"""
Multi-Objective Sustainability Optimizer for COOLPREDICT X.

Optimizes 5 competing objectives:
1. Total Energy (kW)
2. Direct Water Consumption (L/hr)
3. Carbon Emissions (kgCO2e/hr)
4. Operating Cost (USD/hr)
5. Thermal Risk (projected temperature margin)

Implements:
- Weighted-Sum Optimization (explicit user preference weights)
- NSGA-II Pareto Optimization (non-dominated sorting + crowding distance)
- Hard thermal & water-cap constraint handling
- Weight sensitivity analysis
"""

from typing import Any, Dict, List, Tuple

import numpy as np

from coolpredict_x.config import STRATEGY_KEYS
from coolpredict_x.twin.cooling import evaluate_cooling_strategy


def _evaluate_candidate(
    strategy_idx: int,
    workload_shift_pct: float,
    base_it_kw: float,
    rack_power_kw: float,
    ambient_temp_c: float,
    humidity_pct: float,
    current_server_temp_c: float,
    grid_carbon_g_kwh: float,
    water_stress_index: float,
    water_limit_l_hr: float,
) -> Dict[str, Any]:
    s_key = STRATEGY_KEYS[strategy_idx % len(STRATEGY_KEYS)]
    eff_it_kw = base_it_kw * (1.0 - workload_shift_pct / 100.0)
    eff_rack_kw = rack_power_kw * (1.0 - workload_shift_pct / 100.0)
    res = evaluate_cooling_strategy(
        strategy_key=s_key,
        it_power_kw=eff_it_kw,
        rack_power_kw=eff_rack_kw,
        ambient_temp_c=ambient_temp_c,
        humidity_pct=humidity_pct,
        current_server_temp_c=current_server_temp_c,
        grid_carbon_g_kwh=grid_carbon_g_kwh,
        water_stress_index=water_stress_index,
        water_limit_l_hr=water_limit_l_hr,
    )
    thermal_risk_val = max(0.0, res["projected_temp_c"] - 65.0)
    if not res["feasible"]:
        thermal_risk_val += 100.0

    res["workload_deferral_pct"] = round(workload_shift_pct, 1)
    res["thermal_risk_metric"] = round(thermal_risk_val, 2)
    return res


def run_weighted_optimization(
    weights: Dict[str, float],
    base_it_kw: float = 350.0,
    rack_power_kw: float = 25.0,
    ambient_temp_c: float = 28.0,
    humidity_pct: float = 55.0,
    current_server_temp_c: float = 65.0,
    grid_carbon_g_kwh: float = 480.0,
    water_stress_index: float = 3.2,
    water_limit_l_hr: float = 1200.0,
    allow_workload_deferral: bool = True,
) -> Dict[str, Any]:
    deferral_grid = [0.0, 10.0, 20.0] if allow_workload_deferral else [0.0]
    candidates: List[Dict[str, Any]] = []
    for idx in range(len(STRATEGY_KEYS)):
        for d in deferral_grid:
            candidates.append(
                _evaluate_candidate(
                    idx, d, base_it_kw, rack_power_kw, ambient_temp_c, humidity_pct,
                    current_server_temp_c, grid_carbon_g_kwh, water_stress_index, water_limit_l_hr
                )
            )

    feasible = [c for c in candidates if c["feasible"]]
    pool = feasible if feasible else candidates

    # Min-max normalize objectives across pool
    keys = ["total_power_kw", "direct_water_consumption_l_hr", "carbon_kg_hr", "operating_cost_usd_hr", "thermal_risk_metric"]
    w_map = {
        "total_power_kw": weights.get("energy", 0.2),
        "direct_water_consumption_l_hr": weights.get("water", 0.25),
        "carbon_kg_hr": weights.get("carbon", 0.2),
        "operating_cost_usd_hr": weights.get("cost", 0.15),
        "thermal_risk_metric": weights.get("thermal_risk", 0.2),
    }
    w_sum = sum(w_map.values()) or 1.0
    for k in w_map:
        w_map[k] /= w_sum

    mins = {k: min(c[k] for c in pool) for k in keys}
    maxs = {k: max(c[k] for c in pool) for k in keys}

    for c in pool:
        score = 0.0
        for k in keys:
            denom = max(maxs[k] - mins[k], 1e-6)
            score += w_map[k] * ((c[k] - mins[k]) / denom)
        if not c["feasible"]:
            score += 10.0
        c["weighted_score"] = round(score, 4)

    ranked = sorted(pool, key=lambda x: x["weighted_score"])
    return {
        "best_solution": ranked[0],
        "ranked_solutions": ranked[:10],
        "feasible_count": len(feasible),
        "note": "No single solution is universally optimal; ranking depends on the selected objective weights.",
    }


def _fast_non_dominated_sort(objs: np.ndarray) -> List[List[int]]:
    n = len(objs)
    S = [[] for _ in range(n)]
    n_dom = np.zeros(n, dtype=int)
    fronts: List[List[int]] = [[]]

    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            p_le_q = np.all(objs[p] <= objs[q]) and np.any(objs[p] < objs[q])
            q_le_p = np.all(objs[q] <= objs[p]) and np.any(objs[q] < objs[p])
            if p_le_q:
                S[p].append(q)
            elif q_le_p:
                n_dom[p] += 1
        if n_dom[p] == 0:
            fronts[0].append(p)

    i = 0
    while fronts[i]:
        nxt: List[int] = []
        for p in fronts[i]:
            for q in S[p]:
                n_dom[q] -= 1
                if n_dom[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return [f for f in fronts if f]


def _crowding_distance(objs: np.ndarray, front: List[int]) -> np.ndarray:
    m = objs.shape[1]
    dist = np.zeros(len(front))
    if len(front) <= 2:
        dist[:] = np.inf
        return dist
    f_objs = objs[front]
    for obj_i in range(m):
        order = np.argsort(f_objs[:, obj_i])
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        span = f_objs[order[-1], obj_i] - f_objs[order[0], obj_i]
        if span <= 1e-9:
            continue
        for k in range(1, len(front) - 1):
            dist[order[k]] += (f_objs[order[k + 1], obj_i] - f_objs[order[k - 1], obj_i]) / span
    return dist


def run_nsga2_pareto(
    base_it_kw: float = 350.0,
    rack_power_kw: float = 25.0,
    ambient_temp_c: float = 28.0,
    humidity_pct: float = 55.0,
    current_server_temp_c: float = 65.0,
    grid_carbon_g_kwh: float = 480.0,
    water_stress_index: float = 3.2,
    water_limit_l_hr: float = 1200.0,
    pop_size: int = 36,
    generations: int = 20,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    NSGA-II evolutionary multi-objective optimization over:
      x[0] in [0, 5] (strategy index)
      x[1] in [0, 25] (flexible workload deferral %)
    Minimizes [total_power_kw, direct_water_consumption_l_hr, carbon_kg_hr, operating_cost_usd_hr, thermal_risk_metric].
    """
    rng = np.random.default_rng(seed)
    # Population: (strategy_idx, deferral_pct)
    pop_s = rng.integers(0, len(STRATEGY_KEYS), size=pop_size)
    pop_d = rng.uniform(0.0, 25.0, size=pop_size)

    def eval_pop(s_arr, d_arr) -> Tuple[List[Dict[str, Any]], np.ndarray]:
        recs = [
            _evaluate_candidate(
                int(s), float(d), base_it_kw, rack_power_kw, ambient_temp_c, humidity_pct,
                current_server_temp_c, grid_carbon_g_kwh, water_stress_index, water_limit_l_hr
            )
            for s, d in zip(s_arr, d_arr)
        ]
        objs = np.array([
            [
                r["total_power_kw"] + (0 if r["feasible"] else 1e4),
                r["direct_water_consumption_l_hr"] + (0 if r["feasible"] else 1e4),
                r["carbon_kg_hr"] + (0 if r["feasible"] else 1e4),
                r["operating_cost_usd_hr"] + (0 if r["feasible"] else 1e4),
                r["thermal_risk_metric"],
            ]
            for r in recs
        ])
        return recs, objs

    for _ in range(generations):
        # Offspring via crossover + mutation
        off_s = pop_s.copy()
        off_d = pop_d.copy()
        for i in range(0, pop_size - 1, 2):
            if rng.random() < 0.8:
                off_s[i], off_s[i + 1] = off_s[i + 1], off_s[i]
                alpha = rng.random()
                d1 = alpha * pop_d[i] + (1 - alpha) * pop_d[i + 1]
                d2 = (1 - alpha) * pop_d[i] + alpha * pop_d[i + 1]
                off_d[i], off_d[i + 1] = d1, d2
            if rng.random() < 0.25:
                off_s[i] = rng.integers(0, len(STRATEGY_KEYS))
            if rng.random() < 0.35:
                off_d[i] = float(np.clip(off_d[i] + rng.normal(0, 4.0), 0.0, 25.0))

        comb_s = np.concatenate([pop_s, off_s])
        comb_d = np.concatenate([pop_d, off_d])
        _, comb_objs = eval_pop(comb_s, comb_d)
        fronts = _fast_non_dominated_sort(comb_objs)

        new_idx: List[int] = []
        for f in fronts:
            if len(new_idx) + len(f) <= pop_size:
                new_idx.extend(f)
            else:
                cd = _crowding_distance(comb_objs, f)
                order = np.argsort(-cd)
                needed = pop_size - len(new_idx)
                new_idx.extend([f[k] for k in order[:needed]])
                break

        pop_s = comb_s[new_idx]
        pop_d = comb_d[new_idx]

    final_recs, final_objs = eval_pop(pop_s, pop_d)
    fronts = _fast_non_dominated_sort(final_objs)
    pareto_idx = fronts[0] if fronts else list(range(len(final_recs)))

    # Deduplicate similar solutions on Pareto front
    seen = set()
    pareto_front: List[Dict[str, Any]] = []
    for idx in pareto_idx:
        r = final_recs[idx]
        sig = (r["strategy_key"], round(r["workload_deferral_pct"], 0))
        if sig not in seen and r["feasible"]:
            seen.add(sig)
            pareto_front.append(r)

    if not pareto_front:
        pareto_front = [final_recs[i] for i in pareto_idx[:5]]

    return {
        "pareto_front": pareto_front,
        "pareto_size": len(pareto_front),
        "generations": generations,
        "population_size": pop_size,
        "tradeoff_note": "Each Pareto-optimal point improves at least one objective (energy, water, carbon, cost, thermal risk) at the expense of another.",
    }


def weight_sensitivity_analysis(**kwargs) -> List[Dict[str, Any]]:
    profiles = {
        "Water-First": {"energy": 0.10, "water": 0.55, "carbon": 0.15, "cost": 0.10, "thermal_risk": 0.10},
        "Carbon-First": {"energy": 0.15, "water": 0.15, "carbon": 0.50, "cost": 0.10, "thermal_risk": 0.10},
        "Cost-First": {"energy": 0.15, "water": 0.10, "carbon": 0.10, "cost": 0.55, "thermal_risk": 0.10},
        "Thermal-Safety-First": {"energy": 0.10, "water": 0.15, "carbon": 0.10, "cost": 0.10, "thermal_risk": 0.55},
        "Balanced": {"energy": 0.20, "water": 0.25, "carbon": 0.20, "cost": 0.15, "thermal_risk": 0.20},
    }
    rows = []
    for name, w in profiles.items():
        res = run_weighted_optimization(weights=w, **kwargs)
        best = res["best_solution"]
        rows.append({
            "priority_profile": name,
            "recommended_strategy": best["strategy_key"],
            "workload_deferral_pct": best["workload_deferral_pct"],
            "total_power_kw": best["total_power_kw"],
            "direct_water_l_hr": best["direct_water_consumption_l_hr"],
            "carbon_kg_hr": best["carbon_kg_hr"],
            "operating_cost_usd_hr": best["operating_cost_usd_hr"],
            "projected_temp_c": best["projected_temp_c"],
        })
    return rows
