"""
Intelligent Cooling Strategy Engine for COOLPREDICT X.

Evaluates 6 cooling strategies:
1. Conventional CRAC/CRAH Air Cooling (conventional_air)
2. Air-Side Economization (air_economizer)
3. Direct-to-Chip Liquid Cooling (liquid_direct)
4. Single-Phase Immersion Cooling (immersion)
5. Evaporative Cooling Tower (evaporative)
6. Hybrid Economizer + Direct Liquid Trim (hybrid)

Includes explicit engineering assumptions, applicability gates,
and never assumes every technology fits every facility.
"""

from typing import Any, Dict, List

from coolpredict_x.config import COOLING_STRATEGIES, STRATEGY_KEYS


def evaluate_cooling_strategy(
    strategy_key: str,
    it_power_kw: float,
    rack_power_kw: float,
    ambient_temp_c: float,
    humidity_pct: float,
    current_server_temp_c: float,
    grid_carbon_g_kwh: float = 480.0,
    water_stress_index: float = 3.2,
    electricity_water_l_kwh: float = 1.8,
    electricity_price_usd_kwh: float = 0.12,
    water_price_usd_m3: float = 2.4,
    water_limit_l_hr: float = 1e9,
) -> Dict[str, Any]:
    spec = COOLING_STRATEGIES[strategy_key]

    # Applicability checks
    inapplicable_reasons: List[str] = []
    if ambient_temp_c > spec.max_ambient_c:
        inapplicable_reasons.append(f"Ambient {ambient_temp_c:.1f} C > max {spec.max_ambient_c:.1f} C")
    if humidity_pct > spec.max_humidity_pct:
        inapplicable_reasons.append(f"Humidity {humidity_pct:.1f}% > max {spec.max_humidity_pct:.1f}%")
    if rack_power_kw > spec.max_rack_kw:
        inapplicable_reasons.append(f"Rack density {rack_power_kw:.1f} kW > max {spec.max_rack_kw:.1f} kW")

    # Effective thermal rejection degrades if ambient is high or humidity is high (for evaporative)
    ambient_penalty = max(0.0, (ambient_temp_c - 25.0) * 0.008)
    humidity_penalty = max(0.0, (humidity_pct - 60.0) * 0.006) if strategy_key == "evaporative" else 0.0
    eff = max(0.25, spec.thermal_effectiveness - ambient_penalty - humidity_penalty)

    # Energy & PUE
    cooling_power_kw = it_power_kw * spec.cooling_power_ratio * (1.0 + 0.5 * ambient_penalty)
    total_power_kw = it_power_kw + cooling_power_kw
    pue = total_power_kw / max(it_power_kw, 1e-6)

    # Resulting equilibrium server temperature estimate (software thermal model)
    heat_rise = 0.42 * rack_power_kw + 0.35 * max(ambient_temp_c - 20.0, 0.0)
    equilibrium_temp_c = 34.0 + heat_rise * (1.15 - 0.72 * eff)
    projected_temp_c = 0.55 * current_server_temp_c + 0.45 * equilibrium_temp_c

    # Water (direct consumption vs withdrawal vs indirect electricity footprint)
    direct_consumption_l_hr = it_power_kw * spec.water_consumption_l_per_kwh_it
    direct_withdrawal_l_hr = direct_consumption_l_hr * spec.water_withdrawal_multiplier
    indirect_water_l_hr = total_power_kw * electricity_water_l_kwh
    total_water_footprint_l_hr = direct_consumption_l_hr + indirect_water_l_hr

    if direct_consumption_l_hr > water_limit_l_hr:
        inapplicable_reasons.append(
            f"Direct water {direct_consumption_l_hr:.1f} L/hr exceeds site limit {water_limit_l_hr:.1f} L/hr"
        )

    # Carbon & Operating Cost
    carbon_kg_hr = total_power_kw * grid_carbon_g_kwh / 1000.0
    energy_cost_usd_hr = total_power_kw * electricity_price_usd_kwh
    water_cost_usd_hr = (direct_withdrawal_l_hr / 1000.0) * water_price_usd_m3
    maint_cost_usd_hr = spec.maintenance_cost_usd_hr * (it_power_kw / 500.0)
    total_opex_usd_hr = energy_cost_usd_hr + water_cost_usd_hr + maint_cost_usd_hr

    # Thermal reliability score (0-100)
    thermal_margin_c = 95.0 - projected_temp_c
    thermal_reliability = max(0.0, min(100.0, 50.0 + 2.0 * thermal_margin_c))
    if projected_temp_c >= 90.0:
        inapplicable_reasons.append(f"Projected temp {projected_temp_c:.1f} C violates thermal safety margin")

    feasible = len(inapplicable_reasons) == 0

    # Stress-weighted environmental impact index (lower is better)
    env_impact_score = (
        0.45 * (carbon_kg_hr / max(it_power_kw, 1.0)) * 100.0
        + 0.55 * (direct_consumption_l_hr / max(it_power_kw, 1.0)) * (1.0 + 0.35 * water_stress_index) * 10.0
    )

    return {
        "strategy_key": strategy_key,
        "strategy_name": spec.name,
        "color": spec.color,
        "feasible": feasible,
        "inapplicable_reasons": inapplicable_reasons,
        "thermal_effectiveness": round(eff, 3),
        "pue": round(pue, 3),
        "cooling_power_kw": round(cooling_power_kw, 2),
        "total_power_kw": round(total_power_kw, 2),
        "projected_temp_c": round(projected_temp_c, 2),
        "thermal_reliability_score": round(thermal_reliability, 1),
        "direct_water_consumption_l_hr": round(direct_consumption_l_hr, 2),
        "direct_water_withdrawal_l_hr": round(direct_withdrawal_l_hr, 2),
        "indirect_water_l_hr": round(indirect_water_l_hr, 2),
        "total_water_footprint_l_hr": round(total_water_footprint_l_hr, 2),
        "carbon_kg_hr": round(carbon_kg_hr, 2),
        "operating_cost_usd_hr": round(total_opex_usd_hr, 2),
        "environmental_impact_score": round(env_impact_score, 2),
        "applicability": spec.applicability,
        "assumptions_source": spec.assumptions_source,
    }


def evaluate_all_cooling_strategies(**kwargs) -> List[Dict[str, Any]]:
    results = [evaluate_cooling_strategy(k, **kwargs) for k in STRATEGY_KEYS]
    return sorted(results, key=lambda r: (not r["feasible"], r["environmental_impact_score"]))
