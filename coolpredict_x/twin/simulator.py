"""
Predictive Digital Twin Simulator for COOLPREDICT X.

NOTE: This is a configurable SOFTWARE SIMULATION of a data center
thermal, energy, water, and carbon environment -- NOT a live physical
BMS/DCIM hardware connection.
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List

import numpy as np

from coolpredict_x.config import COOLING_STRATEGIES, THERMAL_THRESHOLDS
from coolpredict_x.twin.carbon import compute_carbon_intelligence
from coolpredict_x.twin.water import compute_water_intelligence


@dataclass
class DigitalTwinConfig:
    num_racks: int = 20
    rack_capacity_kw: float = 25.0
    workload_pct: float = 60.0
    cooling_capacity_factor: float = 1.0  # 1.0 = nominal, <1.0 = degraded chiller/pump
    ambient_temp_c: float = 28.0
    humidity_pct: float = 55.0
    strategy_key: str = "liquid_direct"
    grid_carbon_g_kwh: float = 480.0
    water_stress_index: float = 3.2
    electricity_water_l_kwh: float = 1.8
    water_cap_l_hr: float = 1200.0
    horizon_steps: int = 24
    step_minutes: int = 30
    seed: int = 42


def simulate_digital_twin(cfg: DigitalTwinConfig) -> Dict[str, Any]:
    rng = np.random.default_rng(cfg.seed)
    spec = COOLING_STRATEGIES[cfg.strategy_key]

    total_it_capacity_kw = cfg.num_racks * cfg.rack_capacity_kw
    base_it_kw = total_it_capacity_kw * (0.20 + 0.80 * (cfg.workload_pct / 100.0))

    # Initialize thermal state
    server_temp = 35.0 + 0.35 * cfg.workload_pct + 0.20 * cfg.ambient_temp_c
    inlet_temp = 19.0 + 0.18 * max(cfg.ambient_temp_c - 16.0, 0.0)

    trajectory: List[Dict[str, Any]] = []
    violations = 0

    for step in range(cfg.horizon_steps):
        hour = (step * cfg.step_minutes // 60) % 24
        # Mild diurnal ambient & workload ripple
        amb_step = cfg.ambient_temp_c + 2.5 * np.sin(2 * np.pi * (hour - 10) / 24.0)
        wl_step = float(np.clip(cfg.workload_pct + rng.normal(0, 3.0), 5.0, 100.0))
        it_kw = total_it_capacity_kw * (0.20 + 0.80 * (wl_step / 100.0))

        # Effective cooling capacity
        eff = spec.thermal_effectiveness * max(0.3, cfg.cooling_capacity_factor)
        if cfg.strategy_key == "evaporative":
            eff = max(0.25, eff - max(0.0, (cfg.humidity_pct - 60.0) * 0.005))

        heat_gain = 0.16 * wl_step + 0.08 * max(amb_step - 15.0, 0.0)
        cooling_pull = eff * 0.42 * max(server_temp - 22.0, 5.0)
        server_temp = float(np.clip(server_temp + heat_gain - cooling_pull + rng.normal(0, 0.4), 25.0, 108.0))
        inlet_temp = float(np.clip(18.5 + 0.22 * max(amb_step - 16.0, 0.0) + (1.0 - eff) * 5.0, 15.0, 42.0))
        outlet_temp = float(np.clip(inlet_temp + 7.5 + 0.14 * wl_step, 24.0, 75.0))

        if server_temp >= THERMAL_THRESHOLDS["server_safety_ceiling_c"]:
            violations += 1

        cooling_kw = it_kw * spec.cooling_power_ratio / max(0.5, cfg.cooling_capacity_factor)
        direct_cons_l_hr = it_kw * spec.water_consumption_l_per_kwh_it
        direct_withd_l_hr = direct_cons_l_hr * spec.water_withdrawal_multiplier

        water_info = compute_water_intelligence(
            it_power_kw=it_kw,
            cooling_power_kw=cooling_kw,
            direct_consumption_l_hr=direct_cons_l_hr,
            direct_withdrawal_l_hr=direct_withd_l_hr,
            water_stress_index=cfg.water_stress_index,
            electricity_water_l_kwh=cfg.electricity_water_l_kwh,
            municipal_water_cap_l_hr=cfg.water_cap_l_hr,
        )
        carbon_info = compute_carbon_intelligence(
            it_power_kw=it_kw,
            cooling_power_kw=cooling_kw,
            grid_carbon_g_kwh=cfg.grid_carbon_g_kwh,
        )

        trajectory.append({
            "step": step,
            "time_min": step * cfg.step_minutes,
            "hour_of_day": hour,
            "workload_pct": round(wl_step, 1),
            "ambient_temp_c": round(amb_step, 2),
            "inlet_temp_c": round(inlet_temp, 2),
            "server_temp_c": round(server_temp, 2),
            "outlet_temp_c": round(outlet_temp, 2),
            "it_power_kw": round(it_kw, 2),
            "cooling_power_kw": round(cooling_kw, 2),
            "total_power_kw": round(it_kw + cooling_kw, 2),
            "pue": round((it_kw + cooling_kw) / max(it_kw, 1e-6), 3),
            "direct_water_l_hr": water_info["direct_water_consumption_l_hr"],
            "total_water_footprint_l_hr": water_info["total_water_footprint_l_hr"],
            "carbon_kg_hr": carbon_info["scope2_total_kg_hr"],
            "water_cap_exceeded": water_info["exceeds_municipal_cap"],
        })

    step_hrs = cfg.step_minutes / 60.0
    total_energy_kwh = sum(r["total_power_kw"] * step_hrs for r in trajectory)
    total_direct_water_l = sum(r["direct_water_l_hr"] * step_hrs for r in trajectory)
    total_carbon_kg = sum(r["carbon_kg_hr"] * step_hrs for r in trajectory)

    return {
        "simulation_notice": "SOFTWARE_DIGITAL_TWIN_SIMULATION (Not connected to live physical BMS/DCIM hardware)",
        "config": asdict(cfg),
        "strategy_name": spec.name,
        "summary": {
            "total_it_capacity_kw": round(total_it_capacity_kw, 1),
            "avg_server_temp_c": round(float(np.mean([r["server_temp_c"] for r in trajectory])), 2),
            "peak_server_temp_c": round(float(np.max([r["server_temp_c"] for r in trajectory])), 2),
            "avg_pue": round(float(np.mean([r["pue"] for r in trajectory])), 3),
            "total_energy_kwh": round(total_energy_kwh, 2),
            "total_direct_water_l": round(total_direct_water_l, 2),
            "total_carbon_kg": round(total_carbon_kg, 2),
            "thermal_safety_violations": violations,
        },
        "trajectory": trajectory,
    }
