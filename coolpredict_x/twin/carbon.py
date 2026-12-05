"""
Carbon Intelligence Engine for COOLPREDICT X.

Computes Scope 2 operational carbon emissions from IT electricity and
cooling electricity under configurable grid carbon intensity (gCO2e/kWh),
plus Carbon Usage Effectiveness (CUE) and carbon-aware scenario analysis.
"""

from typing import Any, Dict, List


def compute_carbon_intelligence(
    it_power_kw: float,
    cooling_power_kw: float,
    grid_carbon_g_kwh: float = 480.0,
    renewable_ppa_pct: float = 0.0,
    embodied_cooling_amortized_kg_hr: float = 1.5,
) -> Dict[str, Any]:
    total_power_kw = it_power_kw + cooling_power_kw
    effective_grid_g_kwh = grid_carbon_g_kwh * (1.0 - max(0.0, min(100.0, renewable_ppa_pct)) / 100.0)

    it_carbon_kg_hr = it_power_kw * effective_grid_g_kwh / 1000.0
    cooling_carbon_kg_hr = cooling_power_kw * effective_grid_g_kwh / 1000.0
    scope2_total_kg_hr = it_carbon_kg_hr + cooling_carbon_kg_hr
    total_with_amortized_kg_hr = scope2_total_kg_hr + embodied_cooling_amortized_kg_hr

    cue_kg_per_kwh_it = scope2_total_kg_hr / max(it_power_kw, 1e-6)
    annual_tons_co2e = scope2_total_kg_hr * 8760.0 / 1000.0

    # Carbon-aware sensitivity across grid intensities
    scenarios: List[Dict[str, float]] = []
    for g in [50, 200, 450, 710, 900]:
        eff_g = g * (1.0 - renewable_ppa_pct / 100.0)
        kg_hr = total_power_kw * eff_g / 1000.0
        scenarios.append({
            "grid_intensity_g_kwh": float(g),
            "scope2_kg_hr": round(kg_hr, 2),
            "cooling_share_kg_hr": round(cooling_power_kw * eff_g / 1000.0, 2),
        })

    return {
        "grid_carbon_g_kwh": round(grid_carbon_g_kwh, 1),
        "renewable_ppa_pct": round(renewable_ppa_pct, 1),
        "effective_grid_g_kwh": round(effective_grid_g_kwh, 1),
        "it_carbon_kg_hr": round(it_carbon_kg_hr, 2),
        "cooling_carbon_kg_hr": round(cooling_carbon_kg_hr, 2),
        "scope2_total_kg_hr": round(scope2_total_kg_hr, 2),
        "embodied_cooling_amortized_kg_hr": round(embodied_cooling_amortized_kg_hr, 2),
        "total_carbon_kg_hr": round(total_with_amortized_kg_hr, 2),
        "cue_kg_co2_per_kwh_it": round(cue_kg_per_kwh_it, 3),
        "projected_annual_tons_co2e": round(annual_tons_co2e, 1),
        "grid_sensitivity_scenarios": scenarios,
    }
