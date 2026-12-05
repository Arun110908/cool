"""
Water Intelligence Engine for COOLPREDICT X.

Explicitly distinguishes:
- Water Withdrawal: total water drawn from municipal/surface source (includes blowdown/return)
- Water Consumption: water evaporated or lost on-site (not returned to local watershed)
- Indirect Water Footprint: off-site consumptive water from electricity generation (EWIF)
- Total Water Footprint: Direct Consumption + Indirect Water (no double counting of withdrawal)

Also computes Water Usage Effectiveness (WUE = Direct Annual/Hourly Water L / IT kWh),
regional water-stress risk, water availability restrictions, and rainwater harvesting offsets.
"""

from typing import Any, Dict


def compute_water_intelligence(
    it_power_kw: float,
    cooling_power_kw: float,
    direct_consumption_l_hr: float,
    direct_withdrawal_l_hr: float,
    water_stress_index: float = 3.2,
    electricity_water_l_kwh: float = 1.8,
    rainwater_catchment_area_m2: float = 1200.0,
    annual_rainfall_mm: float = 1000.0,
    rainwater_runoff_coeff: float = 0.80,
    municipal_water_cap_l_hr: float = 1200.0,
    region_name: str = "Configurable Region",
) -> Dict[str, Any]:
    total_power_kw = it_power_kw + cooling_power_kw
    # Indirect water footprint from electricity (IT + Cooling)
    indirect_it_water_l_hr = it_power_kw * electricity_water_l_kwh
    indirect_cooling_water_l_hr = cooling_power_kw * electricity_water_l_kwh
    indirect_total_l_hr = indirect_it_water_l_hr + indirect_cooling_water_l_hr

    # Avoid double counting: Total Consumptive Footprint = Direct Consumption + Indirect Electricity Consumption
    total_consumptive_footprint_l_hr = direct_consumption_l_hr + indirect_total_l_hr

    # WUE (Liters of direct water per kWh of IT energy)
    wue_l_per_kwh = direct_consumption_l_hr / max(it_power_kw, 1e-6)
    total_wue_l_per_kwh = total_consumptive_footprint_l_hr / max(it_power_kw, 1e-6)

    # Rainwater harvesting potential (1 mm rain on 1 m2 = 1 L)
    annual_rain_l = rainwater_catchment_area_m2 * annual_rainfall_mm * rainwater_runoff_coeff
    avg_rainwater_offset_l_hr = annual_rain_l / 8760.0
    net_municipal_withdrawal_l_hr = max(0.0, direct_withdrawal_l_hr - avg_rainwater_offset_l_hr)
    rainwater_coverage_pct = min(100.0, 100.0 * avg_rainwater_offset_l_hr / max(direct_withdrawal_l_hr, 1e-6))

    # Scarcity-adjusted water impact (WRI Aqueduct-style 0-5 weighting)
    stress_tier = (
        "EXTREMELY HIGH" if water_stress_index >= 4.0 else
        "HIGH" if water_stress_index >= 3.0 else
        "MEDIUM-HIGH" if water_stress_index >= 2.0 else
        "LOW-MEDIUM"
    )
    scarcity_weighted_l_hr = direct_consumption_l_hr * (1.0 + 0.4 * water_stress_index)
    exceeds_municipal_cap = net_municipal_withdrawal_l_hr > municipal_water_cap_l_hr

    return {
        "region_name": region_name,
        "water_stress_index": round(water_stress_index, 2),
        "water_stress_tier": stress_tier,
        "direct_water_withdrawal_l_hr": round(direct_withdrawal_l_hr, 2),
        "direct_water_consumption_l_hr": round(direct_consumption_l_hr, 2),
        "indirect_water_it_l_hr": round(indirect_it_water_l_hr, 2),
        "indirect_water_cooling_l_hr": round(indirect_cooling_water_l_hr, 2),
        "indirect_water_total_l_hr": round(indirect_total_l_hr, 2),
        "total_water_footprint_l_hr": round(total_consumptive_footprint_l_hr, 2),
        "wue_direct_l_kwh": round(wue_l_per_kwh, 3),
        "wue_total_footprint_l_kwh": round(total_wue_l_per_kwh, 3),
        "rainwater_offset_l_hr": round(avg_rainwater_offset_l_hr, 2),
        "rainwater_coverage_pct": round(rainwater_coverage_pct, 1),
        "net_municipal_withdrawal_l_hr": round(net_municipal_withdrawal_l_hr, 2),
        "municipal_water_cap_l_hr": round(municipal_water_cap_l_hr, 2),
        "exceeds_municipal_cap": bool(exceeds_municipal_cap),
        "scarcity_weighted_water_l_hr": round(scarcity_weighted_l_hr, 2),
        "accounting_note": (
            "Total Water Footprint = Direct Consumption + Indirect Electricity Water Footprint. "
            "Withdrawal is reported separately from Consumption to avoid double counting."
        ),
    }
