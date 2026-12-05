"""
Configurable engineering assumptions, cooling technology parameters,
regional water-stress profiles, grid carbon intensities, and ASHRAE-inspired
thermal safety envelopes.

All parameters are explicitly documented and configurable so no simulation
assumptions are hidden.
"""

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class CoolingStrategySpec:
    key: str
    name: str
    color: str
    cooling_power_ratio: float      # Cooling kW per kW of IT load (PUE - 1)
    water_consumption_l_per_kwh_it: float  # Direct evaporative/consumptive L per kWh IT
    water_withdrawal_multiplier: float     # Withdrawal / Consumption ratio (>= 1.0)
    thermal_effectiveness: float    # 0-1 heat rejection effectiveness
    maintenance_cost_usd_hr: float  # Base O&M cost per hour (for 500 kW reference)
    max_ambient_c: float            # Practical ambient upper limit (°C)
    max_humidity_pct: float         # Practical relative humidity upper limit (%)
    min_rack_kw: float              # Minimum rack density where economically viable
    max_rack_kw: float              # Maximum rack density safely supported (kW/rack)
    applicability: str
    assumptions_source: str


COOLING_STRATEGIES: Dict[str, CoolingStrategySpec] = {
    "conventional_air": CoolingStrategySpec(
        key="conventional_air",
        name="Conventional CRAC/CRAH Air Cooling",
        color="#94A3B8",
        cooling_power_ratio=0.45,
        water_consumption_l_per_kwh_it=0.20,
        water_withdrawal_multiplier=1.25,
        thermal_effectiveness=0.55,
        maintenance_cost_usd_hr=6.5,
        max_ambient_c=42.0,
        max_humidity_pct=90.0,
        min_rack_kw=2.0,
        max_rack_kw=15.0,
        applicability="Legacy low-to-medium density racks (<15 kW/rack); high PUE (~1.45).",
        assumptions_source="ASHRAE TC 9.9 (2021) & LBNL Data Center Energy Report (2024)",
    ),
    "air_economizer": CoolingStrategySpec(
        key="air_economizer",
        name="Air-Side Economization (Free Cooling)",
        color="#10B981",
        cooling_power_ratio=0.14,
        water_consumption_l_per_kwh_it=0.05,
        water_withdrawal_multiplier=1.10,
        thermal_effectiveness=0.62,
        maintenance_cost_usd_hr=4.2,
        max_ambient_c=22.0,
        max_humidity_pct=75.0,
        min_rack_kw=2.0,
        max_rack_kw=20.0,
        applicability="Cool/temperate climates when outdoor air <= 22 C and RH <= 75%.",
        assumptions_source="ASHRAE TC 9.9 Free-Cooling Envelope (2021)",
    ),
    "evaporative": CoolingStrategySpec(
        key="evaporative",
        name="Evaporative Cooling Tower",
        color="#EF4444",
        cooling_power_ratio=0.22,
        water_consumption_l_per_kwh_it=1.80,
        water_withdrawal_multiplier=1.40,
        thermal_effectiveness=0.76,
        maintenance_cost_usd_hr=7.8,
        max_ambient_c=45.0,
        max_humidity_pct=70.0,
        min_rack_kw=5.0,
        max_rack_kw=30.0,
        applicability="Low-energy cooling in dry climates, but highest direct water use; degraded in high humidity.",
        assumptions_source="Mytton (2021) npj Clean Water; Li et al. (2023) arXiv:2304.03271",
    ),
    "liquid_direct": CoolingStrategySpec(
        key="liquid_direct",
        name="Direct-to-Chip Liquid Cooling (Closed-Loop)",
        color="#0EA5E9",
        cooling_power_ratio=0.11,
        water_consumption_l_per_kwh_it=0.12,
        water_withdrawal_multiplier=1.15,
        thermal_effectiveness=0.88,
        maintenance_cost_usd_hr=8.5,
        max_ambient_c=46.0,
        max_humidity_pct=95.0,
        min_rack_kw=15.0,
        max_rack_kw=80.0,
        applicability="High-density AI/GPU clusters (15-80 kW/rack); minimal direct water loss.",
        assumptions_source="NVIDIA DSX Reference Design / ASHRAE Liquid Cooling Guidelines",
    ),
    "immersion": CoolingStrategySpec(
        key="immersion",
        name="Single-Phase Immersion Cooling",
        color="#8B5CF6",
        cooling_power_ratio=0.07,
        water_consumption_l_per_kwh_it=0.03,
        water_withdrawal_multiplier=1.05,
        thermal_effectiveness=0.95,
        maintenance_cost_usd_hr=10.5,
        max_ambient_c=48.0,
        max_humidity_pct=98.0,
        min_rack_kw=30.0,
        max_rack_kw=120.0,
        applicability="Ultra-high-density AI/HPC racks (>30 kW/rack); near-zero water use; requires specialized chassis.",
        assumptions_source="ASHRAE Liquid/Immersion Literature & Li et al. (2023)",
    ),
    "hybrid": CoolingStrategySpec(
        key="hybrid",
        name="Hybrid (Economizer + Direct Liquid Trim)",
        color="#F59E0B",
        cooling_power_ratio=0.12,
        water_consumption_l_per_kwh_it=0.18,
        water_withdrawal_multiplier=1.20,
        thermal_effectiveness=0.84,
        maintenance_cost_usd_hr=7.2,
        max_ambient_c=44.0,
        max_humidity_pct=90.0,
        min_rack_kw=8.0,
        max_rack_kw=60.0,
        applicability="Mixed-density facilities balancing free-air economization with liquid trim for peak loads.",
        assumptions_source="Composite engineering model (ASHRAE + closed-loop CDU trim)",
    ),
}

STRATEGY_KEYS: List[str] = list(COOLING_STRATEGIES.keys())

# Regional presets (illustrative scenario profiles; user-configurable in UI/API)
REGION_PROFILES: Dict[str, Dict[str, float]] = {
    "Chennai, India (High Water Stress / High Grid Carbon)": {
        "water_stress_index": 4.4,
        "grid_carbon_g_kwh": 710.0,
        "electricity_water_l_kwh": 2.1,
        "electricity_price_usd_kwh": 0.11,
        "water_price_usd_m3": 2.40,
        "annual_rainfall_mm": 1400.0,
    },
    "Phoenix, USA (Arid / High Water Stress)": {
        "water_stress_index": 4.1,
        "grid_carbon_g_kwh": 390.0,
        "electricity_water_l_kwh": 1.8,
        "electricity_price_usd_kwh": 0.12,
        "water_price_usd_m3": 2.80,
        "annual_rainfall_mm": 210.0,
    },
    "Singapore (Tropical / High Stress / Moderate Carbon)": {
        "water_stress_index": 3.8,
        "grid_carbon_g_kwh": 410.0,
        "electricity_water_l_kwh": 1.5,
        "electricity_price_usd_kwh": 0.18,
        "water_price_usd_m3": 2.75,
        "annual_rainfall_mm": 2160.0,
    },
    "Dublin, Ireland (Temperate / Low-Med Stress)": {
        "water_stress_index": 1.4,
        "grid_carbon_g_kwh": 280.0,
        "electricity_water_l_kwh": 1.1,
        "electricity_price_usd_kwh": 0.21,
        "water_price_usd_m3": 1.60,
        "annual_rainfall_mm": 760.0,
    },
    "Stockholm, Sweden (Cold / Low Stress / Low Carbon)": {
        "water_stress_index": 0.6,
        "grid_carbon_g_kwh": 45.0,
        "electricity_water_l_kwh": 0.5,
        "electricity_price_usd_kwh": 0.09,
        "water_price_usd_m3": 1.20,
        "annual_rainfall_mm": 540.0,
    },
}

THERMAL_THRESHOLDS = {
    "inlet_recommended_min_c": 18.0,
    "inlet_recommended_max_c": 27.0,
    "inlet_allowable_max_c": 32.0,
    "server_moderate_c": 70.0,
    "server_high_c": 82.0,
    "server_critical_c": 90.0,
    "server_safety_ceiling_c": 95.0,
}

BASE_FEATURE_ORDER = [
    "workload_intensity",
    "ambient_temp_c",
    "humidity_pct",
    "hour_of_day",
    "current_server_temp_c",
    "load_trend",
]

EXTENDED_FEATURE_ORDER = [
    "workload_intensity",
    "ambient_temp_c",
    "humidity_pct",
    "hour_of_day",
    "current_server_temp_c",
    "inlet_temp_c",
    "outlet_temp_c",
    "load_trend",
    "it_power_kw",
    "grid_carbon_intensity_g_kwh",
    "water_stress_index",
]
