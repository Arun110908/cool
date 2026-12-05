"""
CoolPredict -- Synthetic Data Center Thermal & Cooling Dataset Generator

Generates realistic-shaped (NOT real) sensor data for an AI data center:
workload intensity, ambient conditions, current server temperature --
and derives what cooling strategy SHOULD be used and how much water
that strategy would consume. This lets us train ML models to predict
future thermal load and recommend the most water-efficient cooling
method BEFORE the server overheats (proactive, not reactive).

Cooling methods modeled (matches real industry approaches):
  - air_economizer : free cooling using outside air. ~0 water, only
                      works when ambient temp is low enough.
  - liquid_direct   : direct-to-chip liquid cooling, closed loop.
                      Very low water use, works at almost any ambient temp.
  - immersion       : full immersion cooling. Zero evaporative water use,
                      best for very high sustained loads.
  - evaporative     : traditional water-based cooling tower. Effective but
                      by far the most water-hungry -- the "wasteful default"
                      this project tries to avoid using unless necessary.
"""

import argparse
import os
import numpy as np
import pandas as pd

RANDOM_STATE = 42


def generate(rows: int, seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # --- Sensor inputs (what the system currently observes) ---
    workload_intensity = rng.uniform(5, 100, rows)          # % GPU/CPU utilization
    ambient_temp_c = rng.normal(24, 7, rows).clip(-5, 45)    # outside air temp
    humidity_pct = rng.uniform(20, 90, rows)
    hour_of_day = rng.integers(0, 24, rows)
    current_server_temp_c = (
        35 + 0.35 * workload_intensity + 0.25 * ambient_temp_c
        + rng.normal(0, 3, rows)
    ).clip(30, 95)
    load_trend = rng.uniform(-15, 25, rows)  # predicted load change over next 30 min (%), from a time-series model upstream

    # --- Future thermal load (regression target): what temp will the ---
    # --- server reach in ~30 min if nothing changes ---
    future_server_temp_c = (
        current_server_temp_c + 0.4 * load_trend + rng.normal(0, 2, rows)
    ).clip(30, 100)

    # --- Recommended cooling method (classification target) ---
    # Rule-of-thumb logic mirroring real operator playbooks, used here to
    # LABEL the synthetic data (the ML model then learns to reproduce and
    # generalize this decision from raw sensor readings).
    def pick_method(temp, ambient, workload):
        if temp < 55 and ambient < 20:
            return "air_economizer"
        elif temp < 75:
            return "liquid_direct"
        elif workload > 70 or temp >= 85:
            return "immersion"
        else:
            return "evaporative"

    cooling_method = np.array([
        pick_method(t, a, w) for t, a, w in zip(future_server_temp_c, ambient_temp_c, workload_intensity)
    ])

    # --- Water usage (liters/hour) each method would consume at this load ---
    # Rough relative water intensity per method (illustrative, literature-informed
    # ordering: evaporative >> air_economizer > liquid_direct > immersion)
    base_water = {
        "evaporative": 18.0,
        "air_economizer": 3.0,
        "liquid_direct": 1.2,
        "immersion": 0.3,
    }
    water_usage_l_per_hr = np.array([
        base_water[m] * (1 + w / 100) + rng.normal(0, 0.4, 1)[0]
        for m, w in zip(cooling_method, workload_intensity)
    ]).clip(0.05, None)

    # What water usage WOULD have been if the wasteful default (evaporative,
    # always-on) were used instead -- lets us show "water saved" in the demo.
    baseline_water_l_per_hr = base_water["evaporative"] * (1 + workload_intensity / 100)

    df = pd.DataFrame({
        "workload_intensity": workload_intensity.round(1),
        "ambient_temp_c": ambient_temp_c.round(1),
        "humidity_pct": humidity_pct.round(1),
        "hour_of_day": hour_of_day,
        "current_server_temp_c": current_server_temp_c.round(1),
        "load_trend": load_trend.round(2),
        "future_server_temp_c": future_server_temp_c.round(1),
        "recommended_cooling_method": cooling_method,
        "water_usage_l_per_hr": water_usage_l_per_hr.round(3),
        "baseline_water_l_per_hr": baseline_water_l_per_hr.round(3),
    })
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--output", type=str, default="data/coolpredict_demo.csv")
    args = parser.parse_args()

    df = generate(args.rows, args.seed)
    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Wrote {len(df)} rows to {args.output}")
    print("\nCooling method distribution:")
    print(df["recommended_cooling_method"].value_counts())
    print(f"\nAvg water usage (smart):    {df['water_usage_l_per_hr'].mean():.2f} L/hr")
    print(f"Avg water usage (baseline): {df['baseline_water_l_per_hr'].mean():.2f} L/hr")
    savings_pct = 100 * (1 - df["water_usage_l_per_hr"].sum() / df["baseline_water_l_per_hr"].sum())
    print(f"Estimated water savings:    {savings_pct:.1f}%")
