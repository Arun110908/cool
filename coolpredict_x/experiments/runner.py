"""
Reproducible Experiment & Research Lab for COOLPREDICT X.

Executes and logs:
1. Multi-model benchmark (regression & classification)
2. 6-strategy cooling comparison
3. Multi-objective optimization & weight sensitivity
4. Feature ablation study
5. +1 std sensitivity analysis
6. Stress / robustness tests (5 extreme scenarios)
7. Uncertainty & OOD calibration check
8. Controller benchmark (Reactive vs MPC vs Q-Learning vs DQN-Lite)
"""

import datetime as dt
import json
import os
from typing import Any, Dict, List

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

from coolpredict_x.data.pipeline import DatasetArtifact, split_and_scale
from coolpredict_x.ml.uncertainty import assess_prediction_uncertainty
from coolpredict_x.optimization.control import benchmark_controllers
from coolpredict_x.optimization.multi_objective import (
    run_nsga2_pareto,
    weight_sensitivity_analysis,
)
from coolpredict_x.twin.cooling import evaluate_all_cooling_strategies


STRESS_SCENARIOS: Dict[str, Dict[str, float]] = {
    "Extreme Heat Wave": {
        "workload_intensity": 90.0, "ambient_temp_c": 44.0, "humidity_pct": 30.0,
        "hour_of_day": 14, "current_server_temp_c": 88.0, "inlet_temp_c": 31.0,
        "outlet_temp_c": 54.0, "load_trend": 15.0, "it_power_kw": 460.0,
        "grid_carbon_intensity_g_kwh": 680.0, "water_stress_index": 4.4,
    },
    "Cold Night Idle": {
        "workload_intensity": 10.0, "ambient_temp_c": -2.0, "humidity_pct": 55.0,
        "hour_of_day": 3, "current_server_temp_c": 39.0, "inlet_temp_c": 16.5,
        "outlet_temp_c": 27.0, "load_trend": -5.0, "it_power_kw": 140.0,
        "grid_carbon_intensity_g_kwh": 220.0, "water_stress_index": 1.2,
    },
    "Sudden AI Training Spike": {
        "workload_intensity": 96.0, "ambient_temp_c": 26.0, "humidity_pct": 50.0,
        "hour_of_day": 11, "current_server_temp_c": 58.0, "inlet_temp_c": 22.0,
        "outlet_temp_c": 44.0, "load_trend": 24.0, "it_power_kw": 484.0,
        "grid_carbon_intensity_g_kwh": 510.0, "water_stress_index": 3.5,
    },
    "High Humidity Monsoon": {
        "workload_intensity": 55.0, "ambient_temp_c": 29.0, "humidity_pct": 89.0,
        "hour_of_day": 16, "current_server_temp_c": 65.0, "inlet_temp_c": 24.0,
        "outlet_temp_c": 40.0, "load_trend": 4.0, "it_power_kw": 320.0,
        "grid_carbon_intensity_g_kwh": 620.0, "water_stress_index": 3.8,
    },
    "Near-Critical Thermal": {
        "workload_intensity": 75.0, "ambient_temp_c": 36.0, "humidity_pct": 45.0,
        "hour_of_day": 15, "current_server_temp_c": 91.0, "inlet_temp_c": 29.0,
        "outlet_temp_c": 52.0, "load_trend": 6.0, "it_power_kw": 400.0,
        "grid_carbon_intensity_g_kwh": 590.0, "water_stress_index": 4.1,
    },
}


def run_ablation_study(artifact: DatasetArtifact, seed: int = 42) -> List[Dict[str, Any]]:
    df = artifact.df_clean
    full_feats = artifact.feature_columns
    configs = {
        "Full Feature Set": full_feats,
        "Without load_trend": [f for f in full_feats if f != "load_trend"],
        "Without ambient_temp_c": [f for f in full_feats if f != "ambient_temp_c"],
        "Without current_server_temp_c": [f for f in full_feats if f != "current_server_temp_c"],
    }
    rows = []
    for label, feats in configs.items():
        if not feats:
            continue
        sp = split_and_scale(df, feats, temporal=artifact.has_temporal_resolution, seed=seed)
        m = lgb.LGBMRegressor(n_estimators=180, learning_rate=0.05, num_leaves=20, random_state=seed, verbosity=-1)
        m.fit(sp["X_train_s"], sp["yreg_train"])
        pred = m.predict(sp["X_test_s"])
        rows.append({
            "ablation_variant": label,
            "num_features": len(feats),
            "mae_c": round(float(mean_absolute_error(sp["yreg_test"], pred)), 4),
            "r2": round(float(r2_score(sp["yreg_test"], pred)), 4),
        })
    return rows


def run_sensitivity_analysis(bundle: Dict[str, Any], df: pd.DataFrame) -> List[Dict[str, Any]]:
    feats = bundle["feature_order"]
    base_row = df[feats].mean().to_frame().T
    base_scaled = pd.DataFrame(bundle["scaler"].transform(base_row), columns=feats)
    base_pred = float(bundle["regressor"].predict(base_scaled)[0])

    rows = []
    for f in feats:
        pert = base_row.copy()
        pert[f] = pert[f] + float(df[f].std())
        pert_s = pd.DataFrame(bundle["scaler"].transform(pert), columns=feats)
        new_pred = float(bundle["regressor"].predict(pert_s)[0])
        rows.append({
            "feature": f,
            "delta_temp_c_per_1std": round(new_pred - base_pred, 3),
        })
    return sorted(rows, key=lambda x: -abs(x["delta_temp_c_per_1std"]))


def run_stress_tests(bundle: Dict[str, Any]) -> List[Dict[str, Any]]:
    feats = bundle["feature_order"]
    rows = []
    for name, sc in STRESS_SCENARIOS.items():
        row_df = pd.DataFrame([{f: sc.get(f, 0.0) for f in feats}])
        res = assess_prediction_uncertainty(bundle, row_df)
        rows.append({
            "scenario": name,
            "predicted_temp_c": res["predicted_temp_c"],
            "pi_90_range": f"[{res['pi_90_lower_c']}, {res['pi_90_upper_c']}]",
            "recommended_method": res["recommended_method"],
            "confidence_label": res["confidence_label"],
            "thermal_risk": res["thermal_risk"]["level"],
            "is_ood": res["is_ood"],
        })
    return rows


def run_full_experiment_suite(
    artifact: DatasetArtifact,
    bundle: Dict[str, Any],
    output_dir: str = None,
) -> Dict[str, Any]:
    seed = bundle.get("seed", 42)
    exp_id = f"exp-{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"

    cooling_bench = evaluate_all_cooling_strategies(
        it_power_kw=350.0,
        rack_power_kw=25.0,
        ambient_temp_c=30.0,
        humidity_pct=60.0,
        current_server_temp_c=65.0,
        grid_carbon_g_kwh=480.0,
        water_stress_index=3.5,
    )
    nsga2 = run_nsga2_pareto(seed=seed)
    weight_sens = weight_sensitivity_analysis()
    ablation = run_ablation_study(artifact, seed=seed)
    sensitivity = run_sensitivity_analysis(bundle, artifact.df_clean)
    stress = run_stress_tests(bundle)
    controllers = benchmark_controllers(n_episodes=60, steps=20, seed=seed)

    # OOD sanity check on extreme synthetic out-of-range point
    feats = bundle["feature_order"]
    ood_row = artifact.df_clean[feats].mean().to_frame().T
    ood_row["ambient_temp_c"] = 62.0
    ood_row["workload_intensity"] = 125.0
    ood_probe = assess_prediction_uncertainty(bundle, ood_row)

    report = {
        "experiment_id": exp_id,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "dataset_name": artifact.dataset_name,
        "dataset_provenance": artifact.provenance,
        "dataset_version_hash": artifact.version_hash,
        "model_id": bundle["model_id"],
        "random_seed": seed,
        "primary_metrics": bundle["metrics"],
        "regression_benchmark": bundle["regression_benchmark"],
        "classification_benchmark": bundle["classification_benchmark"],
        "secondary_metrics": bundle["secondary_metrics"],
        "horizon_metrics": bundle["horizon_metrics"],
        "cooling_strategy_benchmark": cooling_bench,
        "nsga2_pareto_front": nsga2["pareto_front"],
        "weight_sensitivity": weight_sens,
        "ablation_study": ablation,
        "sensitivity_analysis": sensitivity,
        "stress_tests": stress,
        "ood_probe_check": {
            "is_ood": ood_probe["is_ood"],
            "confidence_label": ood_probe["confidence_label"],
            "mahalanobis_distance": ood_probe["mahalanobis_distance"],
        },
        "controller_benchmark": controllers,
    }

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "latest_experiment_results.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        pd.DataFrame(bundle["regression_benchmark"]).to_csv(
            os.path.join(output_dir, "regression_benchmark.csv"), index=False
        )
        pd.DataFrame(cooling_bench).to_csv(
            os.path.join(output_dir, "cooling_benchmark.csv"), index=False
        )
        pd.DataFrame(controllers).to_csv(
            os.path.join(output_dir, "controller_benchmark.csv"), index=False
        )

    return report
