"""
Master Reproducible Experiment & Training Script for COOLPREDICT X.

Generates the versioned synthetic dataset, trains and benchmarks all ML
models, runs the full experiment suite (ablation, sensitivity, stress,
NSGA-II, cooling comparison, controller benchmark), and persists artifacts.
"""

import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from coolpredict_x.data.pipeline import generate_synthetic_dataset, load_and_prepare_dataset
from coolpredict_x.experiments.runner import run_full_experiment_suite
from coolpredict_x.ml.trainer import save_model_bundle, train_full_bundle


def main():
    data_path = os.path.join(ROOT_DIR, "data", "coolpredict_x_synthetic.csv")
    model_path = os.path.join(ROOT_DIR, "models", "coolpredict_x_bundle.joblib")
    exp_dir = os.path.join(ROOT_DIR, "experiments_output")

    print("[1/3] Generating reproducible SYNTHETIC dataset (3,000 rows, seed=42)...")
    df = generate_synthetic_dataset(rows=3000, seed=42, interval_minutes=30)
    os.makedirs(os.path.dirname(data_path), exist_ok=True)
    df.to_csv(data_path, index=False)

    artifact = load_and_prepare_dataset(
        df, provenance="SYNTHETIC", dataset_name="coolpredict_x_synthetic", seed=42
    )
    print(f"      Dataset hash: {artifact.version_hash} | Temporal: {artifact.has_temporal_resolution}")

    print("[2/3] Training & benchmarking 6+ ML model families + quantile uncertainty...")
    bundle = train_full_bundle(artifact, seed=42)
    save_model_bundle(bundle, model_path)
    print(f"      Best Regressor:  {bundle['best_regressor_name']} (R2={bundle['metrics']['regressor_r2']}, MAE={bundle['metrics']['regressor_mae']} C, RMSE={bundle['metrics']['regressor_rmse']} C)")
    print(f"      Best Classifier: {bundle['best_classifier_name']} (Acc={bundle['metrics']['classifier_accuracy']}, F1={bundle['metrics']['classifier_f1_weighted']})")
    print(f"      90% PI Coverage: {bundle['metrics']['pi_90_coverage']:.1%}")

    print("[3/3] Running full reproducible experiment suite...")
    report = run_full_experiment_suite(artifact, bundle, output_dir=exp_dir)
    print(f"      Saved experiment outputs to {exp_dir} (id={report['experiment_id']})")
    print("      Controller benchmark summary:")
    for c in report["controller_benchmark"]:
        print(
            f"        - {c['controller']:<32} | Temp={c['avg_temp_c']} C | "
            f"Water={c['avg_water_l_step']} L/step | Energy={c['avg_energy_kwh_step']} kWh | "
            f"Violations={c['safety_violations']}"
        )


if __name__ == "__main__":
    main()
