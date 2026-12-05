import pandas as pd

from coolpredict_x.data.pipeline import generate_synthetic_dataset, load_and_prepare_dataset
from coolpredict_x.ml.explainability import explain_instance, global_feature_importance
from coolpredict_x.ml.trainer import train_full_bundle
from coolpredict_x.ml.uncertainty import assess_prediction_uncertainty


def test_training_uncertainty_and_shap():
    df = generate_synthetic_dataset(rows=240, seed=42)
    art = load_and_prepare_dataset(df, provenance="SYNTHETIC", dataset_name="unit_test")
    bundle = train_full_bundle(art, seed=42)

    assert len(bundle["regression_benchmark"]) >= 6
    assert len(bundle["classification_benchmark"]) >= 6
    assert 0.0 <= bundle["metrics"]["pi_90_coverage"] <= 1.0

    # Normal in-distribution point
    in_dist = df[bundle["feature_order"]].iloc[[10]]
    res_in = assess_prediction_uncertainty(bundle, in_dist)
    assert res_in["pi_90_lower_c"] <= res_in["pi_90_upper_c"]
    assert res_in["thermal_risk"]["level"] in {"LOW", "MODERATE", "HIGH", "CRITICAL"}

    # Extreme out-of-distribution point
    ood = in_dist.copy()
    ood["ambient_temp_c"] = 75.0
    ood["workload_intensity"] = 140.0
    res_ood = assess_prediction_uncertainty(bundle, ood)
    assert res_ood["is_ood"] is True
    assert res_ood["confidence_label"] == "LOW_UNCERTAIN"

    # SHAP local and global
    exp = explain_instance(bundle, in_dist, background_df=df)
    assert set(exp["regressor_shap"].keys()) == set(bundle["feature_order"])
    assert len(exp["narrative"]) > 20
    g_imp = global_feature_importance(bundle, df, max_samples=50)
    assert len(g_imp["regressor_global_importance"]) == len(bundle["feature_order"])
