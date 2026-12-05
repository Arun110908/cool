"""
Explainable AI (SHAP) Module for COOLPREDICT X.

Computes local and global SHAP feature attributions for both the
thermal regressor and cooling-strategy classifier, plus plain-language
operator explanations.
"""

from typing import Any, Dict, List

import numpy as np
import pandas as pd
import shap


def _make_explainer(model: Any, background: pd.DataFrame):
    try:
        return shap.TreeExplainer(model)
    except Exception:
        return shap.Explainer(model, background)


def explain_instance(
    bundle: Dict[str, Any],
    row_df: pd.DataFrame,
    background_df: pd.DataFrame = None,
) -> Dict[str, Any]:
    features = bundle["feature_order"]
    row_ordered = row_df[features]
    scaled = pd.DataFrame(bundle["scaler"].transform(row_ordered), columns=features)
    bg = scaled if background_df is None else pd.DataFrame(
        bundle["scaler"].transform(background_df[features].head(100)), columns=features
    )

    reg_exp = _make_explainer(bundle["regressor"], bg)
    reg_vals = np.asarray(reg_exp.shap_values(scaled))[0]
    reg_contrib = {f: round(float(v), 4) for f, v in zip(features, reg_vals)}

    clf_exp = _make_explainer(bundle["classifier"], bg)
    clf_vals_raw = clf_exp.shap_values(scaled)
    pred_idx = int(bundle["classifier"].predict(scaled)[0])
    pred_method = str(bundle["label_encoder"].inverse_transform([pred_idx])[0])

    if isinstance(clf_vals_raw, list):
        clf_vals = np.asarray(clf_vals_raw[pred_idx])[0]
    else:
        arr = np.asarray(clf_vals_raw)
        if arr.ndim == 3:
            clf_vals = arr[0, :, pred_idx]
        else:
            clf_vals = arr[0]

    clf_contrib = {f: round(float(v), 4) for f, v in zip(features, clf_vals)}

    # Plain-language operator narrative
    top_reg = sorted(reg_contrib.items(), key=lambda x: -abs(x[1]))[:3]
    top_clf = sorted(clf_contrib.items(), key=lambda x: -abs(x[1]))[:3]

    reg_reasons = [
        f"{k.replace('_', ' ')} ({'+' if v > 0 else ''}{v:.2f} C)" for k, v in top_reg
    ]
    clf_reasons = [
        f"{k.replace('_', ' ')} ({'supports' if v > 0 else 'opposes'}, {v:+.2f})" for k, v in top_clf
    ]
    narrative = (
        f"Temperature forecast is primarily driven by {', '.join(reg_reasons)}. "
        f"Cooling recommendation '{pred_method}' is primarily shaped by {', '.join(clf_reasons)}."
    )

    return {
        "predicted_method": pred_method,
        "regressor_shap": reg_contrib,
        "classifier_shap": clf_contrib,
        "narrative": narrative,
    }


def global_feature_importance(
    bundle: Dict[str, Any],
    sample_df: pd.DataFrame,
    max_samples: int = 200,
) -> Dict[str, Any]:
    features = bundle["feature_order"]
    sub = sample_df[features].head(max_samples)
    scaled = pd.DataFrame(bundle["scaler"].transform(sub), columns=features)

    reg_exp = _make_explainer(bundle["regressor"], scaled)
    reg_vals = np.asarray(reg_exp.shap_values(scaled))
    mean_abs = np.mean(np.abs(reg_vals), axis=0)
    reg_global = [
        {"feature": f, "mean_abs_shap": round(float(v), 4)}
        for f, v in sorted(zip(features, mean_abs), key=lambda x: -x[1])
    ]

    return {"regressor_global_importance": reg_global}
