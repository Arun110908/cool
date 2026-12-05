"""
Uncertainty & Risk Intelligence Module for COOLPREDICT X.

Provides:
- 90% prediction intervals via quantile regression (q=0.05, q=0.95)
- Mahalanobis & feature-wise Z-score Out-of-Distribution (OOD) detection
- Confidence classification (HIGH / MODERATE / LOW_UNCERTAIN)
- Data quality & domain-boundary warnings
- ASHRAE-informed 4-tier thermal risk classification
"""

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from coolpredict_x.config import THERMAL_THRESHOLDS


def classify_thermal_risk(predicted_temp_c: float, upper_95_c: float) -> Dict[str, Any]:
    if predicted_temp_c >= THERMAL_THRESHOLDS["server_critical_c"] or upper_95_c >= THERMAL_THRESHOLDS["server_safety_ceiling_c"]:
        level = "CRITICAL"
        color = "#EF4444"
        action = "Immediate cooling escalation or workload shedding required."
    elif predicted_temp_c >= THERMAL_THRESHOLDS["server_high_c"]:
        level = "HIGH"
        color = "#F97316"
        action = "Switch to high-effectiveness cooling (liquid/immersion) proactively."
    elif predicted_temp_c >= THERMAL_THRESHOLDS["server_moderate_c"]:
        level = "MODERATE"
        color = "#F59E0B"
        action = "Monitor thermal trend; avoid evaporative default unless needed."
    else:
        level = "LOW"
        color = "#10B981"
        action = "Nominal envelope; prioritize free-air or low-water strategies."
    return {"level": level, "color": color, "recommended_action": action}


def assess_prediction_uncertainty(
    bundle: Dict[str, Any],
    row_df: pd.DataFrame,
) -> Dict[str, Any]:
    features = bundle["feature_order"]
    row_ordered = row_df[features].copy()
    scaled = pd.DataFrame(bundle["scaler"].transform(row_ordered), columns=features)

    point_temp = float(bundle["regressor"].predict(scaled)[0])
    q05 = float(bundle["q_low"].predict(scaled)[0])
    q95 = float(bundle["q_high"].predict(scaled)[0])
    lower_c = min(q05, point_temp - 0.5)
    upper_c = max(q95, point_temp + 0.5)
    interval_width = round(upper_c - lower_c, 2)

    proba = bundle["classifier"].predict_proba(scaled)[0]
    pred_idx = int(np.argmax(proba))
    method = str(bundle["label_encoder"].inverse_transform([pred_idx])[0])
    clf_confidence = float(proba[pred_idx])

    # OOD detection via feature-wise z-score & Mahalanobis distance
    ood_stats = bundle["ood_stats"]
    z_scores: Dict[str, float] = {}
    out_of_range_features: List[str] = []
    for f in features:
        val = float(row_ordered.iloc[0][f])
        mu = float(ood_stats["mean"][f])
        sd = float(ood_stats["std"][f])
        z = abs(val - mu) / max(sd, 1e-6)
        z_scores[f] = round(z, 2)
        if val < float(ood_stats["min"][f]) or val > float(ood_stats["max"][f]) or z > 3.0:
            out_of_range_features.append(f)

    cov_inv = np.array(ood_stats["cov_inv"])
    vec = scaled.values[0]
    mahalanobis = float(np.sqrt(max(0.0, vec @ cov_inv @ vec.T)))
    ood_threshold = float(np.sqrt(len(features)) * 2.5)
    is_ood = len(out_of_range_features) > 0 or mahalanobis > ood_threshold

    warnings: List[str] = []
    if is_ood:
        warnings.append(
            f"Out-of-Distribution (OOD) input detected (Mahalanobis={mahalanobis:.2f} > {ood_threshold:.2f}; "
            f"unusual features: {out_of_range_features or ['joint combination']}). Treat prediction as uncertain."
        )
    if interval_width > 10.0:
        warnings.append(f"Wide 90% prediction interval ({interval_width:.1f} C) indicates elevated model uncertainty.")
    if clf_confidence < 0.65:
        warnings.append(f"Low cooling-strategy classification confidence ({clf_confidence:.1%}) near decision boundary.")
    if bundle.get("dataset_provenance") == "SYNTHETIC":
        warnings.append("Model trained on SYNTHETIC simulation data; validate on facility telemetry before production use.")

    if is_ood or interval_width > 12.0 or clf_confidence < 0.55:
        confidence_label = "LOW_UNCERTAIN"
    elif interval_width > 7.5 or clf_confidence < 0.78:
        confidence_label = "MODERATE"
    else:
        confidence_label = "HIGH"

    risk = classify_thermal_risk(point_temp, upper_c)

    return {
        "predicted_temp_c": round(point_temp, 2),
        "pi_90_lower_c": round(lower_c, 2),
        "pi_90_upper_c": round(upper_c, 2),
        "interval_width_c": interval_width,
        "recommended_method": method,
        "method_probabilities": {
            str(cls): round(float(p), 4)
            for cls, p in zip(bundle["label_encoder"].classes_, proba)
        },
        "classifier_confidence": round(clf_confidence, 4),
        "mahalanobis_distance": round(mahalanobis, 3),
        "ood_threshold": round(ood_threshold, 3),
        "is_ood": bool(is_ood),
        "out_of_range_features": out_of_range_features,
        "confidence_label": confidence_label,
        "thermal_risk": risk,
        "warnings": warnings,
    }
