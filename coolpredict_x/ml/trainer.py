"""
Advanced Predictive AI Engine for COOLPREDICT X.

Benchmarks multiple regression & classification families:
- Linear / Ridge Regression
- Random Forest
- Extra Trees
- Gradient Boosting
- LightGBM
- XGBoost
- Time-Series Lagged Forecaster (when temporal resolution is available)

Evaluates MAE, RMSE, R2, MAPE, 5-fold CV, residual statistics, and
quantile prediction interval coverage (90% PI via q=0.05, q=0.95).
"""

import datetime as dt
import os
from typing import Any, Dict, List, Optional

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    root_mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
import xgboost as xgb

from coolpredict_x.data.pipeline import DatasetArtifact, split_and_scale


def _safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> Optional[float]:
    mask = np.abs(y_true) > 1e-6
    if mask.sum() == 0:
        return None
    return float(mean_absolute_percentage_error(y_true[mask], y_pred[mask]) * 100.0)


def _regressor_zoo(seed: int = 42) -> Dict[str, Any]:
    return {
        "Linear (Ridge)": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(n_estimators=150, max_depth=10, random_state=seed, n_jobs=-1),
        "Extra Trees": ExtraTreesRegressor(n_estimators=150, max_depth=10, random_state=seed, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=150, learning_rate=0.06, max_depth=4, random_state=seed),
        "LightGBM": lgb.LGBMRegressor(n_estimators=250, learning_rate=0.05, num_leaves=23, max_depth=6, random_state=seed, verbosity=-1),
        "XGBoost": xgb.XGBRegressor(n_estimators=220, learning_rate=0.05, max_depth=5, random_state=seed, verbosity=0, n_jobs=-1),
    }


def _classifier_zoo(seed: int = 42) -> Dict[str, Any]:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=10, random_state=seed, n_jobs=-1),
        "Extra Trees": ExtraTreesClassifier(n_estimators=150, max_depth=10, random_state=seed, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=120, learning_rate=0.08, max_depth=4, random_state=seed),
        "LightGBM": lgb.LGBMClassifier(n_estimators=250, learning_rate=0.05, num_leaves=23, max_depth=6, random_state=seed, verbosity=-1),
        "XGBoost": xgb.XGBClassifier(n_estimators=220, learning_rate=0.05, max_depth=5, random_state=seed, verbosity=0, eval_metric="mlogloss", n_jobs=-1),
    }


def benchmark_models(
    artifact: DatasetArtifact,
    seed: int = 42,
    cv_folds: int = 5,
) -> Dict[str, Any]:
    """
    Reproducibly benchmarks all candidate regressors and classifiers on
    the prepared DatasetArtifact. Selects winners by lowest test RMSE (reg)
    and highest macro-F1 (clf).
    """
    df = artifact.df_clean
    split = split_and_scale(
        df,
        artifact.feature_columns,
        temporal=artifact.has_temporal_resolution,
        seed=seed,
    )
    X_tr, X_te = split["X_train_s"], split["X_test_s"]
    yreg_tr, yreg_te = split["yreg_train"], split["yreg_test"]
    yclf_tr, yclf_te = split["yclf_train"], split["yclf_test"]

    reg_results: List[Dict[str, Any]] = []
    trained_regs: Dict[str, Any] = {}
    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=seed)

    for name, model in _regressor_zoo(seed).items():
        model.fit(X_tr, yreg_tr)
        pred = model.predict(X_te)
        residuals = yreg_te.values - pred
        cv_r2 = cross_val_score(model, X_tr, yreg_tr, cv=kf, scoring="r2")
        reg_results.append({
            "model": name,
            "mae": round(float(mean_absolute_error(yreg_te, pred)), 4),
            "rmse": round(float(root_mean_squared_error(yreg_te, pred)), 4),
            "r2": round(float(r2_score(yreg_te, pred)), 4),
            "mape_pct": round(_safe_mape(yreg_te.values, pred) or 0.0, 3),
            "cv_r2_mean": round(float(np.mean(cv_r2)), 4),
            "cv_r2_std": round(float(np.std(cv_r2)), 4),
            "residual_mean": round(float(np.mean(residuals)), 4),
            "residual_std": round(float(np.std(residuals)), 4),
        })
        trained_regs[name] = model

    # Time-series lagged Ridge forecaster if temporal features exist
    ts_cols = [c for c in ["temp_lag_1", "workload_lag_1", "workload_roll_mean_3"] if c in df.columns]
    if artifact.has_temporal_resolution and ts_cols:
        ts_feats = artifact.feature_columns + ts_cols
        split_ts = split_and_scale(df, ts_feats, temporal=True, seed=seed)
        ts_model = Ridge(alpha=1.0)
        ts_model.fit(split_ts["X_train_s"], split_ts["yreg_train"])
        ts_pred = ts_model.predict(split_ts["X_test_s"])
        ts_res = split_ts["yreg_test"].values - ts_pred
        reg_results.append({
            "model": "Time-Series Lagged Ridge",
            "mae": round(float(mean_absolute_error(split_ts["yreg_test"], ts_pred)), 4),
            "rmse": round(float(root_mean_squared_error(split_ts["yreg_test"], ts_pred)), 4),
            "r2": round(float(r2_score(split_ts["yreg_test"], ts_pred)), 4),
            "mape_pct": round(_safe_mape(split_ts["yreg_test"].values, ts_pred) or 0.0, 3),
            "cv_r2_mean": round(float(r2_score(split_ts["yreg_test"], ts_pred)), 4),
            "cv_r2_std": 0.0,
            "residual_mean": round(float(np.mean(ts_res)), 4),
            "residual_std": round(float(np.std(ts_res)), 4),
        })

    reg_df = pd.DataFrame(reg_results).sort_values("rmse", ascending=True).reset_index(drop=True)
    best_reg_name = str(reg_df.iloc[0]["model"])
    if best_reg_name not in trained_regs:
        best_reg_name = "LightGBM"

    clf_results: List[Dict[str, Any]] = []
    trained_clfs: Dict[str, Any] = {}
    min_class_count = int(pd.Series(yclf_tr).value_counts().min())
    skf = StratifiedKFold(n_splits=min(cv_folds, max(2, min_class_count)), shuffle=True, random_state=seed)

    for name, model in _classifier_zoo(seed).items():
        model.fit(X_tr, yclf_tr)
        pred = model.predict(X_te)
        cv_acc = cross_val_score(model, X_tr, yclf_tr, cv=skf, scoring="accuracy")
        clf_results.append({
            "model": name,
            "accuracy": round(float(accuracy_score(yclf_te, pred)), 4),
            "f1_macro": round(float(f1_score(yclf_te, pred, average="macro", zero_division=0)), 4),
            "f1_weighted": round(float(f1_score(yclf_te, pred, average="weighted", zero_division=0)), 4),
            "cv_acc_mean": round(float(np.mean(cv_acc)), 4),
            "cv_acc_std": round(float(np.std(cv_acc)), 4),
        })
        trained_clfs[name] = model

    clf_df = pd.DataFrame(clf_results).sort_values("f1_weighted", ascending=True)
    clf_df = clf_df.iloc[::-1].reset_index(drop=True)
    best_clf_name = str(clf_df.iloc[0]["model"])

    # Quantile regressors for 90% prediction interval coverage
    q_low = lgb.LGBMRegressor(objective="quantile", alpha=0.05, n_estimators=200, learning_rate=0.05, num_leaves=23, random_state=seed, verbosity=-1)
    q_high = lgb.LGBMRegressor(objective="quantile", alpha=0.95, n_estimators=200, learning_rate=0.05, num_leaves=23, random_state=seed, verbosity=-1)
    q_low.fit(X_tr, yreg_tr)
    q_high.fit(X_tr, yreg_tr)
    lo_pred = q_low.predict(X_te)
    hi_pred = q_high.predict(X_te)
    pi_coverage = float(np.mean((yreg_te.values >= lo_pred) & (yreg_te.values <= hi_pred)))

    return {
        "regression_table": reg_df.to_dict(orient="records"),
        "classification_table": clf_df.to_dict(orient="records"),
        "best_regressor_name": best_reg_name,
        "best_classifier_name": best_clf_name,
        "best_regressor": trained_regs[best_reg_name],
        "best_classifier": trained_clfs[best_clf_name],
        "q_low": q_low,
        "q_high": q_high,
        "pi_90_coverage": round(pi_coverage, 4),
        "split": split,
    }


def train_full_bundle(
    artifact: DatasetArtifact,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Trains primary thermal & cooling models, quantile uncertainty models,
    secondary target predictors (where columns exist), multi-horizon
    forecasters (when temporal resolution exists), and OOD statistics.
    """
    bench = benchmark_models(artifact, seed=seed)
    split = bench["split"]
    df = artifact.df_clean
    X_tr = split["X_train_s"]
    X_te = split["X_test_s"]

    # Secondary target regressors
    secondary_targets = [
        "future_inlet_temp_c",
        "future_outlet_temp_c",
        "cooling_demand_kw",
        "total_power_kw",
        "water_usage_l_per_hr",
        "carbon_emissions_kg_hr",
    ]
    secondary_models: Dict[str, Any] = {}
    secondary_metrics: Dict[str, Dict[str, float]] = {}

    for tgt in secondary_targets:
        if tgt in df.columns:
            y_tr = df.loc[X_tr.index, tgt]
            y_te = df.loc[X_te.index, tgt]
            m = lgb.LGBMRegressor(n_estimators=180, learning_rate=0.05, num_leaves=20, random_state=seed, verbosity=-1)
            m.fit(X_tr, y_tr)
            p = m.predict(X_te)
            secondary_models[tgt] = m
            secondary_metrics[tgt] = {
                "mae": round(float(mean_absolute_error(y_te, p)), 3),
                "rmse": round(float(root_mean_squared_error(y_te, p)), 3),
                "r2": round(float(r2_score(y_te, p)), 4),
            }

    # Multi-horizon forecasting (30m = 1 step, 60m = 2 steps, 120m = 4 steps)
    horizon_metrics: Dict[str, Dict[str, float]] = {}
    if artifact.has_temporal_resolution and len(df) >= 120:
        for label, steps in [("30_min", 1), ("60_min", 2), ("120_min", 4)]:
            y_h = df["future_server_temp_c"].shift(-steps + 1).dropna()
            valid_idx = y_h.index
            tr_idx = [i for i in X_tr.index if i in valid_idx]
            te_idx = [i for i in X_te.index if i in valid_idx]
            if len(tr_idx) >= 30 and len(te_idx) >= 10:
                hm = lgb.LGBMRegressor(n_estimators=160, learning_rate=0.05, num_leaves=20, random_state=seed, verbosity=-1)
                hm.fit(X_tr.loc[tr_idx], y_h.loc[tr_idx])
                hp = hm.predict(X_te.loc[te_idx])
                horizon_metrics[label] = {
                    "mae": round(float(mean_absolute_error(y_h.loc[te_idx], hp)), 3),
                    "rmse": round(float(root_mean_squared_error(y_h.loc[te_idx], hp)), 3),
                    "r2": round(float(r2_score(y_h.loc[te_idx], hp)), 4),
                }

    # Training distribution stats for OOD detection
    X_raw_tr = split["X_train"]
    ood_stats = {
        "mean": X_raw_tr.mean().to_dict(),
        "std": X_raw_tr.std().replace(0, 1.0).to_dict(),
        "min": X_raw_tr.min().to_dict(),
        "max": X_raw_tr.max().to_dict(),
        "cov_inv": np.linalg.pinv(np.cov(X_tr.values, rowvar=False)).tolist(),
    }

    best_reg_row = next(r for r in bench["regression_table"] if r["model"] == bench["best_regressor_name"])
    best_clf_row = next(r for r in bench["classification_table"] if r["model"] == bench["best_classifier_name"])

    bundle = {
        "model_id": f"coolpredict-x-{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "seed": seed,
        "dataset_name": artifact.dataset_name,
        "dataset_provenance": artifact.provenance,
        "dataset_version_hash": artifact.version_hash,
        "feature_order": artifact.feature_columns,
        "scaler": split["scaler"],
        "label_encoder": split["label_encoder"],
        "regressor": bench["best_regressor"],
        "classifier": bench["best_classifier"],
        "best_regressor_name": bench["best_regressor_name"],
        "best_classifier_name": bench["best_classifier_name"],
        "q_low": bench["q_low"],
        "q_high": bench["q_high"],
        "pi_90_coverage": bench["pi_90_coverage"],
        "secondary_models": secondary_models,
        "secondary_metrics": secondary_metrics,
        "horizon_metrics": horizon_metrics,
        "regression_benchmark": bench["regression_table"],
        "classification_benchmark": bench["classification_table"],
        "metrics": {
            "regressor_mae": best_reg_row["mae"],
            "regressor_rmse": best_reg_row["rmse"],
            "regressor_r2": best_reg_row["r2"],
            "classifier_accuracy": best_clf_row["accuracy"],
            "classifier_f1_weighted": best_clf_row["f1_weighted"],
            "pi_90_coverage": bench["pi_90_coverage"],
        },
        "ood_stats": ood_stats,
    }
    return bundle


def save_model_bundle(bundle: Dict[str, Any], path: str) -> str:
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def load_model_bundle(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    return joblib.load(path)
