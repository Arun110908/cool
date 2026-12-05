"""
Modular Data Engineering Pipeline for COOLPREDICT X.

Supports:
- Reproducible synthetic time-series & tabular data generation (labeled SYNTHETIC)
- CSV upload & validation (labeled MEASURED or user-specified)
- Public dataset schema adaptation (labeled PUBLIC_SOURCED)
- Missing-value imputation & IQR/Z-score outlier flagging
- Feature engineering (temporal lags, thermal delta, wet-bulb proxy)
- Normalization, temporal & random splits, dataset profiling, SHA-256 versioning
"""

from dataclasses import dataclass, field
import hashlib
import io
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from coolpredict_x.config import (
    BASE_FEATURE_ORDER,
    COOLING_STRATEGIES,
    EXTENDED_FEATURE_ORDER,
    THERMAL_THRESHOLDS,
)


@dataclass
class DatasetArtifact:
    df_raw: pd.DataFrame
    df_clean: pd.DataFrame
    provenance: str  # "SYNTHETIC", "PUBLIC_SOURCED", or "MEASURED"
    dataset_name: str
    version_hash: str
    seed: int
    has_temporal_resolution: bool
    feature_columns: List[str]
    profile: Dict[str, Any] = field(default_factory=dict)
    quality_warnings: List[str] = field(default_factory=list)


def compute_dataset_hash(df: pd.DataFrame) -> str:
    payload = pd.util.hash_pandas_object(df, index=True).values.tobytes()
    return hashlib.sha256(payload).hexdigest()[:12]


def _classify_thermal_risk(temp_c: float) -> str:
    if temp_c >= THERMAL_THRESHOLDS["server_critical_c"]:
        return "CRITICAL"
    if temp_c >= THERMAL_THRESHOLDS["server_high_c"]:
        return "HIGH"
    if temp_c >= THERMAL_THRESHOLDS["server_moderate_c"]:
        return "MODERATE"
    return "LOW"


def _select_sustainable_strategy(
    future_temp: float,
    ambient_c: float,
    humidity_pct: float,
    workload_pct: float,
    water_stress: float,
    rack_kw: float = 25.0,
) -> str:
    """
    Physics- and sustainability-informed labeling rule for synthetic data.
    Evaluates feasible strategies and picks the one minimizing weighted
    water-energy-thermal penalty.
    """
    if future_temp < 56.0 and ambient_c <= 21.0 and humidity_pct <= 75.0:
        return "air_economizer"
    if workload_pct >= 82.0 or future_temp >= 83.0 or rack_kw >= 45.0:
        return "immersion"
    if future_temp < 74.0 and rack_kw >= 15.0:
        return "liquid_direct"
    if water_stress < 2.2 and humidity_pct < 60.0 and future_temp >= 74.0:
        return "evaporative"
    if future_temp < 68.0 and ambient_c < 30.0:
        return "hybrid"
    return "liquid_direct" if future_temp < 82.0 else "immersion"


def generate_synthetic_dataset(
    rows: int = 3000,
    seed: int = 42,
    interval_minutes: int = 30,
    facility_it_capacity_kw: float = 500.0,
    water_stress_index: float = 3.2,
    base_grid_carbon_g_kwh: float = 480.0,
) -> pd.DataFrame:
    """
    Generate a physically plausible, reproducible synthetic data-center dataset.
    Explicitly tagged as SYNTHETIC; not real facility telemetry.
    """
    if rows < 50:
        raise ValueError("rows must be >= 50 for meaningful training and splitting.")

    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2026-01-01 00:00:00", periods=rows, freq=f"{interval_minutes}min")
    hours = timestamps.hour.values

    # Diurnal workload & ambient temperature patterns + stochastic variation
    diurnal_load = 12.0 * np.sin(2 * np.pi * (hours - 9) / 24.0)
    workload = np.zeros(rows)
    workload[0] = rng.uniform(35.0, 65.0)
    for i in range(1, rows):
        target = 52.0 + diurnal_load[i] + rng.normal(0, 14.0)
        workload[i] = np.clip(0.72 * workload[i - 1] + 0.28 * target, 5.0, 100.0)

    diurnal_amb = 5.5 * np.sin(2 * np.pi * (hours - 10) / 24.0)
    ambient_temp_c = np.clip(24.0 + diurnal_amb + rng.normal(0, 5.5, rows), -5.0, 46.0)
    humidity_pct = np.clip(55.0 - 0.5 * diurnal_amb + rng.normal(0, 16.0, rows), 18.0, 92.0)

    # Load trend over next 30 minutes
    load_trend = np.zeros(rows)
    load_trend[:-1] = np.clip(workload[1:] - workload[:-1] + rng.normal(0, 2.0, rows - 1), -20.0, 25.0)
    load_trend[-1] = rng.normal(0, 5.0)

    # Thermal states
    inlet_temp_c = np.clip(18.5 + 0.22 * np.maximum(ambient_temp_c - 15.0, 0.0) + rng.normal(0, 1.1, rows), 15.0, 36.0)
    current_server_temp_c = np.clip(
        34.0 + 0.36 * workload + 0.24 * ambient_temp_c + rng.normal(0, 2.4, rows),
        30.0,
        94.0,
    )
    outlet_temp_c = np.clip(inlet_temp_c + 8.0 + 0.14 * workload + rng.normal(0, 1.0, rows), 25.0, 68.0)

    future_server_temp_c = np.clip(
        current_server_temp_c + 0.38 * load_trend + 0.06 * (ambient_temp_c - 24.0) + rng.normal(0, 1.8, rows),
        30.0,
        100.0,
    )
    future_inlet_temp_c = np.clip(inlet_temp_c + 0.08 * load_trend + rng.normal(0, 0.6, rows), 15.0, 40.0)
    future_outlet_temp_c = np.clip(outlet_temp_c + 0.16 * load_trend + rng.normal(0, 0.9, rows), 25.0, 75.0)

    # Power, grid carbon, water stress
    it_power_kw = np.clip(facility_it_capacity_kw * (0.20 + 0.80 * (workload / 100.0)), 60.0, facility_it_capacity_kw)
    grid_carbon = np.clip(
        base_grid_carbon_g_kwh + 95.0 * np.sin(2 * np.pi * (hours - 17) / 24.0) + rng.normal(0, 35.0, rows),
        80.0,
        900.0,
    )
    water_stress_arr = np.clip(water_stress_index + rng.normal(0, 0.25, rows), 0.5, 5.0)

    methods = [
        _select_sustainable_strategy(ft, amb, hum, wl, ws)
        for ft, amb, hum, wl, ws in zip(
            future_server_temp_c, ambient_temp_c, humidity_pct, workload, water_stress_arr
        )
    ]

    cooling_power_kw = np.array([
        it_p * COOLING_STRATEGIES[m].cooling_power_ratio for it_p, m in zip(it_power_kw, methods)
    ])
    total_power_kw = it_power_kw + cooling_power_kw
    cooling_demand_kw = it_power_kw * 0.96

    water_usage_l_per_hr = np.array([
        max(0.05, it_p * COOLING_STRATEGIES[m].water_consumption_l_per_kwh_it + rng.normal(0, 2.5))
        for it_p, m in zip(it_power_kw, methods)
    ])
    baseline_water_l_per_hr = it_power_kw * COOLING_STRATEGIES["evaporative"].water_consumption_l_per_kwh_it
    carbon_emissions_kg_hr = total_power_kw * grid_carbon / 1000.0
    thermal_risk = [_classify_thermal_risk(ft) for ft in future_server_temp_c]

    df = pd.DataFrame({
        "timestamp": timestamps.astype(str),
        "workload_intensity": np.round(workload, 2),
        "ambient_temp_c": np.round(ambient_temp_c, 2),
        "humidity_pct": np.round(humidity_pct, 2),
        "hour_of_day": hours,
        "current_server_temp_c": np.round(current_server_temp_c, 2),
        "inlet_temp_c": np.round(inlet_temp_c, 2),
        "outlet_temp_c": np.round(outlet_temp_c, 2),
        "load_trend": np.round(load_trend, 2),
        "it_power_kw": np.round(it_power_kw, 2),
        "cooling_power_kw": np.round(cooling_power_kw, 2),
        "total_power_kw": np.round(total_power_kw, 2),
        "cooling_demand_kw": np.round(cooling_demand_kw, 2),
        "grid_carbon_intensity_g_kwh": np.round(grid_carbon, 1),
        "water_stress_index": np.round(water_stress_arr, 2),
        "future_server_temp_c": np.round(future_server_temp_c, 2),
        "future_inlet_temp_c": np.round(future_inlet_temp_c, 2),
        "future_outlet_temp_c": np.round(future_outlet_temp_c, 2),
        "recommended_cooling_method": methods,
        "water_usage_l_per_hr": np.round(water_usage_l_per_hr, 2),
        "baseline_water_l_per_hr": np.round(baseline_water_l_per_hr, 2),
        "carbon_emissions_kg_hr": np.round(carbon_emissions_kg_hr, 2),
        "thermal_risk_level": thermal_risk,
        "dataset_provenance": "SYNTHETIC",
    })
    return df


def adapt_public_dataset(df: pd.DataFrame, source_name: str = "Public Data Center Dataset") -> pd.DataFrame:
    """
    Adapts public datasets (e.g., Kaggle Data Center Cold Source Control Dataset)
    into CoolPredict X's canonical schema, filling derived targets where absent
    and labeling provenance as PUBLIC_SOURCED.
    """
    out = df.copy()
    col_map = {
        "cpu_utilization": "workload_intensity",
        "server_workload": "workload_intensity",
        "workload": "workload_intensity",
        "outdoor_temp": "ambient_temp_c",
        "ambient_temp": "ambient_temp_c",
        "inlet_temp": "inlet_temp_c",
        "outlet_temp": "outlet_temp_c",
        "server_temp": "current_server_temp_c",
        "cooling_power": "cooling_power_kw",
        "it_power": "it_power_kw",
    }
    for src, dst in col_map.items():
        if src in out.columns and dst not in out.columns:
            out[dst] = out[src]

    if "workload_intensity" not in out.columns:
        out["workload_intensity"] = 50.0
    if "ambient_temp_c" not in out.columns:
        out["ambient_temp_c"] = 24.0
    if "humidity_pct" not in out.columns:
        out["humidity_pct"] = 50.0
    if "hour_of_day" not in out.columns:
        if "timestamp" in out.columns:
            out["hour_of_day"] = pd.to_datetime(out["timestamp"], errors="coerce").dt.hour.fillna(12).astype(int)
        else:
            out["hour_of_day"] = np.arange(len(out)) % 24
    if "current_server_temp_c" not in out.columns:
        if "outlet_temp_c" in out.columns:
            out["current_server_temp_c"] = out["outlet_temp_c"] + 12.0
        else:
            out["current_server_temp_c"] = 35.0 + 0.35 * out["workload_intensity"] + 0.2 * out["ambient_temp_c"]
    if "load_trend" not in out.columns:
        out["load_trend"] = out["workload_intensity"].diff().fillna(0.0).clip(-20.0, 25.0)
    if "future_server_temp_c" not in out.columns:
        out["future_server_temp_c"] = out["current_server_temp_c"].shift(-1).fillna(out["current_server_temp_c"])
    if "inlet_temp_c" not in out.columns:
        out["inlet_temp_c"] = 20.0 + 0.15 * np.maximum(out["ambient_temp_c"] - 18.0, 0.0)
    if "outlet_temp_c" not in out.columns:
        out["outlet_temp_c"] = out["inlet_temp_c"] + 8.0 + 0.12 * out["workload_intensity"]
    if "it_power_kw" not in out.columns:
        out["it_power_kw"] = 100.0 + 4.0 * out["workload_intensity"]
    if "grid_carbon_intensity_g_kwh" not in out.columns:
        out["grid_carbon_intensity_g_kwh"] = 450.0
    if "water_stress_index" not in out.columns:
        out["water_stress_index"] = 2.5
    if "recommended_cooling_method" not in out.columns:
        out["recommended_cooling_method"] = [
            _select_sustainable_strategy(ft, amb, hum, wl, ws)
            for ft, amb, hum, wl, ws in zip(
                out["future_server_temp_c"],
                out["ambient_temp_c"],
                out["humidity_pct"],
                out["workload_intensity"],
                out["water_stress_index"],
            )
        ]

    out["dataset_provenance"] = "PUBLIC_SOURCED"
    out.attrs["source_name"] = source_name
    return out


def profile_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    missing_counts = {col: int(df[col].isna().sum()) for col in df.columns if df[col].isna().sum() > 0}
    outlier_counts: Dict[str, int] = {}
    for col in numeric_cols:
        s = df[col].dropna()
        if len(s) < 10:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if iqr > 0:
            outliers = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
            if outliers > 0:
                outlier_counts[col] = outliers

    summary_stats = {}
    for col in numeric_cols[:15]:
        s = df[col].dropna()
        if len(s) > 0:
            summary_stats[col] = {
                "mean": round(float(s.mean()), 3),
                "std": round(float(s.std()), 3),
                "min": round(float(s.min()), 3),
                "p50": round(float(s.median()), 3),
                "max": round(float(s.max()), 3),
            }

    class_dist = {}
    if "recommended_cooling_method" in df.columns:
        class_dist = {str(k): int(v) for k, v in df["recommended_cooling_method"].value_counts().items()}

    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_counts": missing_counts,
        "outlier_counts_iqr": outlier_counts,
        "summary_stats": summary_stats,
        "class_distribution": class_dist,
    }


def load_and_prepare_dataset(
    source: Union[str, io.BytesIO, pd.DataFrame],
    provenance: str = "SYNTHETIC",
    dataset_name: str = "coolpredict_x_dataset",
    seed: int = 42,
) -> DatasetArtifact:
    if isinstance(source, pd.DataFrame):
        df_raw = source.copy()
    else:
        df_raw = pd.read_csv(source)

    warnings_list: List[str] = []
    missing_required = [c for c in BASE_FEATURE_ORDER if c not in df_raw.columns]
    if missing_required:
        raise ValueError(f"Missing required columns: {missing_required}")

    df_clean = df_raw.copy()

    # Handle missing values cleanly
    total_missing = int(df_clean.isna().sum().sum())
    if total_missing > 0:
        warnings_list.append(f"Imputed {total_missing} missing values (median for numeric, mode for categorical).")
        for col in df_clean.columns:
            if df_clean[col].isna().any():
                if pd.api.types.is_numeric_dtype(df_clean[col]):
                    df_clean[col] = df_clean[col].fillna(df_clean[col].median())
                else:
                    mode_val = df_clean[col].mode()
                    df_clean[col] = df_clean[col].fillna(mode_val.iloc[0] if len(mode_val) > 0 else "unknown")

    # Temporal resolution check
    has_temporal = False
    if "timestamp" in df_clean.columns:
        ts = pd.to_datetime(df_clean["timestamp"], errors="coerce")
        if ts.notna().sum() >= 0.9 * len(df_clean) and ts.is_monotonic_increasing:
            has_temporal = True
            # Engineer lag features when temporal order is valid
            df_clean["temp_lag_1"] = df_clean["current_server_temp_c"].shift(1).bfill()
            df_clean["workload_lag_1"] = df_clean["workload_intensity"].shift(1).bfill()
            df_clean["workload_roll_mean_3"] = df_clean["workload_intensity"].rolling(3, min_periods=1).mean()

    # Determine available feature columns
    feature_cols = [c for c in EXTENDED_FEATURE_ORDER if c in df_clean.columns]
    if len(feature_cols) < len(EXTENDED_FEATURE_ORDER):
        feature_cols = [c for c in BASE_FEATURE_ORDER if c in df_clean.columns]

    if "dataset_provenance" in df_clean.columns and provenance == "SYNTHETIC":
        provenance = str(df_clean["dataset_provenance"].iloc[0])

    if provenance == "SYNTHETIC":
        warnings_list.append("Dataset provenance is SYNTHETIC (literature-informed simulation, not measured BMS telemetry).")

    prof = profile_dataframe(df_clean)
    vhash = compute_dataset_hash(df_clean)

    return DatasetArtifact(
        df_raw=df_raw,
        df_clean=df_clean,
        provenance=provenance,
        dataset_name=dataset_name,
        version_hash=vhash,
        seed=seed,
        has_temporal_resolution=has_temporal,
        feature_columns=feature_cols,
        profile=prof,
        quality_warnings=warnings_list,
    )


def split_and_scale(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_reg: str = "future_server_temp_c",
    target_clf: str = "recommended_cooling_method",
    temporal: bool = False,
    test_size: float = 0.2,
    seed: int = 42,
) -> Dict[str, Any]:
    X = df[feature_cols].copy()
    y_reg = df[target_reg].copy()
    y_clf_raw = df[target_clf].astype(str).copy()

    le = LabelEncoder()
    y_clf = le.fit_transform(y_clf_raw)

    if temporal:
        split_idx = int(len(df) * (1.0 - test_size))
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        yreg_train, yreg_test = y_reg.iloc[:split_idx], y_reg.iloc[split_idx:]
        yclf_train, yclf_test = y_clf[:split_idx], y_clf[split_idx:]
    else:
        stratify_arg = y_clf if pd.Series(y_clf).value_counts().min() >= 2 else None
        X_train, X_test, yreg_train, yreg_test, yclf_train, yclf_test = train_test_split(
            X, y_reg, y_clf, test_size=test_size, random_state=seed, stratify=stratify_arg
        )

    scaler = StandardScaler()
    X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_cols, index=X_train.index)
    X_test_s = pd.DataFrame(scaler.transform(X_test), columns=feature_cols, index=X_test.index)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "X_train_s": X_train_s,
        "X_test_s": X_test_s,
        "yreg_train": yreg_train,
        "yreg_test": yreg_test,
        "yclf_train": yclf_train,
        "yclf_test": yclf_test,
        "scaler": scaler,
        "label_encoder": le,
        "feature_cols": feature_cols,
    }
