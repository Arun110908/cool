"""
CoolPredict -- Model Training

Trains two models on the same sensor features:
  1. Thermal Load Regressor  -> predicts future_server_temp_c (LightGBM Regressor)
  2. Cooling Method Classifier -> predicts recommended_cooling_method (LightGBM Classifier)

Both share the same input features, so a single SHAP explainer setup
covers both: "why does the system expect this temperature, and why
did it recommend this cooling method."
"""

import argparse
import datetime as dt
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, classification_report
import lightgbm as lgb

FEATURE_ORDER = [
    "workload_intensity", "ambient_temp_c", "humidity_pct",
    "hour_of_day", "current_server_temp_c", "load_trend",
]
RANDOM_STATE = 42


def load_data(path: str):
    df = pd.read_csv(path)
    X = df[FEATURE_ORDER]
    y_temp = df["future_server_temp_c"]
    y_method = df["recommended_cooling_method"]
    return X, y_temp, y_method


def train(input_path: str, output_path: str):
    X, y_temp, y_method = load_data(input_path)

    X_train, X_test, ytemp_train, ytemp_test, ymethod_train, ymethod_test = train_test_split(
        X, y_temp, y_method, test_size=0.2, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=FEATURE_ORDER)
    X_test_s = pd.DataFrame(scaler.transform(X_test), columns=FEATURE_ORDER)

    label_encoder = LabelEncoder()
    ymethod_train_enc = label_encoder.fit_transform(ymethod_train)
    ymethod_test_enc = label_encoder.transform(ymethod_test)

    # --- Model 1: Thermal load regressor ---
    print("Training thermal load regressor...")
    regressor = lgb.LGBMRegressor(
        n_estimators=300, learning_rate=0.05, num_leaves=15, max_depth=5,
        random_state=RANDOM_STATE, verbosity=-1,
    )
    regressor.fit(X_train_s, ytemp_train)
    temp_pred = regressor.predict(X_test_s)
    mae = mean_absolute_error(ytemp_test, temp_pred)
    r2 = r2_score(ytemp_test, temp_pred)
    print(f"  MAE: {mae:.2f} C   R2: {r2:.4f}")

    # --- Model 2: Cooling method classifier ---
    print("\nTraining cooling method classifier...")
    classifier = lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=15, max_depth=5,
        random_state=RANDOM_STATE, verbosity=-1,
    )
    classifier.fit(X_train_s, ymethod_train_enc)
    method_pred = classifier.predict(X_test_s)
    acc = accuracy_score(ymethod_test_enc, method_pred)
    print(f"  Accuracy: {acc:.4f}")
    print(classification_report(ymethod_test_enc, method_pred, target_names=label_encoder.classes_))

    # --- Persist artifact ---
    model_id = f"coolpredict-{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    artifact = {
        "regressor": regressor,
        "classifier": classifier,
        "scaler": scaler,
        "label_encoder": label_encoder,
        "feature_order": FEATURE_ORDER,
        "model_id": model_id,
        "metrics": {"regressor_mae": mae, "regressor_r2": r2, "classifier_accuracy": acc},
    }
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    joblib.dump(artifact, output_path)
    print(f"\nSaved model artifact to {output_path} (model_id={model_id})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="data/coolpredict_demo.csv")
    parser.add_argument("--output", type=str, default="models/coolpredict_model.joblib")
    args = parser.parse_args()
    train(args.input, args.output)
