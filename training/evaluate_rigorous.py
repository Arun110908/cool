"""
CoolPredict -- Rigorous Evaluation Suite

Goes beyond a single train/test split to give defensible, reviewable
numbers:

1. 5-FOLD CROSS-VALIDATION       -- average performance across folds,
                                     not a single lucky/unlucky split
2. THREE-WAY BASELINE COMPARISON -- (a) always-evaporative (naive),
                                     (b) simple threshold-based reactive
                                         rule (today's typical practice),
                                     (c) our ML model (proactive)
3. CONFIDENCE INTERVALS          -- multiple random seeds, report mean +/- std
4. SENSITIVITY ANALYSIS          -- how much does the prediction change
                                     when one input feature is perturbed?
5. STRESS TESTING                -- extreme/edge-case scenarios, does the
                                     model behave sensibly?

Run: python training/evaluate_rigorous.py
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, KFold, train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score
import lightgbm as lgb

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FEATURE_ORDER = [
    "workload_intensity", "ambient_temp_c", "humidity_pct",
    "hour_of_day", "current_server_temp_c", "load_trend",
]

WATER_RATES = {"evaporative": 18.0, "air_economizer": 3.0, "liquid_direct": 1.2, "immersion": 0.3}


# ----------------------------------------------------------------------
# 1 & 3. CROSS-VALIDATION WITH MULTIPLE SEEDS (confidence intervals)
# ----------------------------------------------------------------------
def cross_validate_multi_seed(df, n_seeds=5, n_folds=5):
    reg_r2_scores, reg_mae_scores, clf_acc_scores = [], [], []

    X = df[FEATURE_ORDER]
    y_temp = df["future_server_temp_c"]
    y_method_raw = df["recommended_cooling_method"]
    le = LabelEncoder()
    y_method = le.fit_transform(y_method_raw)

    for seed in range(n_seeds):
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        for train_idx, test_idx in kf.split(X):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            ytemp_train, ytemp_test = y_temp.iloc[train_idx], y_temp.iloc[test_idx]
            ymethod_train, ymethod_test = y_method[train_idx], y_method[test_idx]

            scaler = StandardScaler()
            X_train_s = scaler.fit_transform(X_train)
            X_test_s = scaler.transform(X_test)

            reg = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=15,
                                     max_depth=5, random_state=seed, verbosity=-1)
            reg.fit(X_train_s, ytemp_train)
            pred = reg.predict(X_test_s)
            reg_r2_scores.append(r2_score(ytemp_test, pred))
            reg_mae_scores.append(mean_absolute_error(ytemp_test, pred))

            clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15,
                                      max_depth=5, random_state=seed, verbosity=-1)
            clf.fit(X_train_s, ymethod_train)
            clf_pred = clf.predict(X_test_s)
            clf_acc_scores.append(accuracy_score(ymethod_test, clf_pred))

    return {
        "reg_r2_mean": np.mean(reg_r2_scores), "reg_r2_std": np.std(reg_r2_scores),
        "reg_mae_mean": np.mean(reg_mae_scores), "reg_mae_std": np.std(reg_mae_scores),
        "clf_acc_mean": np.mean(clf_acc_scores), "clf_acc_std": np.std(clf_acc_scores),
        "n_runs": len(reg_r2_scores),
    }


# ----------------------------------------------------------------------
# 2. THREE-WAY BASELINE COMPARISON
# ----------------------------------------------------------------------
def simple_threshold_reactive(row):
    """Mimics today's typical data center practice: reactive, coarse rules
    based only on CURRENT temperature (no prediction, no ambient awareness)."""
    t = row["current_server_temp_c"]
    if t < 60:
        return "air_economizer"
    elif t < 80:
        return "evaporative"   # <- typical real-world default: safe but wasteful
    else:
        return "evaporative"


def three_way_comparison(df, seed=42):
    X = df[FEATURE_ORDER]
    y_method_raw = df["recommended_cooling_method"]
    le = LabelEncoder()
    y_method = le.fit_transform(y_method_raw)

    X_train, X_test, ymethod_train, ymethod_test, df_train, df_test = train_test_split(
        X, y_method, df, test_size=0.2, random_state=seed
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15,
                              max_depth=5, random_state=seed, verbosity=-1)
    clf.fit(X_train_s, ymethod_train)
    ml_pred_idx = clf.predict(X_test_s)
    ml_pred = le.inverse_transform(ml_pred_idx)

    reactive_pred = df_test.apply(simple_threshold_reactive, axis=1).values
    always_evap_pred = np.array(["evaporative"] * len(df_test))

    def water_cost(preds, workloads):
        return np.array([WATER_RATES[m] * (1 + w / 100) for m, w in zip(preds, workloads)])

    workloads = df_test["workload_intensity"].values
    water_always = water_cost(always_evap_pred, workloads)
    water_reactive = water_cost(reactive_pred, workloads)
    water_ml = water_cost(ml_pred, workloads)

    return {
        "always_evaporative_water": water_always.sum(),
        "simple_reactive_water": water_reactive.sum(),
        "ml_model_water": water_ml.sum(),
        "ml_vs_always_savings_pct": 100 * (1 - water_ml.sum() / water_always.sum()),
        "ml_vs_reactive_savings_pct": 100 * (1 - water_ml.sum() / water_reactive.sum()),
        "ml_accuracy_vs_optimal_label": accuracy_score(ymethod_test, ml_pred_idx),
    }


# ----------------------------------------------------------------------
# 4. SENSITIVITY ANALYSIS
# ----------------------------------------------------------------------
def sensitivity_analysis(df, seed=42):
    X = df[FEATURE_ORDER]
    y_temp = df["future_server_temp_c"]
    scaler = StandardScaler()
    X_s = pd.DataFrame(scaler.fit_transform(X), columns=FEATURE_ORDER)

    reg = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=15,
                             max_depth=5, random_state=seed, verbosity=-1)
    reg.fit(X_s, y_temp)

    base_row = X.mean().to_frame().T
    base_scaled = scaler.transform(base_row)
    base_pred = reg.predict(base_scaled)[0]

    results = {}
    for feat in FEATURE_ORDER:
        perturbed = base_row.copy()
        std = X[feat].std()
        perturbed[feat] = perturbed[feat] + std  # perturb by 1 std dev
        perturbed_scaled = scaler.transform(perturbed)
        new_pred = reg.predict(perturbed_scaled)[0]
        results[feat] = new_pred - base_pred

    return base_pred, results


# ----------------------------------------------------------------------
# 5. STRESS TESTING (extreme scenarios)
# ----------------------------------------------------------------------
STRESS_SCENARIOS = {
    "Extreme heat wave":       {"workload_intensity": 90, "ambient_temp_c": 44, "humidity_pct": 30, "hour_of_day": 14, "current_server_temp_c": 88, "load_trend": 15},
    "Cold night, idle load":   {"workload_intensity": 10, "ambient_temp_c": -3, "humidity_pct": 60, "hour_of_day": 3,  "current_server_temp_c": 40, "load_trend": -5},
    "Sudden workload spike":   {"workload_intensity": 95, "ambient_temp_c": 25, "humidity_pct": 50, "hour_of_day": 10, "current_server_temp_c": 55, "load_trend": 24},
    "High humidity, moderate": {"workload_intensity": 50, "ambient_temp_c": 28, "humidity_pct": 88, "hour_of_day": 16, "current_server_temp_c": 65, "load_trend": 3},
    "Near-critical temp":      {"workload_intensity": 70, "ambient_temp_c": 35, "humidity_pct": 45, "hour_of_day": 13, "current_server_temp_c": 92, "load_trend": 5},
}


def stress_test(df, seed=42):
    X = df[FEATURE_ORDER]
    y_temp = df["future_server_temp_c"]
    y_method_raw = df["recommended_cooling_method"]
    le = LabelEncoder()
    y_method = le.fit_transform(y_method_raw)

    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)

    reg = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=15,
                             max_depth=5, random_state=seed, verbosity=-1)
    reg.fit(X_s, y_temp)
    clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15,
                              max_depth=5, random_state=seed, verbosity=-1)
    clf.fit(X_s, y_method)

    results = {}
    for name, scenario in STRESS_SCENARIOS.items():
        row = pd.DataFrame([scenario])[FEATURE_ORDER]
        row_s = scaler.transform(row)
        pred_temp = reg.predict(row_s)[0]
        pred_method_idx = clf.predict(row_s)[0]
        pred_method = le.inverse_transform([pred_method_idx])[0]
        safe = pred_temp < 95  # arbitrary safety ceiling for this demo
        results[name] = {"predicted_temp": pred_temp, "recommended": pred_method, "within_safe_range": safe}

    return results


if __name__ == "__main__":
    from training.generate_data import generate
    df = generate(3000)

    print("=" * 70)
    print("1. CROSS-VALIDATION (5 seeds x 5 folds = 25 runs)")
    print("=" * 70)
    cv = cross_validate_multi_seed(df)
    print(f"Regressor R2:        {cv['reg_r2_mean']:.4f} +/- {cv['reg_r2_std']:.4f}")
    print(f"Regressor MAE:       {cv['reg_mae_mean']:.2f} +/- {cv['reg_mae_std']:.2f} C")
    print(f"Classifier Accuracy: {cv['clf_acc_mean']:.4f} +/- {cv['clf_acc_std']:.4f}")
    print(f"(across {cv['n_runs']} train/test runs)")

    print("\n" + "=" * 70)
    print("2. THREE-WAY BASELINE COMPARISON")
    print("=" * 70)
    comp = three_way_comparison(df)
    print(f"Always-evaporative water use:  {comp['always_evaporative_water']:.1f} L (naive baseline)")
    print(f"Simple reactive-rule water use: {comp['simple_reactive_water']:.1f} L (today's typical practice)")
    print(f"CoolPredict ML water use:       {comp['ml_model_water']:.1f} L (proactive, ours)")
    print(f"\nSavings vs always-evaporative: {comp['ml_vs_always_savings_pct']:.1f}%")
    print(f"Savings vs simple reactive:    {comp['ml_vs_reactive_savings_pct']:.1f}%")

    print("\n" + "=" * 70)
    print("3. SENSITIVITY ANALYSIS (perturb each feature by +1 std dev)")
    print("=" * 70)
    base_pred, sens = sensitivity_analysis(df)
    print(f"Baseline predicted temp: {base_pred:.2f} C\n")
    for feat, delta in sorted(sens.items(), key=lambda x: -abs(x[1])):
        print(f"  {feat:<25} {delta:+.2f} C change")

    print("\n" + "=" * 70)
    print("4. STRESS TESTING (extreme scenarios)")
    print("=" * 70)
    stress = stress_test(df)
    for name, r in stress.items():
        status = "OK" if r["within_safe_range"] else "!! UNSAFE !!"
        print(f"  {name:<28} -> {r['predicted_temp']:.1f} C | {r['recommended']:<16} | {status}")
