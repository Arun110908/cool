# CoolPredict — Complete Source Audit & Migration Plan

**Audit Date:** 2026-12-04  
**Backup Location:** `backup_v1/` (contains full copy of original `app/`, `training/`, `data/`, `models/`, `README.md`, `requirements.txt`)  

---

## 1. Existing Repository Inventory

| Component | Path | Status | Findings |
|---|---|---|---|
| Synthetic Data Generator | `training/generate_data.py` | Working | Generates 3,000 rows (`seed=42`) with 6 input features, rule-labeled `recommended_cooling_method`, and water-only cost. No time-series timestamps, no power/energy/carbon columns, no data dictionary or versioning hash. |
| Model Training | `training/train.py` | Working | Trains single `LGBMRegressor` + `LGBMClassifier` with `StandardScaler` & `LabelEncoder`. No model comparison, no RMSE/MAPE/PI coverage, no quantile regression or OOD detection. |
| Rigorous Evaluation | `training/evaluate_rigorous.py` | Working | 5-seed × 5-fold CV, 3-way baseline (always-evaporative vs simple reactive vs ML), +1 std sensitivity, 5 stress scenarios. |
| RL Proof-of-Concept | `training/rl_experiment.py` | Working (toy) | Tabular Q-learning (4,000 episodes, discretized 10×5×5 state space) on simplified dynamics. No MPC or continuous-state DQN comparison. |
| Dashboard | `app/dashboard.py` | Working (single-file) | Branded as "Ardiv's HydroGuard", single page with sliders + SHAP bar plots. No FastAPI separation, no digital twin, no multi-objective optimization, no carbon/energy/workload/maintenance views, no CSV/PDF export. |
| Duplicate Nested Copy | `coolpredict/` | **Duplicate / Bug** | Nested copy of an older version (`coolpredict/app/dashboard.py` is 7,478 bytes vs 17,286 bytes in `app/dashboard.py`). |
| Virtual Environment | `.venv/` | **Broken Symlink** | `.venv/bin/python3` points to `/Users/arun/Downloads/new2/.venv/bin/python3` (outside project root), making the repo non-portable. |
| Automated Tests | None | **Missing** | Zero unit, API, integration, or data-validation tests. |

---

## 2. Baseline Reproducibility Verification

Executed `training/evaluate_rigorous.py` against the original codebase before any modifications:
- **5-Seed × 5-Fold CV (25 runs):**
  - Regressor $R^2$: `0.9629 ± 0.0017`
  - Regressor MAE: `1.72 ± 0.05 °C`
  - Classifier Accuracy: `0.9364 ± 0.0089`
- **Three-Way Water Comparison (test set, 600 rows):**
  - Always-evaporative: `16,346.6 L`
  - Simple reactive threshold rule: `9,954.1 L`
  - CoolPredict ML: `1,267.5 L` (`92.2%` vs always-evaporative, `87.3%` vs reactive)
- **Stress Testing:** 5 extreme scenarios all stayed below `95 °C`; near-critical scenario (`92 °C`) predicted `82.5 °C` with `liquid_direct` (honestly noted boundary misclassification).

---

## 3. Identified Limitations & Proposed Migration to CoolPredict X

1. **Scope Limitation (Water-Only):** Original CoolPredict only optimizes water without modeling IT/cooling electricity, PUE, Scope 2 carbon, indirect water footprint of electricity, operating cost, regional water stress, or workload SLAs. **Migration:** Add full Digital Twin, 6 cooling strategies, Water Intelligence (withdrawal vs consumption vs footprint), Carbon Intelligence, and Multi-Objective Optimizer (Weighted + NSGA-II).
2. **Single Model Family:** Only LightGBM was trained. **Migration:** Benchmark Linear Regression, Random Forest, Extra Trees, Gradient Boosting, LightGBM, XGBoost, and Lagged Time-Series Ridge with MAE, RMSE, $R^2$, MAPE, CV, residual analysis, and 90% prediction interval coverage.
3. **No Uncertainty or OOD Detection:** Point estimates only. **Migration:** Add quantile regression (`q=0.05, 0.50, 0.95`), Mahalanobis/z-score OOD detection, data quality warnings, and 4-tier thermal risk classification.
4. **Architectural Coupling & Broken `.venv`:** Single-file Streamlit app and external `.venv` symlink. **Migration:** Clean modular package `coolpredict_x/`, FastAPI REST backend (`backend/main.py`), 15-page Streamlit research UI (`frontend/app.py`), self-contained `.venv_x`, and full `pytest` suite.
5. **Duplicate Nested Directory:** `coolpredict/` nested folder contains stale files. **Migration:** Remove stale duplicate after backup is verified in `backup_v1/`.
