# COOLPREDICT X

**An Explainable AI-Driven Predictive Digital Twin and Multi-Objective Optimization Framework for Sustainable Data Center Operations**

COOLPREDICT X transforms the original CoolPredict proof-of-concept into a modular, reproducible, laptop-runnable research platform that jointly evaluates thermal reliability, energy consumption, direct and indirect water footprints, Scope 2 carbon emissions, operating cost, regional water stress, and SLA-constrained workload scheduling.

---

## One-Command Setup

```bash
python3 -m venv .venv_x && .venv_x/bin/pip install -r requirements.txt && .venv_x/bin/python scripts/run_all_experiments.py
```

## One-Command Run

```bash
./run.sh
```

Or launch the FastAPI REST backend separately:

```bash
.venv_x/bin/uvicorn backend.main:app --reload --port 8000
```

## Automated Tests

```bash
.venv_x/bin/pytest -v tests/
```

---

## Architecture Overview

- `coolpredict_x/data/`: CSV ingestion, public dataset adapter, reproducible synthetic generator (`SYNTHETIC` / `PUBLIC_SOURCED` / `MEASURED` provenance), missing-value imputation, IQR outlier profiling, and SHA-256 dataset versioning.
- `coolpredict_x/ml/`: Multi-model benchmarking (Ridge, Random Forest, Extra Trees, Gradient Boosting, LightGBM, XGBoost, Time-Series Lagged Ridge), 90% quantile prediction intervals, Mahalanobis/Z-score OOD detection, ASHRAE-informed thermal risk classification, and SHAP local/global explainability.
- `coolpredict_x/twin/`: Software Digital Twin simulator, 6-strategy cooling engine (`conventional_air`, `air_economizer`, `liquid_direct`, `immersion`, `evaporative`, `hybrid`), Water Intelligence (withdrawal vs. consumption vs. indirect electricity footprint + rainwater harvesting), and Carbon Intelligence (Scope 2 + CUE).
- `coolpredict_x/optimization/`: Weighted-sum & NSGA-II Pareto optimizer, SLA-constrained workload scheduler, and controller benchmark (Reactive vs. MPC vs. Tabular Q-Learning vs. DQN-Lite).
- `coolpredict_x/maintenance/`: IsolationForest + thermal-excess anomaly detection with explicit `SIMULATED_ALERT` vs. `REAL_TELEMETRY_ALERT` provenance.
- `coolpredict_x/experiments/` & `coolpredict_x/reporting/`: Reproducible experiment runner and CSV/PDF report exporter.
- `backend/main.py`: FastAPI REST API.
- `frontend/app.py`: 15-page dark/light theme Streamlit research dashboard with Plotly charts.

---

## Troubleshooting

- **ModuleNotFoundError when running scripts:** Run commands from the project root using `.venv_x/bin/python` or `.venv_x/bin/pytest`.
- **Slow first startup:** `matplotlib` and `shap` build font/numba caches on first run (~10 seconds); subsequent runs are immediate.
- **Port already in use:** Pass `--server.port 8502` to `streamlit run frontend/app.py`.
