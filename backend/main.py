"""
FastAPI REST API for COOLPREDICT X.

Exposes clean endpoints for:
- Health & model metadata
- Predictive inference + uncertainty + SHAP
- Software Digital Twin simulation
- 6-strategy cooling evaluation
- Water & Carbon intelligence
- Multi-objective optimization (Weighted & NSGA-II)
- Workload scheduling simulation
- Predictive maintenance analysis
- Reproducible experiment suite
"""

import os
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd

from coolpredict_x import __version__
from coolpredict_x.data.pipeline import generate_synthetic_dataset, load_and_prepare_dataset
from coolpredict_x.experiments.runner import run_full_experiment_suite
from coolpredict_x.maintenance.monitor import analyze_equipment_health
from coolpredict_x.ml.explainability import explain_instance
from coolpredict_x.ml.trainer import load_model_bundle, save_model_bundle, train_full_bundle
from coolpredict_x.ml.uncertainty import assess_prediction_uncertainty
from coolpredict_x.optimization.multi_objective import run_nsga2_pareto, run_weighted_optimization
from coolpredict_x.optimization.workload import generate_sample_workloads, simulate_workload_scheduling
from coolpredict_x.twin.carbon import compute_carbon_intelligence
from coolpredict_x.twin.cooling import evaluate_all_cooling_strategies
from coolpredict_x.twin.simulator import DigitalTwinConfig, simulate_digital_twin
from coolpredict_x.twin.water import compute_water_intelligence

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT_DIR, "models", "coolpredict_x_bundle.joblib")
DATA_PATH = os.path.join(ROOT_DIR, "data", "coolpredict_x_synthetic.csv")

app = FastAPI(
    title="COOLPREDICT X Research API",
    version=__version__,
    description="Explainable AI-Driven Predictive Digital Twin & Multi-Objective Optimization API",
)


def _get_bundle() -> Dict[str, Any]:
    bundle = load_model_bundle(MODEL_PATH)
    if bundle is None:
        df = generate_synthetic_dataset(rows=1500, seed=42)
        os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
        df.to_csv(DATA_PATH, index=False)
        art = load_and_prepare_dataset(df, provenance="SYNTHETIC", dataset_name="coolpredict_x_synthetic")
        bundle = train_full_bundle(art, seed=42)
        save_model_bundle(bundle, MODEL_PATH)
    return bundle


class PredictRequest(BaseModel):
    workload_intensity: float = Field(60.0, ge=0.0, le=150.0)
    ambient_temp_c: float = Field(28.0, ge=-20.0, le=70.0)
    humidity_pct: float = Field(55.0, ge=0.0, le=100.0)
    hour_of_day: int = Field(14, ge=0, le=23)
    current_server_temp_c: float = Field(65.0, ge=15.0, le=120.0)
    inlet_temp_c: float = 22.0
    outlet_temp_c: float = 40.0
    load_trend: float = 5.0
    it_power_kw: float = 340.0
    grid_carbon_intensity_g_kwh: float = 480.0
    water_stress_index: float = 3.2
    include_shap: bool = True


class TwinRequest(BaseModel):
    num_racks: int = 20
    rack_capacity_kw: float = 25.0
    workload_pct: float = 60.0
    cooling_capacity_factor: float = 1.0
    ambient_temp_c: float = 28.0
    humidity_pct: float = 55.0
    strategy_key: str = "liquid_direct"
    grid_carbon_g_kwh: float = 480.0
    water_stress_index: float = 3.2
    electricity_water_l_kwh: float = 1.8
    water_cap_l_hr: float = 1200.0
    horizon_steps: int = 24
    step_minutes: int = 30
    seed: int = 42


class CoolingEvalRequest(BaseModel):
    it_power_kw: float = 350.0
    rack_power_kw: float = 25.0
    ambient_temp_c: float = 28.0
    humidity_pct: float = 55.0
    current_server_temp_c: float = 65.0
    grid_carbon_g_kwh: float = 480.0
    water_stress_index: float = 3.2
    electricity_water_l_kwh: float = 1.8
    water_limit_l_hr: float = 1200.0


class OptimizeRequest(BaseModel):
    base_it_kw: float = 350.0
    rack_power_kw: float = 25.0
    ambient_temp_c: float = 28.0
    humidity_pct: float = 55.0
    current_server_temp_c: float = 65.0
    grid_carbon_g_kwh: float = 480.0
    water_stress_index: float = 3.2
    water_limit_l_hr: float = 1200.0
    weights: Dict[str, float] = Field(
        default_factory=lambda: {"energy": 0.2, "water": 0.25, "carbon": 0.2, "cost": 0.15, "thermal_risk": 0.2}
    )


@app.get("/health")
def health():
    bundle = _get_bundle()
    return {
        "status": "ok",
        "project": "COOLPREDICT X",
        "version": __version__,
        "model_id": bundle["model_id"],
        "dataset_provenance": bundle["dataset_provenance"],
        "metrics": bundle["metrics"],
    }


@app.post("/predict")
def predict(req: PredictRequest):
    bundle = _get_bundle()
    payload = req.model_dump()
    row_df = pd.DataFrame([{f: payload.get(f, 0.0) for f in bundle["feature_order"]}])
    unc = assess_prediction_uncertainty(bundle, row_df)
    shap_info = explain_instance(bundle, row_df) if req.include_shap else None
    return {"prediction": unc, "explainability": shap_info, "model_id": bundle["model_id"]}


@app.post("/twin/simulate")
def twin_simulate(req: TwinRequest):
    try:
        cfg = DigitalTwinConfig(**req.model_dump())
        return simulate_digital_twin(cfg)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid cooling strategy: {exc}")


@app.post("/cooling/compare")
def cooling_compare(req: CoolingEvalRequest):
    return {"strategies": evaluate_all_cooling_strategies(**req.model_dump())}


@app.post("/optimize")
def optimize(req: OptimizeRequest):
    weighted = run_weighted_optimization(
        weights=req.weights,
        base_it_kw=req.base_it_kw,
        rack_power_kw=req.rack_power_kw,
        ambient_temp_c=req.ambient_temp_c,
        humidity_pct=req.humidity_pct,
        current_server_temp_c=req.current_server_temp_c,
        grid_carbon_g_kwh=req.grid_carbon_g_kwh,
        water_stress_index=req.water_stress_index,
        water_limit_l_hr=req.water_limit_l_hr,
    )
    pareto = run_nsga2_pareto(
        base_it_kw=req.base_it_kw,
        rack_power_kw=req.rack_power_kw,
        ambient_temp_c=req.ambient_temp_c,
        humidity_pct=req.humidity_pct,
        current_server_temp_c=req.current_server_temp_c,
        grid_carbon_g_kwh=req.grid_carbon_g_kwh,
        water_stress_index=req.water_stress_index,
        water_limit_l_hr=req.water_limit_l_hr,
    )
    return {"weighted": weighted, "nsga2": pareto}


@app.get("/workload/sample")
def workload_sample(n_jobs: int = 16, capacity_kw: float = 400.0):
    jobs = generate_sample_workloads(n_jobs=n_jobs, seed=42)
    return simulate_workload_scheduling(jobs, facility_capacity_kw=capacity_kw)


@app.get("/maintenance/sample")
def maintenance_sample():
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
    else:
        df = generate_synthetic_dataset(rows=1000, seed=42)
    return analyze_equipment_health(df, provenance="SYNTHETIC")


@app.get("/experiments/run")
def experiments_run():
    df = pd.read_csv(DATA_PATH) if os.path.exists(DATA_PATH) else generate_synthetic_dataset(rows=1500, seed=42)
    art = load_and_prepare_dataset(df, provenance="SYNTHETIC", dataset_name="coolpredict_x_synthetic")
    bundle = _get_bundle()
    return run_full_experiment_suite(art, bundle)
