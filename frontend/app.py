"""
COOLPREDICT X -- Research-Grade Predictive Digital Twin & Sustainability Dashboard

15 functional pages powered by coolpredict_x:
1. Executive Overview
2. Digital Twin
3. Predictive Analytics
4. Cooling Intelligence
5. Sustainability Intelligence
6. Water Intelligence
7. Carbon Intelligence
8. Workload Optimizer
9. Predictive Maintenance
10. Explainable AI
11. Optimization Lab
12. Research Experiments
13. Dataset Management
14. Model Performance
15. Reports and Export
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from coolpredict_x.config import COOLING_STRATEGIES, REGION_PROFILES, STRATEGY_KEYS
from coolpredict_x.data.pipeline import (
    adapt_public_dataset,
    generate_synthetic_dataset,
    load_and_prepare_dataset,
)
from coolpredict_x.experiments.runner import run_full_experiment_suite
from coolpredict_x.maintenance.monitor import analyze_equipment_health
from coolpredict_x.ml.explainability import explain_instance, global_feature_importance
from coolpredict_x.ml.trainer import load_model_bundle, save_model_bundle, train_full_bundle
from coolpredict_x.ml.uncertainty import assess_prediction_uncertainty
from coolpredict_x.optimization.control import benchmark_controllers
from coolpredict_x.optimization.multi_objective import (
    run_nsga2_pareto,
    run_weighted_optimization,
    weight_sensitivity_analysis,
)
from coolpredict_x.optimization.workload import (
    generate_sample_workloads,
    simulate_workload_scheduling,
)
from coolpredict_x.reporting.exporter import build_csv_report, build_pdf_report
from coolpredict_x.twin.carbon import compute_carbon_intelligence
from coolpredict_x.twin.cooling import evaluate_all_cooling_strategies
from coolpredict_x.twin.simulator import DigitalTwinConfig, simulate_digital_twin
from coolpredict_x.twin.water import compute_water_intelligence

def _resolve_path(env_var: str, default_rel: str) -> str:
    raw = os.getenv(env_var, "").strip()
    if not raw:
        return os.path.join(ROOT_DIR, default_rel)
    return raw if os.path.isabs(raw) else os.path.join(ROOT_DIR, raw)


BACKEND_API_URL = os.getenv("BACKEND_API_URL", "").strip()
MODEL_PATH = _resolve_path("MODEL_PATH", os.path.join("models", "coolpredict_x_bundle.joblib"))
DATA_PATH = _resolve_path("DATA_PATH", os.path.join("data", "coolpredict_x_synthetic.csv"))
EXP_JSON_PATH = os.path.join(ROOT_DIR, "experiments_output", "latest_experiment_results.json")

st.set_page_config(
    page_title="COOLPREDICT X | Sustainable Data Center Digital Twin",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Theme & Styling
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 💠 COOLPREDICT X")
    st.caption("Explainable Predictive Digital Twin & Multi-Objective Sustainability Platform")
    theme_mode = st.radio("Theme", ["Dark Research", "Light Academic"], horizontal=True)

is_dark = theme_mode == "Dark Research"
plotly_tpl = "plotly_dark" if is_dark else "plotly_white"

if is_dark:
    st.markdown(
        """
        <style>
        .stApp { background: linear-gradient(135deg, #07111a 0%, #0d1f2d 100%); color: #e6f1f8; }
        div[data-testid="stMetric"] {
            background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.10);
            border-radius: 12px; padding: 12px 14px;
        }
        .cx-banner {
            padding: 14px 20px; border-radius: 14px;
            background: linear-gradient(90deg, rgba(14,165,233,0.16), rgba(16,185,129,0.14));
            border: 1px solid rgba(255,255,255,0.12); margin-bottom: 14px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        """
        <style>
        .stApp { background: #f8fafc; color: #0f172a; }
        div[data-testid="stMetric"] {
            background: #ffffff; border: 1px solid #e2e8f0;
            border-radius: 12px; padding: 12px 14px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        }
        .cx-banner {
            padding: 14px 20px; border-radius: 14px;
            background: linear-gradient(90deg, rgba(14,165,233,0.10), rgba(16,185,129,0.10));
            border: 1px solid #cbd5e1; margin-bottom: 14px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Cached Loaders & Session State
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading trained COOLPREDICT X bundle...")
def get_bundle():
    b = load_model_bundle(MODEL_PATH)
    if b is None:
        df = generate_synthetic_dataset(rows=1500, seed=42)
        os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
        df.to_csv(DATA_PATH, index=False)
        art = load_and_prepare_dataset(df, provenance="SYNTHETIC", dataset_name="coolpredict_x_synthetic")
        b = train_full_bundle(art, seed=42)
        save_model_bundle(b, MODEL_PATH)
    return b


@st.cache_data(show_spinner=False)
def get_default_dataset():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    return generate_synthetic_dataset(rows=3000, seed=42)


@st.cache_data(show_spinner=False)
def get_saved_experiments():
    if os.path.exists(EXP_JSON_PATH):
        with open(EXP_JSON_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


if "active_df" not in st.session_state:
    st.session_state["active_df"] = get_default_dataset()
    st.session_state["active_provenance"] = "SYNTHETIC"
    st.session_state["active_dataset_name"] = "coolpredict_x_synthetic"

bundle = get_bundle()
active_df: pd.DataFrame = st.session_state["active_df"]
active_prov: str = st.session_state["active_provenance"]

# ---------------------------------------------------------------------------
# Sidebar Navigation (15 Pages) + Global Facility Context
# ---------------------------------------------------------------------------
PAGES = [
    "1. Executive Overview",
    "2. Digital Twin",
    "3. Predictive Analytics",
    "4. Cooling Intelligence",
    "5. Sustainability Intelligence",
    "6. Water Intelligence",
    "7. Carbon Intelligence",
    "8. Workload Optimizer",
    "9. Predictive Maintenance",
    "10. Explainable AI",
    "11. Optimization Lab",
    "12. Research Experiments",
    "13. Dataset Management",
    "14. Model Performance",
    "15. Reports and Export",
]

with st.sidebar:
    page = st.radio("Navigation", PAGES, index=0)
    st.divider()
    region_name = st.selectbox("Regional Profile", list(REGION_PROFILES.keys()), index=0)
    reg_cfg = REGION_PROFILES[region_name]
    st.caption(
        f"Water Stress: **{reg_cfg['water_stress_index']}/5** | "
        f"Grid Carbon: **{reg_cfg['grid_carbon_g_kwh']} gCO2e/kWh**"
    )
    st.info(
        f"Active Dataset: `{st.session_state['active_dataset_name']}`\n\n"
        f"Provenance: **{active_prov}** ({len(active_df)} rows)"
    )


def _sample_input_row(wl=62.0, amb=28.0, hum=55.0, hr=14, srv=66.0, trend=6.0):
    return pd.DataFrame([{
        "workload_intensity": wl,
        "ambient_temp_c": amb,
        "humidity_pct": hum,
        "hour_of_day": hr,
        "current_server_temp_c": srv,
        "inlet_temp_c": round(18.5 + 0.2 * max(amb - 15.0, 0.0), 2),
        "outlet_temp_c": round(27.0 + 0.14 * wl, 2),
        "load_trend": trend,
        "it_power_kw": round(100.0 + 4.0 * wl, 1),
        "grid_carbon_intensity_g_kwh": reg_cfg["grid_carbon_g_kwh"],
        "water_stress_index": reg_cfg["water_stress_index"],
    }])


# ===========================================================================
# PAGE 1: EXECUTIVE OVERVIEW
# ===========================================================================
if page == "1. Executive Overview":
    st.markdown(
        """
        <div class="cx-banner">
            <h2 style="margin:0;">COOLPREDICT X — Executive Overview</h2>
            <p style="margin:4px 0 0 0;">
                Explainable AI-Driven Predictive Digital Twin &amp; Multi-Objective Optimization Framework
                for Sustainable Data Center Operations.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.warning(
        "Research Simulation Notice: All digital twin trajectories and default synthetic datasets are "
        "software simulations, not live physical BMS/DCIM telemetry.",
        icon="🔬",
    )

    m = bundle["metrics"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Best Thermal Regressor", bundle["best_regressor_name"], f"R2 = {m['regressor_r2']}")
    c2.metric("Thermal MAE / RMSE", f"{m['regressor_mae']} C", f"RMSE {m['regressor_rmse']} C")
    c3.metric("Best Cooling Classifier", bundle["best_classifier_name"], f"Acc = {m['classifier_accuracy']:.1%}")
    c4.metric("90% PI Coverage", f"{m['pi_90_coverage']:.1%}", "Quantile LGBM")
    c5.metric("Active Provenance", active_prov, f"{len(active_df)} rows")

    cooling_rows = evaluate_all_cooling_strategies(
        it_power_kw=350.0,
        rack_power_kw=25.0,
        ambient_temp_c=28.0,
        humidity_pct=55.0,
        current_server_temp_c=65.0,
        grid_carbon_g_kwh=reg_cfg["grid_carbon_g_kwh"],
        water_stress_index=reg_cfg["water_stress_index"],
        electricity_water_l_kwh=reg_cfg["electricity_water_l_kwh"],
    )
    df_cool = pd.DataFrame(cooling_rows)

    col_l, col_r = st.columns(2)
    with col_l:
        fig = px.scatter(
            df_cool,
            x="direct_water_consumption_l_hr",
            y="total_power_kw",
            size="carbon_kg_hr",
            color="strategy_key",
            hover_name="strategy_name",
            title="Cooling Strategy Trade-Off: Direct Water vs. Total Power",
            template=plotly_tpl,
        )
        st.plotly_chart(fig, use_container_width=True)
    with col_r:
        fig2 = px.bar(
            df_cool,
            x="strategy_key",
            y="environmental_impact_score",
            color="feasible",
            title="Stress-Weighted Environmental Impact Score (Lower = Better)",
            template=plotly_tpl,
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("System Snapshot across 6 Cooling Technologies")
    st.dataframe(
        df_cool[[
            "strategy_name", "feasible", "pue", "projected_temp_c",
            "direct_water_consumption_l_hr", "carbon_kg_hr", "operating_cost_usd_hr"
        ]],
        use_container_width=True,
    )

# ===========================================================================
# PAGE 2: DIGITAL TWIN
# ===========================================================================
elif page == "2. Digital Twin":
    st.header("Virtual Data Center Digital Twin")
    st.info("Software Digital Twin Simulation — configurable virtual facility, not connected to physical hardware.")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        num_racks = st.slider("Server Racks", 5, 60, 20)
        rack_kw = st.slider("Rack Capacity (kW)", 5.0, 80.0, 25.0)
    with c2:
        wl_pct = st.slider("IT Workload (%)", 10.0, 100.0, 65.0)
        cool_cap = st.slider("Cooling Capacity Factor", 0.4, 1.2, 1.0, 0.05)
    with c3:
        amb_c = st.slider("Ambient Temp (C)", -5.0, 46.0, 30.0)
        hum_pct = st.slider("Humidity (%)", 15.0, 95.0, 55.0)
    with c4:
        strat = st.selectbox("Cooling Strategy", STRATEGY_KEYS, index=STRATEGY_KEYS.index("liquid_direct"))
        horizon = st.slider("Horizon (30-min steps)", 8, 48, 24)

    cfg = DigitalTwinConfig(
        num_racks=num_racks,
        rack_capacity_kw=rack_kw,
        workload_pct=wl_pct,
        cooling_capacity_factor=cool_cap,
        ambient_temp_c=amb_c,
        humidity_pct=hum_pct,
        strategy_key=strat,
        grid_carbon_g_kwh=reg_cfg["grid_carbon_g_kwh"],
        water_stress_index=reg_cfg["water_stress_index"],
        electricity_water_l_kwh=reg_cfg["electricity_water_l_kwh"],
        horizon_steps=horizon,
    )
    sim = simulate_digital_twin(cfg)
    s = sim["summary"]
    traj = pd.DataFrame(sim["trajectory"])

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Peak Server Temp", f"{s['peak_server_temp_c']} C", f"Violations: {s['thermal_safety_violations']}")
    m2.metric("Average PUE", f"{s['avg_pue']}")
    m3.metric("Total Energy", f"{s['total_energy_kwh']} kWh")
    m4.metric("Direct Water", f"{s['total_direct_water_l']} L")
    m5.metric("Scope 2 Carbon", f"{s['total_carbon_kg']} kgCO2e")

    fig_t = go.Figure()
    fig_t.add_trace(go.Scatter(x=traj["time_min"], y=traj["server_temp_c"], name="Server Temp (C)", line=dict(width=3)))
    fig_t.add_trace(go.Scatter(x=traj["time_min"], y=traj["outlet_temp_c"], name="Outlet Temp (C)"))
    fig_t.add_trace(go.Scatter(x=traj["time_min"], y=traj["inlet_temp_c"], name="Inlet Temp (C)"))
    fig_t.add_hline(y=95.0, line_dash="dash", line_color="red", annotation_text="Safety Ceiling (95 C)")
    fig_t.update_layout(title="Digital Twin Thermal Trajectory", xaxis_title="Simulation Time (min)", yaxis_title="Temperature (C)", template=plotly_tpl)
    st.plotly_chart(fig_t, use_container_width=True)

    fig_r = px.line(
        traj, x="time_min", y=["total_power_kw", "direct_water_l_hr", "carbon_kg_hr"],
        title="Simulated Power, Direct Water, and Carbon Trajectory", template=plotly_tpl
    )
    st.plotly_chart(fig_r, use_container_width=True)

# ===========================================================================
# PAGE 3: PREDICTIVE ANALYTICS
# ===========================================================================
elif page == "3. Predictive Analytics":
    st.header("Predictive Analytics & Uncertainty Intelligence")

    with st.form("pred_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            wl = st.slider("Workload Intensity (%)", 0.0, 120.0, 62.0)
            amb = st.slider("Ambient Temp (C)", -10.0, 55.0, 28.0)
        with c2:
            hum = st.slider("Humidity (%)", 10.0, 100.0, 55.0)
            hr = st.slider("Hour of Day", 0, 23, 14)
        with c3:
            srv = st.slider("Current Server Temp (C)", 25.0, 105.0, 66.0)
            trend = st.slider("30-Min Load Trend (%)", -25.0, 30.0, 6.0)
        run_pred = st.form_submit_button("Run Predictive Inference & OOD Check", use_container_width=True)

    row_df = _sample_input_row(wl, amb, hum, hr, srv, trend)
    res = assess_prediction_uncertainty(bundle, row_df)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Forecast Server Temp (+30m)", f"{res['predicted_temp_c']} C", f"90% PI: [{res['pi_90_lower_c']}, {res['pi_90_upper_c']}]")
    k2.metric("Recommended Cooling", res["recommended_method"], f"Confidence: {res['classifier_confidence']:.1%}")
    k3.metric("Prediction Certainty", res["confidence_label"], f"Mahalanobis: {res['mahalanobis_distance']}")
    k4.metric("Thermal Risk Tier", res["thermal_risk"]["level"], res["thermal_risk"]["recommended_action"][:36] + "...")

    for w in res["warnings"]:
        st.warning(w)

    prob_df = pd.DataFrame([
        {"strategy": k, "probability": v} for k, v in res["method_probabilities"].items()
    ]).sort_values("probability", ascending=True)
    fig = px.bar(prob_df, x="probability", y="strategy", orientation="h", title="Cooling Strategy Probability Distribution", template=plotly_tpl)
    st.plotly_chart(fig, use_container_width=True)

# ===========================================================================
# PAGE 4: COOLING INTELLIGENCE
# ===========================================================================
elif page == "4. Cooling Intelligence":
    st.header("Intelligent 6-Strategy Cooling Engine")
    c1, c2, c3, c4 = st.columns(4)
    it_kw = c1.number_input("IT Load (kW)", 50.0, 2000.0, 350.0)
    rack_kw = c2.number_input("Rack Density (kW/rack)", 2.0, 120.0, 28.0)
    amb_c = c3.slider("Ambient Temp (C)", -5.0, 48.0, 29.0)
    hum_pct = c4.slider("Relative Humidity (%)", 15.0, 95.0, 60.0)

    rows = evaluate_all_cooling_strategies(
        it_power_kw=it_kw,
        rack_power_kw=rack_kw,
        ambient_temp_c=amb_c,
        humidity_pct=hum_pct,
        current_server_temp_c=65.0,
        grid_carbon_g_kwh=reg_cfg["grid_carbon_g_kwh"],
        water_stress_index=reg_cfg["water_stress_index"],
        electricity_water_l_kwh=reg_cfg["electricity_water_l_kwh"],
    )
    df_c = pd.DataFrame(rows)
    st.dataframe(df_c[[
        "strategy_name", "feasible", "thermal_effectiveness", "pue", "projected_temp_c",
        "direct_water_consumption_l_hr", "carbon_kg_hr", "operating_cost_usd_hr", "inapplicable_reasons"
    ]], use_container_width=True)

    fig = px.bar(
        df_c, x="strategy_key", y=["direct_water_consumption_l_hr", "indirect_water_l_hr"],
        barmode="stack", title="Direct vs. Indirect Water Footprint by Cooling Strategy (L/hr)", template=plotly_tpl
    )
    st.plotly_chart(fig, use_container_width=True)

# ===========================================================================
# PAGE 5: SUSTAINABILITY INTELLIGENCE
# ===========================================================================
elif page == "5. Sustainability Intelligence":
    st.header("Joint Water-Energy-Carbon Sustainability Intelligence")
    it_kw = st.slider("Facility IT Power (kW)", 100.0, 1000.0, 400.0)
    rows = evaluate_all_cooling_strategies(
        it_power_kw=it_kw,
        rack_power_kw=25.0,
        ambient_temp_c=28.0,
        humidity_pct=55.0,
        current_server_temp_c=65.0,
        grid_carbon_g_kwh=reg_cfg["grid_carbon_g_kwh"],
        water_stress_index=reg_cfg["water_stress_index"],
        electricity_water_l_kwh=reg_cfg["electricity_water_l_kwh"],
    )
    df_s = pd.DataFrame(rows)
    fig = px.parallel_coordinates(
        df_s,
        dimensions=["total_power_kw", "direct_water_consumption_l_hr", "carbon_kg_hr", "operating_cost_usd_hr", "thermal_reliability_score"],
        color="environmental_impact_score",
        title="Multi-Dimensional Sustainability Trade-Offs across Cooling Strategies",
        template=plotly_tpl,
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption("No single strategy dominates all 5 axes simultaneously; regional water stress and grid carbon shift the optimal choice.")

# ===========================================================================
# PAGE 6: WATER INTELLIGENCE
# ===========================================================================
elif page == "6. Water Intelligence":
    st.header("Water Intelligence Engine (Withdrawal vs. Consumption vs. Footprint)")
    c1, c2, c3, c4 = st.columns(4)
    strat = c1.selectbox("Cooling Technology", STRATEGY_KEYS, index=2)
    it_kw = c2.slider("IT Load (kW)", 100.0, 1000.0, 400.0)
    catchment = c3.number_input("Rainwater Catchment (m2)", 0.0, 10000.0, 1500.0)
    water_cap = c4.number_input("Municipal Water Cap (L/hr)", 50.0, 5000.0, 600.0)

    spec = COOLING_STRATEGIES[strat]
    cool_kw = it_kw * spec.cooling_power_ratio
    d_cons = it_kw * spec.water_consumption_l_per_kwh_it
    d_withd = d_cons * spec.water_withdrawal_multiplier

    wi = compute_water_intelligence(
        it_power_kw=it_kw,
        cooling_power_kw=cool_kw,
        direct_consumption_l_hr=d_cons,
        direct_withdrawal_l_hr=d_withd,
        water_stress_index=reg_cfg["water_stress_index"],
        electricity_water_l_kwh=reg_cfg["electricity_water_l_kwh"],
        rainwater_catchment_area_m2=catchment,
        annual_rainfall_mm=reg_cfg["annual_rainfall_mm"],
        municipal_water_cap_l_hr=water_cap,
        region_name=region_name,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Direct Consumption", f"{wi['direct_water_consumption_l_hr']} L/hr", f"WUE: {wi['wue_direct_l_kwh']} L/kWh")
    m2.metric("Direct Withdrawal", f"{wi['direct_water_withdrawal_l_hr']} L/hr", f"Net after rain: {wi['net_municipal_withdrawal_l_hr']} L/hr")
    m3.metric("Indirect Electricity Water", f"{wi['indirect_water_total_l_hr']} L/hr", "Off-site power gen")
    m4.metric("Water Stress Tier", wi["water_stress_tier"], f"Cap Exceeded: {wi['exceeds_municipal_cap']}")

    st.info(wi["accounting_note"])
    wf_df = pd.DataFrame([
        {"Component": "Direct Cooling Consumption", "Liters_per_hr": wi["direct_water_consumption_l_hr"]},
        {"Component": "Indirect IT Electricity Water", "Liters_per_hr": wi["indirect_water_it_l_hr"]},
        {"Component": "Indirect Cooling Electricity Water", "Liters_per_hr": wi["indirect_water_cooling_l_hr"]},
        {"Component": "Rainwater Harvesting Offset", "Liters_per_hr": wi["rainwater_offset_l_hr"]},
    ])
    st.plotly_chart(px.bar(wf_df, x="Component", y="Liters_per_hr", title="Water Footprint Breakdown", template=plotly_tpl), use_container_width=True)

# ===========================================================================
# PAGE 7: CARBON INTELLIGENCE
# ===========================================================================
elif page == "7. Carbon Intelligence":
    st.header("Carbon Intelligence Engine (Scope 2 & Grid Sensitivity)")
    c1, c2, c3 = st.columns(3)
    strat = c1.selectbox("Strategy", STRATEGY_KEYS, index=2)
    it_kw = c2.slider("IT Load (kW)", 100.0, 1000.0, 400.0, key="carb_it")
    ppa_pct = c3.slider("Renewable PPA Offset (%)", 0.0, 100.0, 20.0)

    cool_kw = it_kw * COOLING_STRATEGIES[strat].cooling_power_ratio
    ci = compute_carbon_intelligence(
        it_power_kw=it_kw,
        cooling_power_kw=cool_kw,
        grid_carbon_g_kwh=reg_cfg["grid_carbon_g_kwh"],
        renewable_ppa_pct=ppa_pct,
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Scope 2 Carbon", f"{ci['scope2_total_kg_hr']} kgCO2e/hr")
    m2.metric("Cooling Carbon Share", f"{ci['cooling_carbon_kg_hr']} kgCO2e/hr")
    m3.metric("CUE", f"{ci['cue_kg_co2_per_kwh_it']} kg/kWh-IT")
    m4.metric("Annualized Scope 2", f"{ci['projected_annual_tons_co2e']} tCO2e/yr")

    scen_df = pd.DataFrame(ci["grid_sensitivity_scenarios"])
    st.plotly_chart(
        px.line(scen_df, x="grid_intensity_g_kwh", y=["scope2_kg_hr", "cooling_share_kg_hr"],
                markers=True, title="Grid Carbon Intensity Sensitivity", template=plotly_tpl),
        use_container_width=True,
    )

# ===========================================================================
# PAGE 8: WORKLOAD OPTIMIZER
# ===========================================================================
elif page == "8. Workload Optimizer":
    st.header("SLA-Constrained Workload Intelligence & Scheduling")
    c1, c2 = st.columns(2)
    n_jobs = c1.slider("Number of Incoming Jobs", 8, 30, 16)
    cap_kw = c2.slider("Facility IT Capacity Cap (kW)", 250.0, 800.0, 420.0)

    jobs = generate_sample_workloads(n_jobs=n_jobs, seed=42)
    sched = simulate_workload_scheduling(jobs, facility_capacity_kw=cap_kw)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Baseline Carbon (24h)", f"{sched['baseline']['total_carbon_kg']} kg")
    m2.metric("Sustainability-Aware Carbon", f"{sched['sustainability_aware']['total_carbon_kg']} kg", f"-{sched['carbon_savings_pct']}%")
    m3.metric("Cost Savings", f"{sched['cost_savings_pct']}%", f"SLA Violations: {sched['sustainability_aware']['sla_violations']}")
    m4.metric("Peak IT Power", f"{sched['sustainability_aware']['peak_power_kw']} kW", f"Baseline: {sched['baseline']['peak_power_kw']} kW")

    hr_df = pd.DataFrame({
        "Hour": list(range(24)),
        "Baseline_IT_kW": sched["baseline"]["hourly_it_kw"],
        "Sustainable_IT_kW": sched["sustainability_aware"]["hourly_it_kw"],
        "Grid_Carbon_g_kWh": sched["carbon_profile_24h"],
    })
    st.plotly_chart(
        px.line(hr_df, x="Hour", y=["Baseline_IT_kW", "Sustainable_IT_kW"], title="24-Hour Load Shaping (Flexible Batch Jobs Shifted)", template=plotly_tpl),
        use_container_width=True,
    )
    st.dataframe(pd.DataFrame(sched["sustainability_aware"]["schedule"]), use_container_width=True)

# ===========================================================================
# PAGE 9: PREDICTIVE MAINTENANCE
# ===========================================================================
elif page == "9. Predictive Maintenance":
    st.header("Predictive Maintenance & Equipment Health Monitoring")
    maint = analyze_equipment_health(active_df, provenance=active_prov)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Equipment Health Index", f"{maint['equipment_health_index']} / 100")
    m2.metric("Alert Source", maint["alert_source"])
    m3.metric("Flagged Anomalies", f"{maint['anomaly_count']} ({maint['anomaly_rate_pct']}%)")
    m4.metric("Cooling Degradation Events", f"{maint['cooling_degradation_events']}")

    for al in maint["alerts"]:
        st.warning(f"[{al['source']} | {al['severity']}] **{al['component']}**: {al['message']}")

    plot_df = active_df.head(400).copy().reset_index(drop=True)
    plot_df["is_anomaly"] = plot_df.index.isin(maint["anomaly_indices"])
    fig = px.scatter(
        plot_df, x="workload_intensity", y="current_server_temp_c",
        color="is_anomaly", title="Thermal vs. Workload Envelope (Anomalies Highlighted)", template=plotly_tpl
    )
    st.plotly_chart(fig, use_container_width=True)

# ===========================================================================
# PAGE 10: EXPLAINABLE AI
# ===========================================================================
elif page == "10. Explainable AI":
    st.header("Explainable AI (SHAP Local & Global Attributions)")
    c1, c2, c3 = st.columns(3)
    wl = c1.slider("Workload (%)", 5.0, 100.0, 72.0, key="xai_wl")
    amb = c2.slider("Ambient (C)", -5.0, 45.0, 30.0, key="xai_amb")
    srv = c3.slider("Current Server Temp (C)", 30.0, 95.0, 71.0, key="xai_srv")

    row_df = _sample_input_row(wl=wl, amb=amb, srv=srv)
    exp = explain_instance(bundle, row_df, background_df=active_df)
    st.success(exp["narrative"])

    col1, col2 = st.columns(2)
    with col1:
        s_reg = pd.Series(exp["regressor_shap"]).sort_values(key=abs, ascending=True)
        fig1 = px.bar(x=s_reg.values, y=s_reg.index, orientation="h", title="Local SHAP: Temperature Forecast (C)", template=plotly_tpl)
        st.plotly_chart(fig1, use_container_width=True)
    with col2:
        s_clf = pd.Series(exp["classifier_shap"]).sort_values(key=abs, ascending=True)
        fig2 = px.bar(x=s_clf.values, y=s_clf.index, orientation="h", title=f"Local SHAP: Choosing '{exp['predicted_method']}'", template=plotly_tpl)
        st.plotly_chart(fig2, use_container_width=True)

    g_imp = pd.DataFrame(global_feature_importance(bundle, active_df)["regressor_global_importance"])
    st.plotly_chart(px.bar(g_imp, x="mean_abs_shap", y="feature", orientation="h", title="Global Mean |SHAP| Importance", template=plotly_tpl), use_container_width=True)

# ===========================================================================
# PAGE 11: OPTIMIZATION LAB
# ===========================================================================
elif page == "11. Optimization Lab":
    st.header("Multi-Objective Sustainability Optimization Lab (Weighted + NSGA-II)")
    c1, c2, c3, c4, c5 = st.columns(5)
    w_e = c1.slider("Energy Weight", 0.0, 1.0, 0.20)
    w_w = c2.slider("Water Weight", 0.0, 1.0, 0.30)
    w_c = c3.slider("Carbon Weight", 0.0, 1.0, 0.20)
    w_cost = c4.slider("Cost Weight", 0.0, 1.0, 0.15)
    w_t = c5.slider("Thermal Risk Weight", 0.0, 1.0, 0.15)

    w_res = run_weighted_optimization(
        weights={"energy": w_e, "water": w_w, "carbon": w_c, "cost": w_cost, "thermal_risk": w_t},
        grid_carbon_g_kwh=reg_cfg["grid_carbon_g_kwh"],
        water_stress_index=reg_cfg["water_stress_index"],
    )
    nsga = run_nsga2_pareto(
        grid_carbon_g_kwh=reg_cfg["grid_carbon_g_kwh"],
        water_stress_index=reg_cfg["water_stress_index"],
    )

    best = w_res["best_solution"]
    st.success(
        f"Weighted-Sum Top Choice: **{best['strategy_name']}** (Workload Deferral: {best['workload_deferral_pct']}%) | "
        f"Power: {best['total_power_kw']} kW | Direct Water: {best['direct_water_consumption_l_hr']} L/hr | Carbon: {best['carbon_kg_hr']} kg/hr"
    )

    pf = pd.DataFrame(nsga["pareto_front"])
    fig = px.scatter(
        pf, x="direct_water_consumption_l_hr", y="carbon_kg_hr",
        color="strategy_key", size="total_power_kw", hover_data=["operating_cost_usd_hr", "projected_temp_c", "workload_deferral_pct"],
        title="NSGA-II Pareto Front: Direct Water vs. Carbon Emissions", template=plotly_tpl
    )
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(pd.DataFrame(weight_sensitivity_analysis()), use_container_width=True)

# ===========================================================================
# PAGE 12: RESEARCH EXPERIMENTS
# ===========================================================================
elif page == "12. Research Experiments":
    st.header("Reproducible Research & Control Experiments")
    saved = get_saved_experiments()

    if st.button("Re-Run Full Experiment Suite (Seed=42)"):
        with st.spinner("Running ablation, sensitivity, stress tests, and controller benchmarks..."):
            art = load_and_prepare_dataset(active_df, provenance=active_prov, dataset_name=st.session_state["active_dataset_name"])
            saved = run_full_experiment_suite(art, bundle, output_dir=os.path.join(ROOT_DIR, "experiments_output"))
            st.success(f"Completed experiment run `{saved['experiment_id']}`.")

    if saved:
        st.subheader("Controller Benchmark (Reactive vs. MPC vs. Q-Learning vs. DQN-Lite)")
        ctrl_df = pd.DataFrame(saved["controller_benchmark"])
        st.dataframe(ctrl_df, use_container_width=True)
        st.plotly_chart(
            px.bar(ctrl_df, x="controller", y="avg_water_l_step", color="controller", title="Controller Water Consumption (L/step)", template=plotly_tpl),
            use_container_width=True,
        )
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Feature Ablation Study")
            st.dataframe(pd.DataFrame(saved["ablation_study"]), use_container_width=True)
        with c2:
            st.subheader("Stress Test Scenarios")
            st.dataframe(pd.DataFrame(saved["stress_tests"]), use_container_width=True)

# ===========================================================================
# PAGE 13: DATASET MANAGEMENT
# ===========================================================================
elif page == "13. Dataset Management":
    st.header("Dataset Management, Profiling & Versioning")
    up = st.file_uploader("Upload Facility CSV (MEASURED) or Public Dataset CSV", type=["csv"])
    prov_choice = st.selectbox("Provenance Label for Uploaded CSV", ["MEASURED", "PUBLIC_SOURCED", "SYNTHETIC"])
    if up is not None:
        raw_up = pd.read_csv(up)
        if prov_choice == "PUBLIC_SOURCED":
            raw_up = adapt_public_dataset(raw_up, source_name=up.name)
        st.session_state["active_df"] = raw_up
        st.session_state["active_provenance"] = prov_choice
        st.session_state["active_dataset_name"] = up.name
        st.success(f"Loaded `{up.name}` ({len(raw_up)} rows) with provenance **{prov_choice}**.")
        active_df = raw_up
        active_prov = prov_choice

    art = load_and_prepare_dataset(active_df, provenance=active_prov, dataset_name=st.session_state["active_dataset_name"])
    st.write(f"**Version Hash:** `{art.version_hash}` | **Temporal Resolution:** `{art.has_temporal_resolution}` | **Provenance:** `{art.provenance}`")
    for w in art.quality_warnings:
        st.info(w)
    st.dataframe(active_df.head(50), use_container_width=True)
    st.json(art.profile)

# ===========================================================================
# PAGE 14: MODEL PERFORMANCE
# ===========================================================================
elif page == "14. Model Performance":
    st.header("Model Benchmarking & Residual Diagnostics")
    reg_df = pd.DataFrame(bundle["regression_benchmark"])
    clf_df = pd.DataFrame(bundle["classification_benchmark"])

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Regression Model Comparison")
        st.dataframe(reg_df, use_container_width=True)
        st.plotly_chart(px.bar(reg_df, x="model", y="rmse", color="r2", title="Regressor RMSE (Lower = Better)", template=plotly_tpl), use_container_width=True)
    with c2:
        st.subheader("Classification Model Comparison")
        st.dataframe(clf_df, use_container_width=True)
        st.plotly_chart(px.bar(clf_df, x="model", y="f1_weighted", color="accuracy", title="Classifier Weighted F1", template=plotly_tpl), use_container_width=True)

    if bundle.get("horizon_metrics"):
        st.subheader("Multi-Horizon Thermal Forecasting (30m / 60m / 120m)")
        st.dataframe(pd.DataFrame(bundle["horizon_metrics"]).T, use_container_width=True)

# ===========================================================================
# PAGE 15: REPORTS AND EXPORT
# ===========================================================================
elif page == "15. Reports and Export":
    st.header("Downloadable Research & Sustainability Reports (CSV & PDF)")
    scenario_title = st.text_input("Report Scenario Title", f"CoolPredict X Evaluation - {region_name}")

    cooling_rows = evaluate_all_cooling_strategies(
        it_power_kw=350.0, rack_power_kw=25.0, ambient_temp_c=28.0, humidity_pct=55.0,
        current_server_temp_c=65.0, grid_carbon_g_kwh=reg_cfg["grid_carbon_g_kwh"],
        water_stress_index=reg_cfg["water_stress_index"], electricity_water_l_kwh=reg_cfg["electricity_water_l_kwh"],
    )
    row_df = _sample_input_row()
    pred_info = assess_prediction_uncertainty(bundle, row_df)
    top = cooling_rows[0]
    wi = compute_water_intelligence(
        it_power_kw=350.0, cooling_power_kw=top["cooling_power_kw"],
        direct_consumption_l_hr=top["direct_water_consumption_l_hr"],
        direct_withdrawal_l_hr=top["direct_water_withdrawal_l_hr"],
        water_stress_index=reg_cfg["water_stress_index"],
        electricity_water_l_kwh=reg_cfg["electricity_water_l_kwh"],
        region_name=region_name,
    )
    ci = compute_carbon_intelligence(
        it_power_kw=350.0, cooling_power_kw=top["cooling_power_kw"],
        grid_carbon_g_kwh=reg_cfg["grid_carbon_g_kwh"],
    )
    nsga = run_nsga2_pareto(grid_carbon_g_kwh=reg_cfg["grid_carbon_g_kwh"], water_stress_index=reg_cfg["water_stress_index"])

    csv_bytes = build_csv_report(cooling_rows)
    pdf_bytes = build_pdf_report(
        scenario_title=scenario_title,
        dataset_info={
            "Dataset Name": st.session_state["active_dataset_name"],
            "Provenance": active_prov,
            "Model ID": bundle["model_id"],
            "Regressor": f"{bundle['best_regressor_name']} (R2={bundle['metrics']['regressor_r2']})",
            "Classifier": f"{bundle['best_classifier_name']} (Acc={bundle['metrics']['classifier_accuracy']})",
        },
        prediction_info=pred_info,
        cooling_rows=cooling_rows,
        water_info=wi,
        carbon_info=ci,
        pareto_rows=nsga["pareto_front"],
    )

    c1, c2 = st.columns(2)
    c1.download_button("Download Cooling & Sustainability CSV", data=csv_bytes, file_name="coolpredict_x_report.csv", mime="text/csv", use_container_width=True)
    c2.download_button("Download Full PDF Report", data=pdf_bytes, file_name="coolpredict_x_report.pdf", mime="application/pdf", use_container_width=True)
