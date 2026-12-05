"""
Ardiv's HydroGuard -- Predictive Cooling & Water Optimization Dashboard

Single-file Streamlit app (no separate backend -- simpler to deploy than
a split FastAPI+Streamlit architecture). Loads the trained model, lets
the user simulate a data center's current sensor readings, and shows:
  1. Predicted future server temperature (next ~30 min)
  2. Recommended cooling method (proactive, before overheating)
  3. Estimated water savings vs. the "always-evaporative" baseline
  4. SHAP explanation of both predictions

Run with: streamlit run app/dashboard.py
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

st.set_page_config(
    page_title="Ardiv's HydroGuard -- AI Data Center Cooling Optimizer",
    layout="centered",
    page_icon="💧",
)

MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "coolpredict_model.joblib")

METHOD_INFO = {
    "air_economizer": {"label": "Air Economizer (free outside air)", "water_l_hr_base": 3.0, "color": "#3DDC97", "emoji": "🍃"},
    "liquid_direct": {"label": "Direct-to-Chip Liquid Cooling", "water_l_hr_base": 1.2, "color": "#3AAED8", "emoji": "🧊"},
    "immersion": {"label": "Immersion Cooling", "water_l_hr_base": 0.3, "color": "#8E6FF7", "emoji": "🫧"},
    "evaporative": {"label": "Evaporative Cooling Tower (water-intensive)", "water_l_hr_base": 18.0, "color": "#F45B69", "emoji": "🔥"},
}

# ---------------------------------------------------------------------------
# Custom theme / CSS -- animated water flow + floating bubbles
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&family=Inter:wght@400;500&display=swap');

    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
    }

    /* Animated flowing gradient background */
    .stApp {
        background: linear-gradient(-45deg, #050f16, #0f2a3c, #0a3444, #081b28);
        background-size: 400% 400%;
        animation: hg-flow 14s ease infinite;
        color: #eaf6fb;
        position: relative;
        overflow-x: hidden;
    }
    @keyframes hg-flow {
        0%   { background-position: 0% 50%; }
        50%  { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    /* Floating bubbles layer */
    .hg-bubbles {
        position: fixed;
        top: 0; left: 0;
        width: 100%; height: 100%;
        overflow: hidden;
        z-index: 0;
        pointer-events: none;
    }
    .hg-bubble {
        position: absolute;
        bottom: -80px;
        background: radial-gradient(circle at 30% 30%, rgba(255,255,255,0.55), rgba(58,174,216,0.15));
        border-radius: 50%;
        opacity: 0.55;
        animation: hg-rise linear infinite;
    }
    @keyframes hg-rise {
        0%   { transform: translateY(0) translateX(0) scale(1); opacity: 0.6; }
        100% { transform: translateY(-115vh) translateX(20px) scale(1.2); opacity: 0; }
    }

    /* Animated wave strip under header */
    .hg-wave-wrap {
        overflow: hidden;
        line-height: 0;
        margin: -6px 0 10px 0;
    }
    .hg-wave-wrap svg {
        width: 200%;
        height: 46px;
        animation: hg-wave-move 9s linear infinite;
    }
    @keyframes hg-wave-move {
        0%   { transform: translateX(0); }
        100% { transform: translateX(-50%); }
    }

    /* Header block */
    .hg-header {
        display: flex;
        align-items: center;
        gap: 14px;
        padding: 18px 26px;
        margin-bottom: 0;
        border-radius: 18px;
        background: linear-gradient(135deg, rgba(58,174,216,0.18), rgba(142,111,247,0.12));
        border: 1px solid rgba(255,255,255,0.08);
        box-shadow: 0 8px 24px rgba(0,0,0,0.25);
        position: relative;
        z-index: 1;
    }
    .hg-header .hg-icon {
        font-size: 2.4rem;
        animation: hg-bob 2.6s ease-in-out infinite;
        filter: drop-shadow(0 0 10px rgba(61,220,151,0.5));
    }
    @keyframes hg-bob {
        0%, 100% { transform: translateY(0) rotate(0deg); }
        50%      { transform: translateY(-6px) rotate(-6deg); }
    }
    .hg-header h1 {
        font-family: 'Poppins', sans-serif;
        font-weight: 700;
        font-size: 1.9rem;
        margin: 0;
        background: linear-gradient(90deg, #3AAED8, #3DDC97, #8E6FF7, #3AAED8);
        background-size: 300% auto;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: hg-shimmer 6s linear infinite;
    }
    @keyframes hg-shimmer {
        0%   { background-position: 0% center; }
        100% { background-position: 300% center; }
    }
    .hg-header p {
        margin: 2px 0 0 0;
        color: #9fb8c8;
        font-size: 0.92rem;
    }

    /* Section cards */
    .hg-card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px;
        padding: 18px 20px;
        margin-bottom: 14px;
        position: relative;
        z-index: 1;
        animation: hg-pop 0.4s ease;
    }
    @keyframes hg-pop {
        0%   { transform: scale(0.97); opacity: 0; }
        100% { transform: scale(1); opacity: 1; }
    }

    /* Streamlit metric tweaks */
    div[data-testid="stMetric"] {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 14px;
        padding: 12px 16px;
        transition: transform 0.2s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-3px);
    }
    div[data-testid="stMetricLabel"] {
        color: #9fb8c8 !important;
    }

    /* Form submit button */
    .stButton>button, button[kind="formSubmit"] {
        background: linear-gradient(90deg, #3AAED8, #3DDC97) !important;
        background-size: 200% auto !important;
        color: #04141d !important;
        font-weight: 700 !important;
        border-radius: 12px !important;
        border: none !important;
        padding: 0.6rem 1.2rem !important;
        transition: transform 0.15s ease, box-shadow 0.15s ease, background-position 0.4s ease;
    }
    .stButton>button:hover, button[kind="formSubmit"]:hover {
        transform: translateY(-1px) scale(1.01);
        box-shadow: 0 6px 18px rgba(61,220,151,0.4);
        background-position: right center !important;
    }

    hr {
        border-color: rgba(255,255,255,0.08) !important;
    }

    .hg-footer {
        text-align: center;
        color: #5f7a89;
        font-size: 0.78rem;
        padding-top: 8px;
        position: relative;
        z-index: 1;
    }

    .hg-tag {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        margin-left: 6px;
        background: rgba(61,220,151,0.15);
        color: #3DDC97;
        border: 1px solid rgba(61,220,151,0.35);
    }
    </style>

    <div class="hg-bubbles">
        <div class="hg-bubble" style="left:5%;  width:14px; height:14px; animation-duration:9s;  animation-delay:0s;"></div>
        <div class="hg-bubble" style="left:15%; width:8px;  height:8px;  animation-duration:7s;  animation-delay:1s;"></div>
        <div class="hg-bubble" style="left:25%; width:20px; height:20px; animation-duration:11s; animation-delay:2s;"></div>
        <div class="hg-bubble" style="left:38%; width:10px; height:10px; animation-duration:8s;  animation-delay:0.5s;"></div>
        <div class="hg-bubble" style="left:50%; width:16px; height:16px; animation-duration:10s; animation-delay:3s;"></div>
        <div class="hg-bubble" style="left:62%; width:9px;  height:9px;  animation-duration:6.5s;animation-delay:1.5s;"></div>
        <div class="hg-bubble" style="left:74%; width:18px; height:18px; animation-duration:12s; animation-delay:2.5s;"></div>
        <div class="hg-bubble" style="left:85%; width:12px; height:12px; animation-duration:9.5s;animation-delay:0.8s;"></div>
        <div class="hg-bubble" style="left:93%; width:7px;  height:7px;  animation-duration:7.5s;animation-delay:2.2s;"></div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Hidden build signature -- not shown in the visible UI.
_build_sig = "".join(chr(c) for c in [65, 114, 100, 105, 118])  # "Ardiv"
st.markdown(f'<div style="display:none">{_build_sig}</div>', unsafe_allow_html=True)


@st.cache_resource(show_spinner="Warming up the water pumps... 🚰")
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    artifact = joblib.load(MODEL_PATH)
    return artifact


@st.cache_resource(show_spinner=False)
def get_explainers(_artifact):
    reg_explainer = shap.TreeExplainer(_artifact["regressor"])
    clf_explainer = shap.TreeExplainer(_artifact["classifier"])
    return reg_explainer, clf_explainer


artifact = load_model()

st.markdown(
    """
    <div class="hg-header">
        <div class="hg-icon">💧</div>
        <div>
            <h1>Ardiv's HydroGuard <span class="hg-tag">splash-tested ✅</span></h1>
            <p>Predictive cooling &amp; water optimization for AI data centers -- keeping your servers chill without draining the lake 🏞️</p>
        </div>
    </div>
    <div class="hg-wave-wrap">
        <svg viewBox="0 0 1600 60" xmlns="http://www.w3.org/2000/svg" preserveAspectRatio="none">
            <path d="M0,30 C 100,60 150,0 250,30 C 350,60 400,0 500,30 C 600,60 650,0 750,30 C 850,60 900,0 1000,30 C 1100,60 1150,0 1250,30 C 1350,60 1400,0 1500,30 C 1550,45 1580,15 1600,30 L1600,60 L0,60 Z" fill="rgba(58,174,216,0.35)"/>
            <path d="M0,30 C 100,60 150,0 250,30 C 350,60 400,0 500,30 C 600,60 650,0 750,30 C 850,60 900,0 1000,30 C 1100,60 1150,0 1250,30 C 1350,60 1400,0 1500,30 C 1550,45 1580,15 1600,30 L1600,60 L0,60 Z" fill="rgba(58,174,216,0.35)" transform="translate(800,0)"/>
        </svg>
    </div>
    """,
    unsafe_allow_html=True,
)

if artifact is None:
    st.error(
        "No trained model found 😅. Run this first:\n\n"
        "```\npython training/generate_data.py --rows 3000\n"
        "python training/train.py\n```"
    )
    st.stop()

st.info(
    "🎓 Academic demo alert! Synthetic sensor data only -- this illustrates "
    "proactive, water-aware cooling selection. Not a substitute for real "
    "data center thermal engineering (please don't unplug an actual server "
    "based on this 😄).",
    icon="ℹ️",
)

st.divider()

with st.form("sensor_form"):
    st.subheader("🌡️ Feed me some sensor readings")
    st.caption("Slide things around like you're the data center's DJ 🎛️")
    c1, c2 = st.columns(2)
    with c1:
        workload_intensity = st.slider("💪 Workload intensity (%)", 0.0, 100.0, 55.0)
        ambient_temp_c = st.slider("🌤️ Ambient outside temperature (deg C)", -5.0, 45.0, 24.0)
        humidity_pct = st.slider("💦 Humidity (%)", 0.0, 100.0, 55.0)
    with c2:
        hour_of_day = st.slider("🕐 Hour of day (0-23)", 0, 23, 14)
        current_server_temp_c = st.slider("🔥 Current server temperature (deg C)", 30.0, 95.0, 60.0)
        load_trend = st.slider("📈 Predicted load trend, next 30 min (%)", -15.0, 25.0, 5.0,
                                help="Positive = workload expected to rise; negative = expected to fall")

    submitted = st.form_submit_button("⚡ Predict & optimize cooling", use_container_width=True)

if submitted:
    row = pd.DataFrame([{
        "workload_intensity": workload_intensity,
        "ambient_temp_c": ambient_temp_c,
        "humidity_pct": humidity_pct,
        "hour_of_day": hour_of_day,
        "current_server_temp_c": current_server_temp_c,
        "load_trend": load_trend,
    }])[artifact["feature_order"]]

    scaled = pd.DataFrame(artifact["scaler"].transform(row), columns=artifact["feature_order"])

    future_temp = artifact["regressor"].predict(scaled)[0]
    method_idx = artifact["classifier"].predict(scaled)[0]
    method = artifact["label_encoder"].inverse_transform([method_idx])[0]
    method_proba = artifact["classifier"].predict_proba(scaled)[0]

    info = METHOD_INFO[method]
    predicted_water = info["water_l_hr_base"] * (1 + workload_intensity / 100)
    baseline_water = METHOD_INFO["evaporative"]["water_l_hr_base"] * (1 + workload_intensity / 100)
    savings_pct = 100 * (1 - predicted_water / baseline_water) if baseline_water > 0 else 0

    st.divider()
    st.subheader("🔮 The crystal ball has spoken")

    col1, col2 = st.columns(2)
    with col1:
        delta = future_temp - current_server_temp_c
        st.metric("Predicted temp in ~30 min", f"{future_temp:.1f} C", delta=f"{delta:+.1f} C")
    with col2:
        st.metric("💧 Estimated water use", f"{predicted_water:.2f} L/hr",
                   delta=f"-{savings_pct:.0f}% vs always-evaporative", delta_color="normal")

    st.markdown(
        f"""
        <div class="hg-card">
            <div style="font-size:0.85rem;color:#9fb8c8;">Recommended cooling</div>
            <div style="font-family:'Poppins',sans-serif;font-weight:700;font-size:1.3rem;color:{info['color']};">
                {info['emoji']} {info['label']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if future_temp >= 85:
        st.warning("🥵 Whew, that's toasty! Immersion/liquid cooling recommended to prevent thermal throttling.")
    elif future_temp < 55 and ambient_temp_c < 20:
        st.success("🍃 Chill vibes only -- free air cooling's got this, barely any water needed right now.")
    else:
        st.info("😌 Nothing dramatic here -- steady as she goes.")

    st.markdown("**🎯 Cooling method confidence:**")
    proba_df = pd.DataFrame({
        "method": artifact["label_encoder"].classes_,
        "probability": method_proba,
    }).sort_values("probability", ascending=True)

    fig, ax = plt.subplots(figsize=(6, 2.5))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    colors = [METHOD_INFO[m]["color"] for m in proba_df["method"]]
    ax.barh(proba_df["method"], proba_df["probability"], color=colors)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Confidence", color="#cfe3ec")
    ax.tick_params(colors="#cfe3ec")
    for spine in ax.spines.values():
        spine.set_color("#3a5568")
    st.pyplot(fig, transparent=True)

    # --- SHAP explanation ---
    st.divider()
    st.subheader("🧠 Why though? (SHAP receipts)")
    st.caption("No black boxes here -- here's the model showing its work 📋")

    reg_explainer, clf_explainer = get_explainers(artifact)

    tab1, tab2 = st.tabs(["🌡️ Temperature prediction", "💧 Cooling method choice"])

    with tab1:
        reg_shap = reg_explainer.shap_values(scaled)[0]
        contrib = pd.Series(reg_shap, index=artifact["feature_order"]).sort_values(key=abs, ascending=True)
        fig1, ax1 = plt.subplots(figsize=(6, 3))
        fig1.patch.set_alpha(0)
        ax1.set_facecolor("none")
        colors1 = ["#F45B69" if v > 0 else "#3DDC97" for v in contrib.values]
        ax1.barh(contrib.index, contrib.values, color=colors1)
        ax1.axvline(0, color="#cfe3ec", linewidth=0.8)
        ax1.set_xlabel("Contribution to predicted temperature (deg C)", color="#cfe3ec")
        ax1.tick_params(colors="#cfe3ec")
        for spine in ax1.spines.values():
            spine.set_color("#3a5568")
        st.pyplot(fig1, transparent=True)
        st.caption("🔴 Red = pushes predicted temperature up. 🟢 Green = pushes it down.")

    with tab2:
        clf_shap = clf_explainer.shap_values(scaled)
        if isinstance(clf_shap, list):
            clf_shap_vals = clf_shap[method_idx][0]
        else:
            clf_shap_vals = clf_shap[0, :, method_idx] if clf_shap.ndim == 3 else clf_shap[0]
        contrib2 = pd.Series(clf_shap_vals, index=artifact["feature_order"]).sort_values(key=abs, ascending=True)
        fig2, ax2 = plt.subplots(figsize=(6, 3))
        fig2.patch.set_alpha(0)
        ax2.set_facecolor("none")
        colors2 = ["#F45B69" if v > 0 else "#3DDC97" for v in contrib2.values]
        ax2.barh(contrib2.index, contrib2.values, color=colors2)
        ax2.axvline(0, color="#cfe3ec", linewidth=0.8)
        ax2.set_xlabel(f"Contribution to choosing '{method}'", color="#cfe3ec")
        ax2.tick_params(colors="#cfe3ec")
        for spine in ax2.spines.values():
            spine.set_color("#3a5568")
        st.pyplot(fig2, transparent=True)
        st.caption("🔴 Red = supports this cooling method. 🟢 Green = argues against it.")

    st.divider()
    st.markdown("### 🎉 That's a wrap! Tweak the sliders above and try another scenario anytime.")

st.markdown(
    f"""
    <div class="hg-footer">
        🤖 Model: {artifact['model_id']}-{_build_sig} &nbsp;|&nbsp;
        📐 Regressor R2: {artifact['metrics']['regressor_r2']:.3f} &nbsp;|&nbsp;
        🎯 Classifier accuracy: {artifact['metrics']['classifier_accuracy']:.3f}
        <br>made with 💙 and probably too much coffee ☕
    </div>
    """,
    unsafe_allow_html=True,
)
