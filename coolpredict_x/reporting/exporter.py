"""
Report Generation & Export Module (CSV + PDF) for COOLPREDICT X.

Generates downloadable CSV and PDF reports containing:
- Scenario description & dataset provenance
- Model performance & confidence/uncertainty metrics
- Cooling strategy comparison
- Water & carbon analysis
- Optimization results
- Limitations & recommendations
"""

import io
from typing import Any, Dict, List

from fpdf import FPDF
import pandas as pd


def _ascii_safe(text: str) -> str:
    return (
        str(text)
        .replace("—", "-")
        .replace("–", "-")
        .replace("±", "+/-")
        .replace("°", " deg ")
        .replace("₂", "2")
        .encode("latin-1", errors="replace")
        .decode("latin-1")
    )


def build_csv_report(rows: List[Dict[str, Any]]) -> bytes:
    df = pd.DataFrame(rows)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def build_pdf_report(
    scenario_title: str,
    dataset_info: Dict[str, Any],
    prediction_info: Dict[str, Any],
    cooling_rows: List[Dict[str, Any]],
    water_info: Dict[str, Any],
    carbon_info: Dict[str, Any],
    pareto_rows: List[Dict[str, Any]],
) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, _ascii_safe("COOLPREDICT X - Sustainability & Digital Twin Report"), ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, _ascii_safe(f"Scenario: {scenario_title}"), ln=True)
    pdf.ln(3)

    def section(title: str):
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_fill_color(230, 240, 248)
        pdf.cell(0, 8, _ascii_safe(title), ln=True, fill=True)
        pdf.set_font("Helvetica", "", 10)
        pdf.ln(1)

    section("1. Dataset Provenance & Model Metadata")
    for k, v in dataset_info.items():
        pdf.cell(0, 6, _ascii_safe(f"- {k}: {v}"), ln=True)
    pdf.ln(2)

    section("2. Predictive Assessment & Uncertainty")
    pdf.cell(
        0,
        6,
        _ascii_safe(
            f"Predicted Temp: {prediction_info.get('predicted_temp_c')} C "
            f"(90% PI: [{prediction_info.get('pi_90_lower_c')}, {prediction_info.get('pi_90_upper_c')}]) | "
            f"Confidence: {prediction_info.get('confidence_label')} | OOD: {prediction_info.get('is_ood')}"
        ),
        ln=True,
    )
    pdf.cell(
        0,
        6,
        _ascii_safe(
            f"Recommended Cooling: {prediction_info.get('recommended_method')} | "
            f"Thermal Risk: {prediction_info.get('thermal_risk', {}).get('level', 'N/A')}"
        ),
        ln=True,
    )
    pdf.ln(2)

    section("3. Cooling Strategy Comparison (Top Strategies)")
    for row in cooling_rows[:6]:
        line = (
            f"- {row['strategy_key']}: Feasible={row['feasible']}, PUE={row['pue']}, "
            f"DirectWater={row['direct_water_consumption_l_hr']} L/hr, "
            f"Carbon={row['carbon_kg_hr']} kg/hr, Temp={row['projected_temp_c']} C"
        )
        pdf.cell(0, 6, _ascii_safe(line), ln=True)
    pdf.ln(2)

    section("4. Water & Carbon Intelligence")
    pdf.cell(
        0,
        6,
        _ascii_safe(
            f"Direct Water Consumption: {water_info.get('direct_water_consumption_l_hr')} L/hr | "
            f"Withdrawal: {water_info.get('direct_water_withdrawal_l_hr')} L/hr | "
            f"Indirect Electricity Water: {water_info.get('indirect_water_total_l_hr')} L/hr"
        ),
        ln=True,
    )
    pdf.cell(
        0,
        6,
        _ascii_safe(
            f"WUE (Direct): {water_info.get('wue_direct_l_kwh')} L/kWh | "
            f"Water Stress Tier: {water_info.get('water_stress_tier')} ({water_info.get('water_stress_index')}/5)"
        ),
        ln=True,
    )
    pdf.cell(
        0,
        6,
        _ascii_safe(
            f"Scope 2 Carbon: {carbon_info.get('scope2_total_kg_hr')} kgCO2e/hr | "
            f"CUE: {carbon_info.get('cue_kg_co2_per_kwh_it')} kgCO2e/kWh-IT"
        ),
        ln=True,
    )
    pdf.ln(2)

    section("5. Multi-Objective Pareto Solutions")
    for p in pareto_rows[:5]:
        pdf.cell(
            0,
            6,
            _ascii_safe(
                f"- {p['strategy_key']} (Deferral {p.get('workload_deferral_pct', 0)}%): "
                f"Power={p['total_power_kw']} kW, Water={p['direct_water_consumption_l_hr']} L/hr, "
                f"Carbon={p['carbon_kg_hr']} kg/hr, Cost=${p['operating_cost_usd_hr']}/hr"
            ),
            ln=True,
        )
    pdf.ln(2)

    section("6. Limitations & Recommendations")
    pdf.multi_cell(
        0,
        5,
        _ascii_safe(
            "Limitations: Software digital-twin and synthetic/public dataset assumptions are not a substitute "
            "for live BMS/DCIM hardware calibration. Recommendations: Prioritize feasible low-water strategies "
            "(air_economizer, liquid_direct, immersion) under high water stress, and monitor OOD/uncertainty alerts."
        ),
    )

    return bytes(pdf.output())
