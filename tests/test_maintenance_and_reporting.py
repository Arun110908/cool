from coolpredict_x.data.pipeline import generate_synthetic_dataset
from coolpredict_x.maintenance.monitor import analyze_equipment_health
from coolpredict_x.reporting.exporter import build_csv_report, build_pdf_report
from coolpredict_x.twin.carbon import compute_carbon_intelligence
from coolpredict_x.twin.cooling import evaluate_all_cooling_strategies
from coolpredict_x.twin.water import compute_water_intelligence


def test_maintenance_provenance_labels():
    df = generate_synthetic_dataset(rows=150, seed=42)
    sim_res = analyze_equipment_health(df, provenance="SYNTHETIC")
    assert sim_res["alert_source"] == "SIMULATED_ALERT"

    real_res = analyze_equipment_health(df, provenance="MEASURED")
    assert real_res["alert_source"] == "REAL_TELEMETRY_ALERT"


def test_csv_and_pdf_export():
    cooling_rows = evaluate_all_cooling_strategies(
        it_power_kw=300.0, rack_power_kw=25.0, ambient_temp_c=28.0,
        humidity_pct=55.0, current_server_temp_c=65.0,
    )
    csv_b = build_csv_report(cooling_rows)
    assert b"strategy_key" in csv_b

    wi = compute_water_intelligence(300.0, 33.0, 36.0, 42.0)
    ci = compute_carbon_intelligence(300.0, 33.0)
    pdf_b = build_pdf_report(
        scenario_title="Unit Test Report",
        dataset_info={"Provenance": "SYNTHETIC"},
        prediction_info={"predicted_temp_c": 68.0, "pi_90_lower_c": 64.0, "pi_90_upper_c": 72.0, "confidence_label": "HIGH", "is_ood": False, "recommended_method": "liquid_direct", "thermal_risk": {"level": "LOW"}},
        cooling_rows=cooling_rows,
        water_info=wi,
        carbon_info=ci,
        pareto_rows=cooling_rows[:2],
    )
    assert pdf_b.startswith(b"%PDF")
