from coolpredict_x.twin.carbon import compute_carbon_intelligence
from coolpredict_x.twin.cooling import evaluate_all_cooling_strategies, evaluate_cooling_strategy
from coolpredict_x.twin.simulator import DigitalTwinConfig, simulate_digital_twin
from coolpredict_x.twin.water import compute_water_intelligence


def test_cooling_applicability_gates():
    # Air economizer must be infeasible at 38 C ambient
    econ = evaluate_cooling_strategy(
        "air_economizer",
        it_power_kw=300.0,
        rack_power_kw=15.0,
        ambient_temp_c=38.0,
        humidity_pct=50.0,
        current_server_temp_c=60.0,
    )
    assert econ["feasible"] is False
    assert len(econ["inapplicable_reasons"]) >= 1

    all_strats = evaluate_all_cooling_strategies(
        it_power_kw=300.0,
        rack_power_kw=25.0,
        ambient_temp_c=28.0,
        humidity_pct=55.0,
        current_server_temp_c=65.0,
    )
    assert len(all_strats) == 6


def test_water_and_carbon_accounting():
    wi = compute_water_intelligence(
        it_power_kw=400.0,
        cooling_power_kw=44.0,
        direct_consumption_l_hr=100.0,
        direct_withdrawal_l_hr=140.0,
        water_stress_index=4.2,
        electricity_water_l_kwh=2.0,
    )
    assert wi["direct_water_withdrawal_l_hr"] >= wi["direct_water_consumption_l_hr"]
    # Total footprint = direct consumption + indirect electricity (no withdrawal double-count)
    assert wi["total_water_footprint_l_hr"] == round(100.0 + (400.0 + 44.0) * 2.0, 2)

    ci = compute_carbon_intelligence(it_power_kw=400.0, cooling_power_kw=44.0, grid_carbon_g_kwh=500.0, renewable_ppa_pct=50.0)
    assert ci["effective_grid_g_kwh"] == 250.0
    assert ci["scope2_total_kg_hr"] == round(444.0 * 250.0 / 1000.0, 2)


def test_digital_twin_consistency():
    cfg = DigitalTwinConfig(num_racks=10, rack_capacity_kw=20.0, workload_pct=60.0, horizon_steps=12)
    sim = simulate_digital_twin(cfg)
    assert "SOFTWARE_DIGITAL_TWIN_SIMULATION" in sim["simulation_notice"]
    assert len(sim["trajectory"]) == 12
    assert sim["summary"]["avg_pue"] >= 1.0
