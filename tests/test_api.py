from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_api_health_and_endpoints():
    r_live = client.get("/health/live")
    assert r_live.status_code == 200
    assert r_live.json()["status"] == "live"

    r_ready = client.get("/health/ready")
    assert r_ready.status_code == 200
    assert r_ready.json()["status"] == "ready"

    r = client.get("/health", headers={"Origin": "http://localhost:8501"})
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.headers.get("access-control-allow-origin") == "http://localhost:8501"

    r_pred = client.post("/predict", json={"workload_intensity": 65.0, "ambient_temp_c": 29.0})
    assert r_pred.status_code == 200
    assert "predicted_temp_c" in r_pred.json()["prediction"]

    r_twin = client.post("/twin/simulate", json={"strategy_key": "liquid_direct", "horizon_steps": 8})
    assert r_twin.status_code == 200
    assert len(r_twin.json()["trajectory"]) == 8

    r_bad_twin = client.post("/twin/simulate", json={"strategy_key": "nonexistent_strategy"})
    assert r_bad_twin.status_code == 400

    r_opt = client.post("/optimize", json={"base_it_kw": 350.0})
    assert r_opt.status_code == 200
    assert "pareto_front" in r_opt.json()["nsga2"]

    r_wl = client.get("/workload/sample")
    assert r_wl.status_code == 200

    r_maint = client.get("/maintenance/sample")
    assert r_maint.status_code == 200
