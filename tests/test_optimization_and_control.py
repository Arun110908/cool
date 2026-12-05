from coolpredict_x.optimization.control import benchmark_controllers
from coolpredict_x.optimization.multi_objective import run_nsga2_pareto, run_weighted_optimization
from coolpredict_x.optimization.workload import generate_sample_workloads, simulate_workload_scheduling


def test_weighted_and_nsga2_optimization():
    w_res = run_weighted_optimization(
        weights={"energy": 0.2, "water": 0.4, "carbon": 0.2, "cost": 0.1, "thermal_risk": 0.1}
    )
    assert w_res["best_solution"]["feasible"] is True

    nsga = run_nsga2_pareto(pop_size=24, generations=10, seed=42)
    assert nsga["pareto_size"] >= 1


def test_workload_scheduler_respects_constraints():
    jobs = generate_sample_workloads(n_jobs=12, seed=42)
    res = simulate_workload_scheduling(jobs, facility_capacity_kw=500.0)
    assert res["sustainability_aware"]["sla_violations"] == 0
    assert res["sustainability_aware"]["total_carbon_kg"] <= res["baseline"]["total_carbon_kg"] + 1e-6


def test_controller_benchmark():
    ctrl = benchmark_controllers(n_episodes=15, steps=10, seed=42)
    assert len(ctrl) == 4
    names = {c["controller"] for c in ctrl}
    assert "Model Predictive Control (MPC)" in names
    assert "DQN-Lite (Continuous FA)" in names
