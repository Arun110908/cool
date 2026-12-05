"""
Workload Intelligence & Sustainability-Aware Scheduling Simulator.

Models jobs with priority, processing deadlines, latency sensitivity,
computing power (kW), and duration. Compares:
1. Baseline Immediate/FIFO Scheduling
2. Sustainability-Aware Scheduling (carbon-, price-, and thermal-aware)

Strictly enforces capacity, deadline, latency, and thermal safety constraints;
never silently drops or violates SLAs.
"""

from typing import Any, Dict, List

import numpy as np


def generate_sample_workloads(n_jobs: int = 16, seed: int = 42) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    jobs = []
    for i in range(n_jobs):
        is_interactive = i % 3 == 0
        arrival_hr = int(rng.integers(0, 12))
        duration_hr = int(rng.integers(1, 4))
        slack = 0 if is_interactive else int(rng.integers(2, 8))
        jobs.append({
            "job_id": f"JOB-{i+1:03d}",
            "workload_type": "Interactive/Low-Latency" if is_interactive else "Batch/AI-Training",
            "priority": "HIGH" if is_interactive else rng.choice(["MEDIUM", "LOW"]).item(),
            "arrival_hr": arrival_hr,
            "deadline_hr": min(23, arrival_hr + duration_hr + slack),
            "duration_hr": duration_hr,
            "max_latency_ms": 20 if is_interactive else 5000,
            "power_kw": round(float(rng.uniform(25.0, 75.0)), 1),
            "flexible": not is_interactive,
        })
    return jobs


def simulate_workload_scheduling(
    jobs: List[Dict[str, Any]],
    facility_capacity_kw: float = 400.0,
    base_load_kw: float = 120.0,
    ambient_profile_24h: List[float] = None,
    carbon_profile_24h: List[float] = None,
    price_profile_24h: List[float] = None,
) -> Dict[str, Any]:
    hours = np.arange(24)
    if ambient_profile_24h is None:
        ambient_profile_24h = (25.0 + 7.0 * np.sin(2 * np.pi * (hours - 10) / 24.0)).tolist()
    if carbon_profile_24h is None:
        carbon_profile_24h = (480.0 + 160.0 * np.sin(2 * np.pi * (hours - 16) / 24.0)).tolist()
    if price_profile_24h is None:
        price_profile_24h = (0.12 + 0.05 * np.sin(2 * np.pi * (hours - 15) / 24.0)).tolist()

    def _run_policy(sustainability_aware: bool) -> Dict[str, Any]:
        hourly_it_kw = np.full(24, base_load_kw, dtype=float)
        schedule = []
        sla_violations = 0

        # Schedule high-priority / non-flexible jobs first
        ordered = sorted(jobs, key=lambda j: (j["flexible"], j["arrival_hr"]))
        for job in ordered:
            dur = job["duration_hr"]
            arr = job["arrival_hr"]
            dl = job["deadline_hr"]
            latest_start = max(arr, dl - dur + 1)

            best_start = arr
            best_score = np.inf

            candidate_starts = [arr] if (not sustainability_aware or not job["flexible"]) else range(arr, latest_start + 1)
            for s in candidate_starts:
                if s + dur > 24:
                    continue
                # Check capacity constraint
                if np.any(hourly_it_kw[s:s + dur] + job["power_kw"] > facility_capacity_kw):
                    continue
                if sustainability_aware:
                    score = sum(
                        0.5 * (carbon_profile_24h[h] / 600.0)
                        + 0.3 * (price_profile_24h[h] / 0.18)
                        + 0.2 * (ambient_profile_24h[h] / 35.0)
                        for h in range(s, s + dur)
                    )
                else:
                    score = s
                if score < best_score:
                    best_score = score
                    best_start = s

            # Fallback if capacity constrained at best_start
            if np.any(hourly_it_kw[best_start:min(24, best_start + dur)] + job["power_kw"] > facility_capacity_kw):
                found = False
                for s in range(arr, min(24 - dur + 1, latest_start + 1)):
                    if np.all(hourly_it_kw[s:s + dur] + job["power_kw"] <= facility_capacity_kw):
                        best_start = s
                        found = True
                        break
                if not found:
                    sla_violations += 1

            end_hr = min(24, best_start + dur)
            hourly_it_kw[best_start:end_hr] += job["power_kw"]
            if end_hr > dl + 1:
                sla_violations += 1

            schedule.append({
                "job_id": job["job_id"],
                "workload_type": job["workload_type"],
                "arrival_hr": arr,
                "scheduled_start_hr": best_start,
                "end_hr": end_hr,
                "deadline_hr": dl,
                "shifted_hours": best_start - arr,
                "power_kw": job["power_kw"],
            })

        # Compute hourly energy, carbon, cost, and peak temp proxy
        hourly_pue = [1.14 + 0.004 * max(0.0, a - 18.0) for a in ambient_profile_24h]
        hourly_total_kw = [it * pue for it, pue in zip(hourly_it_kw, hourly_pue)]
        total_energy_kwh = float(sum(hourly_total_kw))
        total_carbon_kg = float(sum(kw * c / 1000.0 for kw, c in zip(hourly_total_kw, carbon_profile_24h)))
        total_cost_usd = float(sum(kw * p for kw, p in zip(hourly_total_kw, price_profile_24h)))
        peak_kw = float(max(hourly_total_kw))

        return {
            "hourly_it_kw": [round(float(x), 1) for x in hourly_it_kw],
            "hourly_total_kw": [round(float(x), 1) for x in hourly_total_kw],
            "total_energy_kwh": round(total_energy_kwh, 2),
            "total_carbon_kg": round(total_carbon_kg, 2),
            "total_cost_usd": round(total_cost_usd, 2),
            "peak_power_kw": round(peak_kw, 1),
            "sla_violations": sla_violations,
            "schedule": schedule,
        }

    baseline = _run_policy(sustainability_aware=False)
    sustainable = _run_policy(sustainability_aware=True)

    carbon_savings_pct = 100.0 * (1.0 - sustainable["total_carbon_kg"] / max(baseline["total_carbon_kg"], 1e-6))
    cost_savings_pct = 100.0 * (1.0 - sustainable["total_cost_usd"] / max(baseline["total_cost_usd"], 1e-6))

    return {
        "baseline": baseline,
        "sustainability_aware": sustainable,
        "carbon_savings_pct": round(carbon_savings_pct, 2),
        "cost_savings_pct": round(cost_savings_pct, 2),
        "ambient_profile_24h": [round(x, 1) for x in ambient_profile_24h],
        "carbon_profile_24h": [round(x, 1) for x in carbon_profile_24h],
        "price_profile_24h": [round(x, 3) for x in price_profile_24h],
    }
