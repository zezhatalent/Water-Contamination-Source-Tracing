"""
Module 6 - Validation
=====================

Localization accuracy is measured over many randomized contamination
scenarios (random source, mass, duration, start time, half-life).

Metrics (on detectable scenarios)

* Top-1 accuracy  - the true source is the top candidate,
* Top-3 accuracy  - the true source is in the top 3 candidates,
* mean rank,
* mean topological distance (hops) between the estimated and the true source,
* accuracy within 1 hop (the injector usually can be pinned to a short
  pipe stretch between two sensors),
* mean injection-time estimation error.

A confusion matrix (true source x predicted source) and a per-source accuracy
breakdown are also returned.
"""
from __future__ import annotations

import random

import numpy as np

from .flow_simulation import FlowSimulation
from .sensors import detect_sensors
from .synthetic_data import generate_scenario
from .source_tracer import BayesianTracer, fuse_results


def _rank_of(result, true_node):
    ordered = [u for u, _, _ in result["ranking"]]
    return ordered.index(true_node) + 1 if true_node in ordered else len(ordered) + 1


def run_validation(network, n_scenarios: int = 30, seed: int = 7, gnn_tracer=None) -> dict:
    """Run a batch of randomized scenarios and compute localization metrics."""
    rng = random.Random(seed)
    sim = FlowSimulation(network)
    bayes = BayesianTracer(network)
    idx = network.node_index
    confusion = np.zeros((len(network.node_ids), len(network.node_ids)), dtype=int)
    rows = []

    for i in range(n_scenarios):
        event = generate_scenario(network, rng)
        result = sim.run(event)
        det, peaks = detect_sensors(network, result)

        row = {
            "scenario_id": i,
            "true_source": event.source,
            "true_source_name": network.G.nodes[event.source]["name"],
            "mass_g": round(event.mass_g, 1),
            "duration_s": round(event.duration_s, 1),
            "start_time_s": round(event.start_time_s, 1),
            "half_life_s": round(event.half_life_s, 1),
            "detected": len(det) > 0,
            "num_detections": len(det),
            "detected_at": [[s, round(t, 1)] for s, t in sorted(det.items())],
            "peak_concentration_mgl": round(max(peaks.values()), 2) if peaks else 0.0,
        }

        if det:
            bay = bayes.trace(det)
            gnn = gnn_tracer.predict_ranking(det, result) if gnn_tracer else None
            fused = fuse_results(network, bay, gnn)
            true = event.source

            row["bayesian"] = {
                "best": bay["best"],
                "rank": _rank_of(bay, true),
                "confidence": round(bay["confidence"], 4),
                "hit1": bay["best"] == true,
                "injection_time_est_s": bay["injection_time_est_s"],
            }
            if gnn:
                row["gnn"] = {
                    "best": gnn["best"],
                    "rank": _rank_of(gnn, true),
                    "confidence": round(gnn["confidence"], 4),
                    "hit1": gnn["best"] == true,
                }
            row["fused"] = {
                "best": fused["best"],
                "rank": _rank_of(fused, true),
                "confidence": round(fused["confidence"], 4),
                "hit1": fused["best"] == true,
                "graph_distance": int(network.graph_distance(fused["best"], true)),
                "injection_time_est_s": bay["injection_time_est_s"],
            }
            confusion[idx[true], idx[fused["best"]]] += 1
        rows.append(row)

    det_rows = [r for r in rows if r["detected"]]
    nd = len(det_rows)

    def top1(rows_, key):
        vals = [r[key] for r in rows_ if r.get(key)]
        return round(sum(1 for v in vals if v["hit1"]) / len(vals), 4) if vals else None

    def top3(rows_, key):
        vals = [r[key] for r in rows_ if r.get(key)]
        return round(sum(1 for v in vals if v["rank"] <= 3) / len(vals), 4) if vals else None

    def mean_rank(rows_, key):
        vals = [r[key]["rank"] for r in rows_ if r.get(key)]
        return round(float(np.mean(vals)), 2) if vals else None

    metrics = {
        "n_scenarios": n_scenarios,
        "n_detectable": nd,
        "n_undetectable": n_scenarios - nd,
        "detection_rate": round(nd / n_scenarios, 4) if n_scenarios else 0.0,
        "bayesian_top1": top1(det_rows, "bayesian"),
        "bayesian_top3": top3(det_rows, "bayesian"),
        "bayesian_mean_rank": mean_rank(det_rows, "bayesian"),
        "gnn_top1": top1(det_rows, "gnn"),
        "gnn_top3": top3(det_rows, "gnn"),
        "fused_top1": top1(det_rows, "fused"),
        "fused_top3": top3(det_rows, "fused"),
        "fused_mean_rank": mean_rank(det_rows, "fused"),
        "fused_within_1hop": round(sum(1 for r in det_rows if r["fused"]["graph_distance"] <= 1) / nd, 4) if nd else 0.0,
        "fused_mean_graph_distance": round(float(np.mean([r["fused"]["graph_distance"] for r in det_rows])), 2) if nd else 0.0,
        "injection_time_mae_s": round(float(np.mean(
            [abs(r["fused"]["injection_time_est_s"] - r["start_time_s"]) for r in det_rows])), 1) if nd else 0.0,
    }

    per_source = []
    for n in network.node_ids:
        sub = [r for r in det_rows if r["true_source"] == n]
        per_source.append({
            "node": n,
            "name": network.G.nodes[n]["name"],
            "count": len(sub),
            "top1": round(sum(1 for r in sub if r["fused"]["hit1"]) / len(sub), 3) if sub else None,
        })

    return {
        "metrics": metrics,
        "per_source_accuracy": per_source,
        "confusion_matrix": [[int(x) for x in row_] for row_ in confusion.tolist()],
        "scenarios": rows,
    }
