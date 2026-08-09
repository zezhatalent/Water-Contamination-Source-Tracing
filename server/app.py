"""
FastAPI backend
===============

REST API consumed by the React + D3.js dashboard.

Endpoints
---------
GET  /                     project / health information
GET  /api/network          graph topology + hydraulics
POST /api/scenario/new     generate (or inject at a specific node) a random
                           contamination scenario and simulate it
POST /api/tracing/trace    run Bayesian / GNN / fused source tracing on the
                           current scenario
POST /api/validation/run   batch localization-accuracy validation
POST /api/gnn/train        train the GNN source tracer on synthetic scenarios

Run:  uvicorn server.app:app --reload --port 8000
"""
from __future__ import annotations

import random
import time
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from network.water_network import WaterNetwork
from network.flow_simulation import ContaminationEvent, FlowSimulation
from network.sensors import SensorLayer, detect_sensors
from network.source_tracer import BayesianTracer, GNNTracer, fuse_results, TORCH_AVAILABLE
from network.synthetic_data import generate_scenario
from network.validation import run_validation

app = FastAPI(
    title="Water Contamination Source Tracing API",
    description="AI + Graph Analysis for Water Contamination Source Tracing",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------------------------------------------------ runtime state
NETWORK = WaterNetwork()
SIM = FlowSimulation(NETWORK)
SENSORS = SensorLayer(NETWORK, seed=0)
BAYES = BayesianTracer(NETWORK)
STATE = {
    "scenario": None,
    "sim": None,
    "detections": None,
    "peaks": None,
    "readings": None,
    "gnn": None,  # GNNTracer
}

# downsampling factor applied to time series sent to the browser
DOWN = 3


# ------------------------------------------------------------------- helpers
def _serialize_result(result: dict) -> dict:
    return {
        "best": result["best"],
        "best_name": NETWORK.G.nodes[result["best"]]["name"],
        "confidence": result["confidence"],
        "injection_time_est_s": result.get("injection_time_est_s"),
        "ranking": [
            {"node": u, "name": name, "probability": p}
            for u, p, name in result["ranking"]
        ],
    }


def build_scenario_payload(event, sim, detections, peaks, readings) -> dict:
    conc_down = sim.downsample(DOWN)
    times_down = sim.times[::DOWN].tolist()
    scenario = event.to_dict()
    scenario["source_name"] = NETWORK.G.nodes[event.source]["name"]

    sensors = []
    for s in NETWORK.sensor_nodes:
        rd = readings[s]
        sensors.append({
            "node": s,
            "name": NETWORK.G.nodes[s]["name"],
            "detected": s in detections,
            "detection_time_s": round(detections[s], 1) if s in detections else None,
            "peak_mgl": round(peaks[s], 3) if s in peaks else 0.0,
            "baseline": SENSORS.baseline[s],
            "ph": rd["ph"][::DOWN].tolist(),
            "turbidity": rd["turbidity"][::DOWN].tolist(),
            "conductivity": rd["conductivity"][::DOWN].tolist(),
            "concentration": rd["concentration"][::DOWN].tolist(),
        })

    return {
        "network": NETWORK.to_dict(),
        "scenario": scenario,
        "sim": {
            "dt_s": sim.dt * DOWN,
            "n_steps": len(times_down),
            "times": times_down,
            "node_concentration": {f"n{n}": arr.tolist() for n, arr in conc_down.items()},
        },
        "sensors": sensors,
        "detections": [
            {"node": s, "name": NETWORK.G.nodes[s]["name"],
             "detection_time_s": round(t, 1), "peak_mgl": round(peaks[s], 3)}
            for s, t in sorted(detections.items())
        ],
    }


# --------------------------------------------------------------- endpoints
@app.get("/")
def root():
    return {
        "project": "AI + Graph Analysis for Water Contamination Source Tracing",
        "status": "ok",
        "nodes": len(NETWORK.node_ids),
        "edges": NETWORK.G.number_of_edges(),
        "sensors": NETWORK.sensor_nodes,
        "torch_available": TORCH_AVAILABLE,
        "gnn_trained": STATE["gnn"] is not None and STATE["gnn"].model is not None,
    }


@app.get("/api/network")
def network_info():
    return NETWORK.to_dict()


class ScenarioRequest(BaseModel):
    source: Optional[int] = None
    seed: Optional[int] = None
    mass_g: Optional[float] = None
    duration_s: Optional[float] = None
    start_time_s: Optional[float] = None


@app.post("/api/scenario/new")
def new_scenario(req: ScenarioRequest):
    rng = random.Random(req.seed) if req.seed is not None else random.Random()
    if req.source is not None:
        if req.source not in NETWORK.node_ids:
            raise HTTPException(400, f"Unknown node id {req.source}.")
        event = ContaminationEvent(
            req.source,
            mass_g=req.mass_g if req.mass_g is not None else rng.uniform(400, 1200),
            duration_s=req.duration_s if req.duration_s is not None else rng.uniform(300, 1800),
            start_time_s=req.start_time_s if req.start_time_s is not None else rng.uniform(0, 1800),
        )
    else:
        event = generate_scenario(NETWORK, rng)

    sim = SIM.run(event)
    detections, peaks = detect_sensors(NETWORK, sim)
    readings = SENSORS.sample_readings(sim)

    STATE.update(scenario=event, sim=sim, detections=detections,
                 peaks=peaks, readings=readings)
    return build_scenario_payload(event, sim, detections, peaks, readings)


@app.post("/api/tracing/trace")
def trace():
    det = STATE["detections"]
    sim = STATE["sim"]
    scenario = STATE["scenario"]
    if not det:
        return {
            "detected": False,
            "message": "No sensor detected the contaminant - the source cannot be localized.",
        }

    bay = BAYES.trace(det)
    gnn_result = None
    if STATE["gnn"] is not None:
        gnn_result = STATE["gnn"].predict_ranking(det, sim)
    fused = fuse_results(NETWORK, bay, gnn_result)

    return {
        "detected": True,
        "true_source": scenario.source,
        "true_source_name": NETWORK.G.nodes[scenario.source]["name"],
        "scenario": scenario.to_dict(),
        "detections": [{"node": s, "name": NETWORK.G.nodes[s]["name"],
                        "detection_time_s": round(t, 1)} for s, t in sorted(det.items())],
        "bayesian": _serialize_result(bay),
        "gnn": _serialize_result(gnn_result) if gnn_result else None,
        "fused": _serialize_result(fused),
    }


class ValidationRequest(BaseModel):
    n_scenarios: int = 20
    seed: int = 7
    use_gnn: bool = True


@app.post("/api/validation/run")
def validation(req: ValidationRequest):
    n = max(1, min(req.n_scenarios, 200))
    gnn = STATE["gnn"] if (req.use_gnn and STATE["gnn"] is not None) else None
    return run_validation(NETWORK, n_scenarios=n, seed=req.seed, gnn_tracer=gnn)


class TrainRequest(BaseModel):
    n_scenarios: int = 300
    epochs: int = 40
    seed: int = 7


@app.post("/api/gnn/train")
def train_gnn(req: TrainRequest):
    if not TORCH_AVAILABLE:
        raise HTTPException(501, "PyTorch is not installed. Run: pip install torch")
    if STATE["gnn"] is None:
        STATE["gnn"] = GNNTracer(NETWORK)
    t0 = time.time()
    info = STATE["gnn"].train(
        n_scenarios=req.n_scenarios, epochs=req.epochs, seed=req.seed)
    info["elapsed_s"] = round(time.time() - t0, 1)
    return {"status": "trained", **info}
