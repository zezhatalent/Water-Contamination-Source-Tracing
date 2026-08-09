# AI + Graph Analysis for Water Contamination Source Tracing

A contamination source-localisation system for a water distribution network.
A contaminant is injected at an unknown node and transported through the
network with the flow; online sensors detect its arrival and a graph-based
Bayesian inference model (plus a graph-convolutional neural network) estimates
the most probable injection point from the sensor detection pattern and
timing.

## Architecture

```
network/          pure-Python hydraulic + contaminant transport model
server/           FastAPI REST API
frontend/         React + D3.js dashboard (Vite)
tools/            DOCX report generator + figures
docs/             generated figures and Project_Report.docx
```

## Tech stack

| Layer       | Library |
|-------------|---------|
| Graph       | NetworkX (directed graph of the water system) |
| Simulation  | pure Python + NumPy (pulse-based advection, no EPANET) |
| Deep learning| PyTorch (2-layer GCN, no torch-geometric required) |
| API         | FastAPI + Uvicorn |
| Dashboard   | React 18 + D3.js 7 (Vite dev server with proxy) |
| Report      | python-docx + matplotlib |

## Modules

| # | Module | Key file |
|---|--------|----------|
| 1 | Network modelling | `network/water_network.py` |
| 2 | Sensor layer | `network/sensors.py` |
| 3 | Contamination simulation | `network/flow_simulation.py` |
| 4 | Source tracing (Bayesian + GNN) | `network/source_tracer.py` |
| 5 | React + D3.js dashboard | `frontend/src/` |
| 6 | Validation | `network/validation.py` |

## Quick start (Windows)

```
1.  Double-click setup.bat
2.  Double-click start.bat
3.  Open http://localhost:5173
```

## Manual setup

```bash
# Python environment
python -m venv .venv
.venv\Scripts\activate        # Windows (or source .venv/bin/activate on Linux/Mac)
pip install -r requirements.txt

# Frontend
cd frontend
npm install
npm run dev
```

## Running the backend

```bash
uvicorn server.app:app --reload --port 8000
```

API docs at http://127.0.0.1:8000/docs

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Health / project info |
| GET | `/api/network` | Graph topology + hydraulics |
| POST | `/api/scenario/new` | Generate (or specify) a random contamination scenario |
| POST | `/api/tracing/trace` | Run Bayesian / GNN / fused source localisation |
| POST | `/api/validation/run` | Batch validation across N random scenarios |
| POST | `/api/gnn/train` | Train the GNN tracer on synthetic scenarios |

## Network

The example network has 14 nodes and 13 pipes (a tree shaped water
distribution system):

* **Node 0** - Treatment plant (source)
* **Node 1** - Pump station
* **Nodes 2-4** - Trunk junctions
* **Nodes 5-7** - District junctions
* **Nodes 8-12** - Consumer nodes
* **Node 13** - Elevated storage tank

Sensors (pH / turbidity / conductivity) are installed at nodes 1, 2, 3, 4, 5,
6, 8, 9, 10, 11, 12, 13 (12 of 14 nodes).  Node 0 (treatment plant) is
deliberately not instrumented, which keeps a small known ambiguity on the
plant-to-pump stretch.

## Generating the project report

```bash
python tools/generate_report.py                   # full (includes GNN)
python tools/generate_report.py --no-gnn          # Bayesian only
python tools/generate_report.py --validation-scenarios 25
```

Produces `docs/Project_Report.docx` with figures.

## How the source tracing works

### Bayesian estimator (Module 4)

1. For every node *u* in the network, a reference contamination event is
   injected and the sensor detection pattern is predicted.
2. A candidate *u* is **valid** only if all actually-observed detections are
   a subset of the sensors it would trigger.
3. For valid candidates, the injection-time offset is estimated as the median
   of the observed-vs-predicted residuals.
4. The likelihood score is the product of Gaussian likelihoods over all
   observed sensors, times a mild penalty for each sensor the candidate
   over-predicts.
5. Normalised scores give the posterior distribution over source nodes.

Because the network is a tree with sensors at many nodes, the posterior
concentrates on the pipe segment between the two bounding sensors where the
true injection happened.

### GNN estimator (Module 4)

A two-layer graph convolutional network maps per-node features (sensor
status, relative detection delay, demand, out-degree, distance from source)
to a logit for every node, softmaxed into a source distribution. It is
trained on thousands of randomly-generated contamination scenarios.

### Fused estimator

The final estimate is a weighted average (50/50) of the Bayesian and GNN
posteriors.

## Known limitations

* **Ambiguity along unsensored pipe stretches.** If two candidate nodes lie
  on the same pipe between two sensors and there is no intermediate sensor,
  they are indistinguishable; the model assigns equal probability to both.
  The *within-1-hop* accuracy metric captures this: contamination is
  correctly pinned to the correct pipe segment.
* **Undetectable scenarios.** When the contaminant is injected at a node
  where the concentration never reaches any sensor (e.g. very low mass or
  very short duration), the system reports "no detection" and the source
  cannot be localised.
