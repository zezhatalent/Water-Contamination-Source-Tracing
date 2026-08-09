"""Network modelling package for the water contamination source-tracing project."""
from .water_network import WaterNetwork
from .flow_simulation import ContaminationEvent, FlowSimulation, SimResult
from .sensors import SensorLayer, detect_sensors, DETECTION_THRESHOLD_MGL
from .synthetic_data import generate_scenario, generate_scenarios
from .source_tracer import BayesianTracer, GNNTracer, fuse_results
from .validation import run_validation

__all__ = [
    "WaterNetwork",
    "ContaminationEvent",
    "FlowSimulation",
    "SimResult",
    "SensorLayer",
    "detect_sensors",
    "DETECTION_THRESHOLD_MGL",
    "BayesianTracer",
    "GNNTracer",
    "fuse_results",
    "generate_scenario",
    "generate_scenarios",
    "run_validation",
]
