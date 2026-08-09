"""
Module 2 - Sensor Layer
=======================

Simulated online water-quality sensors (pH, turbidity, conductivity) at the
key junctions of the network.  Each sensor has a baseline value plus
measurement noise.  The contaminant is assumed to be a conservative chemical
with the following signature:

    turbidity     increases   +alpha_turb * c
    conductivity  increases   +alpha_cond * c
    pH            decreases   -alpha_ph   * c

A *detection* is recorded the first time the local contaminant concentration
exceeds ``DETECTION_THRESHOLD_MGL``.  The detection time (plus pattern) is the
input of the source-tracing model.
"""
from __future__ import annotations

import random

import numpy as np

#: concentration (mg/L) above which a sensor flags an alarm
DETECTION_THRESHOLD_MGL = 0.05

# contaminant -> reading transfer coefficients
ALPHA_TURB = 0.9    # NTU per mg/L
ALPHA_COND = 35.0   # uS/cm per mg/L
ALPHA_PH = 0.06     # pH drop per mg/L


class SensorLayer:
    """Baselines, noise and reading generation for all sensors."""

    def __init__(self, network, seed: int = 0):
        self.network = network
        self.rng = random.Random(seed)
        self.baseline = {}
        for n in network.sensor_nodes:
            self.baseline[n] = {
                "ph": round(self.rng.uniform(7.30, 7.70), 3),
                "turbidity": round(self.rng.uniform(0.40, 0.60), 3),
                "conductivity": round(self.rng.uniform(380.0, 420.0), 1),
            }
        self.noise = {"ph": 0.02, "turbidity": 0.02, "conductivity": 3.0}

    def sample_readings(self, sim_result) -> dict:
        """Full time series of pH / turbidity / conductivity per sensor.

        Returns dict  sensor_node -> {ph, turbidity, conductivity, concentration}
        (each value an ndarray aligned with sim_result.times).
        """
        out = {}
        for n in self.network.sensor_nodes:
            c = sim_result.concentration_series(n)
            base = self.baseline[n]
            out[n] = {
                "ph": base["ph"] - ALPHA_PH * c + np.random.normal(0, self.noise["ph"], c.shape),
                "turbidity": base["turbidity"] + ALPHA_TURB * c
                             + np.random.normal(0, self.noise["turbidity"], c.shape),
                "conductivity": base["conductivity"] + ALPHA_COND * c
                                + np.random.normal(0, self.noise["conductivity"], c.shape),
                "concentration": c,
            }
        return out


def detect_sensors(network, sim_result, threshold_mgl: float = DETECTION_THRESHOLD_MGL):
    """Detect the contaminant at every sensor.

    Returns
    -------
    detections : dict  sensor_node -> first detection time (s)
    peaks      : dict  sensor_node -> peak concentration (mg/L)
    """
    detections, peaks = {}, {}
    for n in network.sensor_nodes:
        c = sim_result.concentration_series(n)
        idx = np.where(c >= threshold_mgl)[0]
        if len(idx) > 0:
            detections[n] = float(idx[0]) * sim_result.dt
            peaks[n] = float(np.max(c))
    return detections, peaks
