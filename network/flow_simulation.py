"""
Module 3 - Contamination Simulation
===================================

A contaminant is injected at a single node and advected downstream with the
water.  The transport model is a discrete-time *mass-pulse* scheme:

1. the injection is split into pulses of mass ``rate * dt`` at the source;
2. each pulse is delayed by the pipe travel time when it crosses an edge
   (``travel time = length / velocity``);
3. at a junction the pulse mass is split among the outgoing pipes in
   proportion to the pipe flows, and the share of water withdrawn by the
   local demand removes the same share of contaminant mass;
4. a first-order decay (half-life) reduces the mass while the pulse travels;
5. the concentration observed at a node during a time step is
   ``mass / (Q_in * dt)`` (mg/L).

Everything is pure Python + NumPy - no hydraulic solver or EPANET required.
"""
from __future__ import annotations

import math

import numpy as np


class ContaminationEvent:
    """A single contamination injection at one node."""

    def __init__(self, source_node: int, mass_g: float = 800.0,
                 duration_s: float = 600.0, start_time_s: float = 0.0,
                 half_life_s: float = 7200.0):
        self.source = int(source_node)
        self.mass_g = float(mass_g)
        self.duration_s = float(duration_s)
        self.start_time_s = float(start_time_s)
        self.half_life_s = float(half_life_s)
        self.injection_rate_gps = self.mass_g / self.duration_s if self.duration_s > 0 else self.mass_g

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "mass_g": round(self.mass_g, 1),
            "duration_s": round(self.duration_s, 1),
            "start_time_s": round(self.start_time_s, 1),
            "half_life_s": round(self.half_life_s, 1),
        }


class SimResult:
    """Result of a contamination simulation.

    Attributes
    ----------
    dt : float            simulation time step (s)
    times : np.ndarray     time axis (s)
    node_conc : dict       node id -> concentration time series (mg/L)
    event : ContaminationEvent
    network : WaterNetwork
    """

    def __init__(self, dt, times, node_conc, event, network):
        self.dt = dt
        self.times = times
        self.node_conc = node_conc
        self.event = event
        self.network = network

    def concentration_series(self, node: int) -> np.ndarray:
        return self.node_conc[node]

    def downsample(self, factor: int = 3) -> dict:
        return {n: arr[::factor] for n, arr in self.node_conc.items()}


class FlowSimulation:
    """Discrete-time contamination transport simulation."""

    def __init__(self, network, dt_s: float = 30.0, horizon_s: float = 6 * 3600):
        self.network = network
        self.dt = dt_s
        self.horizon = horizon_s

    # ---------------------------------------------------------------- core
    def run(self, event: ContaminationEvent) -> SimResult:
        G = self.network.G
        dt = self.dt
        steps = int(math.ceil(self.horizon / dt))
        times = np.arange(steps) * dt

        # number of time steps a mass pulse needs to cross each pipe
        delay = {}
        for u, v, d in G.edges(data=True):
            delay[(u, v)] = max(1, int(round(d["travel_time_s"] / dt)))

        decay_lambda = math.log(2.0) / event.half_life_s if event.half_life_s > 0 else 0.0

        demand = {n: G.nodes[n]["demand_lps"] for n in G.nodes}
        flow_in = self.network.flow_in

        # arrivals[n][k] = contaminant mass (g) that arrives at node n
        # during time step k (injected there, or carried there by a pipe)
        arrivals = {n: np.zeros(steps, dtype=float) for n in G.nodes}
        conc = {n: np.zeros(steps, dtype=float) for n in G.nodes}

        # inject pulses at the source node
        rate = event.injection_rate_gps
        inject_steps = max(1, int(round(event.duration_s / dt)))
        start_step = max(0, int(round(event.start_time_s / dt)))
        for k in range(inject_steps):
            idx = start_step + k
            if 0 <= idx < steps:
                arrivals[event.source][idx] += rate * dt

        # propagate pulses through the network
        for s in range(steps):
            for v in G.nodes:
                m = arrivals[v][s]
                if m <= 0:
                    continue
                q_in = flow_in.get(v, 0.0)
                vol_l = q_in * dt
                conc[v][s] += (m * 1000.0) / vol_l if vol_l > 0 else 0.0  # mg/L

                # water consumed by the local demand carries its share of mass away
                out_flow = q_in - demand.get(v, 0.0)
                if out_flow <= 0:
                    continue
                m_next = m * (out_flow / q_in) if q_in > 0 else m
                if m_next <= 0:
                    continue

                for child in G.successors(v):
                    edge = G[v][child]
                    share = edge["flow_lps"] / out_flow
                    m_child = m_next * share * math.exp(-decay_lambda * edge["travel_time_s"])
                    ns = s + delay[(v, child)]
                    if ns < steps:
                        arrivals[child][ns] += m_child

        return SimResult(dt, times, conc, event, self.network)
