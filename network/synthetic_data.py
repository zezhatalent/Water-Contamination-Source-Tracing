"""
Synthetic contamination scenario generator
===========================================

Creates randomized contamination events used to

* train the GNN source tracer,
* run batch validation (Module 6).

A scenario is fully defined by: source node, injected mass, injection
duration, injection start time and contaminant half-life.  All parameters are
sampled from plausible ranges.
"""
from __future__ import annotations

import random

from .flow_simulation import ContaminationEvent

#: parameter ranges
MASS_RANGE_G = (300.0, 1500.0)
DURATION_RANGE_S = (300.0, 1800.0)
START_RANGE_S = (0.0, 2400.0)
HALF_LIFE_RANGE_S = (3600.0, 10800.0)


def generate_scenario(network, rng: random.Random | None = None) -> ContaminationEvent:
    """Return one random contamination event."""
    if rng is None:
        rng = random.Random()
    source = rng.choice(network.node_ids)
    mass = rng.uniform(*MASS_RANGE_G)
    duration = rng.uniform(*DURATION_RANGE_S)
    start = rng.uniform(*START_RANGE_S)
    half_life = rng.uniform(*HALF_LIFE_RANGE_S)
    return ContaminationEvent(source, mass, duration, start, half_life)


def generate_scenarios(network, n: int, seed: int = 42):
    """Return ``n`` reproducible random scenarios."""
    rng = random.Random(seed)
    return [generate_scenario(network, rng) for _ in range(n)]
