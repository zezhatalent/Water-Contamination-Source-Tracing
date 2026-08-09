"""
Module 1 - Network Modelling
=======================

The water distribution network is modelled as a *directed* NetworkX graph:
the direction of each pipe edge is the direction of steady-state flow, from
the treatment plant toward the consumers.

The network has 14 nodes:

* 1 source (treatment plant) and 1 pump station,
* 6 trunk / district junctions,
* 5 consumer nodes,
* 1 elevated storage tank (modelled as a large water demand while filling).

Each pipe carries `flow_lps` (L/s), computed by a steady-state hydraulic
balance (inflow to a node = local demand + all downstream demand).  Velocity
follows from flow / cross-sectional area, and the advection travel time of a
water parcel through a pipe is length / velocity.

Layout coordinates (x, y) are hand-placed so that the graph reads like a
schematic of a real network and can be drawn directly by D3.js and matplotlib.
"""
from __future__ import annotations

import math

import networkx as nx


def _pipe_area_m2(diameter_mm: float) -> float:
    radius = (diameter_mm / 1000.0) / 2.0
    return math.pi * radius * radius


#: Type -> colour (also used by the dashboard legend)
NODE_TYPE_COLOUR = {
    "source": "#22c55e",
    "pump": "#f59e0b",
    "junction": "#60a5fa",
    "consumer": "#94a3b8",
    "tank": "#22d3ee",
}


class WaterNetwork:
    """A directed graph water distribution network with a hydraulic model."""

    #: Sensor placement: pump station, trunk junctions, district junctions,
    #: consumer taps and the storage tank (every node is either a sensor or
    #: has a sensor somewhere downstream, so every injection point is
    #: observable).  The treatment plant itself (node 0) is deliberately not
    #: instrumented, which keeps a small ambiguity on the plant->pump stretch.
    SENSOR_NODES = [1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13]

    def __init__(self):
        self.G = nx.DiGraph()
        self.sensor_nodes = list(self.SENSOR_NODES)
        self._build()
        self.compute_hydraulics()
        self._undirected = self.G.to_undirected()

    # ------------------------------------------------------------------ build
    def _build(self):
        nodes = [
            (0, dict(name="Treatment Plant",      type="source",   x=0.0, y=6.0, demand_lps=0.0)),
            (1, dict(name="Pump Station",         type="pump",     x=2.0, y=6.0, demand_lps=0.0)),
            (2, dict(name="Trunk Junction A",     type="junction", x=4.0, y=6.0, demand_lps=0.0)),
            (3, dict(name="Trunk Junction B",     type="junction", x=6.0, y=6.0, demand_lps=0.0)),
            (4, dict(name="Trunk Junction C",     type="junction", x=8.0, y=6.0, demand_lps=0.0)),
            (5, dict(name="District Junction 1",  type="junction", x=7.0, y=9.0, demand_lps=2.0)),
            (6, dict(name="District Junction 2",  type="junction", x=8.0, y=3.0, demand_lps=2.0)),
            (7, dict(name="District Junction 3",  type="junction", x=10.0, y=3.0, demand_lps=2.0)),
            (8,  dict(name="Consumer A", type="consumer", x=8.6,  y=9.2, demand_lps=25.0)),
            (9,  dict(name="Consumer B", type="consumer", x=6.8,  y=12.0, demand_lps=20.0)),
            (10, dict(name="Consumer C", type="consumer", x=8.0,  y=0.5, demand_lps=15.0)),
            (11, dict(name="Consumer D", type="consumer", x=11.6, y=4.2, demand_lps=18.0)),
            (12, dict(name="Consumer E", type="consumer", x=10.6, y=8.4, demand_lps=22.0)),
            (13, dict(name="Storage Tank", type="tank",     x=4.2, y=3.0, demand_lps=30.0)),
        ]
        pipes = [
            # (tail, head, pipe attributes)
            (0, 1, dict(length_m=1200, diameter_mm=600, pipe="transmission")),
            (1, 2, dict(length_m=800,  diameter_mm=600, pipe="transmission")),
            (2, 3, dict(length_m=900,  diameter_mm=500, pipe="trunk")),
            (3, 4, dict(length_m=1000, diameter_mm=450, pipe="trunk")),
            (3, 5, dict(length_m=600,  diameter_mm=300, pipe="distribution")),
            (3, 13, dict(length_m=500, diameter_mm=250, pipe="tank-line")),
            (4, 6, dict(length_m=700,  diameter_mm=350, pipe="distribution")),
            (4, 8, dict(length_m=400,  diameter_mm=150, pipe="service")),
            (5, 9, dict(length_m=500,  diameter_mm=200, pipe="service")),
            (6, 7, dict(length_m=600,  diameter_mm=300, pipe="distribution")),
            (6, 10, dict(length_m=450, diameter_mm=150, pipe="service")),
            (7, 11, dict(length_m=400, diameter_mm=150, pipe="service")),
            (7, 12, dict(length_m=350, diameter_mm=150, pipe="service")),
        ]
        self.G.add_nodes_from(nodes)
        self.G.add_edges_from(pipes)

        # ordered node id list (used as the array index for vectors/matrices)
        self.node_ids = list(self.G.nodes)
        self.node_index = {n: i for i, n in enumerate(self.node_ids)}

    # ------------------------------------------------------------ hydraulics
    def compute_hydraulics(self):
        """Compute a steady-state hydraulic solution.

        For the rooted tree the inflow required at a node is

            Q_in(v) = demand(v) + sum_{v -> w} Q_in(w)

        evaluated in post-order from the leaves to the source.  The flow on a
        pipe (u -> v) therefore equals Q_in(v).  Velocity and travel time are
        derived from the diameter and length of the pipe.
        """
        demand = {n: self.G.nodes[n]["demand_lps"] for n in self.G.nodes}
        flow_in = {n: 0.0 for n in self.G.nodes}

        for node in nx.dfs_postorder_nodes(self.G, source=0):
            flow_in[node] = demand[node] + sum(flow_in[c] for c in self.G.successors(node))

        for u, v, d in self.G.edges(data=True):
            q_lps = flow_in[v]
            area = _pipe_area_m2(d["diameter_mm"])
            q_m3s = q_lps / 1000.0
            velocity = q_m3s / area if area > 0 else 0.0
            travel = d["length_m"] / velocity if velocity > 1e-9 else float("inf")
            d["flow_lps"] = round(q_lps, 3)
            d["velocity_mps"] = round(velocity, 4)
            d["travel_time_s"] = travel

        self.flow_in = flow_in
        self.total_demand_lps = sum(demand.values())

    # ------------------------------------------------------------ graph utils
    def downstream_nodes(self, u: int) -> set:
        """All nodes reachable from u following the flow direction."""
        return set(nx.descendants(self.G, u))

    def path_travel_time(self, u: int, v: int):
        """Sum of pipe travel times along the directed path u -> v (seconds)."""
        if u == v:
            return 0.0
        try:
            path = nx.shortest_path(self.G, u, v)
        except nx.NetworkXNoPath:
            return None
        return sum(self.G[path[i]][path[i + 1]]["travel_time_s"] for i in range(len(path) - 1))

    def graph_distance(self, u: int, v: int) -> int:
        """Topological distance (hops on the undirected graph) between u and v."""
        if u == v:
            return 0
        try:
            return nx.shortest_path_length(self._undirected, u, v)
        except nx.NetworkXNoPath:
            return -1

    def has_sensor(self, node: int) -> bool:
        return node in self.sensor_nodes

    # --------------------------------------------------------------- JSON
    def to_dict(self) -> dict:
        """Serialisable description of the network for the API / dashboard."""
        nodes = []
        for n in self.node_ids:
            a = self.G.nodes[n]
            nodes.append({
                "id": n,
                "name": a["name"],
                "type": a["type"],
                "x": a["x"],
                "y": a["y"],
                "demand_lps": a["demand_lps"],
                "has_sensor": self.has_sensor(n),
            })
        edges = []
        for u, v, d in self.G.edges(data=True):
            edges.append({
                "source": u,
                "target": v,
                "length_m": d["length_m"],
                "diameter_mm": d["diameter_mm"],
                "pipe": d["pipe"],
                "flow_lps": d["flow_lps"],
                "velocity_mps": d["velocity_mps"],
                "travel_time_s": round(d["travel_time_s"], 1),
            })
        return {
            "num_nodes": len(nodes),
            "num_edges": len(edges),
            "sensor_nodes": self.sensor_nodes,
            "total_demand_lps": round(self.total_demand_lps, 3),
            "nodes": nodes,
            "edges": edges,
        }


if __name__ == "__main__":  # quick self check (python network/water_network.py)
    net = WaterNetwork()
    print(f"nodes: {net.G.number_of_nodes()}, edges: {net.G.number_of_edges()}, "
          f"total demand: {net.total_demand_lps:.1f} L/s")
    for u, v, d in net.G.edges(data=True):
        print(f"  {u:>2} -> {v:>2}  flow={d['flow_lps']:7.2f} L/s  "
              f"v={d['velocity_mps']:5.3f} m/s  t={d['travel_time_s']:8.1f} s")
