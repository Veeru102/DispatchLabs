"""Query workloads: synthetic ones from the literature, and traces of real simulation runs.

Three kinds, because each answers a different question:

- **random pairs** — uniformly random source and target. The standard first measurement,
  but on a road network it is dominated by long cross-city trips, which is not what a
  dispatcher mostly asks.
- **Dijkstra rank** — for a random source, the targets that are the 2^i-th node Dijkstra
  settles from it (Sanders & Schultes). It separates "how fast is a local query" from "how
  fast is a long one", which is exactly where hierarchical speed-up techniques differ from
  plain search.
- **simulation trace** — every routing query a real dispatch run issued, in the order it
  issued them, tagged with who asked. This is the workload that matters; the other two
  explain it. Order is kept because a cache's hit rate depends on it.

Sources are junctions; targets are the routing node a route to the junction ends at
(:meth:`RoadGraph.target_node`: the junction itself unless it has turn restrictions), so every
backend, searching the same routing graph, is asked exactly what road mode asks.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from types import FrameType
from typing import Any

import numpy as np
from scipy.sparse.csgraph import dijkstra

from dispatch_sim.geo.road import RoadGraph

#: Who issued a traced query, found from the calling module. Order is the code stored.
QUERY_KINDS = ("candidate-ranking", "leg-costing", "assignment", "pairing", "path", "other")
_KIND_BY_MODULE = {
    "dispatch_sim.geo.h3_index": "candidate-ranking",
    "dispatch_sim.engine": "leg-costing",
    "dispatch_sim.matching.naive_greedy": "candidate-ranking",
    "dispatch_sim.matching.h3_greedy": "assignment",
    "dispatch_sim.matching.hungarian_batch": "assignment",
    "dispatch_sim.matching.batched": "assignment",
    "dispatch_sim.batching.pairing": "pairing",
}


@dataclass(slots=True)
class Workload:
    name: str
    sources: np.ndarray  # int64 node ids
    targets: np.ndarray
    description: str
    #: Index into QUERY_KINDS per query, for traces; None for synthetic workloads.
    kinds: np.ndarray | None = None
    #: For Dijkstra-rank workloads, log2 of each query's rank.
    rank_log2: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.sources)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, Any] = {"sources": self.sources, "targets": self.targets}
        if self.kinds is not None:
            arrays["kinds"] = self.kinds
        if self.rank_log2 is not None:
            arrays["rank_log2"] = self.rank_log2
        np.savez_compressed(
            path,
            **arrays,
            header=np.array(
                json.dumps({"name": self.name, "description": self.description, "meta": self.meta})
            ),
        )
        return path

    @classmethod
    def load(cls, path: Path) -> Workload:
        blob = np.load(path, allow_pickle=False)
        header = json.loads(str(blob["header"]))
        return cls(
            name=header["name"],
            description=header["description"],
            meta=header["meta"],
            sources=blob["sources"],
            targets=blob["targets"],
            kinds=blob["kinds"] if "kinds" in blob.files else None,
            rank_log2=blob["rank_log2"] if "rank_log2" in blob.files else None,
        )


def random_pairs(graph: RoadGraph, count: int, seed: int = 0) -> Workload:
    rng = np.random.default_rng(seed)
    n = len(graph)
    return Workload(
        name="random",
        sources=rng.integers(0, n, count),
        targets=graph.target_nodes(rng.integers(0, n, count)),
        description=f"{count:,} uniformly random junction pairs",
        meta={"seed": seed},
    )


def dijkstra_rank(graph: RoadGraph, sources: int, seed: int = 0, min_log2: int = 4) -> Workload:
    """For each random source, one target at every Dijkstra rank 2^min_log2 .. 2^log2(n)."""
    rng = np.random.default_rng(seed)
    n = len(graph)
    max_log2 = int(np.floor(np.log2(n)))
    out_s: list[int] = []
    out_t: list[int] = []
    out_r: list[int] = []
    ends = graph.target_nodes(np.arange(n))
    for source in rng.integers(0, n, sources).tolist():
        field_ = dijkstra(graph.routing_matrix, directed=True, indices=source)[ends]
        # Settle order is distance order; ties broken by node id for determinism.
        order = np.lexsort((np.arange(n), field_))
        for r in range(min_log2, max_log2 + 1):
            out_s.append(source)
            out_t.append(int(ends[order[2**r] if 2**r < n else order[-1]]))
            out_r.append(r)
    return Workload(
        name="dijkstra-rank",
        sources=np.array(out_s, dtype=np.int64),
        targets=np.array(out_t, dtype=np.int64),
        rank_log2=np.array(out_r, dtype=np.int64),
        description=(
            f"{sources} random sources x targets at Dijkstra rank 2^{min_log2}..2^{max_log2}"
        ),
        meta={"seed": seed, "sources": sources},
    )


def _caller_kind() -> int:
    """Which part of the simulation issued the query being recorded.

    Walks up past the router and the travel model to the first frame that is neither. Only
    runs while recording, so its cost never touches a timed run.
    """
    frame: FrameType | None = sys._getframe(2)
    while frame is not None:
        module = frame.f_globals.get("__name__", "")
        if not module.startswith(("dispatch_sim.geo.road", "dispatch_sim.travel")):
            kind = _KIND_BY_MODULE.get(module, "other")
            return QUERY_KINDS.index(kind)
        frame = frame.f_back
    return QUERY_KINDS.index("other")


def record_trace(config: Any, graph: RoadGraph, *, record_events: bool = False) -> Workload:
    """Run one simulation and keep every routing query it issued, in order.

    ``record_events=True`` also records the path queries replay geometry makes, which is the
    API's workload rather than the batch benchmark's.
    """
    from dispatch_sim.engine import SimulationEngine

    sources: list[int] = []
    targets: list[int] = []
    kinds: list[int] = []

    def observe(source: int, target: int, kind: str) -> None:
        sources.append(source)
        targets.append(graph.target_node(target))
        kinds.append(QUERY_KINDS.index("path") if kind == "path" else _caller_kind())

    # Recorded under the H3 index on purpose. These traces are a router benchmark: the
    # ring search ranks its candidates with routing queries, which is the workload Phase 1
    # measured routers on. The road index answers from its own search and asks the router
    # for almost nothing, so recording under it would quietly change what is being measured.
    from dispatch_sim.geo.nearest import build_geo_index
    from dispatch_sim.matching import build_strategy
    from dispatch_sim.travel import RoadNetworkTravelModel

    travel = RoadNetworkTravelModel(graph=graph, speed_ms=config.dasher_speed_ms)
    strategy = build_strategy(config.strategy, travel=travel)
    extra: dict[str, Any] = {}
    if strategy.requires_geo:
        extra["geo"] = build_geo_index(config, travel, "h3")
    graph.on_query = observe
    try:
        engine = SimulationEngine.from_config(
            config,
            road_graph=graph,
            travel=travel,
            strategy=strategy,
            record_events=record_events,
            **extra,
        )
        result = engine.run()
    finally:
        graph.on_query = None
    assert result.summary is not None
    return Workload(
        name=f"trace:{config.strategy}:{config.num_dashers}",
        sources=np.array(sources, dtype=np.int64),
        targets=np.array(targets, dtype=np.int64),
        kinds=np.array(kinds, dtype=np.int8),
        description=(
            f"every query from one {config.duration_minutes:g}-minute {config.strategy} run, "
            f"{config.num_dashers} dashers, {config.arrival_rate_per_min:g} orders/min, "
            f"{config.demand} demand"
        ),
        meta={
            "config": json.loads(config.model_dump_json()),
            "orders": result.summary.total_orders,
            "assigned": result.summary.total_assigned,
        },
    )


def reference_distances(graph: RoadGraph, sources: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Exact answers for a workload, in centimetres, from plain Dijkstra.

    Grouped by target and searched backwards, so each distinct target costs one search
    however many queries share it. This is the oracle every backend is checked against.
    """
    out = np.empty(len(sources), dtype=np.int64)
    order = np.argsort(targets, kind="stable")
    unique, starts = np.unique(targets[order], return_index=True)
    bounds = [*starts.tolist(), len(order)]
    for i, target in enumerate(unique.tolist()):
        rows = order[bounds[i] : bounds[i + 1]]
        field_ = dijkstra(graph.routing_matrix.T.tocsr(), directed=True, indices=target)
        values = field_[sources[rows]]
        out[rows] = np.where(np.isfinite(values), values, -1).astype(np.int64)
    out[sources == targets] = 0
    return out


def kind_counts(workload: Workload) -> dict[str, int]:
    if workload.kinds is None:
        return {}
    counts = np.bincount(workload.kinds, minlength=len(QUERY_KINDS))
    return {k: int(c) for k, c in zip(QUERY_KINDS, counts, strict=True) if c}


def distinct(values: Iterable[int]) -> int:
    return len(set(values))
