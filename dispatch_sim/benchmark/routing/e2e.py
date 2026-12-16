"""End-to-end: what routing costs inside a real simulation run.

A routing microbenchmark says how fast a query is; this says how much of a dispatch run is
spent waiting for one, and how many the run issues. Each configuration runs ``repeats``
times clean for wall time (the minimum is reported: the noise on a loaded machine is all
upward) and once instrumented, for the share of that time spent inside the router. The
instrumented run is only used for the share, never for the wall time.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

from dispatch_sim.config import ScenarioConfig
from dispatch_sim.engine import SimulationEngine
from dispatch_sim.geo.road import RoadGraph


@dataclass(slots=True)
class EndToEnd:
    graph: str
    router: str
    strategy: str
    dashers: int
    seed: int
    wall_seconds: float
    routing_share: float
    queries: int
    full_searches: int
    orders: int
    assigned: int
    delivered: int
    deadhead_per_trip_m: float
    #: sha256 of the run's serialized output. Equal across routers or the run is wrong.
    digest: str
    point_queries: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _instrument(graph: RoadGraph) -> tuple[list[float], Callable[[], None]]:
    """Accumulate wall time spent in the router's public methods. Returns (total, undo)."""
    spent = [0.0]
    originals = {name: getattr(graph, name) for name in ("distance", "route")}

    def timed(fn: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(*args: Any) -> Any:
            started = time.perf_counter()
            try:
                return fn(*args)
            finally:
                spent[0] += time.perf_counter() - started

        return wrapper

    for name, fn in originals.items():
        setattr(graph, name, timed(fn))

    def undo() -> None:
        for name in originals:
            delattr(graph, name)

    return spent, undo


def run_once(config: ScenarioConfig, graph: RoadGraph) -> tuple[float, Any]:
    graph.clear_cache()
    graph.reset_stats()
    engine = SimulationEngine.from_config(config, road_graph=graph, record_events=False)
    started = time.perf_counter()
    result = engine.run()
    return time.perf_counter() - started, result


def measure(config: ScenarioConfig, graph: RoadGraph, *, repeats: int = 3) -> EndToEnd:
    if graph.router != "scipy":
        graph._native_query()  # load the hierarchy now: preprocessing is reported separately
    walls: list[float] = []
    result: Any = None
    for _ in range(repeats):
        wall, result = run_once(config, graph)
        walls.append(wall)
    full_searches = graph.field_computations
    point_queries = graph.point_queries
    digest = hashlib.sha256(json.dumps(result.to_dict(), sort_keys=True).encode()).hexdigest()

    queries = [0]

    def count(_s: int, _t: int, _k: str) -> None:
        queries[0] += 1

    spent, undo = _instrument(graph)
    graph.on_query = count
    try:
        instrumented_wall, _ = run_once(config, graph)
    finally:
        graph.on_query = None
        undo()

    metrics = result.stats["metrics"]
    summary = result.summary
    return EndToEnd(
        graph=graph.city,
        router=graph.router,
        strategy=config.strategy,
        dashers=config.num_dashers,
        seed=config.seed,
        wall_seconds=min(walls),
        routing_share=spent[0] / instrumented_wall if instrumented_wall else 0.0,
        queries=queries[0],
        full_searches=full_searches,
        orders=summary.total_orders,
        assigned=summary.total_assigned,
        delivered=metrics["total_delivered"],
        deadhead_per_trip_m=metrics["total_deadhead"] / max(metrics["total_trips"], 1),
        digest=digest,
        point_queries=point_queries,
    )
