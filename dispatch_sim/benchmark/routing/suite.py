"""What the routing benchmark runs, per graph and per profile.

Budgets are explicit and per graph because the reference backend's cost is proportional to
graph size, not query length: on a million-junction graph a few hundred uncached queries
already take minutes. Where a backend is too slow to run a workload in full, it is left out
of that workload and the report says so — never run on a quietly smaller sample under the
same name.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from dispatch_sim.benchmark.routing.tables import TableSpec
from dispatch_sim.config import AreaBounds, ScenarioConfig
from dispatch_sim.geo.road.build import GRAPH_SOURCES


@dataclass(frozen=True, slots=True)
class TraceSpec:
    strategy: str
    dashers: int
    orders_per_min: float
    minutes: float
    demand: str = "uniform"


@dataclass(frozen=True, slots=True)
class GraphPlan:
    graph: str
    random_pairs: int
    rank_sources: int
    #: Backends run on the synthetic workloads.
    synthetic_backends: tuple[str, ...]
    traces: tuple[TraceSpec, ...] = ()
    #: Backends run on every trace.
    trace_backends: tuple[str, ...] = ("scipy-fieldcache",)
    #: (strategy, dashers) pairs for the end-to-end table, run with ``e2e_spec`` otherwise.
    e2e: tuple[tuple[str, int], ...] = ()
    e2e_spec: TraceSpec | None = None
    e2e_repeats: int = 3
    notes: tuple[str, ...] = field(default=())
    #: Routers each end-to-end configuration is run under (``RoadGraph(router=...)``).
    e2e_routers: tuple[str, ...] = ("scipy",)
    #: Engines whose preprocessing is measured, each in a fresh process.
    preprocess: tuple[str, ...] = ()
    #: Distance tables to time (sources x targets).
    tables: tuple[TableSpec, ...] = ()
    #: Witness-search limits to build and query with, for the trade-off table.
    witness_sweep: tuple[int, ...] = ()
    #: Passes per workload; each query keeps its fastest (see ``measure.run_repeated``).
    repeats: int = 1
    #: Time native backends inside C++ on the synthetic workloads.
    native_timing: bool = False


ALL_STRATEGIES = ("naive", "h3_greedy", "hungarian_batch", "batched")
SCIPY = ("scipy-dijkstra", "scipy-fieldcache")
#: Point-to-point engines, compared on the synthetic workloads.
P2P = ("native-dijkstra", "ch", "routingkit-ch")
#: Every way of answering a trace: the old cache, no cache, the cache on PHAST, rent-or-buy.
CACHES = ("scipy-fieldcache", "ch", "ch-fieldcache", "ch-adaptive", "routingkit-ch")
ROUTERS = ("scipy", "ch", "ch-fields", "ch-adaptive")
_SQUARE_TABLES = (
    TableSpec(1, 1000),
    TableSpec(1000, 1),
    TableSpec(10, 10),
    TableSpec(100, 100),
    TableSpec(1000, 1000),
)

_MADISON_TRACES = tuple(
    TraceSpec(strategy, 300, 20.0, 20.0) for strategy in ("h3_greedy", "hungarian_batch", "batched")
)
_METRO_SPEC = TraceSpec("h3_greedy", 3000, 150.0, 10.0, demand="local")

PROFILES: dict[str, tuple[GraphPlan, ...]] = {
    "full": (
        GraphPlan(
            graph="madison",
            random_pairs=2000,
            rank_sources=60,
            synthetic_backends=SCIPY,
            traces=_MADISON_TRACES,
            trace_backends=SCIPY,
            e2e=tuple((s, n) for s in ALL_STRATEGIES for n in (300, 1000, 2000)),
            e2e_spec=TraceSpec("h3_greedy", 300, 20.0, 20.0),
        ),
        GraphPlan(
            graph="chicago_metro",
            random_pairs=300,
            rank_sources=12,
            synthetic_backends=SCIPY,
            traces=(_METRO_SPEC, TraceSpec("hungarian_batch", 3000, 150.0, 10.0, "local")),
            e2e=(("h3_greedy", 3000), ("hungarian_batch", 3000)),
            e2e_spec=_METRO_SPEC,
            e2e_repeats=1,
            notes=(
                "Traces use `local` demand: on a metropolitan graph, independent pickup and "
                "dropoff draws would make the typical delivery tens of kilometres.",
                "`scipy-dijkstra` is not run on the traces here: at this size a trace replay "
                "without the cache would take hours.",
            ),
        ),
        GraphPlan(
            graph="illinois",
            random_pairs=200,
            rank_sources=8,
            synthetic_backends=SCIPY,
            notes=(
                "Synthetic workloads only: a scaling point between the metro and three states.",
            ),
        ),
        GraphPlan(
            graph="il_in_wi",
            random_pairs=150,
            rank_sources=6,
            synthetic_backends=SCIPY,
            notes=("Synthetic workloads only: no dispatch scenario spans three states.",),
        ),
    ),
    "native": (
        GraphPlan(
            graph="madison",
            random_pairs=5000,
            rank_sources=60,
            synthetic_backends=("scipy-fieldcache", *P2P),
            traces=_MADISON_TRACES,
            trace_backends=(*CACHES, "native-dijkstra"),
            e2e=tuple((s, n) for s in ALL_STRATEGIES for n in (300, 2000)),
            e2e_spec=TraceSpec("h3_greedy", 300, 20.0, 20.0),
            e2e_routers=ROUTERS,
            preprocess=("ch", "routingkit-ch"),
            tables=_SQUARE_TABLES,
            repeats=3,
            native_timing=True,
        ),
        GraphPlan(
            graph="chicago_metro",
            random_pairs=1000,
            rank_sources=20,
            synthetic_backends=("scipy-fieldcache", *P2P),
            traces=(_METRO_SPEC, TraceSpec("hungarian_batch", 3000, 150.0, 10.0, "local")),
            trace_backends=CACHES,
            e2e=(("h3_greedy", 3000), ("hungarian_batch", 3000)),
            e2e_spec=_METRO_SPEC,
            e2e_repeats=1,
            e2e_routers=ROUTERS,
            preprocess=("ch", "routingkit-ch"),
            tables=_SQUARE_TABLES,
            witness_sweep=(25, 50, 100, 200, 500, 1000),
            repeats=3,
            native_timing=True,
            notes=(
                "Traces use `local` demand: on a metropolitan graph, independent pickup and "
                "dropoff draws would make the typical delivery tens of kilometres.",
                "`native-dijkstra` is not run on the traces here: tens of thousands of "
                "multi-millisecond searches per replay add nothing the random pairs do not show.",
            ),
        ),
        GraphPlan(
            graph="il_in_wi",
            random_pairs=1000,
            rank_sources=10,
            synthetic_backends=("scipy-fieldcache", *P2P),
            preprocess=("ch", "routingkit-ch"),
            tables=(
                TableSpec(1, 1000),
                TableSpec(1000, 1),
                TableSpec(100, 100),
                TableSpec(1000, 1000),
            ),
            repeats=3,
            native_timing=True,
            notes=("Synthetic workloads only: no dispatch scenario spans three states.",),
        ),
    ),
    "native-quick": (
        GraphPlan(
            graph="madison",
            random_pairs=300,
            rank_sources=4,
            synthetic_backends=("scipy-fieldcache", *P2P),
            traces=(TraceSpec("h3_greedy", 100, 10.0, 4.0),),
            trace_backends=CACHES,
            e2e=(("h3_greedy", 100),),
            e2e_spec=TraceSpec("h3_greedy", 100, 10.0, 4.0),
            e2e_repeats=1,
            e2e_routers=ROUTERS,
            preprocess=("ch",),
            tables=(TableSpec(1, 50), TableSpec(20, 20)),
            witness_sweep=(100, 500),
            repeats=2,
            native_timing=True,
        ),
    ),
    "quick": (
        GraphPlan(
            graph="madison",
            random_pairs=200,
            rank_sources=4,
            synthetic_backends=SCIPY,
            traces=(TraceSpec("h3_greedy", 100, 10.0, 4.0),),
            trace_backends=SCIPY,
            e2e=(("h3_greedy", 100),),
            e2e_spec=TraceSpec("h3_greedy", 100, 10.0, 4.0),
            e2e_repeats=1,
        ),
    ),
}


def graph_bounds(graph: str) -> AreaBounds:
    min_lat, min_lon, max_lat, max_lon = GRAPH_SOURCES[graph].bounds
    return AreaBounds(min_lat=min_lat, max_lat=max_lat, min_lon=min_lon, max_lon=max_lon)


def scenario(
    graph: str,
    spec: TraceSpec,
    *,
    strategy: str | None = None,
    dashers: int | None = None,
    seed: int = 42,
) -> ScenarioConfig:
    return ScenarioConfig(
        seed=seed,
        duration_minutes=spec.minutes,
        area_bounds=graph_bounds(graph),
        num_dashers=dashers if dashers is not None else spec.dashers,
        arrival_rate_per_min=spec.orders_per_min,
        strategy=strategy or spec.strategy,  # type: ignore[arg-type]
        batch_window_seconds=5.0,
        travel_model="road",
        world="road",
        city=graph,
        demand=spec.demand,  # type: ignore[arg-type]
    )


#: Where each profile writes its report by default.
PROFILE_DOCS: dict[str, Path] = {
    "full": Path("docs/routing_baseline.md"),
    "quick": Path("docs/routing_baseline.md"),
    "native": Path("docs/routing_native.md"),
    "native-quick": Path("docs/routing_native.md"),
}
