"""What the routing benchmark runs, per graph and per profile.

Budgets are explicit and per graph because the reference backend's cost is proportional to
graph size, not query length: on a million-junction graph a few hundred uncached queries
already take minutes. Where a backend is too slow to run a workload in full, it is left out
of that workload and the report says so — never run on a quietly smaller sample under the
same name.
"""

from __future__ import annotations

from dataclasses import dataclass, field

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


ALL_STRATEGIES = ("naive", "h3_greedy", "hungarian_batch", "batched")
SCIPY = ("scipy-dijkstra", "scipy-fieldcache")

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
