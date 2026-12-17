"""End-to-end dispatch benchmark: how fast whole simulations run, and why.

Phase 2 changed how the simulation *asks* for distances, not how they are computed: route
matrices instead of single queries, a road-network index instead of the H3 ring search, and
indexes that adapt to how many dashers are idle. Each change is measured here as a variant
of the same run, in the order it was added, so every speed-up is attributed to the change
that made it. Every variant must make exactly the same decisions; a run whose output
differs in anything but the index's own work counters fails the benchmark.

Three parts:

* **End to end** on road graphs, under realistic loads: a fleet with spare capacity, one
  overloaded at peak (the idle fleet starts full and drains), one that is sparse
  throughout, and a large one.
* **Index operation streams**: every add, remove and query a run made of its index,
  recorded and replayed through each road-index backend inside C++.
* **Straight-line mode**: the H3 index with cells sized once for the whole fleet, against
  cells that follow the idle fleet.
"""

from __future__ import annotations

import gc
import hashlib
import json
import time
from collections.abc import Callable, Sequence, Set
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from dispatch_sim.config import AreaBounds, ScenarioConfig
from dispatch_sim.engine import SimulationEngine
from dispatch_sim.geo.h3_index import H3GeoIndex
from dispatch_sim.geo.nearest import NearestDasherIndex, build_geo_index
from dispatch_sim.geo.road import RoadGraph, native
from dispatch_sim.geo.road.nearest import RoadNearestIndex
from dispatch_sim.models import Dasher, Location
from dispatch_sim.travel import HaversineTravelModel, RoadNetworkTravelModel, TravelModel

# -- variants -----------------------------------------------------------------------------


class SingleQueryRoadModel(RoadNetworkTravelModel):
    """The road model as it was before route matrices: every distance its own query."""

    def distance_matrix(
        self, origins: Sequence[Location], destinations: Sequence[Location]
    ) -> list[list[float]]:
        return TravelModel.distance_matrix(self, origins, destinations)

    def distances_to(self, destination: Location, origins: Sequence[Location]) -> list[float]:
        return TravelModel.distances_to(self, destination, origins)


@dataclass(frozen=True, slots=True)
class Variant:
    name: str
    summary: str
    #: Builds (travel model, index) for a scenario on a graph (None in straight-line mode).
    build: Callable[[ScenarioConfig, RoadGraph | None], tuple[TravelModel, NearestDasherIndex]]
    native: bool = True


def _road(tables: bool, index: str, backend: str | None = None) -> Any:
    def build(config: ScenarioConfig, graph: RoadGraph | None) -> Any:
        assert graph is not None
        model = RoadNetworkTravelModel if tables else SingleQueryRoadModel
        travel = model(graph=graph, speed_ms=config.dasher_speed_ms)
        if index == "h3":
            return travel, build_geo_index(config, travel, "h3")
        return travel, RoadNearestIndex(graph, backend)

    return build


def _straight(adaptive: bool) -> Any:
    def build(config: ScenarioConfig, graph: RoadGraph | None) -> Any:
        travel = HaversineTravelModel(speed_ms=config.dasher_speed_ms)
        index = H3GeoIndex.for_scenario(
            config.area_bounds, config.num_dashers, travel=travel, adaptive=adaptive
        )
        return travel, index

    return build


ROAD_VARIANTS = (
    Variant(
        "phase1",
        "Phase 1 end state: H3 ring search, one road query per distance",
        _road(False, "h3"),
    ),
    Variant("+tables", "route matrices: per-ring and per-window tables", _road(True, "h3")),
    Variant(
        "+road-index",
        "exact road kNN, adaptive backend (the default)",
        _road(True, "road", "adaptive"),
    ),
    Variant(
        "buckets-only", "ablation: road kNN on CH buckets only", _road(True, "road", "buckets")
    ),
    Variant(
        "expansion-only",
        "ablation: road kNN by network expansion only",
        _road(True, "road", "expansion"),
    ),
)
STRAIGHT_VARIANTS = (
    Variant(
        "fixed-cells",
        "H3 cells sized once for the whole fleet (before)",
        _straight(False),
        native=False,
    ),
    Variant(
        "adaptive-cells",
        "H3 cells sized to the idle fleet (the default)",
        _straight(True),
        native=False,
    ),
)


# -- scenarios ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Scenario:
    name: str
    regime: str
    graph: str | None  # None: straight-line mode inside `bounds`
    dashers: int
    orders_per_min: float
    minutes: float
    demand: str = "local"
    bounds: AreaBounds | None = None
    strategies: tuple[str, ...] = ("h3_greedy", "hungarian_batch", "batched")
    repeats: int = 3

    def config(self, strategy: str, seed: int = 42) -> ScenarioConfig:
        from dispatch_sim.benchmark.routing.suite import graph_bounds

        road = self.graph is not None
        return ScenarioConfig(
            seed=seed,
            duration_minutes=self.minutes,
            area_bounds=graph_bounds(self.graph) if self.graph else self.bounds,  # type: ignore[arg-type]
            num_dashers=self.dashers,
            arrival_rate_per_min=self.orders_per_min,
            strategy=strategy,  # type: ignore[arg-type]
            batch_window_seconds=5.0,
            travel_model="road" if road else "haversine",
            world="road" if road else "uniform_box",
            city=self.graph,
            demand=self.demand if road else "uniform",  # type: ignore[arg-type]
        )


CHICAGO_BOX = AreaBounds(min_lat=41.60, max_lat=42.20, min_lon=-88.30, max_lon=-87.50)


# -- end to end ---------------------------------------------------------------------------


@dataclass
class RunResult:
    scenario: str
    regime: str
    graph: str | None
    strategy: str
    variant: str
    dashers: int
    orders_per_min: float
    minutes: float
    wall_seconds: float
    repeats: int
    decisions: str  # digest of everything decided
    orders: int
    delivered: int
    index: dict[str, Any] = field(default_factory=dict)
    switches: int = 0  # adaptive road index: times it changed backend

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _decisions(result: Any) -> str:
    """Everything a run decided, without the index's own work counters."""
    out = json.loads(json.dumps(result.to_dict()))
    out["stats"].pop("geo", None)
    out["stats"].pop("candidates_scanned", None)
    return hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()


def run_variant(
    scenario: Scenario, strategy: str, variant: Variant, graph: RoadGraph | None
) -> RunResult:
    config = scenario.config(strategy)
    best = float("inf")
    result: Any = None
    index: Any = None
    for _ in range(scenario.repeats):
        if graph is not None:
            graph.clear_cache()
        travel, index = variant.build(config, graph)
        engine = SimulationEngine.from_config(
            config, road_graph=graph, travel=travel, geo=index, record_events=False
        )
        gc.collect()
        gc.disable()
        try:
            started = time.perf_counter()
            result = engine.run()
            best = min(best, time.perf_counter() - started)
        finally:
            gc.enable()
    metrics = result.stats["metrics"]
    adaptive = getattr(index, "_native", None)
    return RunResult(
        scenario=scenario.name,
        regime=scenario.regime,
        graph=scenario.graph,
        strategy=strategy,
        variant=variant.name,
        dashers=scenario.dashers,
        orders_per_min=scenario.orders_per_min,
        minutes=scenario.minutes,
        wall_seconds=best,
        repeats=scenario.repeats,
        decisions=_decisions(result),
        orders=result.stats["orders_total"],
        delivered=int(metrics["total_delivered"]),
        index=result.stats.get("geo", {}),
        switches=int(getattr(adaptive, "switches", 0)),
    )


# -- index operation streams --------------------------------------------------------------


@dataclass
class StreamResult:
    scenario: str
    strategy: str
    queries: int
    adds: int
    removes: int
    mean_k: float
    h3_query_seconds: float  # the ring search during the recorded run (Python-timed)
    backends: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


class _RecordingH3(H3GeoIndex):
    """The H3 index, logging every operation as road nodes, with the distances it answered."""

    graph: RoadGraph
    ops: list[tuple[int, int, int, tuple[int, ...], tuple[int, ...]]]
    node_of: dict[str, int]
    query_seconds: float

    def start_recording(self, graph: RoadGraph) -> None:
        self.graph, self.ops, self.node_of, self.query_seconds = graph, [], {}, 0.0

    def _excluded(self, exclude: Set[str]) -> tuple[int, ...]:
        return tuple(self.node_of[d] for d in exclude if d in self.node_of)

    def index_dasher(self, dasher: Dasher) -> None:
        v = self.graph.node_for(dasher.current_location)
        if dasher.id in self.node_of:
            self.ops.append((1, self.node_of[dasher.id], 0, (), ()))
        self.node_of[dasher.id] = v
        self.ops.append((0, v, 0, (), ()))
        super().index_dasher(dasher)

    def remove_dasher(self, dasher_id: str) -> None:
        if dasher_id in self.node_of:
            self.ops.append((1, self.node_of.pop(dasher_id), 0, (), ()))
        super().remove_dasher(dasher_id)

    def k_nearest(
        self, location: Location, k: int, exclude: Set[str] = frozenset()
    ) -> list[tuple[str, float]]:
        started = time.perf_counter()
        out = super().k_nearest(location, k, exclude)
        self.query_seconds += time.perf_counter() - started
        cms = tuple(round(m * 100) for _, m in out)
        q = self.graph.target_node(self.graph.node_for(location))  # where routes end
        self.ops.append((2, q, k, self._excluded(exclude), cms))
        return out

    def nearest_with_cost(
        self, location: Location, exclude: Set[str] = frozenset()
    ) -> tuple[str | None, float, int]:
        started = time.perf_counter()
        out = super().nearest_with_cost(location, exclude)
        self.query_seconds += time.perf_counter() - started
        cms = () if out[0] is None else (round(out[1] * 100),)
        q = self.graph.target_node(self.graph.node_for(location))  # where routes end
        self.ops.append((2, q, 1, self._excluded(exclude), cms))
        return out


def record_stream(
    scenario: Scenario, strategy: str, graph: RoadGraph
) -> tuple[StreamResult, dict[str, Any]]:
    """Run under the H3 index, logging every index operation and the H3 answer's distances."""
    config = scenario.config(strategy)
    travel = RoadNetworkTravelModel(graph=graph, speed_ms=config.dasher_speed_ms)
    h3 = _RecordingH3.for_scenario(config.area_bounds, config.num_dashers, travel=travel)
    assert isinstance(h3, _RecordingH3)
    h3.start_recording(graph)
    SimulationEngine.from_config(
        config, road_graph=graph, travel=travel, geo=h3, record_events=False
    ).run()
    ops, spent = h3.ops, [h3.query_seconds]
    kinds = np.array([o[0] for o in ops], np.uint8)
    arrays: dict[str, Any] = {
        "kinds": kinds,
        "nodes": np.array([o[1] for o in ops], np.uint32),
        "ks": np.array([o[2] for o in ops], np.uint32),
        "offsets": np.concatenate([[0], np.cumsum([len(o[3]) for o in ops])]).astype(np.uint64),
        "excluded": np.array([v for o in ops for v in o[3]], np.uint32),
        "answers": [o[4] for o in ops],
    }
    q = kinds == 2
    stream = StreamResult(
        scenario=scenario.name,
        strategy=strategy,
        queries=int(q.sum()),
        adds=int((kinds == 0).sum()),
        removes=int((kinds == 1).sum()),
        mean_k=float(arrays["ks"][q].mean()) if q.any() else 0.0,
        h3_query_seconds=spent[0],
    )
    return stream, arrays


def replay_stream(
    stream: StreamResult, arrays: dict[str, Any], graph: RoadGraph, repeats: int = 3
) -> None:
    """Replay through each native backend; every answer's k distances must match H3's."""
    dn = native.module()
    makers: dict[str, Callable[[], Any]] = {
        "expansion": lambda: dn.NetworkExpansionKNN(graph.native_graph()),
        "buckets": lambda: dn.BucketKNN(graph.hierarchy_object()),
    }
    kinds, nodes = arrays["kinds"], arrays["nodes"]
    q = kinds == 2
    for name, make in makers.items():
        best: np.ndarray | None = None
        for _ in range(repeats):
            index = make()
            ns, settled, aoff, anodes, adist = index.replay(
                kinds, nodes, arrays["ks"], arrays["offsets"], arrays["excluded"]
            )
            best = ns if best is None else np.minimum(best, ns)
            memory = index.memory_bytes
        assert best is not None
        wrong = _check_answers(kinds, nodes, arrays, aoff, anodes, adist, graph.routing.nodes)
        if wrong:
            raise RuntimeError(f"{name} disagreed with the H3 index on {wrong} queries")
        qn, un = best[q], best[~q]
        stream.backends[name] = {
            "query_p50_us": float(np.median(qn) / 1e3) if len(qn) else 0.0,
            "query_p99_us": float(np.percentile(qn, 99) / 1e3) if len(qn) else 0.0,
            "query_seconds": float(qn.sum() / 1e9),
            "update_p50_us": float(np.median(un) / 1e3) if len(un) else 0.0,
            "update_seconds": float(un.sum() / 1e9),
            "settled_p50": float(np.median(settled[q])) if len(qn) else 0.0,
            "memory_bytes": float(memory),
        }


def _check_answers(
    kinds: np.ndarray,
    nodes: np.ndarray,
    arrays: dict[str, Any],
    aoff: np.ndarray,
    anodes: np.ndarray,
    adist: np.ndarray,
    n: int,
) -> int:
    count = np.zeros(n, np.int64)
    wrong = 0
    j = 0
    offsets, excluded, answers = arrays["offsets"], arrays["excluded"], arrays["answers"]
    for i, kind in enumerate(kinds.tolist()):
        if kind == 0:
            count[nodes[i]] += 1
        elif kind == 1:
            count[nodes[i]] -= 1
        else:
            gone: dict[int, int] = {}
            for v in excluded[offsets[i] : offsets[i + 1]].tolist():
                gone[v] = gone.get(v, 0) + 1
            dists: list[int] = []
            for v, d in zip(
                anodes[aoff[j] : aoff[j + 1]].tolist(),
                adist[aoff[j] : aoff[j + 1]].tolist(),
                strict=True,
            ):
                dists += [d] * int(count[v] - gone.get(v, 0))
            want = answers[i]
            if tuple(sorted(dists)[: len(want)]) != want:
                wrong += 1
            j += 1
    return wrong


# -- the whole benchmark ------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Profile:
    scenarios: tuple[Scenario, ...]
    streams: tuple[tuple[str, str], ...]  # (scenario name, strategy)


PROFILES: dict[str, Profile] = {
    "full": Profile(
        scenarios=(
            Scenario("madison", "spare capacity", "madison", 300, 20.0, 20.0, demand="uniform"),
            Scenario("metro-normal", "spare capacity", "chicago_metro", 3000, 150.0, 10.0),
            Scenario(
                "metro-peak",
                "overloaded: the idle fleet drains",
                "chicago_metro",
                3000,
                400.0,
                10.0,
            ),
            Scenario("metro-sparse", "sparse fleet throughout", "chicago_metro", 500, 60.0, 10.0),
            Scenario(
                "metro-large",
                "large fleet near capacity",
                "chicago_metro",
                10000,
                500.0,
                30.0,
                repeats=1,
            ),
            Scenario(
                "straight-normal",
                "spare capacity",
                None,
                10000,
                300.0,
                30.0,
                bounds=CHICAGO_BOX,
                strategies=("h3_greedy", "hungarian_batch"),
            ),
            Scenario(
                "straight-peak",
                "overloaded",
                None,
                10000,
                1500.0,
                30.0,
                bounds=CHICAGO_BOX,
                strategies=("h3_greedy", "hungarian_batch"),
                repeats=1,
            ),
            Scenario(
                "straight-small",
                "overloaded",
                None,
                2000,
                600.0,
                30.0,
                bounds=CHICAGO_BOX,
                strategies=("h3_greedy", "hungarian_batch"),
            ),
        ),
        streams=(
            ("metro-normal", "h3_greedy"),
            ("metro-normal", "hungarian_batch"),
            ("metro-peak", "hungarian_batch"),
            ("metro-sparse", "hungarian_batch"),
        ),
    ),
    "quick": Profile(
        scenarios=(
            Scenario(
                "madison", "spare capacity", "madison", 120, 15.0, 6.0, demand="uniform", repeats=1
            ),
            Scenario(
                "madison-peak", "overloaded", "madison", 40, 30.0, 6.0, demand="uniform", repeats=1
            ),
            Scenario(
                "straight",
                "overloaded",
                None,
                300,
                120.0,
                6.0,
                bounds=CHICAGO_BOX,
                strategies=("h3_greedy",),
                repeats=1,
            ),
        ),
        streams=(("madison-peak", "hungarian_batch"),),
    ),
}


def run(profile: str, log: Callable[[str], None]) -> dict[str, Any]:
    plan = PROFILES[profile]
    graphs: dict[str, RoadGraph] = {}
    runs: list[RunResult] = []
    have_native = native.available()
    for scenario in plan.scenarios:
        graph = None
        if scenario.graph is not None:
            graph = graphs.get(scenario.graph)
            if graph is None:
                graph = graphs[scenario.graph] = RoadGraph.for_city(scenario.graph)
                if have_native:
                    graph.hierarchy_object()  # preprocessing is reported in routing_native.md
        variants = ROAD_VARIANTS if graph is not None else STRAIGHT_VARIANTS
        for strategy in scenario.strategies:
            done: list[RunResult] = []
            for variant in variants:
                if variant.native and not have_native:
                    continue
                result = run_variant(scenario, strategy, variant, graph)
                done.append(result)
                log(
                    f"[{scenario.name}] {strategy:<16} {variant.name:<15} "
                    f"{result.wall_seconds:8.2f}s"
                )
            if len({r.decisions for r in done}) != 1:
                raise RuntimeError(f"{scenario.name} {strategy}: variants made different decisions")
            runs.extend(done)
    streams: list[StreamResult] = []
    if have_native:
        by_name = {s.name: s for s in plan.scenarios}
        for name, strategy in plan.streams:
            scenario = by_name[name]
            assert scenario.graph is not None
            stream, arrays = record_stream(scenario, strategy, graphs[scenario.graph])
            replay_stream(stream, arrays, graphs[scenario.graph])
            streams.append(stream)
            log(
                f"[{name}] stream {strategy}: {stream.queries:,} queries, "
                f"{stream.adds + stream.removes:,} updates"
            )
    return {
        "profile": profile,
        "native": have_native,
        "runs": [r.to_dict() for r in runs],
        "streams": [s.to_dict() for s in streams],
        "variants": {v.name: v.summary for v in (*ROAD_VARIANTS, *STRAIGHT_VARIANTS)},
    }
