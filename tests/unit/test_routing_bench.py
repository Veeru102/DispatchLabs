"""The routing benchmark measures what it says it measures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.sparse.csgraph import dijkstra

from dispatch_sim.benchmark.routing.backends import (
    NATIVE_BACKENDS,
    CHPointToPoint,
    NullBackend,
    ScipyDijkstra,
    ScipyFieldCache,
    backend_available,
    build_backend,
)
from dispatch_sim.benchmark.routing.measure import LatencySummary, run_repeated, run_workload
from dispatch_sim.benchmark.routing.suite import TraceSpec, scenario
from dispatch_sim.benchmark.routing.tables import TableSpec, measure_tables
from dispatch_sim.benchmark.routing.workloads import (
    QUERY_KINDS,
    Workload,
    dijkstra_rank,
    random_pairs,
    record_trace,
    reference_distances,
)
from dispatch_sim.engine import SimulationEngine
from dispatch_sim.geo.road import RoadGraph

pytestmark = pytest.mark.skipif(
    "madison" not in RoadGraph.available(), reason="madison road graph not built"
)

SMALL = TraceSpec("h3_greedy", 80, 10.0, 4.0)


@pytest.fixture(scope="module")
def graph() -> RoadGraph:
    return RoadGraph.for_city("madison")


def test_every_backend_matches_the_reference_exactly(graph: RoadGraph) -> None:
    workload = random_pairs(graph, 60, seed=3)
    reference = reference_distances(graph, workload.sources, workload.targets)
    assert (reference > 0).all()
    for name in ("scipy-dijkstra", "scipy-fieldcache"):
        measurement, latency = run_workload(build_backend(name, graph), workload, reference)
        assert measurement.mismatches == 0
        assert len(latency) == 60


def test_a_wrong_backend_is_caught(graph: RoadGraph) -> None:
    class OffByOne(ScipyDijkstra):
        name = "off-by-one"

        def distance(self, source: int, target: int) -> int:
            return super().distance(source, target) + (1 if source % 7 == 0 else 0)

    workload = random_pairs(graph, 80, seed=4)
    reference = reference_distances(graph, workload.sources, workload.targets)
    measurement, _ = run_workload(OffByOne(graph), workload, reference)
    expected = int(
        np.count_nonzero((workload.sources % 7 == 0) & (workload.sources != workload.targets))
    )
    assert measurement.mismatches == expected > 0


def test_the_field_cache_is_cold_at_the_start_of_every_workload(graph: RoadGraph) -> None:
    backend = ScipyFieldCache(graph)
    workload = Workload(
        "repeat", np.array([1, 2, 3]), np.array([50, 50, 50]), description="one target"
    )
    reference = reference_distances(graph, workload.sources, workload.targets)
    for _ in range(2):
        measurement, _ = run_workload(backend, workload, reference)
        assert measurement.counters == {"hits": 2, "misses": 1}


def test_rank_targets_are_increasingly_far(graph: RoadGraph) -> None:
    workload = dijkstra_rank(graph, 3, seed=5)
    assert workload.rank_log2 is not None
    for source in np.unique(workload.sources):
        rows = workload.sources == source
        field = dijkstra(graph._csr, directed=True, indices=int(source))
        distances = field[workload.targets[rows]]
        assert (np.diff(distances) >= 0).all()
        # The 2^r-th settled node has at least 2^r nodes at or nearer than it.
        for target, rank in zip(workload.targets[rows], workload.rank_log2[rows], strict=True):
            assert int(np.count_nonzero(field <= field[target])) >= 2**rank


def test_recording_a_trace_does_not_change_the_run(graph: RoadGraph) -> None:
    config = scenario("madison", SMALL)
    plain = SimulationEngine.from_config(config, road_graph=graph).run().to_json()
    record_trace(config, graph)
    assert graph.on_query is None
    again = SimulationEngine.from_config(config, road_graph=graph).run().to_json()
    assert plain == again


@pytest.mark.parametrize(
    ("strategy", "expected"),
    [
        ("h3_greedy", {"candidate-ranking", "leg-costing", "assignment"}),
        ("hungarian_batch", {"candidate-ranking", "leg-costing", "assignment"}),
        ("batched", {"candidate-ranking", "leg-costing", "pairing"}),
    ],
)
def test_traces_say_who_asked(graph: RoadGraph, strategy: str, expected: set[str]) -> None:
    trace = record_trace(scenario("madison", SMALL, strategy=strategy, dashers=40), graph)
    assert trace.kinds is not None
    kinds = {QUERY_KINDS[k] for k in np.unique(trace.kinds)}
    assert expected <= kinds
    assert "other" not in kinds, "a query whose caller the trace cannot name"


def test_a_trace_is_deterministic_and_survives_a_round_trip(
    graph: RoadGraph, tmp_path: Path
) -> None:
    config = scenario("madison", SMALL)
    first, second = record_trace(config, graph), record_trace(config, graph)
    assert np.array_equal(first.sources, second.sources)
    assert np.array_equal(first.targets, second.targets)
    loaded = Workload.load(first.save(tmp_path / "t.npz"))
    assert np.array_equal(loaded.sources, first.sources)
    assert loaded.kinds is not None and first.kinds is not None
    assert np.array_equal(loaded.kinds, first.kinds)
    assert loaded.meta == first.meta


def test_latency_summary_percentiles() -> None:
    summary = LatencySummary.of(np.arange(1, 1001, dtype=np.int64) * 1000)  # 1..1000 us
    assert summary.p50_us == pytest.approx(500.5)
    assert summary.p99_us == pytest.approx(990.01)
    assert summary.max_us == 1000.0


def test_the_quick_profile_writes_a_report(tmp_path: Path) -> None:
    from dispatch_sim.benchmark.routing.cli import main

    docs = tmp_path / "routing.md"
    assert main(["--profile", "quick", "--out", str(tmp_path), "--docs", str(docs), "--quiet"]) == 0
    text = docs.read_text()
    for heading in ("## Method", "## Graphs", "### Query latency", "### End to end"):
        assert heading in text
    assert "wrong**" not in text


# -- native backends, tables, the native profile -------------------------------------------

needs_native = pytest.mark.skipif(
    not backend_available("ch"), reason="native routing core not installed"
)


@needs_native
@pytest.mark.parametrize("native_timing", [False, True])
def test_every_native_backend_matches_the_reference(graph: RoadGraph, native_timing: bool) -> None:
    workload = random_pairs(graph, 80, seed=5)
    reference = reference_distances(graph, workload.sources, workload.targets)
    names = [n for n in NATIVE_BACKENDS if backend_available(n)]
    assert {"native-dijkstra", "ch", "ch-fieldcache", "ch-adaptive"} <= set(names)
    for name in names:
        backend = build_backend(name, graph)
        backend.prepare()
        measurement, _ = run_repeated(
            backend, workload, reference, repeats=2, native_timing=native_timing
        )
        assert measurement.mismatches == 0, name
        expected = (
            "c++" if native_timing and callable(getattr(backend, "time_batch", None)) else "python"
        )
        assert measurement.timing == expected


def test_repeats_keep_each_querys_fastest_time(graph: RoadGraph) -> None:
    workload = random_pairs(graph, 3, seed=6)
    reference = reference_distances(graph, workload.sources, workload.targets)
    passes = iter([[50, 1000, 9000], [3000, 400, 9000], [700, 2000, 8000]])

    class Scripted(NullBackend):
        name = "scripted"

        def time_batch(self, s: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return reference.copy(), np.array(next(passes), dtype=np.int64)

    measurement, fastest = run_repeated(
        Scripted(graph), workload, reference, repeats=3, native_timing=True
    )
    assert fastest.tolist() == [50, 400, 8000]
    assert measurement.latency.max_us == 8.0
    assert measurement.mismatches == 0 and measurement.counters["repeats"] == 3


@needs_native
def test_the_adaptive_backend_buys_fields_for_popular_targets(graph: RoadGraph) -> None:
    backend = build_backend("ch-adaptive", graph)
    backend.prepare()
    target = 123
    sources = np.arange(1, 400) * 13 % len(graph)
    for s in sources.tolist():
        backend.distance(s, target)
    assert backend.misses == 1  # bought once
    assert backend.hits > 0 and backend.point_queries < len(sources)


@needs_native
def test_every_table_method_reproduces_scipy(graph: RoadGraph) -> None:
    ch = build_backend("ch", graph)
    ch.prepare()
    rk = None
    if backend_available("routingkit-ch"):
        rk = build_backend("routingkit-ch", graph)
        rk.prepare()
    specs = (TableSpec(1, 30), TableSpec(30, 1), TableSpec(12, 17))
    results = measure_tables(graph, specs, ch, rk, repeats=1, log=lambda _m: None)
    methods = {r.method for r in results}
    assert {"scipy", "ch-buckets", "ch-phast", "ch-p2p"} <= methods
    assert all(r.exact for r in results)


@needs_native
def test_a_wrong_table_is_caught(graph: RoadGraph) -> None:
    ch = build_backend("ch", graph)
    ch.prepare()
    honest = ch.table

    def off(sources: np.ndarray, targets: np.ndarray) -> np.ndarray:
        table = honest(sources, targets)
        table[0, 0] += 1
        return table

    ch.table = off  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="ch-buckets disagrees"):
        measure_tables(graph, (TableSpec(3, 3),), ch, None, repeats=1, log=lambda _m: None)


@needs_native
def test_the_native_quick_profile_writes_a_report(tmp_path: Path) -> None:
    from dispatch_sim.benchmark.routing.cli import main

    docs = tmp_path / "native.md"
    args = ["--profile", "native-quick", "--out", str(tmp_path), "--docs", str(docs), "--quiet"]
    assert main(args) == 0
    text = docs.read_text()
    for heading in (
        "## Headline",
        "## Preprocessing",
        "### Witness-search limit",
        "## Does the field cache still pay?",
        "### Trace replay",
        "### Distance tables",
        "### End to end, per router",
    ):
        assert heading in text, heading
    assert "wrong**" not in text and "**NO**" not in text


@pytest.mark.skipif(not backend_available("ch"), reason="native core not installed")
def test_preprocessing_saves_the_hierarchy_the_router_loads(tmp_path: Path) -> None:
    """The build measured is of the graph routed on (turn-expanded), saved where both the
    benchmark backend and the router read it, so neither rebuilds it as stale."""
    import shutil

    from dispatch_sim.benchmark.routing import preprocess
    from dispatch_sim.geo.road import native

    for name in ("madison.roadgraph.npz", "madison.turns.npz"):
        shutil.copy(Path("data") / name, tmp_path / name)
    path = tmp_path / "madison.roadgraph.npz"
    road = RoadGraph(path, router="scipy")
    assert road.routing.expanded  # otherwise this test checks nothing

    built = preprocess.run(path, "ch", native.DEFAULT_WITNESS_LIMIT, save=True)
    assert road.hierarchy_cache_path().is_file()
    assert not native.hierarchy_path(path).exists()

    backend = CHPointToPoint(road)
    backend.prepare()
    assert backend.info is not None and backend.info.loaded_from_disk
    assert backend.info.stats["upward_arcs"] == built["upward_arcs"]

    router = RoadGraph(path, router="ch")
    router.distance(router.location_of(0), router.location_of(1))
    assert router.hierarchy is not None and router.hierarchy.loaded_from_disk
