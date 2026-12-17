"""Concurrent routing: every answer exact for the version it reports, under real threads.

The native checker (``native/tests/check_concurrency.cpp``, under ThreadSanitizer) races the
services on random graphs. These tests do the same through the Python bindings on Madison's
routing graph, turn restrictions included, with Python threads: the native calls release
the GIL, so they really do run at once.
"""

from __future__ import annotations

import threading

import numpy as np
import pytest

from dispatch_sim.geo.road import RoadGraph, native
from dispatch_sim.geo.road.graph import CLOSED, UnreachableError
from dispatch_sim.geo.road.service import RouteService
from dispatch_sim.traffic import synthetic_schedule, td

pytestmark = [
    pytest.mark.skipif(not native.available(), reason="needs the native routing core"),
    pytest.mark.skipif("madison" not in RoadGraph.available(), reason="no graph"),
]

MODES = ("snapshot", "lock")


@pytest.fixture(scope="module")
def graph() -> RoadGraph:
    return RoadGraph.for_city("madison", metric="time")


def _pairs(graph: RoadGraph, k: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return rng.integers(0, len(graph), k), rng.integers(0, len(graph), k)


@pytest.mark.parametrize("mode", MODES)
def test_routes_match_an_independent_router_before_and_after_updates(
    graph: RoadGraph, mode: str
) -> None:
    service = RouteService(graph, mode=mode)
    reference = RoadGraph.for_city("madison", metric="time", router="scipy")
    sources, targets = _pairs(graph, 30, seed=1)
    weights = np.array(graph.weights, dtype=np.uint32)
    for step in range(3):
        for s, t in zip(sources.tolist(), targets.tolist(), strict=True):
            try:
                want, _ = reference.route_edges(s, t)
            except UnreachableError:
                with pytest.raises(UnreachableError):
                    service.route(s, t)
                continue
            route = service.route(s, t)
            assert route.cost == pytest.approx(want, abs=1e-9)
            assert route.version == step + 1
            # The arcs drive at exactly the reported cost under that version's weights.
            assert int(weights[route.arcs].astype(np.int64).sum()) / 100 == pytest.approx(
                route.cost, abs=1e-9
            )
        # Slow some roads, close one on a route just taken: a new version.
        rng = np.random.default_rng(step)
        changed = rng.choice(len(weights), 200, replace=False)
        new = (weights[changed].astype(np.int64) * 3).astype(np.uint32)
        new[0] = CLOSED
        weights[changed] = new
        report = service.set_weights(changed, new)
        assert report["version"] == step + 2
        reference.set_weights(weights)


@pytest.mark.parametrize("mode", MODES)
def test_python_threads_never_see_a_half_written_metric(graph: RoadGraph, mode: str) -> None:
    """Readers on four threads while a writer flips every weight between w and exactly 2w:
    odd versions are w, even ones 2w, so each answer has exactly one right value."""
    service = RouteService(graph, mode=mode)
    w = np.array(graph.routing_weights, dtype=np.uint32)
    sources, targets = _pairs(graph, 400, seed=2)
    starts = np.array([graph.routing.start_node(int(s)) for s in sources], dtype=np.uint32)
    goals = graph.target_nodes(targets).astype(np.uint32)
    base, _ = service.native.distances(starts, goals)
    stop = threading.Event()
    seen: list[tuple[np.ndarray, int]] = []
    singles: list[tuple[int, int, int]] = []

    def reader() -> None:
        rng = np.random.default_rng(threading.get_ident() % 2**32)
        while not stop.is_set():
            got, version = service.native.distances(starts, goals, 2)
            seen.append((np.asarray(got), int(version)))
            i = int(rng.integers(len(starts)))
            d, v = service.native.distance(int(starts[i]), int(goals[i]))
            singles.append((i, int(d), int(v)))

    threads = [threading.Thread(target=reader) for _ in range(4)]
    for t in threads:
        t.start()
    for k in range(30):
        service.set_all_weights(w * 2 if k % 2 == 0 else w)
    stop.set()
    for t in threads:
        t.join()

    def expected(version: int) -> np.ndarray:
        factor = 1 if version % 2 == 1 else 2
        return np.where(base >= 0, base * factor, -1)

    assert len({v for _, v in seen}) > 3, "the readers never raced the writer"
    for got, version in seen:
        assert np.array_equal(got, expected(version)), version
    for i, d, version in singles:
        assert d == expected(version)[i]


@pytest.mark.parametrize("mode", MODES)
def test_a_matrix_comes_from_one_version_on_any_number_of_threads(
    graph: RoadGraph, mode: str
) -> None:
    service = RouteService(graph, mode=mode)
    sources, targets = _pairs(graph, 40, seed=3)
    one, v1 = service.matrix(sources, targets, threads=1)
    many, v4 = service.matrix(sources, targets, threads=4)
    assert v1 == v4 == 1
    assert np.array_equal(one, many)
    for i in range(0, 40, 7):
        for j in range(0, 40, 9):
            assert one[i, j] == service.cost(int(sources[i]), int(targets[j]))[0]


def test_the_load_driver_reports_every_answer_against_its_version(graph: RoadGraph) -> None:
    service = RouteService(graph, mode="snapshot")
    sources, targets = _pairs(graph, 200, seed=4)
    starts = np.array([graph.routing.start_node(int(s)) for s in sources], dtype=np.uint32)
    goals = graph.target_nodes(targets).astype(np.uint32)
    base, _ = service.native.distances(starts, goals)
    w = np.array(graph.routing_weights, dtype=np.uint32)
    writer = threading.Thread(
        target=lambda: [service.set_all_weights(w * 2 if k % 2 == 0 else w) for k in range(6)]
    )
    writer.start()
    records = service.native.load(starts, goals, 3, 0.3, 7)
    writer.join()
    assert len(records["answer"]) > 100
    assert set(np.unique(records["thread"]).tolist()) == {0, 1, 2}
    factor = np.where(records["version"] % 2 == 1, 1, 2)
    want = np.where(base[records["pair"]] >= 0, base[records["pair"]] * factor, -1)
    assert np.array_equal(records["answer"], want)
    assert (records["latency_ns"] > 0).all()


def test_the_mode_is_checked(graph: RoadGraph) -> None:
    with pytest.raises(ValueError, match="mode"):
        RouteService(graph, mode="optimistic")


# -- time-dependent: leave at and arrive by --------------------------------------------------


@pytest.fixture(scope="module")
def forecast(graph: RoadGraph) -> td.TimeDependentMetric:
    day = synthetic_schedule(
        graph, seed=5, city_seed=7, duration_s=2 * 3600, start_hour=16.0, epoch_s=600
    )
    return td.oracle(day, np.asarray(graph.free_flow), 0.0)


@pytest.mark.parametrize("mode", MODES)
def test_time_dependent_answers_match_the_single_threaded_router(
    graph: RoadGraph, forecast: td.TimeDependentMetric, mode: str
) -> None:
    service = RouteService(graph, mode=mode, time_dependent=True)
    assert service.install_forecast(forecast)["version"] == 2
    router = td.Router(graph)
    router.use(forecast)
    rng = np.random.default_rng(6)
    for _ in range(25):
        s, t = (int(v) for v in rng.integers(0, len(graph), 2))
        depart = int(rng.integers(0, 3600 * 100))
        try:
            arrive, _ = router.route(s, t, depart)
        except UnreachableError:
            with pytest.raises(UnreachableError):
                service.leave_at(s, t, depart)
            continue
        for astar in (True, False):
            got = service.leave_at(s, t, depart, astar=astar)
            assert (got.time_cs, got.version) == (arrive, 2)
            assert forecast.arrival(got.arcs, depart) == arrive


@pytest.mark.parametrize("mode", MODES)
def test_arrive_by_is_the_latest_departure_that_makes_it(
    graph: RoadGraph, forecast: td.TimeDependentMetric, mode: str
) -> None:
    """Leaving at the answer arrives by the deadline; leaving one centisecond later does
    not; the route returned is one that makes it; A* and Dijkstra agree."""
    service = RouteService(graph, mode=mode, time_dependent=True)
    service.install_forecast(forecast)
    router = td.Router(graph)
    router.use(forecast)
    rng = np.random.default_rng(8)
    checked = 0
    for _ in range(25):
        s, t = (int(v) for v in rng.integers(0, len(graph), 2))
        deadline = int(rng.integers(1800 * 100, 7200 * 100))
        try:
            got = service.arrive_by(s, t, deadline)
        except UnreachableError:
            continue
        assert service.arrive_by(s, t, deadline, astar=False).time_cs == got.time_cs
        assert router.latest_departure(s, t, deadline)[0] == got.time_cs
        if s == t:
            continue
        assert service.leave_at(s, t, got.time_cs).time_cs <= deadline
        assert service.leave_at(s, t, got.time_cs + 1).time_cs > deadline
        assert forecast.arrival(got.arcs, got.time_cs) <= deadline
        checked += 1
    assert checked > 15
