"""Time-dependent earliest-arrival routing: exact, and exactly what a dasher experiences.

Three implementations must agree to the centisecond: the native A* (CH-Potentials), the
native Dijkstra, and the pure-Python Dijkstra. On tiny graphs all three are checked against
brute force (every simple path, each evaluated arc by arc), which uses no search at all.
On Madison, a route planned with perfect foresight arrives exactly when it was predicted to.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest

from dispatch_sim.geo.road import RoadGraph, native
from dispatch_sim.geo.road.graph import UnreachableError
from dispatch_sim.traffic import synthetic_profile, synthetic_schedule, td
from dispatch_sim.travel import TrafficTravelModel
from tests.integration.test_turn_restrictions import _random_graph

pytestmark = pytest.mark.skipif(not native.available(), reason="needs the native routing core")


def _random_metric(
    graph: RoadGraph, rng: np.random.Generator, epochs: int = 6, closed: int = 0
) -> td.TimeDependentMetric:
    """Arc times that swing hard between short epochs, so routes cross many boundaries."""
    free = np.asarray(graph.free_flow).astype(np.int64)
    m = len(free)
    factors = rng.choice([1.0, 1.5, 3.0, 6.0], size=(epochs, m))
    lengths = rng.integers(60, 400, epochs)
    shut = np.zeros(m, dtype=bool)
    shut[rng.choice(m, closed, replace=False)] = True
    return td.TimeDependentMetric(
        label="random",
        starts=np.concatenate(([0], np.cumsum(lengths)[:-1])).astype(np.int64),
        times=np.ceil(free * factors).astype(np.uint32),
        closed=shut,
    )


def test_native_exit_matches_python() -> None:
    rng = np.random.default_rng(0)
    one_arc = native.native_graph(
        np.array([0, 1, 1], dtype=np.int64), np.array([1], dtype=np.int32), np.ones(1, np.uint32)
    )
    for _ in range(200):
        epochs = int(rng.integers(1, 6))
        starts = np.concatenate(([0], np.cumsum(rng.integers(1, 1000, epochs - 1)))).astype(
            np.int64
        )
        # Times up to the uint32 maximum: the native code must not overflow multiplying them.
        times = rng.integers(1, 2**32 - 2, epochs, dtype=np.int64)
        if rng.random() < 0.5:
            times = rng.integers(1, 2000, epochs, dtype=np.int64)
        router = native.module().TDRouter(one_arc)
        router.set_metric(starts, times.astype(np.uint32), np.zeros(1, dtype=np.uint8))
        arc_times = [int(x) for x in times]
        for t in rng.integers(0, int(starts[-1]) + 2000, 5).tolist():
            want = td.exit_time(t, td.epoch_of(t, starts), starts, arc_times.__getitem__)
            assert router.exit(t, 0) == want


def _brute_force(
    graph: RoadGraph, metric: td.TimeDependentMetric, source: int, target: int, depart: int
) -> int | None:
    routing = graph.routing
    start, goal = source, graph.target_node(target)
    times = td.routing_times(graph, metric)
    closed = np.zeros(len(routing.origin), dtype=bool)
    real = routing.origin >= 0
    closed[real] = metric.closed[routing.origin[real]]
    best: int | None = None

    def exit_of(t: int, a: int) -> int:
        return td.exit_time(
            t, td.epoch_of(t, metric.starts), metric.starts, lambda e: int(times[e, a])
        )

    def walk(v: int, t: int, seen: frozenset[int]) -> None:
        nonlocal best
        if v == goal:
            best = t if best is None else min(best, t)
            return
        for a in range(int(routing.indptr[v]), int(routing.indptr[v + 1])):
            w = int(routing.heads[a])
            if not closed[a] and w not in seen:
                walk(w, exit_of(t, a), seen | {w})

    walk(start, depart, frozenset({start}))
    return best


@pytest.mark.parametrize("seed", range(6))
def test_every_router_matches_brute_force_on_tiny_graphs(tmp_path: Path, seed: int) -> None:
    graph = RoadGraph(_random_graph(tmp_path, seed, side=3), router="scipy", metric="time")
    rng = np.random.default_rng(seed)
    router = td.Router(graph)
    for closed in (0, 2):
        metric = _random_metric(graph, rng, closed=closed)
        router.use(metric)
        for s, t in itertools.product(range(len(graph)), repeat=2):
            if s == t:
                continue
            depart = int(rng.integers(0, int(metric.starts[-1]) + 300))
            want = _brute_force(graph, metric, s, t, depart)
            if want is None:
                with pytest.raises(UnreachableError):
                    router.route(s, t, depart)
                continue
            for algorithm in ("astar", "dijkstra"):
                arrive, arcs = router.route(s, t, depart, algorithm=algorithm)
                assert arrive == want, (s, t, depart, algorithm)
                assert metric.arrival(arcs, depart) == want
                assert not metric.closed[arcs].any()
            assert td.earliest_arrival(graph, metric, s, t, depart)[0] == want


@pytest.mark.parametrize("seed", range(4))
def test_native_and_python_agree_on_larger_graphs(tmp_path: Path, seed: int) -> None:
    graph = RoadGraph(_random_graph(tmp_path, seed, side=12), metric="time")
    rng = np.random.default_rng(10 + seed)
    router = td.Router(graph)
    metric = _random_metric(graph, rng, epochs=10, closed=3)
    router.use(metric)
    sources = rng.integers(0, len(graph), 40)
    targets = rng.integers(0, len(graph), 40)
    departs = rng.integers(0, int(metric.starts[-1]), 40)
    for s, t, d in zip(sources.tolist(), targets.tolist(), departs.tolist(), strict=True):
        try:
            want = td.earliest_arrival(graph, metric, s, t, d)[0]
        except UnreachableError:
            continue
        a_star, arcs = router.route(s, t, d)
        assert a_star == want == router.route(s, t, d, algorithm="dijkstra")[0]
        assert metric.arrival(arcs, d) == want
    # One-to-many agrees with one query per target.
    s, d = int(sources[0]), int(departs[0])
    many = router.arrivals(s, d, targets)
    for t, got in zip(targets.tolist(), many.tolist(), strict=True):
        try:
            assert got == router.route(s, t, d)[0]
        except UnreachableError:
            assert got == -1
    # A* settles no more than Dijkstra, query by query.
    _, _, astar = router.time_queries(sources, targets, departs, "astar")
    _, _, dijkstra = router.time_queries(sources, targets, departs, "dijkstra")
    assert (astar <= dijkstra).all()


@pytest.mark.skipif("madison" not in RoadGraph.available(), reason="no graph")
def test_perfect_foresight_arrives_exactly_when_predicted() -> None:
    """Plan with the oracle on Madison, drive under the schedule: same centisecond. And no
    other forecast's route, driven the same way, ever arrives earlier."""
    graph = RoadGraph.for_city("madison", metric="time")
    day = synthetic_schedule(
        graph,
        seed=101,
        city_seed=7,
        closures_per_hour=0,
        duration_s=3 * 3600,
        start_hour=15.0,
        epoch_s=300,
    )
    profile = synthetic_profile(
        graph,
        city_seed=7,
        day_seeds=[1, 2, 3, 4],
        duration_s=3 * 3600,
        start_hour=15.0,
        epoch_s=300,
    )
    free = np.asarray(graph.free_flow)
    travel = TrafficTravelModel(graph=graph, schedule=day)
    router = td.Router(graph)
    rng = np.random.default_rng(3)
    for _ in range(25):
        s, t = (int(v) for v in rng.integers(0, len(graph), 2))
        now = float(rng.uniform(0, 2.5 * 3600))
        depart = td.to_cs(now)
        realized = {}
        for metric in (
            td.oracle(day, free, now),
            td.snapshot(day, free, now),
            td.profiled(day, profile, free, now),
            td.blended(day, profile, free, now),
        ):
            router.use(metric)
            predicted, arcs = router.route(s, t, depart)
            realized[metric.label] = round(travel.drive(arcs, now).until * td.CS)
            if metric.label == "oracle":
                assert realized["oracle"] == predicted
        assert realized["oracle"] == min(realized.values())


def _latest_entry(
    metric: td.TimeDependentMetric, times: np.ndarray, arc: int, deadline: int
) -> int:
    """The latest entry into ``arc`` that leaves by ``deadline``, by bisection on the Python
    exit time (independent of the native inverse)."""

    def exit_of(t: int) -> int:
        return td.exit_time(
            t, td.epoch_of(t, metric.starts), metric.starts, lambda e: int(times[e, arc])
        )

    if int(times[:, arc].max()) == 0:
        return deadline
    lo, hi = deadline - 10**7, deadline
    while lo < hi:
        mid = lo + (hi - lo + 1) // 2
        lo, hi = (mid, hi) if exit_of(mid) <= deadline else (lo, mid - 1)
    return lo


def _brute_force_latest(
    graph: RoadGraph, metric: td.TimeDependentMetric, source: int, target: int, deadline: int
) -> int | None:
    """Every simple path, each arc's inverse applied from the deadline backwards."""
    routing = graph.routing
    start, goal = source, graph.target_node(target)
    times = td.routing_times(graph, metric)
    closed = np.zeros(len(routing.origin), dtype=bool)
    real = routing.origin >= 0
    closed[real] = metric.closed[routing.origin[real]]
    best: int | None = None

    def walk(v: int, path: list[int], seen: frozenset[int]) -> None:
        nonlocal best
        if v == goal:
            t = deadline
            for a in reversed(path):
                t = _latest_entry(metric, times, a, t)
            best = t if best is None else max(best, t)
            return
        for a in range(int(routing.indptr[v]), int(routing.indptr[v + 1])):
            w = int(routing.heads[a])
            if not closed[a] and w not in seen:
                walk(w, [*path, a], seen | {w})

    walk(start, [], frozenset({start}))
    return best


@pytest.mark.parametrize("seed", range(4))
def test_arrive_by_matches_brute_force_on_tiny_graphs(tmp_path: Path, seed: int) -> None:
    graph = RoadGraph(_random_graph(tmp_path, seed, side=3), router="scipy", metric="time")
    rng = np.random.default_rng(100 + seed)
    router = td.Router(graph)
    metric = _random_metric(graph, rng, closed=2)
    router.use(metric)
    for s, t in itertools.product(range(len(graph)), repeat=2):
        if s == t:
            continue
        deadline = int(rng.integers(500, int(metric.starts[-1]) + 3000))
        want = _brute_force_latest(graph, metric, s, t, deadline)
        if want is None:
            with pytest.raises(UnreachableError):
                router.latest_departure(s, t, deadline)
            continue
        for algorithm in ("astar", "dijkstra"):
            leave, arcs = router.latest_departure(s, t, deadline, algorithm=algorithm)
            assert leave == want, (s, t, deadline, algorithm)
            assert metric.arrival(arcs, leave) <= deadline
