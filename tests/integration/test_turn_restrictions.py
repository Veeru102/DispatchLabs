"""Routing under turn restrictions, against an oracle that shares none of its code.

The oracle searches *roads*, not junctions: a line graph whose nodes are arcs and whose edges
are the turns allowed between them, by plain Dijkstra. The router searches the expanded
junction graph of :mod:`dispatch_sim.geo.road.turns`. The two must agree on every distance,
with every router and both metrics, before and after closures; and no route either produces
may make a forbidden turn.

Via-way restrictions (forbidden sequences of three or more roads) get a second oracle,
exhaustive and slow: Dijkstra over the last few roads driven, wide enough to see any
forbidden sequence, on small random graphs.
"""

from __future__ import annotations

import heapq
import itertools
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from dispatch_sim.geo.road import RoadGraph, native, turns
from dispatch_sim.geo.road.build import FORMAT_VERSION
from dispatch_sim.geo.road.graph import CLOSED
from dispatch_sim.models import Location
from dispatch_sim.traffic.schedule import strongly_connected_without

ROUTERS = ["scipy"] + (["ch", "ch-fields", "ch-adaptive"] if native.available() else [])


def _random_graph(directory: Path, seed: int, side: int = 7, via: bool = False) -> Path:
    """A jittered grid: mostly two-way streets, some one-way, a few parallel arcs, weights
    drawn from a handful of values so ties are common. Strongly connected."""
    rng = np.random.default_rng(seed)
    n = side * side
    lat = 43.0 + (np.arange(n) // side) * 0.002 + rng.uniform(-3e-4, 3e-4, n)
    lon = -89.0 + (np.arange(n) % side) * 0.002 + rng.uniform(-3e-4, 3e-4, n)
    arcs: list[tuple[int, int]] = []
    for v in range(n):
        r, c = divmod(v, side)
        for w in ([v + 1] if c + 1 < side else []) + ([v + side] if r + 1 < side else []):
            kind = rng.random()
            if kind < 0.75 or r in (0, side - 1) or c in (0, side - 1):  # two-way rim
                arcs += [(v, w), (w, v)]
            elif kind < 0.9:
                arcs.append((v, w) if rng.random() < 0.5 else (w, v))
        if rng.random() < 0.1 and arcs:
            arcs.append(arcs[-1])  # a parallel arc
    arcs.sort()
    tails = np.array([a for a, _ in arcs])
    heads = np.array([b for _, b in arcs])
    indptr = np.concatenate(([0], np.cumsum(np.bincount(tails, minlength=n))))
    weight = rng.choice([150, 200, 250, 300, 400], len(arcs)).astype(np.uint32)
    geom_lat = np.stack([lat[tails], lat[heads]], 1).ravel().astype(np.float32)
    geom_lon = np.stack([lon[tails], lon[heads]], 1).ravel().astype(np.float32)
    path = directory / f"rand{seed}.roadgraph.npz"
    np.savez(
        path,
        lat=lat.astype(np.float32),
        lon=lon.astype(np.float32),
        indptr=indptr.astype(np.int64),
        indices=heads.astype(np.int32),
        weight_cm=weight,
        duration_cs=rng.choice([100, 150, 200], len(arcs)).astype(np.uint32),
        geom_lat=geom_lat,
        geom_lon=geom_lon,
        geom_offsets=np.arange(0, 2 * len(arcs) + 1, 2, dtype=np.int64),
        meta=np.array(["rand", "", "", "", "", str(FORMAT_VERSION)]),
    )
    plain = RoadGraph(path, router="scipy", turn_restrictions=False)
    assert strongly_connected_without(plain, np.empty(0, dtype=np.int64))
    # Restrictions: random forbidden turns, plus an only-turn at a few junctions.
    pairs: set[tuple[int, int]] = set()
    out_of = [range(int(indptr[v]), int(indptr[v + 1])) for v in range(n)]
    for a in rng.choice(len(arcs), len(arcs) // 3, replace=False).tolist():
        choices = list(out_of[int(heads[a])])
        if rng.random() < 0.2:
            keep = int(rng.choice(choices))
            pairs.update((a, b) for b in choices if b != keep)
        else:
            pairs.add((a, int(rng.choice(choices))))
    sequences: set[tuple[int, ...]] = set()
    if via:  # random walks of three or four roads, some as "only" restrictions
        for a in rng.choice(len(arcs), len(arcs) // 6, replace=False).tolist():
            walk = [a]
            for _ in range(int(rng.integers(1, 3))):
                walk.append(int(rng.choice(list(out_of[int(heads[walk[-1]])]))))
            choices = list(out_of[int(heads[walk[-1]])])
            if rng.random() < 0.3:
                keep = int(rng.choice(choices))
                sequences.update((*walk, b) for b in choices if b != keep)
            else:
                sequences.add((*walk, int(rng.choice(choices))))
    restrictions, _ = turns.connected(
        indptr, heads, turns.TurnRestrictions.from_pairs(sorted(pairs), sequences=sequences)
    )
    turns.save(turns.turns_path(path), restrictions, indptr, heads)
    return path


def _oracle(graph: RoadGraph, weights: np.ndarray, sources: list[int]) -> np.ndarray:
    """Centimetres (or centiseconds) from each source junction to every junction, turning
    only where allowed, by Dijkstra over roads. ``inf`` where unreachable."""
    assert graph.turn_restrictions is not None
    heads, offsets = graph.arc_heads(), graph.arc_offsets()
    m, n = len(heads), len(graph)
    forbidden = set(
        zip(
            graph.turn_restrictions.from_arc.tolist(),
            graph.turn_restrictions.to_arc.tolist(),
            strict=True,
        )
    )
    open_ = weights != CLOSED
    rows, cols, data = [], [], []
    for a in range(m):  # road a, then road b: costs b
        if not open_[a]:
            continue
        for b in range(int(offsets[heads[a]]), int(offsets[heads[a] + 1])):
            if open_[b] and (a, b) not in forbidden:
                rows.append(a)
                cols.append(b)
                data.append(float(weights[b]))
    line = csr_matrix((data, (rows, cols)), shape=(m, m))
    out = np.full((len(sources), n), np.inf)
    for i, s in enumerate(sources):
        starts = [a for a in range(int(offsets[s]), int(offsets[s + 1])) if open_[a]]
        field = np.full(m, np.inf)
        if starts:
            d = np.atleast_2d(dijkstra(line, directed=True, indices=starts))
            field = np.min(d + weights[starts].astype(np.float64)[:, None], axis=0)
        reach = np.full(n, np.inf)
        np.minimum.at(reach, heads, field)
        reach[s] = 0.0
        out[i] = reach
    return out


def _forbidden(graph: RoadGraph) -> set[tuple[int, ...]]:
    """Every forbidden pair and sequence."""
    r = graph.turn_restrictions
    assert r is not None
    out: set[tuple[int, ...]] = set(zip(r.from_arc.tolist(), r.to_arc.tolist(), strict=True))
    out.update(r.sequences)
    return out


def _assert_legal(graph: RoadGraph, arcs: np.ndarray, source: int, target: int) -> None:
    tails, heads = graph.arc_tails(), graph.arc_heads()
    forbidden = _forbidden(graph)
    longest = max(map(len, forbidden))
    route = arcs.tolist()
    assert int(tails[route[0]]) == source and int(heads[route[-1]]) == target
    for i, (a, b) in enumerate(itertools.pairwise(route)):
        assert heads[a] == tails[b], "the route is not connected"
        for k in range(2, min(i + 2, longest) + 1):
            window = tuple(route[i + 2 - k : i + 2])
            assert window not in forbidden, f"forbidden sequence {window}"


def _window_oracle(graph: RoadGraph, weights: np.ndarray, sources: list[int]) -> np.ndarray:
    """Like :func:`_oracle`, for forbidden sequences too: Dijkstra over the last ``k - 1``
    roads driven (``k`` the longest forbidden sequence), so every sequence a route could
    complete is in view. Exhaustive; small graphs only."""
    heads, offsets = graph.arc_heads(), graph.arc_offsets()
    forbidden = _forbidden(graph)
    keep = max(map(len, forbidden)) - 1
    out = np.full((len(sources), len(graph)), np.inf)
    for i, s in enumerate(sources):
        best: dict[tuple[int, ...], float] = {}
        heap: list[tuple[float, tuple[int, ...]]] = [
            (float(weights[a]), (a,))
            for a in range(int(offsets[s]), int(offsets[s + 1]))
            if weights[a] != CLOSED
        ]
        heapq.heapify(heap)
        out[i, s] = 0.0
        while heap:
            d, window = heapq.heappop(heap)
            if window in best:
                continue
            best[window] = d
            v = int(heads[window[-1]])
            out[i, v] = min(out[i, v], d)
            for b in range(int(offsets[v]), int(offsets[v + 1])):
                driven = (*window, b)
                if weights[b] == CLOSED or any(
                    driven[-k:] in forbidden for k in range(2, len(driven) + 1)
                ):
                    continue
                nxt = driven[-keep:]
                if nxt not in best:
                    heapq.heappush(heap, (d + float(weights[b]), nxt))
    return out


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("router", ROUTERS)
def test_every_router_agrees_with_the_road_level_oracle(
    tmp_path: Path, seed: int, router: str
) -> None:
    graph = RoadGraph(_random_graph(tmp_path, seed), router=router)
    assert graph.routing.expanded
    rng = np.random.default_rng(seed)
    sources = rng.integers(0, len(graph), 8).tolist()
    truth = _oracle(graph, np.asarray(graph.weights), sources)
    places = [graph.location_of(v) for v in range(len(graph))]
    for i, s in enumerate(sources):
        targets = rng.integers(0, len(graph), 12).tolist()
        want = truth[i, targets] / 100
        got = [graph.distance(places[s], places[t]) for t in targets]
        assert got == want.tolist()
        matrix = graph.distance_matrix([places[s]], [places[t] for t in targets])[0]
        assert matrix.tolist() == want.tolist()
        for t in targets:
            assert graph.distances_to(places[t], [places[s]]) == [truth[i, t] / 100]
            cost, arcs = graph.route_edges(s, t)
            assert cost == truth[i, t] / 100
            if s != t:
                _assert_legal(graph, arcs, s, t)
                assert int(np.asarray(graph.weights)[arcs].astype(np.int64).sum()) == truth[i, t]


@pytest.mark.parametrize("seed", range(4))
def test_closures_and_slowdowns_keep_the_customizable_router_exact(
    tmp_path: Path, seed: int
) -> None:
    graph = RoadGraph(_random_graph(tmp_path, seed), metric="time")
    rng = np.random.default_rng(100 + seed)
    for _ in range(3):
        weights = np.asarray(graph.free_flow).copy()
        slow = rng.choice(len(weights), len(weights) // 4, replace=False)
        weights[slow] = weights[slow] * rng.integers(2, 5, len(slow))
        closed = [a for a in rng.choice(len(weights), 12, replace=False).tolist()]
        closed = [
            a for a in closed if strongly_connected_without(graph, np.array([a], dtype=np.int64))
        ][:4]
        if closed and strongly_connected_without(graph, np.array(closed)):
            weights[closed] = CLOSED
        graph.set_weights(weights)
        sources = rng.integers(0, len(graph), 5).tolist()
        truth = _oracle(graph, weights, sources)
        for i, s in enumerate(sources):
            for t in rng.integers(0, len(graph), 10).tolist():
                cost, arcs = graph.route_edges(s, t)
                assert cost == truth[i, t] / 100
                if s != t:
                    _assert_legal(graph, arcs, s, t)
                    assert not np.isin(arcs, np.flatnonzero(weights == CLOSED)).any()


@pytest.mark.skipif(not native.available(), reason="needs the native routing core")
@pytest.mark.parametrize("seed", range(4))
def test_both_knn_indexes_rank_by_the_restricted_distance(tmp_path: Path, seed: int) -> None:
    graph = RoadGraph(_random_graph(tmp_path, seed))
    dn = native.module()
    rng = np.random.default_rng(seed)
    objects = rng.choice(len(graph), 15, replace=False).astype(np.uint32)
    truth = _oracle(graph, np.asarray(graph.weights), objects.tolist())  # object -> junction
    for index in (
        dn.NetworkExpansionKNN(graph.native_graph()),
        dn.BucketKNN(graph.hierarchy_object()),
    ):
        index.add_many(objects)
        for q in rng.integers(0, len(graph), 10).tolist():
            nodes, cms = index.nearest(graph.target_node(q), 4, np.empty(0, dtype=np.uint32))
            # Everyone at or within the 4th distance, ties included: the indexes' contract.
            kth = sorted(truth[:, q].tolist())[3]
            got = dict(zip(np.asarray(nodes).tolist(), np.asarray(cms).tolist(), strict=True))
            assert got == {
                int(v): int(truth[i, q])
                for i, v in enumerate(objects.tolist())
                if truth[i, q] <= kth
            }


@pytest.mark.parametrize("seed", range(4))
def test_a_dasher_passing_through_obeys_the_road_it_arrived_on(tmp_path: Path, seed: int) -> None:
    """Rerouting mid-leg starts from the copy of the junction reached along that road."""
    graph = RoadGraph(_random_graph(tmp_path, seed), router="scipy")
    assert graph.turn_restrictions is not None
    restricted = np.unique(graph.turn_restrictions.from_arc)
    heads = graph.arc_heads()
    rng = np.random.default_rng(seed)
    forbidden = set(
        zip(
            graph.turn_restrictions.from_arc.tolist(),
            graph.turn_restrictions.to_arc.tolist(),
            strict=True,
        )
    )
    for a in rng.choice(restricted, min(10, len(restricted)), replace=False).tolist():
        v = int(heads[a])
        for t in rng.integers(0, len(graph), 5).tolist():
            if t == v:
                continue
            try:
                cost, arcs = graph.route_edges(v, t, arrived_by=a)
            except Exception:
                continue  # every allowed turn leads nowhere useful: the engine turns round
            assert (a, int(arcs[0])) not in forbidden
            _assert_legal(graph, arcs, v, t)
            assert cost >= graph.route_edges(v, t)[0]  # never better than a free start


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("router", ROUTERS)
def test_via_way_restrictions_agree_with_the_exhaustive_oracle(
    tmp_path: Path, seed: int, router: str
) -> None:
    graph = RoadGraph(_random_graph(tmp_path, seed, via=True), router=router)
    assert graph.turn_restrictions is not None and graph.turn_restrictions.sequences
    rng = np.random.default_rng(seed)
    sources = rng.integers(0, len(graph), 8).tolist()
    weights = np.asarray(graph.weights)
    truth = _window_oracle(graph, weights, sources)
    # The sequences must matter: pairs alone would give shorter routes somewhere.
    assert (truth > _oracle(graph, weights, sources)).any()
    places = [graph.location_of(v) for v in range(len(graph))]
    for i, s in enumerate(sources):
        targets = rng.integers(0, len(graph), 12).tolist()
        got = graph.distance_matrix([places[s]], [places[t] for t in targets])[0]
        assert got.tolist() == (truth[i, targets] / 100).tolist()
        for t in targets:
            cost, arcs = graph.route_edges(s, t)
            assert cost == truth[i, t] / 100
            if s != t:
                _assert_legal(graph, arcs, s, t)
                assert int(weights[arcs].astype(np.int64).sum()) == truth[i, t]


@pytest.mark.parametrize("seed", range(3))
def test_via_way_restrictions_survive_closures(tmp_path: Path, seed: int) -> None:
    graph = RoadGraph(_random_graph(tmp_path, seed, via=True), router="ch", customizable=True)
    rng = np.random.default_rng(100 + seed)
    weights = np.array(graph.weights)
    for _ in range(3):
        changed = rng.choice(len(weights), 6, replace=False)
        trial = weights.copy()
        trial[changed[:2]] = CLOSED
        trial[changed[2:]] *= 3
        if not strongly_connected_without(graph, np.flatnonzero(trial == CLOSED)):
            continue
        weights = trial
        graph.set_weights(weights)
        sources = rng.integers(0, len(graph), 5).tolist()
        truth = _window_oracle(graph, weights, sources)
        for i, s in enumerate(sources):
            for t in rng.integers(0, len(graph), 10).tolist():
                assert graph.route_edges(s, t)[0] == truth[i, t] / 100


def test_a_sequence_that_is_not_a_path_is_refused() -> None:
    indptr = np.array([0, 1, 2, 3])
    heads = np.array([1, 2, 0])  # a triangle 0 -> 1 -> 2 -> 0
    with pytest.raises(ValueError, match="not a path"):
        turns.expand(indptr, heads, turns.TurnRestrictions.from_pairs([], sequences=[(0, 2, 1)]))
    ok = turns.expand(indptr, heads, turns.TurnRestrictions.from_pairs([], sequences=[(0, 1, 2)]))
    assert ok.expanded


def test_sequences_round_trip_through_the_file(tmp_path: Path) -> None:
    path = _random_graph(tmp_path, 3, via=True)
    plain = RoadGraph(path, turn_restrictions=False)
    saved = turns.load(turns.turns_path(path), plain.arc_offsets(), plain.arc_heads())
    assert saved.sequences
    copy = tmp_path / "copy.turns.npz"
    turns.save(copy, saved, plain.arc_offsets(), plain.arc_heads())
    again = turns.load(copy, plain.arc_offsets(), plain.arc_heads())
    assert again.sequences == saved.sequences
    assert np.array_equal(again.from_arc, saved.from_arc)


def test_restrictions_that_would_strand_a_junction_are_dropped() -> None:
    """A dead end reached by one road: forbidding the U-turn there would trap every route."""
    # 0 <-> 1 <-> 2, 1 <-> 3 (3 is a dead end)
    arcs = [(0, 1), (1, 0), (1, 2), (1, 3), (2, 1), (3, 1)]
    indptr = np.array([0, 1, 4, 5, 6])
    heads = np.array([b for _, b in arcs])
    into_dead_end, out_of_dead_end = 3, 5
    trap = turns.TurnRestrictions.from_pairs([(into_dead_end, out_of_dead_end)])
    assert len(turns.stranded(turns.expand(indptr, heads, trap)))
    kept, dropped = turns.connected(indptr, heads, trap)
    assert dropped == 1 and not len(kept)
    fine = turns.TurnRestrictions.from_pairs([(0, 3)])  # from 0, no right into the dead end
    assert turns.connected(indptr, heads, fine) == (fine, 0)


def test_a_restrictions_file_for_another_graph_is_refused(tmp_path: Path) -> None:
    path = _random_graph(tmp_path, 0)
    other = _random_graph(tmp_path, 1)
    turns.turns_path(other).replace(turns.turns_path(path))
    with pytest.raises(ValueError, match="different graph"):
        RoadGraph(path)
    assert not RoadGraph(path, turn_restrictions=False).routing.expanded


@pytest.mark.skipif("madison" not in RoadGraph.available(), reason="no graph")
def test_madison_routes_obey_every_restriction() -> None:
    graph = RoadGraph.for_city("madison")
    if graph.turn_restrictions is None:
        pytest.skip("no turn restrictions built for madison")
    rng = np.random.default_rng(5)
    sources = rng.integers(0, len(graph), 6).tolist()
    # Pairs only: exact without via-way sequences, a lower bound with them.
    pairs_only = _oracle(graph, np.asarray(graph.weights), sources)
    equal = total = 0
    for i, s in enumerate(sources):
        for t in rng.integers(0, len(graph), 40).tolist():
            cost, arcs = graph.route_edges(s, t)
            assert cost >= pairs_only[i, t] / 100
            equal += cost == pairs_only[i, t] / 100
            total += 1
            if s != t:
                _assert_legal(graph, arcs, s, t)
    if not graph.turn_restrictions.sequences:
        assert equal == total
    else:
        assert equal >= 0.9 * total
    assert math.isfinite(graph.distance(Location(43.07, -89.40), Location(43.08, -89.38)))
