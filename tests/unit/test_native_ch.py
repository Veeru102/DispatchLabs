"""The native contraction hierarchy, checked against scipy: an independent implementation.

``native/tests/check_ch.cpp`` cross-checks the C++ against its own Dijkstra under the
sanitizers; these tests check the Python-facing package against scipy, on hand-made graphs
that are hard for a hierarchy and on the real Madison graph.
"""

from __future__ import annotations

import hashlib
import itertools

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

dn = pytest.importorskip("dispatch_native")


def _graph(n: int, arcs: list[tuple[int, int, int]]) -> tuple[object, csr_matrix]:
    """A native graph and the matching scipy matrix (parallel arcs: scipy keeps the min)."""
    arcs = sorted(arcs)
    indptr = np.zeros(n + 1, dtype=np.int64)
    for u, _, _ in arcs:
        indptr[u + 1] += 1
    indptr = np.cumsum(indptr)
    heads = np.array([v for _, v, _ in arcs], dtype=np.int32)
    weights = np.array([w for _, _, w in arcs], dtype=np.uint32)
    best: dict[tuple[int, int], int] = {}
    for u, v, w in arcs:
        if u != v:
            best[(u, v)] = min(w, best.get((u, v), w))
    # scipy treats an explicit 0 as "no arc", so weights here are always >= 1.
    rows = [u for u, _ in best]
    cols = [v for _, v in best]
    matrix = csr_matrix((list(best.values()), (rows, cols)), shape=(n, n), dtype=np.float64)
    return dn.Graph(indptr, heads, weights), matrix


def _random_arcs(
    rng: np.random.Generator, n: int, m: int, max_w: int
) -> list[tuple[int, int, int]]:
    return [
        (int(rng.integers(n)), int(rng.integers(n)), int(rng.integers(1, max_w + 1)))
        for _ in range(m)
    ]


def _truth(matrix: csr_matrix) -> np.ndarray:
    d = dijkstra(matrix, directed=True)
    return np.where(np.isfinite(d), d, -1).astype(np.int64)


@pytest.mark.parametrize("seed", range(12))
def test_every_query_matches_scipy_on_hostile_random_graphs(seed: int) -> None:
    """Few distinct weights (ties everywhere), parallel arcs, self-loops, one-way arcs,
    several components. Every pair, every query type."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 40))
    arcs = _random_arcs(rng, n, int(rng.integers(0, 4 * n)), max_w=3 if seed % 2 else 500)
    graph, matrix = _graph(n, arcs)
    truth = _truth(matrix)
    ch = dn.ContractionHierarchy.build(graph, witness_settle_limit=[0, 3, 500][seed % 3])
    query = dn.CHQuery(ch)

    for s in range(n):
        for t in range(n):
            assert query.distance(s, t) == truth[s, t]
            cm, path = query.path(s, t)
            assert cm == truth[s, t]
            if cm < 0:
                assert len(path) == 0
                continue
            assert path[0] == s and path[-1] == t
            assert sum(matrix[int(a), int(b)] for a, b in itertools.pairwise(path)) == cm

    nodes = np.arange(n, dtype=np.uint32)
    assert np.array_equal(query.distance_table(nodes, nodes), truth)
    unreachable = dn.UNREACHABLE_U32
    for t in range(n):
        field = query.distances_to_all(t).astype(np.int64)
        assert np.array_equal(np.where(field == unreachable, -1, field), truth[:, t])
        field = query.distances_from_all(t).astype(np.int64)
        assert np.array_equal(np.where(field == unreachable, -1, field), truth[t, :])


def test_distance_table_handles_repeats_and_empty_sides() -> None:
    rng = np.random.default_rng(3)
    graph, matrix = _graph(30, _random_arcs(rng, 30, 90, 50))
    truth = _truth(matrix)
    query = dn.CHQuery(dn.ContractionHierarchy.build(graph))
    sources = np.array([4, 4, 0, 29], dtype=np.uint32)
    targets = np.array([7, 4, 7, 7, 1], dtype=np.uint32)
    assert np.array_equal(query.distance_table(sources, targets), truth[np.ix_(sources, targets)])
    assert query.distance_table(sources, np.array([], dtype=np.uint32)).shape == (4, 0)
    assert query.distance_table(np.array([], dtype=np.uint32), targets).shape == (0, 5)


def test_out_of_range_ids_and_malformed_graphs_are_refused() -> None:
    graph, _ = _graph(3, [(0, 1, 1), (1, 2, 1)])
    query = dn.CHQuery(dn.ContractionHierarchy.build(graph))
    with pytest.raises(IndexError):
        query.distance(0, 3)
    with pytest.raises(IndexError):
        query.path(3, 0)
    with pytest.raises(IndexError):
        query.distance_table(np.array([0], dtype=np.uint32), np.array([9], dtype=np.uint32))
    with pytest.raises(ValueError):  # offsets past the arc array
        dn.Graph(
            np.array([0, 5], dtype=np.int64),
            np.array([0], dtype=np.int32),
            np.array([1], dtype=np.uint32),
        )
    with pytest.raises(ValueError):  # head out of range
        dn.Graph(
            np.array([0, 1], dtype=np.int64),
            np.array([7], dtype=np.int32),
            np.array([1], dtype=np.uint32),
        )


# -- on the real graph ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def madison() -> tuple[object, object, csr_matrix]:
    blob = np.load("data/madison.roadgraph.npz")
    graph = dn.Graph(
        blob["indptr"].astype(np.int64),
        blob["indices"].astype(np.int32),
        blob["weight_cm"].astype(np.uint32),
    )
    n = len(blob["lat"])
    tails = np.repeat(np.arange(n), np.diff(blob["indptr"]))
    _, matrix = _graph(
        n,
        list(
            zip(tails.tolist(), blob["indices"].tolist(), blob["weight_cm"].tolist(), strict=True)
        ),
    )
    return graph, dn.ContractionHierarchy.build(graph), matrix


def test_madison_queries_match_scipy_exactly(madison: tuple[object, object, csr_matrix]) -> None:
    graph, ch, matrix = madison
    query = dn.CHQuery(ch)
    rng = np.random.default_rng(11)
    n = graph.node_count
    targets = rng.integers(0, n, 12)
    fields = dijkstra(matrix.T.tocsr(), directed=True, indices=targets).astype(np.int64)
    sources = rng.integers(0, n, 60)
    for j, t in enumerate(targets.tolist()):
        assert np.array_equal(query.distances_to_all(t).astype(np.int64), fields[j])
        for s in sources.tolist():
            assert query.distance(s, t) == fields[j, s]
            cm, path = query.path(s, t)
            assert cm == fields[j, s]
            # Every step is a real arc, and the arcs (the cheapest of any parallel ones, which
            # _graph keeps) add up to the distance.
            assert sum(matrix[int(a), int(b)] for a, b in itertools.pairwise(path)) == cm
    table = query.distance_table(sources.astype(np.uint32), targets.astype(np.uint32))
    assert np.array_equal(table, fields[:, sources].T)


def test_timed_batch_returns_the_same_answers(madison: tuple[object, object, csr_matrix]) -> None:
    graph, ch, _ = madison
    query = dn.CHQuery(ch)
    rng = np.random.default_rng(5)
    s = rng.integers(0, graph.node_count, 200).astype(np.uint32)
    t = rng.integers(0, graph.node_count, 200).astype(np.uint32)
    dist, ns = query.time_distances(s, t)
    assert [query.distance(int(a), int(b)) for a, b in zip(s, t, strict=True)] == list(dist)
    assert len(ns) == 200 and (np.asarray(ns) > 0).all()
    dijkstra_dist, _ = dn.Dijkstra(graph).time_distances(s, t)
    assert np.array_equal(dist, dijkstra_dist)


def test_build_is_deterministic_and_round_trips_through_a_file(
    madison: tuple[object, object, csr_matrix], tmp_path: object
) -> None:
    graph, ch, _ = madison
    first, second = tmp_path / "a.ch", tmp_path / "b.ch"  # type: ignore[operator]
    ch.save(str(first))
    dn.ContractionHierarchy.build(graph).save(str(second))
    assert (
        hashlib.sha256(first.read_bytes()).digest() == hashlib.sha256(second.read_bytes()).digest()
    )
    loaded = dn.ContractionHierarchy.load(str(first), graph)
    assert np.array_equal(loaded.rank, ch.rank)
    assert loaded.stats == {**ch.stats, "seconds": 0.0}


def test_a_hierarchy_is_never_loaded_against_another_graph(
    madison: tuple[object, object, csr_matrix], tmp_path: object
) -> None:
    graph, ch, _ = madison
    path = tmp_path / "m.ch"  # type: ignore[operator]
    ch.save(str(path))
    blob = np.load("data/madison.roadgraph.npz")
    weights = blob["weight_cm"].astype(np.uint32)
    weights[100] += 1
    other = dn.Graph(blob["indptr"].astype(np.int64), blob["indices"].astype(np.int32), weights)
    with pytest.raises(RuntimeError, match="different graph"):
        dn.ContractionHierarchy.load(str(path), other)
    path.write_bytes(path.read_bytes()[:1000])
    with pytest.raises(RuntimeError):
        dn.ContractionHierarchy.load(str(path), graph)


@pytest.mark.skipif(not dn.routingkit_available(), reason="built without RoutingKit")
def test_routingkit_agrees_on_every_query(madison: tuple[object, object, csr_matrix]) -> None:
    from dispatch_native._routingkit import RoutingKitCH

    graph, ch, _ = madison
    rk, ours = RoutingKitCH(graph), dn.CHQuery(ch)
    rng = np.random.default_rng(9)
    s = rng.integers(0, graph.node_count, 500).astype(np.uint32)
    t = rng.integers(0, graph.node_count, 500).astype(np.uint32)
    assert np.array_equal(rk.time_distances(s, t)[0], ours.time_distances(s, t)[0])
    assert np.array_equal(rk.distance_table(s[:20], t[:30]), ours.distance_table(s[:20], t[:30]))
