"""The customizable hierarchy, on the real Madison graph, checked against scipy.

``native/tests/check_ch.cpp`` cross-checks it against its own Dijkstra on hostile random
graphs under the sanitizers, including that a partial update is bit-identical to customizing
from scratch. These tests check the Python-facing package against an independent router
(scipy) on a real road network, with closures and changing weights.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

dn = pytest.importorskip("dispatch_native")

CLOSED = int(dn.UNREACHABLE_U32)


@pytest.fixture(scope="module")
def madison() -> dict[str, object]:
    blob = np.load("data/madison.roadgraph.npz")
    indptr = blob["indptr"].astype(np.int64)
    heads = blob["indices"].astype(np.int32)
    lat, lon = blob["lat"].astype(np.float64), blob["lon"].astype(np.float64)
    graph = dn.Graph(indptr, heads, blob["weight_cm"].astype(np.uint32))
    order, stats = dn.nested_dissection_order(
        graph, lon * np.cos(np.radians(lat.mean())), lat.copy()
    )
    return {
        "graph": graph,
        "indptr": indptr,
        "heads": heads,
        "tails": np.repeat(np.arange(len(lat)), np.diff(indptr)),
        "n": len(lat),
        "order": order,
        "stats": stats,
        "cm": blob["weight_cm"].astype(np.uint32),
        "cs": blob["duration_cs"].astype(np.uint32),
    }


def _scipy(m: dict[str, object], weights: np.ndarray) -> csr_matrix:
    """The same metric for scipy: closed arcs dropped, parallel arcs at their minimum."""
    keep = weights != CLOSED
    tails, heads = m["tails"][keep], m["heads"][keep]  # type: ignore[index]
    best: dict[tuple[int, int], int] = {}
    for u, v, w in zip(tails.tolist(), heads.tolist(), weights[keep].tolist(), strict=True):
        if u != v:
            best[(u, v)] = min(w, best.get((u, v), w))
    n = int(m["n"])  # type: ignore[call-overload]
    # scipy reads an explicit 0 as "no arc"; Madison's weights are all >= 1.
    rows, cols = zip(*best, strict=True) if best else ((), ())
    return csr_matrix((list(best.values()), (rows, cols)), shape=(n, n), dtype=np.float64)


def _agrees(m: dict[str, object], cch: object, weights: np.ndarray, seed: int) -> None:
    query = dn.CHQuery(cch.hierarchy)  # type: ignore[attr-defined]
    matrix = _scipy(m, weights)
    rng = np.random.default_rng(seed)
    n = int(m["n"])  # type: ignore[call-overload]
    targets = rng.integers(0, n, 6)
    sources = rng.integers(0, n, 40)
    fields = dijkstra(matrix.T.tocsr(), directed=True, indices=targets)
    fields = np.where(np.isfinite(fields), fields, -1).astype(np.int64)
    for j, t in enumerate(targets.tolist()):
        field = query.distances_to_all(t).astype(np.int64)
        assert np.array_equal(np.where(field == CLOSED, -1, field), fields[j])
        for s in sources.tolist():
            assert query.distance(s, t) == fields[j, s]
            cm, path = query.path(s, t)
            assert cm == fields[j, s]
            if cm >= 0:
                assert sum(matrix[int(a), int(b)] for a, b in itertools.pairwise(path)) == cm
    table = query.distance_table(sources.astype(np.uint32), targets.astype(np.uint32))
    assert np.array_equal(table, fields[:, sources].T)


def test_the_order_is_a_deterministic_permutation(madison: dict[str, object]) -> None:
    order = madison["order"]
    assert np.array_equal(np.sort(order), np.arange(madison["n"]))  # type: ignore[arg-type]
    graph = madison["graph"]
    lat = np.load("data/madison.roadgraph.npz")["lat"].astype(np.float64)
    lon = np.load("data/madison.roadgraph.npz")["lon"].astype(np.float64)
    again, _ = dn.nested_dissection_order(graph, lon * np.cos(np.radians(lat.mean())), lat)
    assert np.array_equal(again, order)
    single, _ = dn.nested_dissection_order(
        graph, lon * np.cos(np.radians(lat.mean())), lat, threads=False
    )
    assert np.array_equal(single, order)  # threads change the speed, never the order
    assert madison["stats"]["top_separator"] > 0  # type: ignore[index]


@pytest.mark.parametrize("metric", ["cm", "cs"])
def test_customized_queries_match_scipy(madison: dict[str, object], metric: str) -> None:
    cch = dn.CustomizableCH(madison["graph"], madison["order"])
    weights = madison[metric]
    cch.customize(weights)
    _agrees(madison, cch, weights, seed=1)  # type: ignore[arg-type]


def test_closures_and_slowdowns_match_scipy_after_partial_updates(
    madison: dict[str, object],
) -> None:
    cch = dn.CustomizableCH(madison["graph"], madison["order"])
    weights = np.array(madison["cs"], copy=True)
    cch.customize(weights)
    rng = np.random.default_rng(5)
    for step in range(4):
        arcs = rng.choice(len(weights), size=[3, 40, 400, 2][step], replace=False).astype(np.uint32)
        new = (weights[arcs].astype(np.uint64) * rng.integers(1, 5, len(arcs))).astype(np.uint32)
        new[rng.random(len(arcs)) < 0.2] = CLOSED  # some roads close outright
        weights[arcs] = new
        stats = cch.update(arcs, new)
        assert stats["arcs_reevaluated"] > 0 or stats["full"]
        _agrees(madison, cch, weights, seed=10 + step)
    # Reopening everything restores the free-flow answers exactly.
    cch.update(np.arange(len(weights), dtype=np.uint32), madison["cs"])
    fresh = dn.CustomizableCH(madison["graph"], madison["order"])
    fresh.customize(madison["cs"])
    q1, q2 = dn.CHQuery(cch.hierarchy), dn.CHQuery(fresh.hierarchy)
    pairs = rng.integers(0, madison["n"], (300, 2)).astype(np.uint32)  # type: ignore[call-overload]
    assert np.array_equal(
        q1.time_distances(pairs[:, 0], pairs[:, 1])[0],
        q2.time_distances(pairs[:, 0], pairs[:, 1])[0],
    )


def test_kNN_indexes_follow_the_metric(madison: dict[str, object]) -> None:
    """Expansion takes new weights in place; buckets over the customized hierarchy agree."""
    weights = np.array(madison["cs"], copy=True)
    cch = dn.CustomizableCH(madison["graph"], madison["order"])
    cch.customize(weights)
    expansion = dn.NetworkExpansionKNN(madison["graph"])
    expansion.set_weights(weights)
    rng = np.random.default_rng(3)
    objects = rng.integers(0, madison["n"], 60).astype(np.uint32)  # type: ignore[call-overload]
    expansion.add_many(objects)
    for _ in range(2):
        buckets = dn.BucketKNN(cch.hierarchy)
        buckets.add_many(objects)
        for q in rng.integers(0, madison["n"], 25).tolist():  # type: ignore[call-overload]
            a_nodes, a_dist = expansion.nearest(q, 5, np.zeros(0, np.uint32))
            b_nodes, b_dist = buckets.nearest(q, 5, np.zeros(0, np.uint32))
            assert np.array_equal(a_dist, b_dist) and np.array_equal(a_nodes, b_nodes)
        arcs = rng.choice(len(weights), size=200, replace=False).astype(np.uint32)
        weights[arcs] = CLOSED
        cch.update(arcs, weights[arcs])
        expansion.set_weights(weights)


@pytest.mark.skipif(not dn.routingkit_available(), reason="built without RoutingKit")
def test_routingkit_cch_agrees(madison: dict[str, object]) -> None:
    from dispatch_native._routingkit import RoutingKitCCH

    weights = madison["cs"]
    ours = dn.CustomizableCH(madison["graph"], madison["order"])
    ours.customize(weights)
    theirs = RoutingKitCCH(madison["graph"], madison["order"])
    theirs.customize(weights)
    rng = np.random.default_rng(9)
    pairs = rng.integers(0, madison["n"], (2000, 2)).astype(np.uint32)  # type: ignore[call-overload]
    a, _ = dn.CHQuery(ours.hierarchy).time_distances(pairs[:, 0], pairs[:, 1])
    b, _ = theirs.time_distances(pairs[:, 0], pairs[:, 1])
    assert np.array_equal(a, b)
    assert ours.arc_count == theirs.arc_count  # same order, same chordal completion


@pytest.mark.skipif(not dn.routingkit_available(), reason="built without RoutingKit")
def test_routingkit_cch_honours_closures(madison: dict[str, object]) -> None:
    """Our closed marker is above RoutingKit's infinity; the binding must clamp it, or
    RoutingKit's sums overflow and it routes straight through the closure."""
    from dispatch_native._routingkit import RoutingKitCCH

    weights = np.array(madison["cs"], copy=True)
    rng = np.random.default_rng(4)
    closed = rng.choice(len(weights), 300, replace=False)
    weights[closed] = dn.UNREACHABLE_U32
    ours = dn.CustomizableCH(madison["graph"], madison["order"])
    ours.customize(weights)
    theirs = RoutingKitCCH(madison["graph"], madison["order"])
    theirs.customize(weights)
    pairs = rng.integers(0, madison["n"], (2000, 2)).astype(np.uint32)  # type: ignore[call-overload]
    a, _ = dn.CHQuery(ours.hierarchy).time_distances(pairs[:, 0], pairs[:, 1])
    b, _ = theirs.time_distances(pairs[:, 0], pairs[:, 1])
    assert np.array_equal(a, b)
    _agrees(madison, ours, weights, seed=4)
