"""The road index makes exactly the decisions the H3 index makes, on any backend.

Two indexes answering "which idle dashers are nearest this pickup" by different searches
must agree on every answer, ties included, or a run's assignments would depend on which
one served it. Only the index's own diagnostics may differ (``stats["geo"]`` and
``candidates_scanned``, which count work, not decisions). Across the road index's backends
not even those differ.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from dispatch_sim.config import AreaBounds, ScenarioConfig
from dispatch_sim.engine import SimulationEngine
from dispatch_sim.geo.nearest import build_geo_index, resolve_geo_index
from dispatch_sim.geo.road import RoadGraph, native
from dispatch_sim.geo.road.nearest import RoadNearestIndex, resolve_backend
from dispatch_sim.models import Dasher
from dispatch_sim.travel import RoadNetworkTravelModel

GRAPH = Path("data/madison.roadgraph.npz")
MADISON = AreaBounds(min_lat=43.03, max_lat=43.13, min_lon=-89.51, max_lon=-89.30)
needs_native = pytest.mark.skipif(not native.available(), reason="native core not installed")
BACKENDS = ("adaptive", "buckets", "expansion", "scipy") if native.available() else ("scipy",)


def _config(strategy: str, dashers: int, seed: int, rate: float = 15.0) -> ScenarioConfig:
    return ScenarioConfig(
        seed=seed,
        duration_minutes=8.0,
        area_bounds=MADISON,
        num_dashers=dashers,
        arrival_rate_per_min=rate,
        strategy=strategy,  # type: ignore[arg-type]
        batch_window_seconds=5.0,
        travel_model="road",
        world="road",
        city="madison",
    )


def _run(config: ScenarioConfig, graph: RoadGraph, geo: Any) -> dict[str, Any]:
    travel = RoadNetworkTravelModel(graph=graph)
    index = geo(travel) if callable(geo) else build_geo_index(config, travel, geo)
    result = SimulationEngine.from_config(config, road_graph=graph, travel=travel, geo=index).run()
    return {"run": result.to_dict(), "legs": result.route_legs}


def _decisions(payload: dict[str, Any]) -> str:
    """Everything a run decided, without the index's own work counters."""
    run = json.loads(json.dumps(payload["run"]))
    run["stats"].pop("geo")
    run["stats"].pop("candidates_scanned")
    return hashlib.sha256(json.dumps({**payload, "run": run}, sort_keys=True).encode()).hexdigest()


def _digest(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@pytest.mark.parametrize(
    ("strategy", "dashers", "seed", "rate"),
    [
        ("h3_greedy", 150, 1, 15.0),
        ("h3_greedy", 40, 4, 30.0),  # overloaded: few idle dashers, many retries
        ("hungarian_batch", 300, 2, 15.0),
        ("hungarian_batch", 60, 5, 30.0),
        ("batched", 200, 3, 15.0),
    ],
)
def test_the_road_index_decides_exactly_as_the_h3_index(
    strategy: str, dashers: int, seed: int, rate: float
) -> None:
    config = _config(strategy, dashers, seed, rate)
    graph = RoadGraph(GRAPH)
    h3 = _run(config, graph, "h3")
    graph.clear_cache()
    road = _run(config, graph, "road")
    assert _decisions(road) == _decisions(h3)
    assert road["run"]["stats"]["geo"]["kind"] == "road"
    assert h3["run"]["stats"]["geo"]["kind"] == "h3"


@pytest.mark.parametrize(
    ("strategy", "dashers", "seed"), [("h3_greedy", 60, 6), ("batched", 80, 7)]
)
def test_every_road_backend_produces_the_same_run(strategy: str, dashers: int, seed: int) -> None:
    config = _config(strategy, dashers, seed, rate=25.0)
    graph = RoadGraph(GRAPH)
    digests = {}
    for backend in BACKENDS:
        graph.clear_cache()
        digests[backend] = _digest(
            _run(config, graph, lambda travel, b=backend: RoadNearestIndex(travel.graph, b))
        )
    assert len(set(digests.values())) == 1, digests


# -- the index on its own -------------------------------------------------------------------


def _brute_force(
    graph: RoadGraph, dashers: dict[str, Dasher], q: Any, k: int, exclude: set[str]
) -> list[tuple[str, float]]:
    ranked = sorted(
        (graph.distance(d.current_location, q), d.id)
        for d in dashers.values()
        if d.id not in exclude
    )
    return [(i, m) for m, i in ranked[:k]]


@pytest.mark.parametrize("backend", BACKENDS)
def test_k_nearest_matches_a_brute_force_scan(backend: str) -> None:
    graph = RoadGraph(GRAPH)
    rng = np.random.default_rng(11)
    index = RoadNearestIndex(graph, backend)
    # Few distinct junctions, so many dashers share one and ties are the common case.
    junctions = rng.integers(0, len(graph), 25)
    dashers: dict[str, Dasher] = {}
    for step in range(400):
        roll = rng.random()
        if roll < 0.45 or not dashers:
            did = f"d{rng.integers(0, 60):02d}"  # re-adding an id moves it
            dashers[did] = Dasher(
                id=did, current_location=graph.location_of(int(rng.choice(junctions)))
            )
            index.index_dasher(dashers[did])
        elif roll < 0.6:
            did = str(rng.choice(sorted(dashers)))
            index.remove_dasher(did)
            del dashers[did]
        else:
            q = graph.location_of(
                int(rng.choice(junctions)) if roll < 0.8 else int(rng.integers(0, len(graph)))
            )
            k = int(rng.integers(1, 9))
            exclude = {d for d in dashers if rng.random() < 0.15} | {"not-indexed"}
            expected = _brute_force(graph, dashers, q, k, exclude)
            assert index.k_nearest(q, k, exclude) == expected, step
            best, metres, examined = index.nearest_with_cost(q, exclude)
            if expected:
                assert (best, metres) == expected[0]
                assert examined >= 1
            else:
                assert best is None
        assert len(index) == len(dashers)
    index.remove_dasher("never-there")  # a no-op, not an error


def test_choosing_an_index(monkeypatch: pytest.MonkeyPatch) -> None:
    assert resolve_geo_index("road") == "road"
    assert resolve_geo_index("haversine") == "h3"
    monkeypatch.setenv("DISPATCH_GEO_INDEX", "h3")
    assert resolve_geo_index("road") == "h3"
    monkeypatch.setenv("DISPATCH_GEO_INDEX", "quadtree")
    with pytest.raises(ValueError, match="unknown geo index"):
        resolve_geo_index("road")
    with pytest.raises(ValueError, match="needs road travel"):
        resolve_geo_index("haversine", "road")


def test_choosing_a_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    assert resolve_backend(RoadGraph(GRAPH, router="scipy")) == "scipy"
    with pytest.raises(ValueError, match="unknown road index backend"):
        resolve_backend(RoadGraph(GRAPH), "kd-tree")
    if native.available():
        assert resolve_backend(RoadGraph(GRAPH, router="ch")) == "adaptive"
        monkeypatch.setenv("DISPATCH_ROAD_INDEX", "expansion")
        assert resolve_backend(RoadGraph(GRAPH, router="ch")) == "expansion"
    else:
        with pytest.raises(RuntimeError, match="needs the native core"):
            resolve_backend(RoadGraph(GRAPH), "buckets")


@needs_native
def test_the_adaptive_index_switches_both_ways_and_stays_exact() -> None:
    """Thin the fleet until buckets pay, refill it until they do not; check every answer."""
    from dispatch_sim.geo.road.nearest import AdaptiveKNN

    graph = RoadGraph(GRAPH)
    index = RoadNearestIndex(graph, "adaptive")
    adaptive = index._native
    assert isinstance(adaptive, AdaptiveKNN) and not adaptive.using_buckets
    rng = np.random.default_rng(12)
    dashers: dict[str, Dasher] = {}

    def add(count: int) -> None:
        for _ in range(count):
            did = f"d{len(dashers) + rng.integers(0, 10**6):07d}"
            dashers[did] = Dasher(did, graph.location_of(int(rng.integers(0, len(graph)))))
            index.index_dasher(dashers[did])

    def query(times: int) -> None:
        for _ in range(times):
            q = graph.location_of(int(rng.integers(0, len(graph))))
            assert index.k_nearest(q, 12) == _brute_force(graph, dashers, q, 12, set())

    add(2000)
    query(20)  # plentiful: expansion is cheap, nothing to buy
    assert not adaptive.using_buckets
    for did in sorted(dashers)[:1985]:
        index.remove_dasher(did)
        del dashers[did]
    query(60)  # scarce: each expansion settles a large part of the graph
    assert adaptive.using_buckets
    add(3000)
    query(300)  # plentiful again: bucket upkeep outweighs what expansion would cost
    assert not adaptive.using_buckets
    assert adaptive.switches == 2
