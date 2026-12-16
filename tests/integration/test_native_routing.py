"""The routers are interchangeable: same numbers, same runs, only the speed differs.

Every router answers in the same integer centimetres, so a whole simulation must serialize
byte for byte the same under each, route polylines included. If a router ever returned a
different distance, some dasher somewhere would be assigned differently and this would fail.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from dispatch_sim.config import AreaBounds, ScenarioConfig
from dispatch_sim.engine import SimulationEngine
from dispatch_sim.geo.road import RoadGraph, native
from dispatch_sim.geo.road.graph import FIELD_CACHE_BYTES, RentOrBuy, resolve_router

needs_native = pytest.mark.skipif(not native.available(), reason="native core not installed")

MADISON = AreaBounds(min_lat=43.03, max_lat=43.13, min_lon=-89.51, max_lon=-89.30)
GRAPH = Path("data/madison.roadgraph.npz")


def _config(strategy: str, dashers: int, seed: int) -> ScenarioConfig:
    return ScenarioConfig(
        seed=seed,
        duration_minutes=8.0,
        area_bounds=MADISON,
        num_dashers=dashers,
        arrival_rate_per_min=15.0,
        strategy=strategy,  # type: ignore[arg-type]
        batch_window_seconds=5.0,
        travel_model="road",
        world="road",
        city="madison",
    )


def _digest(graph: RoadGraph, config: ScenarioConfig) -> tuple[str, str]:
    result = SimulationEngine.from_config(config, road_graph=graph).run()
    body = json.dumps(result.to_dict(), sort_keys=True).encode()
    legs = json.dumps(result.route_legs, sort_keys=True).encode()
    return hashlib.sha256(body).hexdigest(), hashlib.sha256(legs).hexdigest()


@needs_native
@pytest.mark.parametrize(
    ("strategy", "dashers", "seed"),
    [("naive", 400, 0), ("h3_greedy", 150, 1), ("hungarian_batch", 300, 2), ("batched", 200, 3)],
)
def test_every_router_produces_the_same_run(strategy: str, dashers: int, seed: int) -> None:
    config = _config(strategy, dashers, seed)
    digests = {
        router: _digest(RoadGraph(GRAPH, router=router), config)
        for router in ("scipy", "ch", "ch-fields", "ch-adaptive")
    }
    assert len(set(digests.values())) == 1, digests


@needs_native
def test_distances_to_agrees_across_routers() -> None:
    graphs = {r: RoadGraph(GRAPH, router=r) for r in ("scipy", "ch", "ch-fields", "ch-adaptive")}
    rng = np.random.default_rng(4)
    reference = graphs["scipy"]
    destination = reference.location_of(int(rng.integers(len(reference))))
    origins = [reference.location_of(int(i)) for i in rng.integers(0, len(reference), 40)]
    answers = {r: g.distances_to(destination, origins) for r, g in graphs.items()}
    assert all(a == answers["scipy"] for a in answers.values())


def test_router_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DISPATCH_ROUTER", "scipy")
    assert resolve_router("auto") == "scipy"
    assert resolve_router("scipy") == "scipy"
    with pytest.raises(ValueError, match="unknown router"):
        resolve_router("astar")
    monkeypatch.delenv("DISPATCH_ROUTER")
    monkeypatch.setattr(native, "_native", None)
    assert resolve_router("auto") == "scipy"  # the fallback, with no native core installed
    with pytest.raises(RuntimeError, match=r"pip install \./native"):
        resolve_router("ch")


@needs_native
def test_a_stale_or_corrupt_hierarchy_is_rebuilt(tmp_path: Path) -> None:
    graph_path = tmp_path / "madison.roadgraph.npz"
    shutil.copy(GRAPH, graph_path)
    stored = native.hierarchy_path(graph_path)
    stored.write_bytes(b"not a hierarchy")

    graph = RoadGraph(graph_path, router="ch")
    a, b = graph.location_of(10), graph.location_of(4000)
    assert graph.distance(a, b) == RoadGraph(graph_path, router="scipy").distance(a, b)
    assert graph.hierarchy is not None and not graph.hierarchy.loaded_from_disk
    assert stored.read_bytes()[:5] == b"DSPCH"  # replaced by a good one

    again = RoadGraph(graph_path, router="ch")
    again.distance(a, b)
    assert again.hierarchy is not None and again.hierarchy.loaded_from_disk


@needs_native
def test_field_cache_is_capped_by_bytes() -> None:
    graph = RoadGraph(GRAPH, router="ch-fields", cache_fields=10**9)
    assert graph._cache_fields == FIELD_CACHE_BYTES // (4 * len(graph))


def test_rent_or_buy_buys_once_rent_reaches_the_price() -> None:
    rent = RentOrBuy(junctions=2000)  # price: 100 settled nodes
    assert rent.price == 100
    assert not rent.pay(7, 60)
    assert not rent.pay(8, 99)  # rent is per target
    assert rent.pay(7, 40)
    assert not rent.pay(7, 1)  # bought targets start over (the caller caches the field)


def test_rent_or_buy_forgets_the_least_recent_target() -> None:
    rent = RentOrBuy(junctions=10**9)
    rent.TRACKED = 2  # type: ignore[misc]
    rent.pay(1, 5)
    rent.pay(2, 5)
    rent.pay(3, 5)
    assert 1 not in rent._paid and 2 in rent._paid and 3 in rent._paid
