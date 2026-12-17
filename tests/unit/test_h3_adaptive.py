"""An H3 index built for a scenario re-sizes its cells to the dashers idle now.

The resolution only changes the work, never the answer: these tests hold the adaptive index
to a brute-force scan across every rebuild, and a whole overloaded run to the same output
with adaptation switched off.
"""

from __future__ import annotations

import hashlib
import json
import random

import h3
import pytest

from dispatch_sim.config import AreaBounds, ScenarioConfig
from dispatch_sim.engine import SimulationEngine
from dispatch_sim.geo.distance import haversine
from dispatch_sim.geo.h3_index import H3GeoIndex
from dispatch_sim.models import Dasher, Location

CHICAGO = AreaBounds(min_lat=41.60, max_lat=42.20, min_lon=-88.30, max_lon=-87.50)


def _fleet(count: int, seed: int) -> list[Dasher]:
    rng = random.Random(seed)
    return [
        Dasher(
            id=f"d{i:05d}",
            current_location=Location(rng.uniform(41.60, 42.20), rng.uniform(-88.30, -87.50)),
        )
        for i in range(count)
    ]


def _brute(fleet: dict[str, Dasher], q: Location, k: int) -> list[tuple[str, float]]:
    ranked = sorted((haversine(d.current_location, q), d.id) for d in fleet.values())
    return [(i, m) for m, i in ranked[:k]]


def test_the_cells_follow_the_idle_fleet_and_the_answers_do_not() -> None:
    dashers = _fleet(4000, seed=1)
    index = H3GeoIndex.for_scenario(CHICAGO, len(dashers))
    index.index_all(dashers)
    fleet = {d.id: d for d in dashers}
    start = index.resolution
    rng = random.Random(2)

    def check(n: int) -> None:
        # The geometry the stopping bound uses must be the current resolution's. A stale
        # edge length only ever errs safe here (it is never larger than the true one), so
        # the answers below would not notice: check it directly.
        index.k_nearest(Location(41.9, -87.9), 1)
        assert index.edge_m == h3.average_hexagon_edge_length(index.resolution, unit="m")
        assert index.max_ring == max(1, index.rings_for_radius(index._diagonal_m))
        for _ in range(n):
            q = Location(rng.uniform(41.60, 42.20), rng.uniform(-88.30, -87.50))
            assert index.k_nearest(q, 12) == _brute(fleet, q, 12)
            best, metres, _ = index.nearest_with_cost(q)
            assert (best, metres) == _brute(fleet, q, 1)[0]

    check(20)
    assert index.resolution == start and index.rebuilds == 0
    for did in sorted(fleet)[:3990]:  # the fleet saturates: ten idle dashers left
        index.remove_dasher(did)
        del fleet[did]
    check(20)
    assert index.resolution < start - 1  # much coarser cells
    assert index.stats()["resolution_changes"] == index.rebuilds >= 1
    coarse = index.resolution
    for d in _fleet(4000, seed=3):  # and drains again
        index.index_dasher(d)
        fleet[d.id] = d
    check(20)
    assert index.resolution > coarse


def test_small_swings_in_the_idle_count_do_not_rebuild() -> None:
    dashers = _fleet(2000, seed=4)
    index = H3GeoIndex.for_scenario(CHICAGO, len(dashers))
    index.index_all(dashers)
    for d in dashers[:900]:  # under half idle: well within a resolution level
        index.remove_dasher(d.id)
        index.k_nearest(Location(41.9, -87.9), 5)
    assert index.rebuilds == 0
    assert "resolution_changes" not in index.stats()


def test_an_index_built_by_hand_or_asked_to_keeps_its_resolution() -> None:
    index = H3GeoIndex(resolution=9)
    index.index_all(_fleet(3, seed=5))
    index.k_nearest(Location(41.9, -87.9), 2)
    assert not index.adaptive and index.resolution == 9
    fixed = H3GeoIndex.for_scenario(CHICAGO, 4000, adaptive=False)
    start = fixed.resolution
    fixed.index_all(_fleet(5, seed=6))
    fixed.k_nearest(Location(41.9, -87.9), 2)
    assert not fixed.adaptive and fixed.resolution == start


@pytest.mark.parametrize("strategy", ["h3_greedy", "hungarian_batch", "batched"])
def test_an_overloaded_run_is_the_same_with_fixed_cells(
    strategy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = ScenarioConfig(
        seed=3,
        duration_minutes=10,
        area_bounds=CHICAGO,
        num_dashers=400,
        arrival_rate_per_min=200,
        strategy=strategy,  # type: ignore[arg-type]
        batch_window_seconds=5.0,
    )

    def decisions() -> tuple[str, dict[str, object]]:
        result = SimulationEngine.from_config(config).run()
        out = json.loads(json.dumps(result.to_dict()))
        geo = out["stats"].pop("geo")
        out["stats"].pop("candidates_scanned")
        return hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest(), geo

    adaptive, geo = decisions()
    assert geo.get("resolution_changes", 0) >= 1  # the scenario really does thin the fleet
    monkeypatch.setattr(H3GeoIndex, "_adapt", lambda self: None)
    fixed, _ = decisions()
    assert adaptive == fixed
