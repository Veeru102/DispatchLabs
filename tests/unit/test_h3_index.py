"""H3GeoIndex: membership bookkeeping, the distance bound, and ring queries."""

from __future__ import annotations

import math
import random

import h3
import pytest

from dispatch_sim.config import AreaBounds
from dispatch_sim.dashers import spawn_dashers
from dispatch_sim.geo import GeoIndex
from dispatch_sim.geo.distance import haversine
from dispatch_sim.geo.h3_index import (
    EDGE_SAFETY_FACTOR,
    MAX_RESOLUTION,
    H3GeoIndex,
)
from dispatch_sim.models import Dasher, Location

BOUNDS = AreaBounds(min_lat=37.70, max_lat=37.82, min_lon=-122.52, max_lon=-122.36)
SQRT3 = math.sqrt(3.0)


def _dasher(did: str, lat: float, lon: float) -> Dasher:
    return Dasher(id=did, current_location=Location(lat, lon))


# -- membership --------------------------------------------------------------------------


def test_index_add_contains_and_remove() -> None:
    ix = H3GeoIndex(resolution=8)
    assert len(ix) == 0 and not ix
    ix.index_dasher(_dasher("d0", 37.75, -122.45))
    assert len(ix) == 1 and "d0" in ix
    assert ix.indexed_ids() == {"d0"}
    assert ix.occupied_cells == 1
    ix.remove_dasher("d0")
    assert len(ix) == 0 and "d0" not in ix
    assert ix.occupied_cells == 0  # the empty bucket is cleaned up, not left behind


def test_removing_an_absent_dasher_is_a_no_op() -> None:
    ix = H3GeoIndex(resolution=8)
    ix.remove_dasher("never-seen")  # must not raise
    ix.index_dasher(_dasher("d0", 37.75, -122.45))
    ix.remove_dasher("d0")
    ix.remove_dasher("d0")
    assert len(ix) == 0


def test_reindexing_moves_a_dasher_between_cells() -> None:
    """A dasher relocating must leave its old cell, or queries there return a ghost."""
    ix = H3GeoIndex(resolution=8)
    far_away = _dasher("d0", 37.75, -122.45)
    ix.index_dasher(far_away)
    old_cell = ix.cell_of(Location(37.75, -122.45))

    moved = Dasher(id="d0", current_location=Location(37.81, -122.38))
    ix.index_dasher(moved)

    assert len(ix) == 1
    assert ix.occupied_cells == 1
    assert ix.cell_of(moved.current_location) != old_cell
    assert ix.ring_dashers(old_cell, 0) == []
    assert ix.location_of("d0") == Location(37.81, -122.38)


def test_moving_within_one_cell_still_updates_the_cached_position() -> None:
    """Same cell, new position: a stale cached location would skew every later distance."""
    ix = H3GeoIndex(resolution=8)
    ix.index_dasher(_dasher("d0", 37.7500, -122.4500))
    start = ix.location_of("d0")
    nudged = Location(37.7502, -122.4502)
    assert ix.cell_of(nudged) == ix.cell_of(start)  # precondition: still the same cell

    ix.index_dasher(Dasher(id="d0", current_location=nudged))
    assert ix.location_of("d0") == nudged
    assert len(ix) == 1


def test_many_dashers_share_and_release_cells() -> None:
    ix = H3GeoIndex(resolution=8)
    for i in range(5):
        ix.index_dasher(_dasher(f"d{i}", 37.7500 + i * 1e-5, -122.4500))
    assert len(ix) == 5
    assert ix.occupied_cells == 1  # all in the same hexagon
    for i in range(5):
        ix.remove_dasher(f"d{i}")
    assert ix.occupied_cells == 0


def test_satisfies_the_geoindex_protocol() -> None:
    assert isinstance(H3GeoIndex(resolution=8), GeoIndex)


# -- the distance bound ------------------------------------------------------------------


def test_bound_is_zero_for_the_query_cell_alone() -> None:
    """Searching only your own cell proves nothing: you may be right on its boundary."""
    ix = H3GeoIndex(resolution=8)
    assert ix.min_distance_outside_disk(0) == 0.0
    assert ix.min_distance_outside_disk(-3) == 0.0


def test_bound_grows_with_ring_and_matches_the_derivation() -> None:
    ix = H3GeoIndex(resolution=8)
    previous = 0.0
    for k in range(1, 10):
        value = ix.min_distance_outside_disk(k)
        expected = ix.edge_m * (SQRT3 * k - (1 - SQRT3 / 2)) * EDGE_SAFETY_FACTOR
        assert value == pytest.approx(expected)
        assert value > previous
        previous = value


def test_bound_holds_against_real_h3_geometry() -> None:
    """The claim the whole search rests on, checked on actual cells rather than ideal ones.

    For random query points, nothing outside grid-disk k may be nearer than the bound says.
    A failure here means ``nearest`` can silently return a second-best dasher.
    """
    rng = random.Random(20240911)
    for resolution in (7, 8, 9, 10):
        ix = H3GeoIndex(resolution=resolution)
        span = ix.edge_m * 8 / 111_000.0
        for _ in range(150):
            p = Location(rng.uniform(37.60, 37.90), rng.uniform(-122.60, -122.30))
            origin = ix.cell_of(p)
            for _ in range(60):
                q = Location(p.lat + rng.uniform(-span, span), p.lon + rng.uniform(-span, span))
                grid_distance = h3.grid_distance(origin, ix.cell_of(q))
                if grid_distance < 1:
                    continue
                # q sits outside every disk smaller than its own grid distance.
                k = grid_distance - 1
                assert haversine(p, q) >= ix.min_distance_outside_disk(k), (
                    f"res={resolution} k={k} bound violated"
                )


def test_rings_for_radius_covers_the_requested_distance() -> None:
    ix = H3GeoIndex(resolution=8)
    assert ix.rings_for_radius(0) == 0
    for metres in (100.0, 1_000.0, 5_000.0, 20_000.0):
        k = ix.rings_for_radius(metres)
        assert ix.min_distance_outside_disk(k) >= metres
        assert ix.min_distance_outside_disk(k - 1) < metres  # and it is the smallest such k


# -- queries -----------------------------------------------------------------------------


def test_ring_and_disk_queries_partition_the_neighbourhood() -> None:
    ix = H3GeoIndex(resolution=8)
    dashers = spawn_dashers(400, BOUNDS, random.Random(3))
    for dasher in dashers:
        ix.index_dasher(dasher)
    here = Location(37.76, -122.44)
    cell = ix.cell_of(here)

    disk2 = ix.disk_dashers(here, 2)
    rings = [ix.ring_dashers(cell, k) for k in range(3)]
    assert disk2 == [*rings[0], *rings[1], *rings[2]]
    assert len(set(disk2)) == len(disk2)  # no dasher counted twice
    assert set(disk2) <= ix.indexed_ids()
    # A wider disk can only add.
    assert set(disk2) <= set(ix.disk_dashers(here, 3))


def test_query_nearby_expands_until_it_finds_something() -> None:
    ix = H3GeoIndex(resolution=9, max_ring=64)
    # One dasher, deliberately several rings away from the query point.
    ix.index_dasher(_dasher("lonely", 37.78, -122.42))
    found = ix.query_nearby(Location(37.75, -122.45))
    assert found == ["lonely"]


def test_query_nearby_returns_nothing_when_the_index_is_empty() -> None:
    ix = H3GeoIndex(resolution=8)
    assert ix.query_nearby(Location(37.75, -122.45)) == []
    assert ix.nearest(Location(37.75, -122.45)) is None


def test_query_nearby_respects_an_explicit_ring_cap() -> None:
    """A cap smaller than the distance finds nothing; one sized for it finds the dasher.

    The cap is computed rather than guessed: at a fine resolution the default 64 rings spans
    only a few kilometres, so a hard-coded expectation here would encode the wrong geometry.
    """
    here, there = Location(37.70, -122.52), Location(37.82, -122.36)
    needed = H3GeoIndex(resolution=10).rings_for_radius(haversine(here, there))
    ix = H3GeoIndex(resolution=10, max_ring=needed)
    ix.index_dasher(_dasher("far", there.lat, there.lon))

    assert ix.query_nearby(here, max_ring=2) == []
    assert ix.query_nearby(here) == ["far"]
    assert ix.nearest(here) == "far"
    assert ix.truncated_queries == 0


def test_truncation_is_counted_exactly_when_the_cap_prevents_a_proof() -> None:
    """Hitting the ring cap is visible, so an over-tight cap cannot silently skew results.

    Truncation is not "the cap was reached" but "a candidate was found and the cap stopped
    us proving it was nearest", so the expectation is derived from the bound itself.
    """
    here = Location(37.7500, -122.4500)
    for offset_m, cap in ((14.0, 1), (350.0, 3), (900.0, 4)):
        ix = H3GeoIndex(resolution=10, max_ring=cap)
        there = Location(here.lat + offset_m / 111_195.0, here.lon)
        ix.index_dasher(_dasher("d", there.lat, there.lon))

        found = ix.nearest(here)
        reachable = h3.grid_distance(ix.cell_of(here), ix.cell_of(there)) <= cap
        provable = reachable and haversine(here, there) <= ix.min_distance_outside_disk(cap)
        assert found == ("d" if reachable else None)
        assert ix.truncated_queries == (1 if reachable and not provable else 0), (
            f"offset={offset_m}m cap={cap}"
        )


def test_a_generous_cap_never_truncates() -> None:
    ix = H3GeoIndex.for_scenario(BOUNDS, 200)
    for dasher in spawn_dashers(200, BOUNDS, random.Random(12)):
        ix.index_dasher(dasher)
    for _ in range(50):
        ix.nearest(Location(37.75, -122.45))
    assert ix.truncated_queries == 0


def test_nearest_excludes_claimed_dashers() -> None:
    ix = H3GeoIndex(resolution=9, max_ring=64)
    ix.index_dasher(_dasher("near", 37.7501, -122.4500))
    ix.index_dasher(_dasher("far", 37.7600, -122.4500))
    here = Location(37.7500, -122.4500)
    assert ix.nearest(here) == "near"
    assert ix.nearest(here, exclude={"near"}) == "far"
    assert ix.nearest(here, exclude={"near", "far"}) is None


# -- resolution selection -----------------------------------------------------------------


def test_for_scenario_picks_finer_cells_as_density_rises() -> None:
    """Cell size must track density, or the index stops paying off as the pool grows."""
    resolutions = [H3GeoIndex.for_scenario(BOUNDS, n).resolution for n in (100, 1_000, 10_000)]
    assert resolutions == sorted(resolutions)
    assert resolutions[0] < resolutions[-1]
    assert all(0 <= r <= MAX_RESOLUTION for r in resolutions)


def test_for_scenario_ring_cap_spans_the_whole_area() -> None:
    """The cap must never be what decides which dasher is picked."""
    for n in (100, 1_000, 10_000):
        ix = H3GeoIndex.for_scenario(BOUNDS, n)
        diagonal = haversine(
            Location(BOUNDS.min_lat, BOUNDS.min_lon), Location(BOUNDS.max_lat, BOUNDS.max_lon)
        )
        assert ix.min_distance_outside_disk(ix.max_ring) >= diagonal


def test_for_scenario_handles_an_empty_pool() -> None:
    ix = H3GeoIndex.for_scenario(BOUNDS, 0)
    assert 0 <= ix.resolution <= MAX_RESOLUTION
    assert ix.max_ring >= 1


def test_rejects_invalid_construction() -> None:
    with pytest.raises(ValueError, match="resolution"):
        H3GeoIndex(resolution=16)
    with pytest.raises(ValueError, match="resolution"):
        H3GeoIndex(resolution=-1)
    with pytest.raises(ValueError, match="max_ring"):
        H3GeoIndex(resolution=8, max_ring=-1)


def test_query_order_is_deterministic() -> None:
    """Byte-identical runs need the candidate order to be stable, not merely correct."""
    dashers = spawn_dashers(200, BOUNDS, random.Random(8))
    here = Location(37.76, -122.44)
    results = []
    for _ in range(3):
        ix = H3GeoIndex(resolution=8)
        for dasher in dashers:
            ix.index_dasher(dasher)
        results.append(ix.disk_dashers(here, 3))
    assert results[0] == results[1] == results[2]


# -- k-nearest ----------------------------------------------------------------------------


def test_k_nearest_matches_brute_force() -> None:
    dashers = spawn_dashers(300, BOUNDS, random.Random(1))
    ix = H3GeoIndex.for_scenario(BOUNDS, 300)
    for dasher in dashers:
        ix.index_dasher(dasher)
    rng = random.Random(77)
    for _ in range(150):
        here = Location(rng.uniform(37.70, 37.82), rng.uniform(-122.52, -122.36))
        for k in (1, 3, 12, 50):
            got = [did for did, _ in ix.k_nearest(here, k)]
            brute = [
                d.id
                for _, d in sorted(
                    ((haversine(here, d.current_location), d) for d in dashers),
                    key=lambda pair: (pair[0], pair[1].id),
                )
            ][:k]
            assert got == brute, f"k={k}"
    assert ix.truncated_queries == 0


def test_k_nearest_returns_distances_in_ascending_order() -> None:
    dashers = spawn_dashers(50, BOUNDS, random.Random(4))
    ix = H3GeoIndex.for_scenario(BOUNDS, 50)
    for dasher in dashers:
        ix.index_dasher(dasher)
    distances = [d for _, d in ix.k_nearest(Location(37.76, -122.44), 10)]
    assert distances == sorted(distances)


def test_asking_for_more_than_the_index_holds_returns_everything_cheaply() -> None:
    """The sparse case, which used to expand to max_ring on every single query.

    With fewer dashers indexed than requested the stopping rule can never be satisfied, so
    without an explicit "we already have them all" exit the search walks every ring to the
    cap. On a busy run — where nearly all dashers are mid-trip — that dominated the runtime.
    """
    ix = H3GeoIndex.for_scenario(BOUNDS, 200)
    ix.index_dasher(_dasher("lonely", 37.7500, -122.4500))

    rings_walked = 0
    original = ix.ring_dashers

    def counting(cell: str, k: int) -> list[str]:
        nonlocal rings_walked
        rings_walked += 1
        return original(cell, k)

    ix.ring_dashers = counting  # type: ignore[method-assign]
    got = ix.k_nearest(Location(37.7501, -122.4501), 12)

    assert [did for did, _ in got] == ["lonely"]
    assert rings_walked <= 3, f"walked {rings_walked} rings to find one dasher"
    assert ix.truncated_queries == 0


def test_k_nearest_degenerate_inputs() -> None:
    ix = H3GeoIndex.for_scenario(BOUNDS, 10)
    here = Location(37.75, -122.45)
    assert ix.k_nearest(here, 5) == [], "empty index"
    ix.index_dasher(_dasher("d0", 37.75, -122.45))
    assert ix.k_nearest(here, 0) == []
    assert ix.k_nearest(here, -1) == []
    assert ix.k_nearest(here, 5, exclude=frozenset({"d0"})) == []


def test_k_nearest_honours_exclusions() -> None:
    ix = H3GeoIndex.for_scenario(BOUNDS, 3)
    for i, lat in enumerate((37.7501, 37.7600, 37.7700)):
        ix.index_dasher(_dasher(f"d{i}", lat, -122.45))
    here = Location(37.7500, -122.45)
    assert [d for d, _ in ix.k_nearest(here, 3)] == ["d0", "d1", "d2"]
    assert [d for d, _ in ix.k_nearest(here, 3, exclude=frozenset({"d0"}))] == ["d1", "d2"]


def test_k_nearest_records_a_truncated_query() -> None:
    """Hitting the ring cap with candidates in hand must be counted, not silently accepted.

    Truncation is a specific situation: candidates were found, others exist beyond the cap,
    and the bound was never satisfied — so these are probably but not provably the nearest.
    Finding *every* indexed dasher is not truncation, however few rings it took.
    """
    here = Location(37.7500, -122.4500)
    ix = H3GeoIndex(resolution=10, max_ring=2)
    assert ix.min_distance_outside_disk(2) < 200.0, "the pair below must sit beyond the bound"
    # Two dashers inside the ring cap but past the provable radius...
    ix.index_dasher(_dasher("near0", here.lat + 0.0015, here.lon))
    ix.index_dasher(_dasher("near1", here.lat + 0.0018, here.lon))
    # ...and two far outside it, so the search cannot simply exhaust the index.
    ix.index_dasher(_dasher("far0", here.lat + 0.05, here.lon))
    ix.index_dasher(_dasher("far1", here.lat + 0.051, here.lon))
    assert ix.truncated_queries == 0

    assert [did for did, _ in ix.k_nearest(here, 2)] == ["near0", "near1"]
    assert ix.truncated_queries == 1, "the cap stopped us proving these are the nearest"


def test_exhausting_the_index_is_not_truncation() -> None:
    """Finding everyone there is counts as proof, however tight the ring cap."""
    ix = H3GeoIndex(resolution=10, max_ring=1)
    here = Location(37.7500, -122.4500)
    for i in range(3):
        ix.index_dasher(_dasher(f"d{i}", here.lat + i * 0.0002, here.lon))
    assert len(ix.k_nearest(here, 3)) == 3
    assert ix.truncated_queries == 0


def test_index_all_is_equivalent_to_indexing_each() -> None:
    dashers = spawn_dashers(25, BOUNDS, random.Random(15))
    one_by_one = H3GeoIndex.for_scenario(BOUNDS, 25)
    for dasher in dashers:
        one_by_one.index_dasher(dasher)
    in_bulk = H3GeoIndex.for_scenario(BOUNDS, 25)
    in_bulk.index_all(dashers)

    assert in_bulk.indexed_ids() == one_by_one.indexed_ids()
    assert in_bulk.occupied_cells == one_by_one.occupied_cells
    assert list(in_bulk) == list(one_by_one), "iteration order must match too"


def test_iterating_the_index_yields_every_dasher_once() -> None:
    ix = H3GeoIndex.for_scenario(BOUNDS, 8)
    ix.index_all(spawn_dashers(8, BOUNDS, random.Random(16)))
    listed = list(ix)
    assert len(listed) == len(set(listed)) == len(ix)
    assert set(listed) == ix.indexed_ids()
