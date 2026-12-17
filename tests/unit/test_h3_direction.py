"""The index must rank dashers by the distance the engine charges: dasher -> pickup.

Straight-line travel is symmetric, so ranking by ``distance(pickup, dasher)`` instead gives
the same answer there and no straight-line test can tell the two apart. A road network with
one-way streets is not symmetric, and ranking by the reverse direction silently picks a
dasher that is near the pickup only if you drive *away* from it. These tests use a travel
model that is deliberately and heavily asymmetric so the direction is observable.
"""

from __future__ import annotations

import random

from dispatch_sim.config import AreaBounds
from dispatch_sim.dashers import spawn_dashers
from dispatch_sim.geo.h3_index import H3GeoIndex
from dispatch_sim.models import Dasher, Location
from dispatch_sim.travel import HaversineTravelModel

BOUNDS = AreaBounds(min_lat=37.70, max_lat=37.82, min_lon=-122.52, max_lon=-122.36)
PICKUP = Location(37.75, -122.45)


class NorthboundIsSlow(HaversineTravelModel):
    """Driving north costs three times the straight line; driving south costs exactly it.

    ``lower_bound`` stays the plain straight line, which is still admissible in both
    directions, so the index's exactness argument applies unchanged.
    """

    def distance(self, a: Location, b: Location) -> float:
        base = super().distance(a, b)
        return base * 3.0 if b.lat > a.lat else base

    def lower_bound(self, a: Location, b: Location) -> float:
        return HaversineTravelModel.distance(self, a, b)


def _index(dashers: list[Dasher]) -> H3GeoIndex:
    index = H3GeoIndex.for_scenario(BOUNDS, len(dashers), travel=NorthboundIsSlow())
    for dasher in dashers:
        index.index_dasher(dasher)
    return index


def test_nearest_is_measured_from_the_dasher_to_the_pickup() -> None:
    # North of the pickup by ~1.1 km: reaching the pickup means driving south (cheap).
    north = Dasher(id="north", current_location=Location(PICKUP.lat + 0.010, PICKUP.lon))
    # South by ~0.7 km: nearer in a straight line, but reaching the pickup is northbound (3x).
    south = Dasher(id="south", current_location=Location(PICKUP.lat - 0.006, PICKUP.lon))
    index = _index([north, south])
    travel = index.travel

    assert travel.distance(north.current_location, PICKUP) < travel.distance(
        south.current_location, PICKUP
    )
    best, distance, _ = index.nearest_with_cost(PICKUP)
    assert best == "north"
    assert distance == travel.distance(north.current_location, PICKUP)
    assert [did for did, _ in index.k_nearest(PICKUP, 2)] == ["north", "south"]


def test_ranking_matches_a_directed_brute_force_scan() -> None:
    """Randomised: nearest and k-nearest agree with a full scan using dasher -> pickup."""
    rng = random.Random(2026)
    model = NorthboundIsSlow()
    for _ in range(150):
        dashers = spawn_dashers(rng.randint(1, 200), BOUNDS, rng)
        index = _index(dashers)
        query = Location(rng.uniform(37.71, 37.81), rng.uniform(-122.51, -122.37))
        scan = sorted((model.distance(d.current_location, query), d.id) for d in dashers)

        _, best_distance, _ = index.nearest_with_cost(query)
        assert best_distance == scan[0][0]

        k = rng.randint(1, 12)
        got = [dist for _, dist in index.k_nearest(query, k)]
        assert got == [dist for dist, _ in scan[:k]]
