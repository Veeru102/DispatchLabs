"""Haversine distance against known coordinate pairs (spec §12)."""

from __future__ import annotations

import math

import pytest

from dispatch_sim.geo.distance import EARTH_RADIUS_M, haversine, trip_distance
from dispatch_sim.models import Location

# One degree of arc on a sphere of radius EARTH_RADIUS_M. Exact for this model, so it makes
# a much better anchor than a quoted real-world figure.
DEG_M = math.pi * EARTH_RADIUS_M / 180.0  # 111_194.93 m


def test_zero_distance_to_self() -> None:
    loc = Location(37.7749, -122.4194)
    assert haversine(loc, loc) == 0.0


def test_one_degree_of_latitude() -> None:
    """A degree of latitude is the same length everywhere on a sphere."""
    for lat in (0.0, 37.0, -60.0, 80.0):
        d = haversine(Location(lat, 10.0), Location(lat + 1.0, 10.0))
        assert d == pytest.approx(DEG_M, rel=1e-9)


def test_one_degree_of_longitude_shrinks_with_latitude() -> None:
    """At the equator a degree of longitude equals a degree of latitude; it shrinks by
    cos(lat) as you move poleward."""
    assert haversine(Location(0.0, 0.0), Location(0.0, 1.0)) == pytest.approx(DEG_M, rel=1e-9)
    for lat in (30.0, 45.0, 60.0):
        d = haversine(Location(lat, 0.0), Location(lat, 1.0))
        assert d == pytest.approx(DEG_M * math.cos(math.radians(lat)), rel=1e-4)


def test_antipodal_points_are_half_the_circumference() -> None:
    """The formula must stay numerically stable where h rounds to exactly 1.0."""
    d = haversine(Location(0.0, 0.0), Location(0.0, 180.0))
    assert d == pytest.approx(math.pi * EARTH_RADIUS_M, rel=1e-9)
    assert haversine(Location(90.0, 0.0), Location(-90.0, 0.0)) == pytest.approx(
        math.pi * EARTH_RADIUS_M, rel=1e-9
    )


@pytest.mark.parametrize(
    ("a", "b", "expected_km"),
    [
        # Published great-circle distances, good to well under 1%.
        (Location(37.7749, -122.4194), Location(40.7128, -74.0060), 4129.0),  # SF - NYC
        (Location(51.5074, -0.1278), Location(48.8566, 2.3522), 343.5),  # London - Paris
        (Location(37.7749, -122.4194), Location(34.0522, -118.2437), 559.1),  # SF - LA
        (Location(35.6762, 139.6503), Location(-33.8688, 151.2093), 7825.0),  # Tokyo - Sydney
    ],
)
def test_known_city_pairs(a: Location, b: Location, expected_km: float) -> None:
    assert haversine(a, b) / 1000.0 == pytest.approx(expected_km, rel=0.005)


def test_symmetry_and_triangle_inequality() -> None:
    a, b, c = Location(37.70, -122.40), Location(37.75, -122.45), Location(37.82, -122.36)
    assert haversine(a, b) == pytest.approx(haversine(b, a))
    assert haversine(a, c) <= haversine(a, b) + haversine(b, c) + 1e-6


def test_small_city_scale_distance() -> None:
    """Sanity at the scale the simulation actually runs at."""
    d = haversine(Location(37.7500, -122.4500), Location(37.7600, -122.4500))
    assert d == pytest.approx(DEG_M / 100.0, rel=1e-6)  # 0.01 deg latitude ~ 1112 m


def test_trip_distance_is_both_legs() -> None:
    origin = Location(37.70, -122.40)
    pickup = Location(37.75, -122.45)
    dropoff = Location(37.76, -122.40)
    assert trip_distance(origin, pickup, dropoff) == pytest.approx(
        haversine(origin, pickup) + haversine(pickup, dropoff)
    )
    # A dasher already standing on the pickup only travels the delivery leg.
    assert trip_distance(pickup, pickup, dropoff) == pytest.approx(haversine(pickup, dropoff))
