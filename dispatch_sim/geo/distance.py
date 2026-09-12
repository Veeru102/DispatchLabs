"""Great-circle distance helpers.

Distances are **straight-line (haversine) metres** on a spherical Earth. This module is the
geometry primitive, not a travel model: the simulation reaches distance through
:mod:`dispatch_sim.travel`, where straight-line and road-network travel are both available.
Nothing here should grow into a router — the router lives in :mod:`dispatch_sim.geo.road`.
"""

from __future__ import annotations

from math import asin, cos, radians, sin, sqrt

from dispatch_sim.models import Location

# Mean Earth radius (metres), the value h3 and most geo libraries use.
EARTH_RADIUS_M = 6_371_000.0


def haversine(a: Location, b: Location) -> float:
    """Great-circle distance between two points, in metres.

    >>> round(haversine(Location(0.0, 0.0), Location(1.0, 0.0)))
    111195
    """
    lat1, lat2 = radians(a.lat), radians(b.lat)
    dlat = lat2 - lat1
    dlon = radians(b.lon - a.lon)
    h = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    # clamp guards against h drifting a hair above 1.0 for antipodal points
    return 2.0 * EARTH_RADIUS_M * asin(sqrt(min(1.0, h)))


def trip_distance(origin: Location, pickup: Location, dropoff: Location) -> float:
    """Full projected trip: ``origin -> pickup -> dropoff``, in metres.

    This is the "delivery distance" the benchmark reports (spec Flow A step 5): the
    repositioning leg plus the delivery leg, since both are distance a dasher actually
    travels because of this order.
    """
    return haversine(origin, pickup) + haversine(pickup, dropoff)
