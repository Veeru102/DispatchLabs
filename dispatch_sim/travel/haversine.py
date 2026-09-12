"""Straight-line travel at a constant speed — the default, and the benchmark baseline."""

from __future__ import annotations

from dispatch_sim.geo.distance import haversine
from dispatch_sim.models import Location
from dispatch_sim.travel.base import TravelModel

#: Metres per second. About 36 km/h, which stands in for road speed, traffic and pickup dwell
#: time all at once. Absolute times are therefore not meaningful; comparisons between
#: strategies are, because every arm runs under identical assumptions.
DEFAULT_SPEED_MS = 10.0


class HaversineTravelModel(TravelModel):
    """Great-circle distance on a spherical Earth, at a fixed speed.

    Every point is reachable and every route is the straight line between its endpoints, so
    ``snap`` is the identity and ``path`` is just the two endpoints. ``lower_bound`` inherits
    the default of returning the true distance, which is exactly right here: there is nothing
    cheaper to compute than the cost function itself.
    """

    name = "haversine"

    def __init__(self, *, speed_ms: float = DEFAULT_SPEED_MS) -> None:
        super().__init__(speed_ms=speed_ms)

    def distance(self, a: Location, b: Location) -> float:
        return haversine(a, b)
