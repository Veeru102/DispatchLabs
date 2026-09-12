"""The travel-model contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from dispatch_sim.models import Location


class TravelModel(ABC):
    """How the simulated world measures distance and time between two points.

    Implementations must honour four properties, because code elsewhere depends on each:

    1. **Deterministic.** ``distance(a, b)`` returns the same float for the same inputs,
       for the life of the process and across processes. The whole benchmark rests on it.
    2. **Non-negative**, and zero for identical points.
    3. **``lower_bound(a, b) <= distance(a, b)``**, always. ``H3GeoIndex`` uses the bound to
       prove it has found the nearest dasher; a bound that can exceed the true distance makes
       the ring search stop early and silently return a second-best result.
    4. **``duration`` is monotonic in ``distance``** along a fixed route, so that scheduling
       an arrival at ``now + duration`` cannot order two stops differently from the order
       their distances imply.

    Symmetry is *not* required. A road network with one-way streets is genuinely asymmetric,
    and ``batching.pairing`` is already written to evaluate both orderings of a pair rather
    than assuming ``d(a, b) == d(b, a)``.
    """

    #: Registry key, and what a scenario config names.
    name: str = "base"
    #: Whether :meth:`path` returns more than the two endpoints. A straight-line model's
    #: route *is* its endpoints, which replay already derives from the stops, so storing
    #: it would be payload with no information in it.
    has_routes: bool = False

    def __init__(self, *, speed_ms: float) -> None:
        if speed_ms <= 0:
            raise ValueError("speed_ms must be positive")
        self.speed_ms = speed_ms

    @abstractmethod
    def distance(self, a: Location, b: Location) -> float:
        """Travel distance from ``a`` to ``b``, in metres."""

    def duration_for_distance(self, metres: float) -> float:
        """Seconds to cover ``metres`` of travel.

        Split out from :meth:`duration` so a caller that already holds the distance — the
        engine, walking a route leg by leg — can get the time without paying for the distance
        twice. Under straight-line travel that is only tidiness; under a road network the
        second call would be a second shortest-path search.

        This shape assumes travel time is a function of distance alone, which is true of every
        model currently in scope (spec §6: road *distance* at constant speed). A per-road-class
        or traffic-aware model would need time to depend on the route, not just its length.
        """
        return metres / self.speed_ms

    def duration(self, a: Location, b: Location) -> float:
        """Travel time from ``a`` to ``b``, in seconds."""
        return self.duration_for_distance(self.distance(a, b))

    def lower_bound(self, a: Location, b: Location) -> float:
        """A value never greater than ``distance(a, b)``.

        Defaults to the true distance, which is trivially admissible. A model with an
        expensive ``distance`` should override this with something cheap: the point is to let
        a spatial index prune candidates without paying for the real cost function.
        """
        return self.distance(a, b)

    def path(self, a: Location, b: Location) -> Sequence[Location]:
        """The polyline actually travelled from ``a`` to ``b``, endpoints included.

        Straight-line models return just the two endpoints. Replay draws whatever comes back,
        so this must describe the route the engine actually charged for — a prettier curve
        here would be a picture of something the simulation never computed.
        """
        return (a, b)

    def snap(self, location: Location) -> Location:
        """Move ``location`` to the nearest point this model can actually travel to.

        Identity for straight-line travel, where every point is reachable. A road model
        returns a position on the network, which is what keeps generated dashers and orders
        out of lakes and off the middle of buildings.
        """
        return location

    def trip_distance(self, origin: Location, pickup: Location, dropoff: Location) -> float:
        """Full projected trip: ``origin -> pickup -> dropoff``, in metres.

        The repositioning leg plus the delivery leg, since a dasher travels both because of
        this order (spec Flow A step 5).
        """
        return self.distance(origin, pickup) + self.distance(pickup, dropoff)

    def route_distance(self, origin: Location, stops: Sequence[Location]) -> float:
        """Total distance walking ``origin`` through ``stops`` in order."""
        total = 0.0
        here = origin
        for stop in stops:
            total += self.distance(here, stop)
            here = stop
        return total

    def __repr__(self) -> str:
        return f"{type(self).__name__}(speed_ms={self.speed_ms})"
