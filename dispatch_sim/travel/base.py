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

    **Cost versus distance.** Strategies rank by :meth:`cost`; metrics report
    :meth:`distance`, in metres. For every model whose travel time is distance over a
    constant speed the two are the same number, and the ``cost*`` methods simply return the
    ``distance*`` ones, so ranking by either is identical. A traffic model ranks by seconds
    instead, and only then do they differ.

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
    #: The unit of :meth:`cost`: ``"m"`` (metres) or ``"s"`` (seconds).
    cost_unit: str = "m"
    #: Whether travel times change as the run goes on. The engine plans such a model's legs
    #: one at a time, as each begins, rather than the whole trip at dispatch.
    time_varying: bool = False

    def __init__(self, *, speed_ms: float) -> None:
        if speed_ms <= 0:
            raise ValueError("speed_ms must be positive")
        self.speed_ms = speed_ms

    @abstractmethod
    def distance(self, a: Location, b: Location) -> float:
        """Travel distance from ``a`` to ``b``, in metres."""

    def distance_matrix(
        self, origins: Sequence[Location], destinations: Sequence[Location]
    ) -> list[list[float]]:
        """``distance(o, d)`` for every origin (rows) and destination (columns).

        Every cell must equal what :meth:`distance` returns for that pair, exactly: callers
        switch between the two freely and the simulation's output must not notice. The
        default simply loops; a model whose distances share work (a road network answering a
        whole table from one search per row and column) overrides it.
        """
        return [[self.distance(o, d) for d in destinations] for o in origins]

    def distances_to(self, destination: Location, origins: Sequence[Location]) -> list[float]:
        """``distance(o, destination)`` for each origin: one column of a matrix."""
        if not origins:
            return []
        return [row[0] for row in self.distance_matrix(origins, (destination,))]

    # -- cost: what strategies minimise ---------------------------------------------------

    def cost(self, a: Location, b: Location) -> float:
        """What getting from ``a`` to ``b`` costs, in :attr:`cost_unit`. Defaults to
        :meth:`distance`."""
        return self.distance(a, b)

    def cost_matrix(
        self, origins: Sequence[Location], destinations: Sequence[Location]
    ) -> list[list[float]]:
        """:meth:`cost` for every origin and destination; same exactness rule as
        :meth:`distance_matrix`."""
        return self.distance_matrix(origins, destinations)

    def costs_to(self, destination: Location, origins: Sequence[Location]) -> list[float]:
        return self.distances_to(destination, origins)

    def cost_floor(self, metres: float) -> float:
        """A lower bound on :meth:`cost` between any two points ``metres`` apart in a straight
        line. ``H3GeoIndex`` stops expanding rings on it.

        The default, ``metres`` itself, is right for any model whose cost is a distance no
        shorter than the straight line, which both distance models are.
        """
        return metres

    def detour_limit(self, metres: float) -> float:
        """A detour allowance given in metres, in :attr:`cost_unit`."""
        return metres

    def trip_cost(self, origin: Location, pickup: Location, dropoff: Location) -> float:
        return self.cost(origin, pickup) + self.cost(pickup, dropoff)

    # -- time -----------------------------------------------------------------------------

    def duration_for_distance(self, metres: float) -> float:
        """Seconds to cover ``metres`` of travel.

        Split out from :meth:`duration` so a caller that already holds the distance — the
        engine, walking a route leg by leg — can get the time without paying for the distance
        twice. Under straight-line travel that is only tidiness; under a road network the
        second call would be a second shortest-path search.

        This shape assumes travel time is a function of distance alone, which is true of both
        models here (road *distance* at constant speed). A per-road-class or traffic-aware
        model would need time to depend on the route, not just its length.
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
        this order.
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


class DistanceTable(TravelModel):
    """A travel model answering from a precomputed matrix over a fixed set of points.

    For code that asks many questions about a small set of points it knows in advance (the
    pairing step compares every order in a window with every other): one
    :meth:`TravelModel.distance_matrix` call up front, then lookups. A pair outside the set
    falls through to the underlying model, so it is never wrong, only slower.
    """

    def __init__(self, model: TravelModel, points: Sequence[Location]) -> None:
        super().__init__(speed_ms=model.speed_ms)
        self.model = model
        self.name = model.name
        self.has_routes = model.has_routes
        self.cost_unit = model.cost_unit
        unique = list(dict.fromkeys(points))
        self._index = {p: i for i, p in enumerate(unique)}
        # Costs, which is what callers of a table compare. Where cost is distance (every
        # model but traffic) the same table answers both.
        self._matrix = model.cost_matrix(unique, unique)

    def cost(self, a: Location, b: Location) -> float:
        i, j = self._index.get(a), self._index.get(b)
        if i is None or j is None:
            return self.model.cost(a, b)
        return float(self._matrix[i][j])

    def distance(self, a: Location, b: Location) -> float:
        if self.cost_unit != "m":
            return self.model.distance(a, b)
        return self.cost(a, b)

    def cost_floor(self, metres: float) -> float:
        return self.model.cost_floor(metres)

    def detour_limit(self, metres: float) -> float:
        return self.model.detour_limit(metres)

    def lower_bound(self, a: Location, b: Location) -> float:
        return self.model.lower_bound(a, b)

    def path(self, a: Location, b: Location) -> Sequence[Location]:
        return self.model.path(a, b)

    def snap(self, location: Location) -> Location:
        return self.model.snap(location)
