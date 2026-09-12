"""DasherPool: source of truth for dasher state and "who is idle".

State machine per dasher::

    IDLE --dispatch--> EN_ROUTE_PICKUP --arrive_at_pickup--> EN_ROUTE_DROPOFF
         ^                                                            |
         +---------------------- complete_delivery --------------------+

Any other transition raises ``InvalidTransitionError``. Silent acceptance of a bad transition
would corrupt utilization/fulfillment metrics without any visible failure, so we fail loudly.

Determinism note: idle dashers are tracked in an insertion-ordered ``dict`` rather than a
``set`` because iteration over a ``set[str]`` depends on ``PYTHONHASHSEED``. Anything that
needs a *sequence* of idle dashers must use :meth:`DasherPool.idle_dashers`, never iterate
the set returned by :meth:`DasherPool.get_idle_ids`.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Iterator

from dispatch_sim.config import AreaBounds
from dispatch_sim.models import Dasher, DasherStatus, Location
from dispatch_sim.world import UniformBoxWorld, World

# Self-transitions are the batched trip (Milestone 4): a dasher carrying two orders visits
# two pickups in a row, then two dropoffs, and stays in the same phase in between. Every
# other transition is still rejected.
_ALLOWED_TRANSITIONS: dict[DasherStatus, frozenset[DasherStatus]] = {
    DasherStatus.IDLE: frozenset({DasherStatus.EN_ROUTE_PICKUP}),
    DasherStatus.EN_ROUTE_PICKUP: frozenset(
        {DasherStatus.EN_ROUTE_PICKUP, DasherStatus.EN_ROUTE_DROPOFF}
    ),
    DasherStatus.EN_ROUTE_DROPOFF: frozenset({DasherStatus.EN_ROUTE_DROPOFF, DasherStatus.IDLE}),
}


class InvalidTransitionError(ValueError):
    """Raised on a dasher status transition that the state machine does not allow."""


class UnknownDasherError(KeyError):
    """Raised when a dasher id is not registered in the pool."""


def random_location(bounds: AreaBounds, rng: random.Random) -> Location:
    """Uniform point within ``bounds`` (uniform in lat/lon, which is fine for a city-sized box)."""
    return Location(
        lat=rng.uniform(bounds.min_lat, bounds.max_lat),
        lon=rng.uniform(bounds.min_lon, bounds.max_lon),
    )


def spawn_dashers(
    count: int,
    bounds: AreaBounds,
    rng: random.Random,
    world: World | None = None,
) -> list[Dasher]:
    """Create ``count`` idle dashers at random locations. IDs are zero-padded and sequential."""
    if count < 0:
        raise ValueError("count must be non-negative")
    placement = world or UniformBoxWorld(bounds)
    width = max(4, len(str(max(count - 1, 0))))
    return [
        Dasher(id=f"dasher-{i:0{width}d}", current_location=placement.sample(rng))
        for i in range(count)
    ]


class DasherPool:
    """Owns all ``Dasher`` objects and enforces their state transitions."""

    def __init__(self, dashers: Iterable[Dasher] = ()) -> None:
        self._dashers: dict[str, Dasher] = {}
        self._idle: dict[str, None] = {}  # insertion-ordered "set"
        # Transition counters — cheap bookkeeping that later feeds utilization metrics.
        self.dispatch_count = 0
        self.delivery_count = 0
        for dasher in dashers:
            self.add(dasher)

    # -- registration -------------------------------------------------------------------

    def add(self, dasher: Dasher) -> None:
        if dasher.id in self._dashers:
            raise ValueError(f"duplicate dasher id {dasher.id!r}")
        self._dashers[dasher.id] = dasher
        if dasher.status is DasherStatus.IDLE:
            self._idle[dasher.id] = None

    def get(self, dasher_id: str) -> Dasher:
        try:
            return self._dashers[dasher_id]
        except KeyError:
            raise UnknownDasherError(dasher_id) from None

    def __contains__(self, dasher_id: object) -> bool:
        return dasher_id in self._dashers

    def __len__(self) -> int:
        return len(self._dashers)

    def __iter__(self) -> Iterator[Dasher]:
        """Iterate all dashers in registration order (deterministic)."""
        return iter(self._dashers.values())

    # -- queries ------------------------------------------------------------------------

    def get_idle_ids(self) -> frozenset[str]:
        """Unordered membership view. Do not iterate this when order matters."""
        return frozenset(self._idle)

    def idle_dashers(self) -> list[Dasher]:
        """Idle dashers in the order they became idle (deterministic)."""
        return [self._dashers[did] for did in self._idle]

    def is_idle(self, dasher_id: str) -> bool:
        return dasher_id in self._idle

    @property
    def idle_count(self) -> int:
        return len(self._idle)

    @property
    def busy_count(self) -> int:
        return len(self._dashers) - len(self._idle)

    def status_counts(self) -> dict[str, int]:
        counts = dict.fromkeys((s.value for s in DasherStatus), 0)
        for dasher in self._dashers.values():
            counts[dasher.status.value] += 1
        return counts

    # -- transitions --------------------------------------------------------------------

    def update_status(self, dasher_id: str, status: DasherStatus) -> None:
        """Generic transition. Raises ``InvalidTransitionError`` if not allowed."""
        dasher = self.get(dasher_id)
        if status not in _ALLOWED_TRANSITIONS[dasher.status]:
            raise InvalidTransitionError(
                f"dasher {dasher_id!r}: {dasher.status.value} -> {status.value} is not allowed"
            )
        dasher.status = status
        if status is DasherStatus.IDLE:
            self._idle[dasher_id] = None
        else:
            self._idle.pop(dasher_id, None)

    def dispatch(self, dasher_id: str, *order_ids: str) -> None:
        """IDLE -> EN_ROUTE_PICKUP, attaching every order on the trip to the dasher.

        One trip is one dispatch however many orders it carries, which is what makes
        ``dispatch_count`` the trip count that batching is meant to reduce.
        """
        if not order_ids:
            raise ValueError(f"dasher {dasher_id!r}: dispatch needs at least one order")
        if len(set(order_ids)) != len(order_ids):
            raise ValueError(f"dasher {dasher_id!r}: duplicate order in {order_ids}")
        # Explicit, because EN_ROUTE_PICKUP -> EN_ROUTE_PICKUP is a legal transition now that
        # batched trips make several pickups in a row. Leaning on the transition table alone
        # would let a second dispatch quietly double-book a dasher already on a trip.
        current = self.get(dasher_id).status
        if current is not DasherStatus.IDLE:
            raise InvalidTransitionError(
                f"dasher {dasher_id!r} is {current.value}, only an idle dasher can be dispatched"
            )
        self.update_status(dasher_id, DasherStatus.EN_ROUTE_PICKUP)
        self._dashers[dasher_id].current_order_ids.extend(order_ids)
        self.dispatch_count += 1

    def arrive_at_pickup(self, dasher_id: str, final: bool = True) -> None:
        """Collect one order. ``final=False`` keeps the dasher heading to another pickup."""
        self.update_status(
            dasher_id,
            DasherStatus.EN_ROUTE_DROPOFF if final else DasherStatus.EN_ROUTE_PICKUP,
        )

    def complete_delivery(
        self,
        dasher_id: str,
        new_location: Location | None = None,
        order_id: str | None = None,
        final: bool = True,
    ) -> None:
        """Drop one order off, relocating the dasher there.

        ``final=False`` is an intermediate stop on a batched trip: that order leaves the
        dasher but the dasher stays busy and does not rejoin the idle pool.
        """
        self.update_status(dasher_id, DasherStatus.IDLE if final else DasherStatus.EN_ROUTE_DROPOFF)
        dasher = self._dashers[dasher_id]
        if final:
            dasher.current_order_ids.clear()
        elif order_id is not None:
            try:
                dasher.current_order_ids.remove(order_id)
            except ValueError:
                raise ValueError(
                    f"dasher {dasher_id!r} is not carrying order {order_id!r}"
                ) from None
        if new_location is not None:
            dasher.current_location = new_location
        self.delivery_count += 1

    # -- serialization ------------------------------------------------------------------

    def to_records(self) -> list[dict[str, object]]:
        return [d.to_record() for d in self._dashers.values()]
