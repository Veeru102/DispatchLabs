"""Simulation clock, event types, and the deterministic event queue.

The event queue is a min-heap keyed by ``(time, sequence_number)``. The sequence number is
assigned monotonically at push time, so two events with the same timestamp always pop in
insertion order. Because sequence numbers are unique, heap comparison never falls through
to comparing ``Event`` objects themselves.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, ClassVar

from dispatch_sim.models import Order


class EventKind(StrEnum):
    ORDER_ARRIVED = "order_arrived"
    DASHER_DISPATCHED = "dasher_dispatched"
    ARRIVED_AT_PICKUP = "arrived_at_pickup"
    DELIVERY_COMPLETED = "delivery_completed"
    DASHER_IDLE = "dasher_idle"
    BATCH_WINDOW_CLOSED = "batch_window_closed"
    SIMULATION_ENDED = "simulation_ended"
    TRAFFIC_CHANGED = "traffic_changed"
    DASHER_REROUTED = "dasher_rerouted"


@dataclass(frozen=True, slots=True)
class Event:
    """Base event. Subclasses set ``kind`` and add payload fields."""

    time: float
    kind: ClassVar[EventKind]

    def payload(self) -> dict[str, Any]:
        """Serializable, JSON-friendly payload (excluding ``time``/``kind``)."""
        return {}

    def to_record(self) -> dict[str, Any]:
        return {"time": self.time, "kind": self.kind.value, **self.payload()}


@dataclass(frozen=True, slots=True)
class OrderArrived(Event):
    order: Order
    kind: ClassVar[EventKind] = EventKind.ORDER_ARRIVED

    def payload(self) -> dict[str, Any]:
        return {"order_id": self.order.id}


@dataclass(frozen=True, slots=True)
class DasherDispatched(Event):
    """A dasher has been assigned an order and departs toward pickup."""

    dasher_id: str
    order_id: str
    #: Further orders riding along on a batched trip, after ``order_id``.
    extra_order_ids: tuple[str, ...] = ()
    kind: ClassVar[EventKind] = EventKind.DASHER_DISPATCHED

    def payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"dasher_id": self.dasher_id, "order_id": self.order_id}
        if self.extra_order_ids:
            payload["extra_order_ids"] = list(self.extra_order_ids)
        return payload


@dataclass(frozen=True, slots=True)
class ArrivedAtPickup(Event):
    dasher_id: str
    order_id: str
    #: False when a batched trip still has another pickup to make, so the dasher stays in
    #: ``EN_ROUTE_PICKUP`` rather than switching to delivering.
    final: bool = True
    #: Metres driven to reach this stop. Engine bookkeeping, deliberately not serialized.
    leg_distance: float = 0.0
    kind: ClassVar[EventKind] = EventKind.ARRIVED_AT_PICKUP

    def payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"dasher_id": self.dasher_id, "order_id": self.order_id}
        if not self.final:
            payload["final"] = False
        return payload


@dataclass(frozen=True, slots=True)
class DeliveryCompleted(Event):
    dasher_id: str
    order_id: str
    #: False when a batched trip still has another order aboard, so the dasher does not go
    #: idle at this stop.
    final: bool = True
    #: Metres driven to reach this stop. Engine bookkeeping, deliberately not serialized.
    leg_distance: float = 0.0
    #: Metres driven since the trip began, used to attribute a distance to this order. On a
    #: batched trip the shared legs count toward both orders, which is why the fleet total
    #: is tracked separately rather than summed from these.
    trip_distance_so_far: float = 0.0
    kind: ClassVar[EventKind] = EventKind.DELIVERY_COMPLETED

    def payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"dasher_id": self.dasher_id, "order_id": self.order_id}
        if not self.final:
            payload["final"] = False
        return payload


@dataclass(frozen=True, slots=True)
class DasherIdle(Event):
    dasher_id: str
    kind: ClassVar[EventKind] = EventKind.DASHER_IDLE

    def payload(self) -> dict[str, Any]:
        return {"dasher_id": self.dasher_id}


@dataclass(frozen=True, slots=True)
class BatchWindowClosed(Event):
    kind: ClassVar[EventKind] = EventKind.BATCH_WINDOW_CLOSED


@dataclass(frozen=True, slots=True)
class TrafficChanged(Event):
    """A new traffic epoch begins: road times (and closures) change from this instant."""

    epoch: int
    kind: ClassVar[EventKind] = EventKind.TRAFFIC_CHANGED

    def payload(self) -> dict[str, Any]:
        return {"epoch": self.epoch}


@dataclass(frozen=True, slots=True)
class DasherRerouted(Event):
    """A dasher reached a junction whose next road on its route had closed, and plans again
    from there."""

    dasher_id: str
    kind: ClassVar[EventKind] = EventKind.DASHER_REROUTED

    def payload(self) -> dict[str, Any]:
        return {"dasher_id": self.dasher_id}


@dataclass(frozen=True, slots=True)
class SimulationEnded(Event):
    kind: ClassVar[EventKind] = EventKind.SIMULATION_ENDED


class EmptyQueueError(LookupError):
    """Raised when popping/peeking an empty ``EventQueue``."""


@dataclass(slots=True)
class _Entry:
    """Heap entry. Ordering is fully determined by ``(time, seq)``; ``event`` is never compared."""

    time: float
    seq: int
    event: Event = field(compare=False)

    def __lt__(self, other: _Entry) -> bool:
        return (self.time, self.seq) < (other.time, other.seq)


class EventQueue:
    """Min-heap of events keyed by ``(time, insertion sequence)``."""

    def __init__(self) -> None:
        self._heap: list[_Entry] = []
        self._seq = itertools.count()
        self._pushed = 0

    def push(self, event: Event) -> int:
        """Enqueue ``event`` and return its sequence number."""
        if event.time < 0 or event.time != event.time:  # negative or NaN
            raise ValueError(f"event time must be a non-negative number, got {event.time!r}")
        seq = next(self._seq)
        heapq.heappush(self._heap, _Entry(event.time, seq, event))
        self._pushed += 1
        return seq

    def pop(self) -> Event:
        if not self._heap:
            raise EmptyQueueError("pop from empty EventQueue")
        return heapq.heappop(self._heap).event

    def peek(self) -> Event:
        if not self._heap:
            raise EmptyQueueError("peek at empty EventQueue")
        return self._heap[0].event

    def peek_time(self) -> float | None:
        return self._heap[0].time if self._heap else None

    def __len__(self) -> int:
        return len(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    @property
    def total_pushed(self) -> int:
        """Number of events ever pushed (useful for run statistics)."""
        return self._pushed


class SimulationClock:
    """Owns simulated time. Advances only via events, never wall-clock."""

    def __init__(self, start: float = 0.0) -> None:
        if start < 0:
            raise ValueError("start time must be non-negative")
        self._now = start

    @property
    def now(self) -> float:
        return self._now

    def advance_to(self, time: float) -> None:
        """Move the clock forward to ``time``. Moving backwards is a bug, so it raises."""
        if time < self._now:
            raise ValueError(f"clock cannot move backwards: now={self._now}, requested={time}")
        self._now = time
