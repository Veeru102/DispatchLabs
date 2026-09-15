"""Core data models: locations, orders, dashers, assignments, run summaries."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any, NamedTuple


class Location(NamedTuple):
    """A WGS84 point. Tuple form keeps it cheap and trivially serializable."""

    lat: float
    lon: float


class OrderStatus(StrEnum):
    PENDING = "pending"
    ASSIGNED = "assigned"
    IN_TRANSIT = "in_transit"
    DELIVERED = "delivered"
    UNFULFILLED = "unfulfilled"


class DasherStatus(StrEnum):
    IDLE = "idle"
    EN_ROUTE_PICKUP = "en_route_pickup"
    EN_ROUTE_DROPOFF = "en_route_dropoff"


@dataclass(slots=True)
class Order:
    id: str
    created_at: float
    pickup_location: Location
    dropoff_location: Location
    status: OrderStatus = OrderStatus.PENDING
    dasher_id: str | None = None
    assigned_at: float | None = None
    delivered_at: float | None = None

    def to_record(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "created_at": self.created_at,
            "pickup_location": list(self.pickup_location),
            "dropoff_location": list(self.dropoff_location),
            "status": self.status.value,
            "dasher_id": self.dasher_id,
            "assigned_at": self.assigned_at,
            "delivered_at": self.delivered_at,
        }


@dataclass(slots=True)
class Dasher:
    id: str
    current_location: Location
    status: DasherStatus = DasherStatus.IDLE
    current_order_ids: list[str] = field(default_factory=list)

    def to_record(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "current_location": list(self.current_location),
            "status": self.status.value,
            "current_order_ids": list(self.current_order_ids),
        }


class StopKind(StrEnum):
    PICKUP = "pickup"
    DROPOFF = "dropoff"


class RouteStop(NamedTuple):
    """One stop on a dasher's trip. A batched trip simply has more of them."""

    kind: StopKind
    order_id: str
    location: Location

    def to_record(self) -> dict[str, Any]:
        return {"kind": self.kind.value, "order_id": self.order_id, "location": list(self.location)}


def solo_route(order: Order) -> tuple[RouteStop, ...]:
    """The implied route of a single-order trip: collect it, deliver it."""
    return (
        RouteStop(StopKind.PICKUP, order.id, order.pickup_location),
        RouteStop(StopKind.DROPOFF, order.id, order.dropoff_location),
    )


@dataclass(frozen=True, slots=True)
class Assignment:
    """One dasher's next trip.

    A plain single-order assignment leaves ``route`` empty and is fully described by
    ``order_id``. Batched trips carry an explicit ``route``, because the
    *order of the stops* is a decision the strategy makes — collecting both pickups before
    either dropoff is usually, but not always, the shorter option.
    """

    order_id: str
    dasher_id: str
    assigned_at: float
    projected_distance: float
    route: tuple[RouteStop, ...] = ()

    def __post_init__(self) -> None:
        if not self.route:
            return
        # A malformed route would have the engine deliver an order it never picked up, or
        # strand one on the dasher forever, so it is rejected at construction rather than
        # halfway through a simulation.
        picked: set[str] = set()
        dropped: set[str] = set()
        for stop in self.route:
            if stop.kind is StopKind.PICKUP:
                if stop.order_id in picked:
                    raise ValueError(f"route picks up {stop.order_id!r} twice")
                picked.add(stop.order_id)
            else:
                if stop.order_id not in picked:
                    raise ValueError(f"route drops off {stop.order_id!r} before picking it up")
                if stop.order_id in dropped:
                    raise ValueError(f"route drops off {stop.order_id!r} twice")
                dropped.add(stop.order_id)
        if picked != dropped:
            missing = sorted(picked - dropped)
            raise ValueError(f"route never delivers {missing}")
        if self.route[0].kind is not StopKind.PICKUP or self.route[0].order_id != self.order_id:
            raise ValueError(
                f"route must begin by picking up {self.order_id!r}, "
                f"got {self.route[0].kind.value} of {self.route[0].order_id!r}"
            )

    @property
    def order_ids(self) -> tuple[str, ...]:
        """Every order on this trip, in pickup order."""
        if not self.route:
            return (self.order_id,)
        return tuple(s.order_id for s in self.route if s.kind is StopKind.PICKUP)

    @property
    def is_batched(self) -> bool:
        return len(self.order_ids) > 1

    def to_record(self) -> dict[str, Any]:
        record = asdict(self)
        record["route"] = [s.to_record() for s in self.route]
        return record


@dataclass(frozen=True, slots=True)
class RunSummary:
    strategy_name: str
    scenario_id: str
    total_orders: int
    total_assigned: int
    unassigned_count: int
    avg_assignment_latency: float
    p95_assignment_latency: float
    avg_delivery_distance: float
    avg_dasher_utilization: float
    throughput_per_min: float

    def to_record(self) -> dict[str, Any]:
        return asdict(self)
