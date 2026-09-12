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


@dataclass(frozen=True, slots=True)
class Assignment:
    order_id: str
    dasher_id: str
    assigned_at: float
    projected_distance: float

    def to_record(self) -> dict[str, Any]:
        return asdict(self)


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
