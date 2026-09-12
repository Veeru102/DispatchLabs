"""MetricsCollector: the numbers this whole project exists to produce.

Everything is recorded at the simulated moment it actually happens — an assignment when the
dasher is committed, a delivery when the dropoff event fires — never projected forward at
assignment time. Counting a delivery before it happens would silently inflate throughput
for any run whose horizon cuts off mid-trip, which is most of them.
"""

from __future__ import annotations

from typing import Any

from dispatch_sim.metrics.summary import mean, percentile
from dispatch_sim.models import Assignment, Order, RunSummary


class MetricsCollector:
    """Accumulates per-order and per-dasher statistics over one run."""

    def __init__(self, num_dashers: int) -> None:
        self.num_dashers = num_dashers
        #: assignment latency per assigned order, seconds (assigned_at - created_at)
        self.assignment_latencies: list[float] = []
        #: projected trip distance per assigned order, metres
        self.assigned_distances: list[float] = []
        #: end-to-end time per delivered order, seconds (delivered_at - created_at)
        self.fulfillment_times: list[float] = []
        #: realised trip distance per delivered order, metres
        self.delivered_distances: list[float] = []
        self.total_assigned = 0
        self.total_delivered = 0
        #: dasher id -> simulated time it has spent busy
        self._busy_total: dict[str, float] = {}
        #: dasher id -> time its current busy stretch started (absent when idle)
        self._busy_since: dict[str, float] = {}
        self._closed_at: float | None = None

    # -- recording ----------------------------------------------------------------------

    def record_assignment(self, order: Order, assignment: Assignment) -> None:
        """Record an order being committed to a dasher (spec Flow A step 5)."""
        latency = assignment.assigned_at - order.created_at
        if latency < 0:
            raise ValueError(
                f"negative assignment latency for {order.id!r}: "
                f"assigned_at={assignment.assigned_at} < created_at={order.created_at}"
            )
        self.assignment_latencies.append(latency)
        self.assigned_distances.append(assignment.projected_distance)
        self.total_assigned += 1
        if assignment.dasher_id in self._busy_since:
            raise ValueError(f"dasher {assignment.dasher_id!r} was already busy")
        self._busy_since[assignment.dasher_id] = assignment.assigned_at

    def record_delivery(self, order: Order, dasher_id: str, at: float, distance: float) -> None:
        """Record a completed delivery and close the dasher's busy stretch."""
        self.fulfillment_times.append(at - order.created_at)
        self.delivered_distances.append(distance)
        self.total_delivered += 1
        started = self._busy_since.pop(dasher_id, None)
        if started is not None:
            self._busy_total[dasher_id] = self._busy_total.get(dasher_id, 0.0) + (at - started)

    def close(self, now: float) -> None:
        """Finalise the run at ``now``, charging dashers still mid-trip for their open time."""
        for dasher_id, started in self._busy_since.items():
            self._busy_total[dasher_id] = self._busy_total.get(dasher_id, 0.0) + max(
                0.0, now - started
            )
        self._busy_since.clear()
        self._closed_at = now

    # -- aggregates ---------------------------------------------------------------------

    @property
    def total_busy_time(self) -> float:
        return sum(self._busy_total.values())

    def utilization(self, elapsed: float) -> float:
        """Fraction of total dasher-time spent on a trip, in ``[0, 1]``."""
        capacity = self.num_dashers * elapsed
        if capacity <= 0:
            return 0.0
        return self.total_busy_time / capacity

    def throughput_per_min(self, elapsed: float) -> float:
        """Completed deliveries per simulated minute."""
        if elapsed <= 0:
            return 0.0
        return self.total_delivered / (elapsed / 60.0)

    def summary(
        self,
        *,
        strategy_name: str,
        scenario_id: str,
        total_orders: int,
        elapsed: float,
    ) -> RunSummary:
        """Aggregate into the spec §8 ``RunSummary``."""
        return RunSummary(
            strategy_name=strategy_name,
            scenario_id=scenario_id,
            total_orders=total_orders,
            total_assigned=self.total_assigned,
            unassigned_count=total_orders - self.total_assigned,
            avg_assignment_latency=mean(self.assignment_latencies),
            p95_assignment_latency=percentile(self.assignment_latencies, 0.95),
            avg_delivery_distance=mean(self.assigned_distances),
            avg_dasher_utilization=self.utilization(elapsed),
            throughput_per_min=self.throughput_per_min(elapsed),
        )

    def extra_stats(self, elapsed: float) -> dict[str, Any]:
        """Metrics that do not fit ``RunSummary``'s fixed shape but are worth reporting."""
        return {
            "total_delivered": self.total_delivered,
            "fulfillment_rate": (
                self.total_delivered / self.total_assigned if self.total_assigned else 0.0
            ),
            "avg_fulfillment_time": mean(self.fulfillment_times),
            "p95_fulfillment_time": percentile(self.fulfillment_times, 0.95),
            "avg_delivered_distance": mean(self.delivered_distances),
            "total_delivered_distance": sum(self.delivered_distances),
            "total_busy_time": self.total_busy_time,
            "elapsed": elapsed,
        }
