"""MetricsCollector: per-order and per-dasher statistics over one run.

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
        #: deadhead (dasher to first pickup) per trip, metres — what the assignment
        #: strategies actually minimise, and so the fair basis for comparing them
        self.deadhead_distances: list[float] = []
        #: metres the fleet has actually driven, counting a shared leg once
        self.total_fleet_distance = 0.0
        self.total_assigned = 0
        self.total_delivered = 0
        #: trips dispatched, and how many orders each carried
        self.total_trips = 0
        self.orders_per_trip: list[int] = []
        #: Trips that finished before the horizon, and what they cost. A fixed cutoff leaves
        #: longer trips disproportionately unfinished, so dividing *all* metres driven by
        #: deliveries completed is biased against anything that makes trips longer —
        #: batching especially. Restricting both halves to finished trips removes that.
        self.completed_trips = 0
        self.completed_trip_distance = 0.0
        self.orders_on_completed_trips = 0
        self._delivered_this_trip: dict[str, int] = {}
        #: dasher id -> simulated time it has spent busy
        self._busy_total: dict[str, float] = {}
        #: dasher id -> time its current busy stretch started (absent when idle)
        self._busy_since: dict[str, float] = {}
        self._closed_at: float | None = None
        #: Under traffic only (see enable_traffic); None keeps it out of the output.
        self._traffic: dict[str, Any] | None = None
        #: (predicted, actual) seconds per completed leg, under traffic.
        self.eta_predicted: list[float] = []
        self.eta_actual: list[float] = []

    # -- recording ----------------------------------------------------------------------

    def record_assignment(
        self, orders: list[Order], assignment: Assignment, deadhead: float
    ) -> None:
        """Record one *trip* being committed to a dasher.

        A batched trip commits several orders at once. Latency is per order, but the dasher
        becomes busy exactly once — counting it per order would both double-book the
        busy-stretch guard and inflate utilization above 100%.
        """
        if not orders:
            raise ValueError("an assignment must carry at least one order")
        for order in orders:
            latency = assignment.assigned_at - order.created_at
            if latency < 0:
                raise ValueError(
                    f"negative assignment latency for {order.id!r}: "
                    f"assigned_at={assignment.assigned_at} < created_at={order.created_at}"
                )
            self.assignment_latencies.append(latency)
        # Per trip, not per order: projected_distance describes the whole route, so adding it
        # once per passenger would count the shared legs twice.
        self.assigned_distances.append(assignment.projected_distance)
        self.deadhead_distances.append(deadhead)
        self.total_assigned += len(orders)
        self.total_trips += 1
        self.orders_per_trip.append(len(orders))
        if assignment.dasher_id in self._busy_since:
            raise ValueError(f"dasher {assignment.dasher_id!r} was already busy")
        self._busy_since[assignment.dasher_id] = assignment.assigned_at

    def enable_traffic(self, schedule: dict[str, Any], planning: str) -> None:
        self._traffic = {
            "schedule": schedule,
            "planning": planning,
            "epochs_applied": 0,
            "arcs_changed": 0,
            "full_customizations": 0,
            "partial_customizations": 0,
            "reroutes": 0,
            "reroutes_turned_around": 0,
        }

    def record_traffic_change(self, report: dict[str, Any]) -> None:
        """A new traffic epoch was put in force. Counts only: the wall-clock cost of the
        update is measured by the benchmarks, never stored in a run's output."""
        assert self._traffic is not None
        self._traffic["epochs_applied"] += 1
        self._traffic["arcs_changed"] += report.get("changed_arcs", 0)
        native = report.get("native")
        if native is not None:
            key = "full_customizations" if native["full"] else "partial_customizations"
            self._traffic[key] += 1

    def record_reroute(self, *, turned_around: bool = False) -> None:
        """A closed road stopped a dasher mid-leg and it planned again. ``turned_around``:
        every turn its road allows was closed, so it left the junction as if stopped."""
        assert self._traffic is not None
        self._traffic["reroutes"] += 1
        if turned_around:
            self._traffic["reroutes_turned_around"] += 1

    def record_eta(self, predicted: float, actual: float) -> None:
        """A leg finished: the time its plan predicted, against the time it took."""
        self.eta_predicted.append(predicted)
        self.eta_actual.append(actual)

    def record_leg(self, metres: float) -> None:
        """Record a leg the fleet has actually driven, as each stop is reached.

        Summing this rather than per-order distances is what makes the batching comparison
        fair: two orders sharing a route drive those metres once, and only a fleet-level
        total reflects that.
        """
        self.total_fleet_distance += metres

    def record_delivery(
        self,
        order: Order,
        dasher_id: str,
        at: float,
        distance: float,
        final: bool = True,
    ) -> None:
        """Record a completed delivery, closing the busy stretch once the trip is over."""
        self.fulfillment_times.append(at - order.created_at)
        self.delivered_distances.append(distance)
        self.total_delivered += 1
        self._delivered_this_trip[dasher_id] = self._delivered_this_trip.get(dasher_id, 0) + 1
        if not final:
            # A mid-trip dropoff: the dasher keeps working, so its busy stretch stays open.
            return
        # `distance` at a final dropoff is the whole trip, so this is its true length.
        self.completed_trips += 1
        self.completed_trip_distance += distance
        self.orders_on_completed_trips += self._delivered_this_trip.pop(dasher_id, 1)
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
        """Aggregate into a ``RunSummary``."""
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
            # Fleet distance counts a shared leg once, so it is the figure that moves when
            # batching works; the per-order totals above cannot show that.
            "total_fleet_distance": self.total_fleet_distance,
            "avg_deadhead": mean(self.deadhead_distances),
            "total_deadhead": sum(self.deadhead_distances),
            "total_trips": self.total_trips,
            "avg_orders_per_trip": mean([float(n) for n in self.orders_per_trip]),
            "shared_trips": sum(1 for n in self.orders_per_trip if n > 1),
            "completed_trips": self.completed_trips,
            "completed_trip_distance": self.completed_trip_distance,
            "orders_on_completed_trips": self.orders_on_completed_trips,
            # A batched trip can deliver its first order and then be cut off by the horizon
            # before the second. That order is genuinely delivered but its trip never
            # finished, so it is excluded from the completed-trip figures above. Reporting
            # the count makes the gap explicit instead of an unexplained discrepancy.
            "orders_delivered_on_unfinished_trips": self.total_delivered
            - self.orders_on_completed_trips,
            # The unbiased efficiency figure: metres driven per order delivered, counting
            # only trips that actually finished.
            "distance_per_completed_order": (
                self.completed_trip_distance / self.orders_on_completed_trips
                if self.orders_on_completed_trips
                else 0.0
            ),
            "elapsed": elapsed,
        } | ({"traffic": self.traffic_stats()} if self._traffic is not None else {})

    def traffic_stats(self) -> dict[str, Any]:
        """How the run's travel times compared with what was planned, under traffic."""
        assert self._traffic is not None
        errors = [a - p for p, a in zip(self.eta_predicted, self.eta_actual, strict=True)]
        absolute = [abs(e) for e in errors]
        return {
            **self._traffic,
            "legs": len(errors),
            "drive_time_s": sum(self.eta_actual),
            "predicted_drive_time_s": sum(self.eta_predicted),
            # Positive: legs took longer than planned.
            "eta_mean_error_s": mean(errors),
            "eta_mae_s": mean(absolute),
            "eta_p95_abs_error_s": percentile(absolute, 0.95),
            "eta_max_abs_error_s": max(absolute, default=0.0),
            # Relative to the predicted time, over the legs that took any time at all.
            "eta_mape": mean(
                [
                    abs(a - p) / p
                    for p, a in zip(self.eta_predicted, self.eta_actual, strict=True)
                    if p > 0
                ]
            ),
        }
