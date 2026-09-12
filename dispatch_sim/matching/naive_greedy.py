"""Naive greedy matching: the O(n)-scan baseline every other strategy is measured against.

Spec Flow A step 3: for each order, linear-scan every currently idle dasher, compute the
haversine distance to the order's pickup, and take the minimum. No index, no batching, no
lookahead — deliberately so. This is the baseline whose scan cost the H3 milestone exists
to beat, so it must stay an honest full scan.
"""

from __future__ import annotations

from dispatch_sim.dashers import DasherPool
from dispatch_sim.geo import GeoIndex
from dispatch_sim.geo.distance import haversine, trip_distance
from dispatch_sim.matching.base import MatchingStrategy
from dispatch_sim.models import Assignment, Order


class NaiveGreedyStrategy(MatchingStrategy):
    """Assign each order to the idle dasher closest to its pickup location."""

    name = "naive"

    def assign(
        self,
        orders: list[Order],
        pool: DasherPool,
        geo: GeoIndex | None,
        now: float,
    ) -> list[Assignment]:
        """Greedily match orders in the order given, nearest-idle-dasher first.

        ``geo`` is ignored: scanning the whole pool is the entire point of this strategy.

        Orders are processed oldest-first (the engine passes them in arrival order), so an
        order that has been waiting is never starved by a newer one. Within one call a
        dasher is claimed at most once; the pool itself is left untouched — the engine
        applies the returned assignments.
        """
        assignments: list[Assignment] = []
        # Snapshot once: insertion-ordered, so ties below break deterministically.
        idle = pool.idle_dashers()
        if not idle:
            return assignments
        claimed: set[str] = set()

        for order in orders:
            if len(claimed) == len(idle):
                break  # every idle dasher is spoken for; remaining orders stay pending

            best = None
            best_pickup_distance = float("inf")
            for dasher in idle:
                if dasher.id in claimed:
                    continue
                self.candidates_scanned += 1
                # Select on distance to pickup (spec Flow A step 3). The dropoff leg is
                # identical for every candidate, so it cannot change the argmin, but
                # selecting on it would be the wrong thing the moment batching arrives.
                d = haversine(dasher.current_location, order.pickup_location)
                if d < best_pickup_distance:
                    best_pickup_distance = d
                    best = dasher

            if best is None:
                continue
            claimed.add(best.id)
            assignments.append(
                Assignment(
                    order_id=order.id,
                    dasher_id=best.id,
                    assigned_at=now,
                    projected_distance=trip_distance(
                        best.current_location, order.pickup_location, order.dropoff_location
                    ),
                )
            )

        return assignments
