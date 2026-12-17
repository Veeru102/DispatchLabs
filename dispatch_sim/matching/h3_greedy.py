"""H3-indexed greedy matching: same decision as the naive scan, a fraction of the work.

The only thing that changes from :class:`NaiveGreedyStrategy` is *how* the
nearest idle dasher is found — an expanding H3 ring search instead of a full pool scan. The
dasher chosen is the same one, and there is a test asserting exactly that over hundreds of
randomised layouts, because an index that quietly returns second-best would invalidate every
comparison the benchmark makes.
"""

from __future__ import annotations

from dispatch_sim.dashers import DasherPool
from dispatch_sim.geo import GeoIndex
from dispatch_sim.geo.nearest import NearestDasherIndex
from dispatch_sim.matching.base import MatchingStrategy
from dispatch_sim.models import Assignment, Order


class MissingGeoIndexError(RuntimeError):
    """Raised when the strategy is run without the index it needs."""


class H3GreedyStrategy(MatchingStrategy):
    """Assign each order to its nearest idle dasher, found via H3 ring expansion."""

    name = "h3_greedy"
    requires_geo = True

    def assign(
        self,
        orders: list[Order],
        pool: DasherPool,
        geo: GeoIndex | None,
        now: float,
    ) -> list[Assignment]:
        if geo is None:
            raise MissingGeoIndexError(
                f"{self.name} needs a GeoIndex; the engine builds one when "
                "MatchingStrategy.requires_geo is True"
            )
        if not isinstance(geo, NearestDasherIndex):
            raise MissingGeoIndexError(
                f"{self.name} needs a nearest-dasher index, got {type(geo).__name__}"
            )

        assignments: list[Assignment] = []
        if not geo:
            return assignments
        # Claimed within this call only. The index still holds these dashers — the engine
        # removes them when it applies the assignment — so they must be excluded here or a
        # second order in the same batch could take one that is already spoken for.
        claimed: set[str] = set()

        for order in orders:
            if len(claimed) == len(geo):
                break
            dasher_id, _, examined = geo.nearest_with_cost(order.pickup_location, exclude=claimed)
            self.candidates_scanned += examined
            if dasher_id is None:
                continue
            claimed.add(dasher_id)
            assignments.append(
                Assignment(
                    order_id=order.id,
                    dasher_id=dasher_id,
                    assigned_at=now,
                    projected_distance=self.travel.trip_distance(
                        geo.location_of(dasher_id), order.pickup_location, order.dropoff_location
                    ),
                )
            )

        return assignments
