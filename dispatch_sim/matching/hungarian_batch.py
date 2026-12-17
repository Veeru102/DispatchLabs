"""Globally optimal one-to-one assignment over a batch of orders.

Greedy matching is optimal for one order and can be arbitrarily bad for several at once:
serving the first order with the dasher that two later orders both needed is a decision it
can never revisit. Buffering a window of orders and solving the whole bipartite assignment
at once fixes that, at the cost of the window's delay and a solver call.

The cost is the **deadhead** — dasher to pickup — not the whole trip. The pickup-to-dropoff
leg is identical whichever dasher takes the order, so including it would add a per-order
constant that changes nothing when every order is served, but would quietly bias *which*
orders get served when dashers are scarce, preferring short deliveries over nearby ones.
Deadhead is also exactly what the greedy strategies minimise, so the comparison is like for
like.

Candidate pruning keeps the matrix small: each order contributes only its
nearest handful of dashers rather than every dasher in the city. Pairs the solver picks that
were never real candidates are dropped afterwards — see :data:`_UNREACHABLE`.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from dispatch_sim.dashers import DasherPool
from dispatch_sim.geo import GeoIndex
from dispatch_sim.geo.nearest import NearestDasherIndex
from dispatch_sim.matching.base import MatchingStrategy
from dispatch_sim.models import Assignment, Location, Order
from dispatch_sim.travel import TravelModel

#: Filler cost for an (order, dasher) pair that is not a real candidate. A finite sentinel
#: rather than ``inf`` because ``linear_sum_assignment`` rejects a matrix it cannot fully
#: cover; pairs that come back holding this value are discarded instead of assigned.
_UNREACHABLE = 1e12

#: Nearest dashers offered per order. Large enough that the solver has room to trade one
#: order's dasher for another's, small enough that the matrix stays far smaller than the pool.
DEFAULT_CANDIDATES_PER_ORDER = 12

#: Most orders handed to the solver in one window, oldest first.
#:
#: An undersupplied run grows its pending queue without bound, and the solver is roughly
#: cubic in the number of rows, so an uncapped window eventually costs more than the
#: simulation it is part of — measured at 3s of wall time for a single 20-minute run before
#: this cap existed. Taking the *oldest* orders also gives the queue a fairness property it
#: otherwise lacks: minimising total distance has no notion of waiting time, so without a
#: FIFO prefix an awkwardly-placed order can be passed over indefinitely.
DEFAULT_MAX_ORDERS_PER_SOLVE = 128


class HungarianBatchStrategy(MatchingStrategy):
    """Minimise total deadhead across a whole batch with the Hungarian algorithm."""

    name = "hungarian_batch"
    requires_geo = True
    batch_mode = True

    def __init__(
        self,
        candidates_per_order: int = DEFAULT_CANDIDATES_PER_ORDER,
        max_orders_per_solve: int = DEFAULT_MAX_ORDERS_PER_SOLVE,
        travel: TravelModel | None = None,
    ) -> None:
        super().__init__(travel=travel)
        if candidates_per_order <= 0:
            raise ValueError("candidates_per_order must be positive")
        if max_orders_per_solve <= 0:
            raise ValueError("max_orders_per_solve must be positive")
        self.candidates_per_order = candidates_per_order
        self.max_orders_per_solve = max_orders_per_solve

    def reset_stats(self) -> None:
        super().reset_stats()
        self.solver_calls = 0
        self.solver_rows = 0
        self.solver_cols = 0
        #: Wall-clock seconds inside the solver. Deliberately *not* part of the serialized
        #: run output — it varies between machines and would break byte-determinism.
        self.solve_seconds = 0.0

    def assign(
        self,
        orders: list[Order],
        pool: DasherPool,
        geo: GeoIndex | None,
        now: float,
    ) -> list[Assignment]:
        if not isinstance(geo, NearestDasherIndex):
            raise TypeError(f"{self.name} needs a nearest-dasher index, got {type(geo).__name__}")
        if not orders or not geo:
            return []
        # Oldest first: bounds the solver and keeps long-waiting orders from being skipped.
        orders = orders[: self.max_orders_per_solve]

        columns, cost = self._cost_matrix([o.pickup_location for o in orders], geo)
        if not columns:
            return []

        started = time.perf_counter()
        rows, cols = linear_sum_assignment(cost)
        self.solve_seconds += time.perf_counter() - started
        self.solver_calls += 1
        self.solver_rows += len(orders)
        self.solver_cols += len(columns)

        return [
            self._to_assignment(orders[r], columns[c], geo, now)
            for r, c in zip(rows, cols, strict=True)
            # A pair at the sentinel means the solver had no real candidate left for that
            # order, not that this dasher should take it.
            if cost[r, c] < _UNREACHABLE
        ]

    def _cost_matrix(
        self, starts: list[Location], geo: NearestDasherIndex
    ) -> tuple[list[str], np.ndarray]:
        """Rows are the given start points (one per order or trip); columns are the union
        of their nearest candidates. Cost is deadhead from dasher to start."""
        per_row: list[dict[str, float]] = []
        columns: dict[str, None] = {}  # insertion-ordered, so column order is deterministic
        for start in starts:
            candidates = geo.k_nearest(start, self.candidates_per_order)
            self.candidates_scanned += len(candidates)
            per_row.append(dict(candidates))
            for dasher_id, _ in candidates:
                columns.setdefault(dasher_id, None)

        column_ids = list(columns)
        index_of = {dasher_id: i for i, dasher_id in enumerate(column_ids)}
        cost = np.full((len(starts), len(column_ids)), _UNREACHABLE, dtype=float)
        for row, distances in enumerate(per_row):
            for dasher_id, distance in distances.items():
                cost[row, index_of[dasher_id]] = distance
        return column_ids, cost

    def _to_assignment(
        self, order: Order, dasher_id: str, geo: NearestDasherIndex, now: float
    ) -> Assignment:
        return Assignment(
            order_id=order.id,
            dasher_id=dasher_id,
            assigned_at=now,
            projected_distance=self.travel.trip_distance(
                geo.location_of(dasher_id), order.pickup_location, order.dropoff_location
            ),
        )
