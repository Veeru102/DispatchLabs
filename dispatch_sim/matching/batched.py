"""Heuristic order batching on top of the batch window (spec M6).

Identical to :class:`HungarianBatchStrategy` except for one step: before solving, orders that
are worth carrying together are fused into a single trip. The solver then assigns *trips* to
dashers rather than orders, so a paired trip occupies one dasher instead of two.

Splitting it this way keeps the comparison clean. ``hungarian_batch`` and ``batched`` share a
window, a candidate-pruning rule and a solver, so any difference between their results is
attributable to the pairing decision alone — which is the number this milestone is meant to
produce.

Deciding *which* orders to pair lives in :mod:`dispatch_sim.batching.pairing`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from dispatch_sim.batching.pairing import (
    DEFAULT_MAX_DETOUR_M,
    DEFAULT_MAX_ORDERS_TO_PAIR,
    pair_orders,
)
from dispatch_sim.dashers import DasherPool
from dispatch_sim.geo import GeoIndex
from dispatch_sim.geo.h3_index import H3GeoIndex
from dispatch_sim.matching.hungarian_batch import (
    _UNREACHABLE,
    DEFAULT_CANDIDATES_PER_ORDER,
    DEFAULT_MAX_ORDERS_PER_SOLVE,
    HungarianBatchStrategy,
)
from dispatch_sim.models import Assignment, Location, Order, RouteStop, StopKind
from dispatch_sim.travel import TravelModel


@dataclass(frozen=True, slots=True)
class _Trip:
    """One unit of work for the solver: a single order, or a pair sharing a route."""

    orders: tuple[Order, ...]
    stops: tuple[RouteStop, ...]

    @property
    def start(self) -> Location:
        return self.orders[0].pickup_location

    @property
    def lead_order_id(self) -> str:
        return self.orders[0].id

    def onward_distance(self, travel: TravelModel) -> float:
        """Metres travelled from the first pickup to the last dropoff.

        Takes the model rather than holding one: a trip is route geometry, and the same
        geometry costs different amounts under different travel models.
        """
        return sum(
            travel.distance(self.stops[i].location, self.stops[i + 1].location)
            for i in range(len(self.stops) - 1)
        )


class BatchedStrategy(HungarianBatchStrategy):
    """Pair compatible orders into shared trips, then assign trips optimally."""

    name = "batched"
    requires_geo = True
    batch_mode = True

    def __init__(
        self,
        candidates_per_order: int = DEFAULT_CANDIDATES_PER_ORDER,
        max_detour_m: float = DEFAULT_MAX_DETOUR_M,
        max_orders_per_solve: int = DEFAULT_MAX_ORDERS_PER_SOLVE,
        max_orders_to_pair: int = DEFAULT_MAX_ORDERS_TO_PAIR,
        travel: TravelModel | None = None,
    ) -> None:
        super().__init__(
            candidates_per_order=candidates_per_order,
            max_orders_per_solve=max_orders_per_solve,
            travel=travel,
        )
        if max_detour_m < 0:
            raise ValueError("max_detour_m must be non-negative")
        self.max_detour_m = max_detour_m
        self.max_orders_to_pair = max_orders_to_pair

    def reset_stats(self) -> None:
        super().reset_stats()
        #: Trips carrying two orders, and orders that travelled on one.
        self.pairs_formed = 0
        self.orders_paired = 0

    def assign(
        self,
        orders: list[Order],
        pool: DasherPool,
        geo: GeoIndex | None,
        now: float,
    ) -> list[Assignment]:
        if not isinstance(geo, H3GeoIndex):
            raise TypeError(f"{self.name} needs an H3GeoIndex, got {type(geo).__name__}")
        if not orders or not geo:
            return []
        # Same cap as the unbatched solver, and it matters more here: pairing compares every
        # order against every other, so an uncapped backlog is quadratic before the solve.
        orders = orders[: self.max_orders_per_solve]

        trips = self._build_trips(orders)
        columns, cost = self._trip_cost_matrix(trips, geo)
        if not columns:
            return []

        started = time.perf_counter()
        rows, cols = linear_sum_assignment(cost)
        self.solve_seconds += time.perf_counter() - started
        self.solver_calls += 1
        self.solver_rows += len(trips)
        self.solver_cols += len(columns)

        return [
            self._to_assignment(trips[r], columns[c], geo, now)
            for r, c in zip(rows, cols, strict=True)
            if cost[r, c] < _UNREACHABLE
        ]

    def _build_trips(self, orders: list[Order]) -> list[_Trip]:
        pairs, singles = pair_orders(
            orders, self.max_detour_m, self.max_orders_to_pair, self.travel
        )
        self.pairs_formed += len(pairs)
        self.orders_paired += 2 * len(pairs)

        trips = [_Trip(orders=(first, second), stops=stops) for first, second, stops in pairs]
        trips.extend(_Trip(orders=(order,), stops=_solo_stops(order)) for order in singles)
        # Pairs first, then singles, each already in a deterministic order; the solver sees
        # the same matrix layout every run.
        return trips

    def _trip_cost_matrix(
        self, trips: list[_Trip], geo: H3GeoIndex
    ) -> tuple[list[str], np.ndarray]:
        """Cost is the deadhead to a trip's first pickup, as for the unbatched solver."""
        per_trip: list[dict[str, float]] = []
        columns: dict[str, None] = {}
        for trip in trips:
            candidates = geo.k_nearest(trip.start, self.candidates_per_order)
            self.candidates_scanned += len(candidates)
            per_trip.append(dict(candidates))
            for dasher_id, _ in candidates:
                columns.setdefault(dasher_id, None)

        column_ids = list(columns)
        index_of = {dasher_id: i for i, dasher_id in enumerate(column_ids)}
        cost = np.full((len(trips), len(column_ids)), _UNREACHABLE, dtype=float)
        for row, distances in enumerate(per_trip):
            for dasher_id, distance in distances.items():
                cost[row, index_of[dasher_id]] = distance
        return column_ids, cost

    def _to_assignment(  # type: ignore[override]
        self, trip: _Trip, dasher_id: str, geo: H3GeoIndex, now: float
    ) -> Assignment:
        deadhead = self.travel.distance(geo.location_of(dasher_id), trip.start)
        return Assignment(
            order_id=trip.lead_order_id,
            dasher_id=dasher_id,
            assigned_at=now,
            projected_distance=deadhead + trip.onward_distance(self.travel),
            # A solo trip needs no explicit route; the engine's default pickup-then-dropoff
            # handling already describes it, and leaving it empty keeps single-order output
            # identical to the other strategies'.
            route=trip.stops if len(trip.orders) > 1 else (),
        )


def _solo_stops(order: Order) -> tuple[RouteStop, ...]:
    return (
        RouteStop(StopKind.PICKUP, order.id, order.pickup_location),
        RouteStop(StopKind.DROPOFF, order.id, order.dropoff_location),
    )
