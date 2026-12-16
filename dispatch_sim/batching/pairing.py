"""Deciding which two orders are worth putting on one dasher.

The failure mode to avoid is an "optimizer" that runs happily but produces worse real
outcomes than greedy because its cost function does not actually capture detour. So a
pairing has to clear two independent bars, and both are measured in metres against routes
that are actually walked:

**It must save the dasher distance.** The baseline is one dasher doing both trips
back-to-back — pickup A, drop A, drive to pickup B, drop B — because that is the real
alternative to one dasher doing them together. Comparing against two separate dashers would
flatter batching by counting a saving that is really just the second dasher's deadhead.

**It must not punish either customer.** Each order's detour is how much farther it travels
on the combined route than it would have gone alone. Both must stay under
``max_detour_m``. A single combined figure would let one order absorb a large delay while
the pair still looked efficient on average.

"Same direction" needs no separate test: two orders heading opposite ways produce a large
detour for at least one of them and fail on that alone.

Route choice is exhaustive rather than heuristic — with two orders there are only four
valid ways to sequence four stops, so the best one is simply computed.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

from dispatch_sim.models import Order, RouteStop, StopKind
from dispatch_sim.travel import DistanceTable, HaversineTravelModel, TravelModel

#: Default ceiling on how much farther either order may travel because of batching. About
#: three minutes of extra driving at the simulation's 10 m/s.
DEFAULT_MAX_DETOUR_M = 2000.0

#: Most orders considered for pairing in one window, oldest first.
#:
#: Pairing compares every order with every other, so an undersupplied run — where the
#: pending queue grows without bound — spends quadratically more time looking for pairs
#: than the solve itself takes. Capping the search is safe in a way that capping the solver
#: is not: a heuristic is free to consider fewer candidates, and orders past the cap are
#: still assigned, just on their own.
DEFAULT_MAX_ORDERS_TO_PAIR = 64


@dataclass(frozen=True, slots=True)
class PairEvaluation:
    """Why a candidate pairing was accepted or rejected."""

    first: Order
    second: Order
    stops: tuple[RouteStop, ...]
    combined_distance: float
    sequential_distance: float
    detours: tuple[float, float]
    accepted: bool
    reason: str

    @property
    def saving(self) -> float:
        """Dasher cost (metres, or seconds under traffic) saved versus doing the two trips
        one after the other."""
        return self.sequential_distance - self.combined_distance

    @property
    def worst_detour(self) -> float:
        return max(self.detours)


def _route_length(travel: TravelModel, stops: tuple[RouteStop, ...]) -> float:
    return sum(travel.cost(stops[i].location, stops[i + 1].location) for i in range(len(stops) - 1))


def _distance_between(travel: TravelModel, stops: tuple[RouteStop, ...], order_id: str) -> float:
    """How far the route travels between picking an order up and dropping it off."""
    positions = {
        (stop.kind, stop.order_id): i for i, stop in enumerate(stops) if stop.order_id == order_id
    }
    start = positions[(StopKind.PICKUP, order_id)]
    end = positions[(StopKind.DROPOFF, order_id)]
    return sum(travel.cost(stops[i].location, stops[i + 1].location) for i in range(start, end))


def _candidate_routes(a: Order, b: Order) -> list[tuple[RouteStop, ...]]:
    """Every stop ordering that is genuinely a batched trip.

    Both pickups must come before either dropoff — that is what "carrying two orders at
    once" means. Orderings like pickup-A, drop-A, pickup-B, drop-B are excluded on purpose:
    they are the *sequential* baseline wearing a route's clothes. Leaving them in the
    candidate set would let the best route be the baseline itself, making the saving zero by
    construction and the whole test vacuous.
    """
    routes: list[tuple[RouteStop, ...]] = []
    for first, second in ((a, b), (b, a)):
        pickups = (
            RouteStop(StopKind.PICKUP, first.id, first.pickup_location),
            RouteStop(StopKind.PICKUP, second.id, second.pickup_location),
        )
        for x, y in ((a, b), (b, a)):
            routes.append(
                (
                    *pickups,
                    RouteStop(StopKind.DROPOFF, x.id, x.dropoff_location),
                    RouteStop(StopKind.DROPOFF, y.id, y.dropoff_location),
                )
            )
    return routes


def evaluate_pair(
    a: Order,
    b: Order,
    max_detour_m: float = DEFAULT_MAX_DETOUR_M,
    travel: TravelModel | None = None,
) -> PairEvaluation:
    """Assess putting ``a`` and ``b`` on one trip, picking the best stop ordering."""
    travel = travel or HaversineTravelModel()
    # Costs throughout (metres, or seconds under traffic: see TravelModel.cost).
    solo_a = travel.cost(a.pickup_location, a.dropoff_location)
    solo_b = travel.cost(b.pickup_location, b.dropoff_location)

    best: tuple[RouteStop, ...] | None = None
    best_length = float("inf")
    for route in _candidate_routes(a, b):
        length = _route_length(travel, route)
        if length < best_length:
            best, best_length = route, length
    assert best is not None

    # The baseline: one dasher doing both trips back to back, free to choose whichever
    # sequence is shorter. Measuring against two *separate* dashers instead would credit
    # batching with the second dasher's deadhead, which it never actually saves.
    sequential = (
        solo_a
        + solo_b
        + min(
            travel.cost(a.dropoff_location, b.pickup_location),
            travel.cost(b.dropoff_location, a.pickup_location),
        )
    )

    detour_a = _distance_between(travel, best, a.id) - solo_a
    detour_b = _distance_between(travel, best, b.id) - solo_b
    worst_detour = max(detour_a, detour_b)
    saving = sequential - best_length

    limit = travel.detour_limit(max_detour_m)
    unit = travel.cost_unit
    if worst_detour > limit:
        accepted = False
        reason = f"detour {worst_detour:.0f}{unit} exceeds {limit:.0f}{unit}"
    elif saving <= 0:
        accepted = False
        reason = f"costs {-saving:.0f}{unit} more than two trips in sequence"
    else:
        accepted = True
        reason = f"saves {saving:.0f}{unit}, worst detour {worst_detour:.0f}{unit}"

    return PairEvaluation(
        first=a if best[0].order_id == a.id else b,
        second=b if best[0].order_id == a.id else a,
        stops=best,
        combined_distance=best_length,
        sequential_distance=sequential,
        detours=(detour_a, detour_b),
        accepted=accepted,
        reason=reason,
    )


def pair_orders(
    orders: list[Order],
    max_detour_m: float = DEFAULT_MAX_DETOUR_M,
    max_orders_to_pair: int = DEFAULT_MAX_ORDERS_TO_PAIR,
    travel: TravelModel | None = None,
) -> tuple[list[tuple[Order, Order, tuple[RouteStop, ...]]], list[Order]]:
    """Greedily pair up a batch, best saving first.

    Returns the accepted pairs (with the route to drive) and the orders left on their own.
    Greedy on saving is not globally optimal — that would be a matching problem in its own
    right — but batches are small and the ordering is deterministic, which matters more here
    than the last few metres.

    Only the first ``max_orders_to_pair`` orders are considered for pairing; the rest are
    returned as singles. Since callers pass the batch oldest-first, that also means the
    longest-waiting orders are the ones given the chance to share a trip.
    """
    considered = orders[:max_orders_to_pair]
    if len(considered) > 1:
        # Every evaluation below asks about the same handful of points, so ask once: on a
        # road network that is one many-to-many table instead of ~20 queries per pair.
        travel = DistanceTable(
            travel or HaversineTravelModel(),
            [p for o in considered for p in (o.pickup_location, o.dropoff_location)],
        )
    evaluations = [
        evaluation
        for a, b in itertools.combinations(considered, 2)
        if (evaluation := evaluate_pair(a, b, max_detour_m, travel)).accepted
    ]
    # Sort by saving, then by the order ids, so equal savings never resolve arbitrarily.
    evaluations.sort(key=lambda e: (-e.saving, e.first.id, e.second.id))

    taken: set[str] = set()
    pairs: list[tuple[Order, Order, tuple[RouteStop, ...]]] = []
    for evaluation in evaluations:
        if evaluation.first.id in taken or evaluation.second.id in taken:
            continue
        taken.add(evaluation.first.id)
        taken.add(evaluation.second.id)
        pairs.append((evaluation.first, evaluation.second, evaluation.stops))
    return pairs, [order for order in orders if order.id not in taken]
