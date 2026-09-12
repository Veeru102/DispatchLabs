"""NaiveGreedyStrategy: does it really pick the *nearest* dasher, and nothing weirder."""

from __future__ import annotations

import math
import random

import pytest

from dispatch_sim.config import AreaBounds
from dispatch_sim.dashers import DasherPool, spawn_dashers
from dispatch_sim.geo.distance import EARTH_RADIUS_M, haversine, trip_distance
from dispatch_sim.matching import available_strategies, build_strategy
from dispatch_sim.matching.naive_greedy import NaiveGreedyStrategy
from dispatch_sim.models import Dasher, DasherStatus, Location, Order

DEG_M = math.pi * EARTH_RADIUS_M / 180.0
_BOUNDS = AreaBounds(min_lat=37.70, max_lat=37.82, min_lon=-122.52, max_lon=-122.36)
PICKUP = Location(37.75, -122.45)
DROPOFF = Location(37.78, -122.42)


def _dasher(did: str, lat: float, lon: float = -122.45) -> Dasher:
    return Dasher(id=did, current_location=Location(lat, lon))


def _order(oid: str, pickup: Location = PICKUP, dropoff: Location = DROPOFF) -> Order:
    return Order(id=oid, created_at=0.0, pickup_location=pickup, dropoff_location=dropoff)


def test_picks_the_nearest_of_three_dashers_not_merely_one() -> None:
    """Spec §11 M3 acceptance: hand-built 3-dasher/1-order case with a known answer.

    Distances to pickup are exact multiples of a degree of latitude, and the nearest dasher
    is deliberately neither first nor last in the pool, so neither "take the first idle one"
    nor "take the last" could pass by accident.
    """
    pool = DasherPool(
        [
            _dasher("far", 37.85),  # 0.10 deg  = 11_119 m
            _dasher("near", 37.76),  # 0.01 deg  =  1_112 m   <- correct answer
            _dasher("mid", 37.79),  # 0.04 deg  =  4_448 m
        ]
    )
    order = _order("o1")

    (assignment,) = NaiveGreedyStrategy().assign([order], pool, None, now=12.0)

    assert assignment.dasher_id == "near"
    assert assignment.order_id == "o1"
    assert assignment.assigned_at == 12.0
    # Distance to pickup is a hundredth of a degree of latitude...
    assert haversine(pool.get("near").current_location, PICKUP) == pytest.approx(
        DEG_M / 100.0, rel=1e-9
    )
    # ...and the reported projection is the whole trip, both legs.
    assert assignment.projected_distance == pytest.approx(
        trip_distance(pool.get("near").current_location, PICKUP, DROPOFF)
    )


def test_selection_ignores_the_dropoff_leg() -> None:
    """The nearer dasher wins even when the dropoff lies right on top of the further one.

    Selecting on the whole trip would still give the same answer (the dropoff leg is shared),
    but this pins the intended rule: nearest *to pickup*.
    """
    pool = DasherPool([_dasher("on_dropoff", 37.85), _dasher("near_pickup", 37.76)])
    order = _order("o1", pickup=PICKUP, dropoff=Location(37.85, -122.45))

    (assignment,) = NaiveGreedyStrategy().assign([order], pool, None, now=0.0)
    assert assignment.dasher_id == "near_pickup"


def test_matches_brute_force_over_many_random_layouts() -> None:
    """Cross-check against an independent argmin on 200 randomised pools."""
    rng = random.Random(4242)
    strategy = NaiveGreedyStrategy()
    for _ in range(200):
        dashers = [
            _dasher(f"d{i}", rng.uniform(37.70, 37.82), rng.uniform(-122.52, -122.36))
            for i in range(rng.randint(1, 25))
        ]
        pool = DasherPool(dashers)
        pickup = Location(rng.uniform(37.70, 37.82), rng.uniform(-122.52, -122.36))
        order = _order("o1", pickup=pickup)

        (assignment,) = strategy.assign([order], pool, None, now=0.0)

        chosen = haversine(pool.get(assignment.dasher_id).current_location, pickup)
        best = min(haversine(d.current_location, pickup) for d in dashers)
        assert chosen == pytest.approx(best)


def test_distance_ties_break_on_idle_order() -> None:
    """Equidistant candidates resolve to whichever became idle first — deterministically."""
    # Mirror-image points north and south of the pickup are exactly equidistant.
    pool = DasherPool([_dasher("south", 37.74), _dasher("north", 37.76)])
    assert haversine(pool.get("south").current_location, PICKUP) == pytest.approx(
        haversine(pool.get("north").current_location, PICKUP)
    )

    (first,) = NaiveGreedyStrategy().assign([_order("o1")], pool, None, now=0.0)
    assert first.dasher_id == "south"

    # Reversing registration order reverses the winner, confirming it is idle order and not
    # something incidental like id sorting.
    reversed_pool = DasherPool([_dasher("north", 37.76), _dasher("south", 37.74)])
    (second,) = NaiveGreedyStrategy().assign([_order("o1")], reversed_pool, None, now=0.0)
    assert second.dasher_id == "north"


def test_each_dasher_claimed_at_most_once_within_a_call() -> None:
    """Two orders wanting the same nearest dasher must not both get it."""
    pool = DasherPool([_dasher("a", 37.76), _dasher("b", 37.90)])
    orders = [_order("o1"), _order("o2")]

    assignments = NaiveGreedyStrategy().assign(orders, pool, None, now=0.0)

    assert [a.order_id for a in assignments] == ["o1", "o2"]
    assert {a.dasher_id for a in assignments} == {"a", "b"}
    # The first (oldest) order gets the genuinely nearest dasher.
    assert assignments[0].dasher_id == "a"


def test_more_orders_than_dashers_leaves_the_newest_pending() -> None:
    pool = DasherPool([_dasher("only", 37.76)])
    orders = [_order("o1"), _order("o2"), _order("o3")]

    assignments = NaiveGreedyStrategy().assign(orders, pool, None, now=0.0)

    assert len(assignments) == 1
    assert assignments[0].order_id == "o1"  # oldest first: no starvation


def test_no_idle_dashers_and_no_orders() -> None:
    strategy = NaiveGreedyStrategy()
    empty = DasherPool()
    assert strategy.assign([_order("o1")], empty, None, now=0.0) == []

    busy = DasherPool([_dasher("d0", 37.76)])
    busy.dispatch("d0", "other-order")
    assert strategy.assign([_order("o1")], busy, None, now=0.0) == []

    idle = DasherPool([_dasher("d0", 37.76)])
    assert strategy.assign([], idle, None, now=0.0) == []


def test_busy_dashers_are_never_selected() -> None:
    pool = DasherPool([_dasher("busy_but_close", 37.751), _dasher("idle_but_far", 37.90)])
    pool.dispatch("busy_but_close", "other-order")

    (assignment,) = NaiveGreedyStrategy().assign([_order("o1")], pool, None, now=0.0)
    assert assignment.dasher_id == "idle_but_far"


def test_strategy_does_not_mutate_the_pool() -> None:
    """The engine applies assignments; the strategy only decides."""
    pool = DasherPool(spawn_dashers(10, _BOUNDS, random.Random(1)))
    before = pool.to_records()

    NaiveGreedyStrategy().assign([_order("o1"), _order("o2")], pool, None, now=0.0)

    assert pool.to_records() == before
    assert pool.idle_count == 10
    assert all(d.status is DasherStatus.IDLE for d in pool)
    assert pool.dispatch_count == 0


def test_repeated_calls_are_identical() -> None:
    pool = DasherPool(spawn_dashers(30, _BOUNDS, random.Random(7)))
    orders = [_order(f"o{i}") for i in range(5)]
    first = NaiveGreedyStrategy().assign(orders, pool, None, now=3.0)
    second = NaiveGreedyStrategy().assign(orders, pool, None, now=3.0)
    assert first == second


def test_registry() -> None:
    assert available_strategies() == ["batched", "h3_greedy", "hungarian_batch", "naive"]
    assert isinstance(build_strategy("naive"), NaiveGreedyStrategy)
    # A fresh instance each time, so per-run state can never leak between runs.
    assert build_strategy("naive") is not build_strategy("naive")
    assert build_strategy("naive").requires_geo is False
    assert build_strategy("naive").batch_mode is False
    with pytest.raises(ValueError, match="unknown strategy"):
        build_strategy("teleport")


def test_the_second_order_skips_a_dasher_the_first_already_claimed() -> None:
    """Within one call the pool has not changed yet, so the strategy tracks claims itself.

    Both orders are nearest to the same dasher. The first takes it; the second must move on
    to the runner-up rather than claiming it again — the engine would reject the duplicate,
    but by then the batch is already wrong.
    """
    contested = _dasher("contested", 37.7500)
    runner_up = _dasher("runner-up", 37.7600)
    pool = DasherPool([contested, runner_up])
    orders = [_order("first"), _order("second")]

    assignments = NaiveGreedyStrategy().assign(orders, pool, None, now=0.0)

    assert [a.dasher_id for a in assignments] == ["contested", "runner-up"]
    assert len({a.dasher_id for a in assignments}) == 2
