"""HungarianBatchStrategy: the optimal assignment, and where it beats greedy (spec M5)."""

from __future__ import annotations

import random

import pytest

from dispatch_sim.config import AreaBounds
from dispatch_sim.dashers import DasherPool, spawn_dashers
from dispatch_sim.geo.distance import haversine
from dispatch_sim.geo.h3_index import H3GeoIndex
from dispatch_sim.matching import build_strategy
from dispatch_sim.matching.h3_greedy import H3GreedyStrategy
from dispatch_sim.matching.hungarian_batch import _UNREACHABLE, HungarianBatchStrategy
from dispatch_sim.models import Dasher, DasherStatus, Location, Order

BOUNDS = AreaBounds(min_lat=37.70, max_lat=37.82, min_lon=-122.52, max_lon=-122.36)


def _dasher(did: str, lat: float, lon: float = -122.45) -> Dasher:
    return Dasher(id=did, current_location=Location(lat, lon))


def _order(oid: str, pickup: Location, dropoff: Location | None = None) -> Order:
    return Order(
        id=oid,
        created_at=0.0,
        pickup_location=pickup,
        dropoff_location=dropoff or Location(37.80, -122.40),
    )


def _indexed(dashers: list[Dasher], hint: int | None = None) -> H3GeoIndex:
    index = H3GeoIndex.for_scenario(BOUNDS, hint if hint is not None else max(len(dashers), 1))
    for dasher in dashers:
        index.index_dasher(dasher)
    return index


def _total_deadhead(assignments: list, pool: DasherPool, orders: list[Order]) -> float:
    by_id = {o.id: o for o in orders}
    return sum(
        haversine(pool.get(a.dasher_id).current_location, by_id[a.order_id].pickup_location)
        for a in assignments
    )


# -- the acceptance test -------------------------------------------------------------------


def test_finds_the_optimum_greedy_provably_misses() -> None:
    """Spec §11 M5 acceptance: a hand-built case with a known optimal answer.

    The classic trap for greedy. Order A is near both dashers; order B is near only one of
    them. Taking A's nearest dasher first is locally right and globally wrong, because it
    strands B with the far dasher. The numbers are chosen so the two answers differ by far
    more than any floating-point slack.

        near  (37.750)   --  A wants it (close), B needs it (only option)
        mid   (37.760)   --  A's fallback, useless to B
        A pickup 37.7505, B pickup 37.7495
    """
    dashers = [_dasher("near", 37.7500), _dasher("mid", 37.7600)]
    pool = DasherPool(dashers)
    index = _indexed(dashers)
    order_a = _order("A", Location(37.75050, -122.45))
    order_b = _order("B", Location(37.74950, -122.45))
    orders = [order_a, order_b]

    greedy = H3GreedyStrategy().assign(orders, pool, index, now=0.0)
    optimal = HungarianBatchStrategy().assign(orders, pool, index, now=0.0)

    # Greedy hands A the nearest dasher and leaves B the distant one.
    assert {a.order_id: a.dasher_id for a in greedy} == {"A": "near", "B": "mid"}
    # The optimum swaps them: A takes mid, which it can afford, so B keeps near.
    assert {a.order_id: a.dasher_id for a in optimal} == {"A": "mid", "B": "near"}

    greedy_cost = _total_deadhead(greedy, pool, orders)
    optimal_cost = _total_deadhead(optimal, pool, orders)
    assert optimal_cost < greedy_cost
    # And it is the true optimum, not merely better: check it against every alternative.
    assert optimal_cost == pytest.approx(min(_all_assignment_costs(orders, dashers)))


def _all_assignment_costs(orders: list[Order], dashers: list[Dasher]) -> list[float]:
    """Every one-to-one assignment's total deadhead, by brute force."""
    import itertools

    costs = []
    for permutation in itertools.permutations(dashers, len(orders)):
        costs.append(
            sum(
                haversine(d.current_location, o.pickup_location)
                for o, d in zip(orders, permutation, strict=True)
            )
        )
    return costs


def test_matches_brute_force_optimum_across_random_batches() -> None:
    """Small enough batches that every assignment can be enumerated and compared."""
    rng = random.Random(4242)
    for _ in range(120):
        n_orders, n_dashers = rng.randint(1, 5), rng.randint(1, 5)
        dashers = spawn_dashers(n_dashers, BOUNDS, rng)
        pool = DasherPool(dashers)
        index = _indexed(dashers)
        orders = [
            _order(f"o{i}", Location(rng.uniform(37.70, 37.82), rng.uniform(-122.52, -122.36)))
            for i in range(n_orders)
        ]
        assignments = HungarianBatchStrategy().assign(orders, pool, index, now=0.0)

        assert len(assignments) == min(n_orders, n_dashers)
        cost = _total_deadhead(assignments, pool, orders)
        best = min(_all_assignment_costs(orders[: min(n_orders, n_dashers)], dashers))
        # With more orders than dashers the solver also chooses *which* orders to serve, so
        # it can only ever beat the fixed-prefix brute force, never lose to it.
        assert cost <= best + 1e-6


def test_never_assigns_a_dasher_twice_or_an_order_twice() -> None:
    rng = random.Random(11)
    dashers = spawn_dashers(30, BOUNDS, rng)
    pool = DasherPool(dashers)
    orders = [
        _order(f"o{i}", Location(rng.uniform(37.70, 37.82), rng.uniform(-122.52, -122.36)))
        for i in range(20)
    ]
    assignments = HungarianBatchStrategy().assign(orders, pool, _indexed(dashers), now=0.0)
    assert len({a.dasher_id for a in assignments}) == len(assignments)
    assert len({a.order_id for a in assignments}) == len(assignments)


def test_more_orders_than_dashers_serves_exactly_the_dashers_available() -> None:
    dashers = [_dasher("d0", 37.7500), _dasher("d1", 37.7510)]
    pool = DasherPool(dashers)
    orders = [_order(f"o{i}", Location(37.75 + i * 0.001, -122.45)) for i in range(6)]
    assignments = HungarianBatchStrategy().assign(orders, pool, _indexed(dashers), now=0.0)
    assert len(assignments) == 2
    assert {a.dasher_id for a in assignments} == {"d0", "d1"}


def test_non_candidate_pairs_are_marked_unreachable_and_never_chosen() -> None:
    """Pruning leaves holes in the matrix, and the solver must never be allowed to fill one.

    Each order contributes only its own nearest dashers as columns, so every column another
    order contributed is a hole for this one. ``linear_sum_assignment`` will happily return
    such a pair when it has nothing better — which would fling a dasher across the city — so
    the sentinel exists to have those pairs discarded afterwards.

    In practice k-nearest sets make an actually-chosen sentinel very hard to provoke, since
    every row brings its own candidate along. The guard is therefore defensive, and what is
    asserted here is the pair of properties that make it sound: the holes are marked, and
    nothing marked is ever returned.
    """
    strategy = HungarianBatchStrategy(candidates_per_order=1)
    dashers = [_dasher("d0", 37.7500, -122.45), _dasher("d1", 37.8190, -122.37)]
    pool = DasherPool(dashers)
    index = _indexed(dashers)
    orders = [
        _order("near", Location(37.7501, -122.45)),
        _order("far", Location(37.8189, -122.37)),
    ]

    columns, cost = strategy._build_cost_matrix(orders, index)
    assert columns == ["d0", "d1"]
    # Each order reached exactly one dasher; the other entry in its row is a hole.
    assert cost[0, 1] >= _UNREACHABLE and cost[1, 0] >= _UNREACHABLE
    assert cost[0, 0] < _UNREACHABLE and cost[1, 1] < _UNREACHABLE

    assignments = strategy.assign(orders, pool, index, now=0.0)
    assert {a.order_id: a.dasher_id for a in assignments} == {"near": "d0", "far": "d1"}
    # No returned assignment corresponds to a hole, whatever the solver proposed.
    by_column = {dasher_id: i for i, dasher_id in enumerate(columns)}
    for row, order in enumerate(orders):
        chosen = next((a.dasher_id for a in assignments if a.order_id == order.id), None)
        if chosen is not None:
            assert cost[row, by_column[chosen]] < _UNREACHABLE


def test_an_order_with_no_reachable_dasher_is_left_for_the_next_window() -> None:
    dashers = [_dasher("only", 37.7500)]
    pool = DasherPool(dashers)
    assignments = HungarianBatchStrategy().assign(
        [_order("near", Location(37.7501, -122.45)), _order("second", Location(37.7502, -122.45))],
        pool,
        _indexed(dashers),
        now=0.0,
    )
    assert len(assignments) == 1, "one dasher can only take one order per window"
    assert assignments[0].order_id == "near"


def test_empty_inputs() -> None:
    dashers = [_dasher("d0", 37.75)]
    assert HungarianBatchStrategy().assign([], DasherPool(dashers), _indexed(dashers), 0.0) == []
    assert (
        HungarianBatchStrategy().assign(
            [_order("o", Location(37.75, -122.45))], DasherPool(), _indexed([], hint=1), 0.0
        )
        == []
    )


def test_does_not_mutate_pool_or_index() -> None:
    dashers = spawn_dashers(20, BOUNDS, random.Random(3))
    pool, index = DasherPool(dashers), _indexed(dashers)
    before = (pool.to_records(), index.indexed_ids())
    orders = [_order(f"o{i}", Location(37.75 + i * 0.002, -122.45)) for i in range(5)]
    HungarianBatchStrategy().assign(orders, pool, index, now=0.0)
    assert (pool.to_records(), index.indexed_ids()) == before
    assert all(d.status is DasherStatus.IDLE for d in pool)


def test_repeated_calls_are_identical() -> None:
    dashers = spawn_dashers(40, BOUNDS, random.Random(9))
    pool, index = DasherPool(dashers), _indexed(dashers)
    orders = [_order(f"o{i}", Location(37.74 + i * 0.004, -122.46)) for i in range(8)]
    first = HungarianBatchStrategy().assign(orders, pool, index, now=2.0)
    second = HungarianBatchStrategy().assign(orders, pool, index, now=2.0)
    assert first == second


def test_wiring() -> None:
    strategy = build_strategy("hungarian_batch")
    assert isinstance(strategy, HungarianBatchStrategy)
    assert strategy.requires_geo is True
    assert strategy.batch_mode is True
    assert strategy.name == "hungarian_batch"
    with pytest.raises(TypeError, match="needs an H3GeoIndex"):
        strategy.assign([_order("o", Location(37.75, -122.45))], DasherPool(), None, 0.0)
    with pytest.raises(ValueError, match="candidates_per_order"):
        HungarianBatchStrategy(candidates_per_order=0)


def test_solver_timings_are_tracked_but_counters_reset() -> None:
    dashers = spawn_dashers(10, BOUNDS, random.Random(5))
    strategy = HungarianBatchStrategy()
    strategy.assign(
        [_order("o", Location(37.75, -122.45))], DasherPool(dashers), _indexed(dashers), 0.0
    )
    assert strategy.solver_calls == 1
    assert strategy.solve_seconds >= 0.0
    strategy.reset_stats()
    assert strategy.solver_calls == 0 and strategy.solve_seconds == 0.0


def test_the_solve_cap_takes_the_oldest_orders() -> None:
    """Bounds a roughly-cubic solver, and gives the queue the fairness it otherwise lacks.

    Minimising total distance has no notion of waiting time, so an awkwardly-placed order
    could be passed over forever. Solving an oldest-first prefix guarantees the longest
    waiters are always in the batch being considered.
    """
    dashers = spawn_dashers(60, BOUNDS, random.Random(12))
    pool, index = DasherPool(dashers), _indexed(dashers)
    orders = [
        _order(f"o{i}", Location(37.70 + i * 0.0004, -122.45), Location(37.80, -122.40))
        for i in range(50)
    ]
    strategy = HungarianBatchStrategy(max_orders_per_solve=10)
    assignments = strategy.assign(orders, pool, index, now=0.0)

    assert len(assignments) == 10
    assert {a.order_id for a in assignments} == {f"o{i}" for i in range(10)}
    assert strategy.solver_rows == 10


def test_the_cap_does_not_bind_on_an_ordinary_batch() -> None:
    dashers = spawn_dashers(40, BOUNDS, random.Random(13))
    pool, index = DasherPool(dashers), _indexed(dashers)
    orders = [
        _order(f"o{i}", Location(37.74 + i * 0.004, -122.46), Location(37.80, -122.40))
        for i in range(12)
    ]
    strategy = HungarianBatchStrategy()
    strategy.assign(orders, pool, index, now=0.0)
    assert strategy.solver_rows == 12


def test_construction_rejects_a_nonsensical_solve_cap() -> None:
    with pytest.raises(ValueError, match="max_orders_per_solve must be positive"):
        HungarianBatchStrategy(max_orders_per_solve=0)
    with pytest.raises(ValueError, match="max_orders_per_solve must be positive"):
        HungarianBatchStrategy(max_orders_per_solve=-5)


def test_a_strategy_reprs_itself_usefully() -> None:
    """Test failures and debugger sessions show these; a bare object address helps nobody."""
    assert repr(HungarianBatchStrategy()) == "HungarianBatchStrategy(name='hungarian_batch')"
