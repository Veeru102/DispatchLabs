"""BatchedStrategy: pairing plus the optimal assignment over trips (spec M6)."""

from __future__ import annotations

import random

import pytest

from dispatch_sim.config import AreaBounds
from dispatch_sim.dashers import DasherPool, spawn_dashers
from dispatch_sim.geo.distance import haversine
from dispatch_sim.geo.h3_index import H3GeoIndex
from dispatch_sim.matching import build_strategy
from dispatch_sim.matching.batched import BatchedStrategy
from dispatch_sim.matching.hungarian_batch import HungarianBatchStrategy
from dispatch_sim.models import Dasher, DasherStatus, Location, Order, StopKind

BOUNDS = AreaBounds(min_lat=37.70, max_lat=37.82, min_lon=-122.52, max_lon=-122.36)
PICKUP = Location(37.750, -122.450)
DROPOFF = Location(37.790, -122.410)


def _order(oid: str, pickup: Location, dropoff: Location) -> Order:
    return Order(id=oid, created_at=0.0, pickup_location=pickup, dropoff_location=dropoff)


def _indexed(dashers: list[Dasher], hint: int | None = None) -> H3GeoIndex:
    index = H3GeoIndex.for_scenario(BOUNDS, hint if hint is not None else max(len(dashers), 1))
    for dasher in dashers:
        index.index_dasher(dasher)
    return index


def _twins() -> list[Order]:
    """Two orders that obviously belong together."""
    return [
        _order("A", PICKUP, DROPOFF),
        _order("B", Location(37.751, -122.451), Location(37.791, -122.411)),
    ]


def test_two_compatible_orders_ride_one_dasher() -> None:
    """The headline behaviour: one trip, one dasher, two orders, an explicit route."""
    dashers = [Dasher("d0", Location(37.749, -122.449)), Dasher("d1", Location(37.700, -122.520))]
    pool = DasherPool(dashers)
    assignments = BatchedStrategy().assign(_twins(), pool, _indexed(dashers), now=0.0)

    assert len(assignments) == 1, "a pairing should consume one dasher, not two"
    trip = assignments[0]
    assert trip.is_batched
    assert set(trip.order_ids) == {"A", "B"}
    assert trip.dasher_id == "d0", "the near dasher, not the one across town"
    assert [s.kind for s in trip.route[:2]] == [StopKind.PICKUP, StopKind.PICKUP]
    assert len(trip.route) == 4


def test_projected_distance_covers_the_whole_batched_route() -> None:
    dashers = [Dasher("d0", Location(37.749, -122.449))]
    pool = DasherPool(dashers)
    (trip,) = BatchedStrategy().assign(_twins(), pool, _indexed(dashers), now=0.0)

    expected = haversine(dashers[0].current_location, trip.route[0].location)
    expected += sum(
        haversine(trip.route[i].location, trip.route[i + 1].location)
        for i in range(len(trip.route) - 1)
    )
    assert trip.projected_distance == pytest.approx(expected)


def test_incompatible_orders_get_a_dasher_each() -> None:
    """Two journeys in opposite corners of the map cannot share a trip.

    Note what does *not* count as incompatible: an order whose dropoff sits next to the
    other's pickup chains together very well, and the heuristic will and should pair those.
    Genuine incompatibility needs both the pickups and the dropoffs far apart.
    """
    dashers = [Dasher("d0", Location(37.706, -122.515)), Dasher("d1", Location(37.815, -122.371))]
    pool = DasherPool(dashers)
    orders = [
        _order("A", Location(37.705, -122.515), Location(37.715, -122.505)),  # far south-west
        _order("B", Location(37.815, -122.370), Location(37.805, -122.380)),  # far north-east
    ]
    assignments = BatchedStrategy().assign(orders, pool, _indexed(dashers), now=0.0)
    assert len(assignments) == 2
    assert all(not a.is_batched for a in assignments)
    assert all(a.route == () for a in assignments), "solo trips carry no explicit route"
    assert {a.order_id: a.dasher_id for a in assignments} == {"A": "d0", "B": "d1"}


def test_falls_back_to_plain_optimal_assignment_when_nothing_pairs() -> None:
    """With pairing disabled the two strategies must agree exactly."""
    rng = random.Random(6)
    dashers = spawn_dashers(25, BOUNDS, rng)
    pool, index = DasherPool(dashers), _indexed(dashers)
    orders = [
        _order(
            f"o{i}",
            Location(rng.uniform(37.70, 37.82), rng.uniform(-122.52, -122.36)),
            Location(rng.uniform(37.70, 37.82), rng.uniform(-122.52, -122.36)),
        )
        for i in range(10)
    ]
    no_pairing = BatchedStrategy(max_detour_m=0.0).assign(orders, pool, index, now=0.0)
    plain = HungarianBatchStrategy().assign(orders, pool, index, now=0.0)
    assert {a.order_id: a.dasher_id for a in no_pairing} == {a.order_id: a.dasher_id for a in plain}


def test_a_batched_trip_never_double_books_an_order_or_a_dasher() -> None:
    rng = random.Random(14)
    dashers = spawn_dashers(40, BOUNDS, rng)
    pool, index = DasherPool(dashers), _indexed(dashers)
    orders = [
        _order(
            f"o{i}",
            Location(rng.uniform(37.74, 37.77), rng.uniform(-122.47, -122.43)),
            Location(rng.uniform(37.78, 37.81), rng.uniform(-122.42, -122.38)),
        )
        for i in range(30)
    ]
    assignments = BatchedStrategy().assign(orders, pool, index, now=0.0)

    seen_orders = [oid for a in assignments for oid in a.order_ids]
    assert len(seen_orders) == len(set(seen_orders))
    assert len({a.dasher_id for a in assignments}) == len(assignments)
    assert set(seen_orders) <= {o.id for o in orders}


def test_pairing_reduces_the_number_of_dashers_needed() -> None:
    """The point of the exercise, at strategy level: same orders, fewer trips."""
    rng = random.Random(2)
    dashers = spawn_dashers(60, BOUNDS, rng)
    pool, index = DasherPool(dashers), _indexed(dashers)
    # Orders drawn from a tight corridor, so many of them genuinely pair.
    orders = [
        _order(
            f"o{i}",
            Location(rng.uniform(37.745, 37.755), rng.uniform(-122.455, -122.445)),
            Location(rng.uniform(37.785, 37.795), rng.uniform(-122.415, -122.405)),
        )
        for i in range(20)
    ]
    batched = BatchedStrategy().assign(orders, pool, index, now=0.0)
    plain = HungarianBatchStrategy().assign(orders, pool, index, now=0.0)

    batched_orders = sum(len(a.order_ids) for a in batched)
    plain_orders = sum(len(a.order_ids) for a in plain)
    assert batched_orders == 20, "pairing should place the whole batch"
    # Fewer trips *and* more orders served. Pruning caps the plain solver here: twenty
    # near-identical pickups share most of their candidates, so the union of columns is
    # smaller than the batch and the surplus orders must wait for the next window. Pairing
    # sidesteps that by needing fewer dashers in the first place.
    assert len(batched) < len(plain)
    assert batched_orders > plain_orders
    assert batched_orders / len(batched) > plain_orders / len(plain)


def test_stats_count_pairs_and_reset() -> None:
    dashers = [Dasher("d0", Location(37.749, -122.449))]
    strategy = BatchedStrategy()
    strategy.assign(_twins(), DasherPool(dashers), _indexed(dashers), now=0.0)
    assert strategy.pairs_formed == 1
    assert strategy.orders_paired == 2
    strategy.reset_stats()
    assert strategy.pairs_formed == 0 and strategy.orders_paired == 0
    assert strategy.solver_calls == 0


def test_does_not_mutate_pool_or_index() -> None:
    dashers = spawn_dashers(20, BOUNDS, random.Random(3))
    pool, index = DasherPool(dashers), _indexed(dashers)
    before = (pool.to_records(), index.indexed_ids())
    BatchedStrategy().assign(_twins(), pool, index, now=0.0)
    assert (pool.to_records(), index.indexed_ids()) == before
    assert all(d.status is DasherStatus.IDLE for d in pool)


def test_repeated_calls_are_identical() -> None:
    rng = random.Random(19)
    dashers = spawn_dashers(30, BOUNDS, rng)
    pool, index = DasherPool(dashers), _indexed(dashers)
    orders = [
        _order(
            f"o{i}",
            Location(rng.uniform(37.74, 37.77), rng.uniform(-122.47, -122.43)),
            Location(rng.uniform(37.78, 37.81), rng.uniform(-122.42, -122.38)),
        )
        for i in range(12)
    ]
    assert BatchedStrategy().assign(orders, pool, index, 1.0) == BatchedStrategy().assign(
        orders, pool, index, 1.0
    )


def test_wiring() -> None:
    strategy = build_strategy("batched")
    assert isinstance(strategy, BatchedStrategy)
    assert strategy.requires_geo is True and strategy.batch_mode is True
    assert strategy.name == "batched"
    with pytest.raises(ValueError, match="max_detour_m"):
        BatchedStrategy(max_detour_m=-1.0)
    with pytest.raises(TypeError, match="needs an H3GeoIndex"):
        strategy.assign(_twins(), DasherPool(), None, 0.0)


def test_empty_inputs() -> None:
    dashers = [Dasher("d0", Location(37.75, -122.45))]
    assert BatchedStrategy().assign([], DasherPool(dashers), _indexed(dashers), 0.0) == []
    assert BatchedStrategy().assign(_twins(), DasherPool(), _indexed([], hint=1), 0.0) == []
