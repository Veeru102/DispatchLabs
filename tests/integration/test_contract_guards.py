"""The guards that catch a broken strategy or a malformed event list (Milestone 6).

These raise paths exist so that a bug surfaces loudly instead of quietly corrupting a run.
An untested guard is a guess that it fires at all, and a guard that cannot fire is dead
code pretending to be a safety net — so each one is provoked here deliberately.

The misbehaving strategies below double as documentation of the
:class:`MatchingStrategy` contract: each one violates exactly one clause of it.
"""

from __future__ import annotations

import pytest

from dispatch_sim.clock import ArrivedAtPickup, DasherDispatched, DeliveryCompleted, OrderArrived
from dispatch_sim.config import AreaBounds
from dispatch_sim.dashers import DasherPool, InvalidTransitionError, UnknownDasherError
from dispatch_sim.engine import SimulationEngine, UnknownOrderError
from dispatch_sim.geo import GeoIndex
from dispatch_sim.geo.h3_index import H3GeoIndex
from dispatch_sim.matching.base import MatchingStrategy
from dispatch_sim.models import Assignment, Dasher, Location, Order

BOUNDS = AreaBounds(min_lat=37.70, max_lat=37.82, min_lon=-122.52, max_lon=-122.36)
PICKUP, DROPOFF = Location(37.750, -122.450), Location(37.790, -122.410)


def _order(oid: str, at: float = 0.0) -> Order:
    return Order(id=oid, created_at=at, pickup_location=PICKUP, dropoff_location=DROPOFF)


def _pool(count: int = 2) -> DasherPool:
    return DasherPool(
        [Dasher(f"d{i}", Location(37.749 + i * 0.001, -122.449)) for i in range(count)]
    )


class _Misbehaving(MatchingStrategy):
    """Base for strategies that break exactly one clause of the contract."""

    name = "misbehaving"

    def __init__(self, make: object) -> None:
        super().__init__()
        self._make = make

    def assign(
        self, orders: list[Order], pool: DasherPool, geo: GeoIndex | None, now: float
    ) -> list[Assignment]:
        return self._make(orders, pool, now)  # type: ignore[operator]


def _engine(strategy: MatchingStrategy, pool: DasherPool | None = None) -> SimulationEngine:
    return SimulationEngine(pool or _pool(), horizon=10_000.0, strategy=strategy)


# -- the strategy contract -----------------------------------------------------------------


def test_a_strategy_that_assigns_one_order_twice_is_caught() -> None:
    """ "At most one assignment per order" — the engine must not silently dispatch both."""
    strategy = _Misbehaving(
        lambda orders, pool, now: [
            Assignment(orders[0].id, "d0", now, 1.0),
            Assignment(orders[0].id, "d1", now, 1.0),
        ]
    )
    engine = _engine(strategy)
    engine.schedule(OrderArrived(time=0.0, order=_order("o1")))
    with pytest.raises(ValueError, match="assigned twice"):
        engine.run()


def test_a_strategy_that_double_books_a_dasher_is_caught() -> None:
    """ "At most one assignment per dasher" — the second would overwrite the first's trip."""
    strategy = _Misbehaving(
        lambda orders, pool, now: [Assignment(order.id, "d0", now, 1.0) for order in orders[:2]]
    )
    engine = _engine(strategy)
    engine.schedule(OrderArrived(time=0.0, order=_order("o1")))
    engine.schedule(OrderArrived(time=0.0, order=_order("o2")))
    with pytest.raises((ValueError, InvalidTransitionError), match=r"idle|dispatched"):
        engine.run()


def test_a_strategy_that_picks_a_busy_dasher_is_caught() -> None:
    """ "Only currently-idle dashers" — the pool is the authority, not the strategy.

    A second, idle dasher is needed for the scenario to exist at all: with none idle the
    engine skips matching entirely and the strategy is never consulted.
    """
    pool = _pool(2)
    pool.dispatch("d0", "elsewhere")
    assert pool.idle_count == 1, "matching only runs when some dasher is available"
    strategy = _Misbehaving(lambda orders, pool_, now: [Assignment(orders[0].id, "d0", now, 1.0)])
    engine = _engine(strategy, pool)
    engine.schedule(OrderArrived(time=0.0, order=_order("o1")))
    with pytest.raises(ValueError, match="is not idle"):
        engine.run()


def test_matching_is_skipped_entirely_when_no_dasher_is_free() -> None:
    """Why the test above needs a spare dasher, pinned so the reason does not get lost."""
    pool = _pool(1)
    pool.dispatch("d0", "elsewhere")
    called = False

    def record(orders: list[Order], pool_: DasherPool, now: float) -> list[Assignment]:
        nonlocal called
        called = True
        return []

    engine = _engine(_Misbehaving(record), pool)
    engine.schedule(OrderArrived(time=0.0, order=_order("o1")))
    engine.run()
    assert not called, "no point asking a strategy to choose from nothing"
    assert engine.get_order("o1").status.value == "unfulfilled"


def test_a_strategy_that_stamps_the_wrong_time_is_caught() -> None:
    """An assignment stamped in the past or future would corrupt every latency metric."""
    strategy = _Misbehaving(
        lambda orders, pool, now: [Assignment(orders[0].id, "d0", now + 60.0, 1.0)]
    )
    engine = _engine(strategy)
    engine.schedule(OrderArrived(time=0.0, order=_order("o1")))
    with pytest.raises(ValueError, match="is stamped"):
        engine.run()


def test_a_strategy_that_invents_a_dasher_says_so_rather_than_blaming_idleness() -> None:
    """An unknown id must not be reported as "not idle".

    ``is_idle`` is False for a dasher that never existed, so checking idleness first gave a
    misleading message that would send anyone debugging it hunting for a phantom trip.
    """
    strategy = _Misbehaving(lambda orders, pool, now: [Assignment(orders[0].id, "ghost", now, 1.0)])
    engine = _engine(strategy)
    engine.schedule(OrderArrived(time=0.0, order=_order("o1")))
    with pytest.raises(UnknownDasherError, match="ghost"):
        engine.run()


def test_a_well_behaved_strategy_is_not_tripped_by_any_of_this() -> None:
    """The guards must catch misbehaviour without rejecting the legitimate case."""
    strategy = _Misbehaving(
        lambda orders, pool, now: [
            Assignment(order.id, dasher.id, now, 1.0)
            for order, dasher in zip(orders, pool.idle_dashers(), strict=False)
        ]
    )
    engine = _engine(strategy)
    engine.schedule(OrderArrived(time=0.0, order=_order("o1")))
    engine.schedule(OrderArrived(time=0.0, order=_order("o2")))
    result = engine.run()
    assert result.stats["order_status_counts"]["delivered"] == 2


# -- malformed event lists ------------------------------------------------------------------


def test_two_orders_with_the_same_id_are_rejected() -> None:
    engine = SimulationEngine(_pool(), horizon=100.0)
    engine.schedule(OrderArrived(time=0.0, order=_order("clash")))
    engine.schedule(OrderArrived(time=1.0, order=_order("clash", at=1.0)))
    with pytest.raises(ValueError, match="duplicate order id"):
        engine.run()


def test_dispatching_an_order_that_is_already_under_way_is_rejected() -> None:
    engine = SimulationEngine(_pool(), horizon=100.0)
    engine.schedule(OrderArrived(time=0.0, order=_order("o1")))
    engine.schedule(DasherDispatched(time=1.0, dasher_id="d0", order_id="o1"))
    engine.schedule(DasherDispatched(time=2.0, dasher_id="d1", order_id="o1"))
    with pytest.raises(ValueError, match="cannot dispatch"):
        engine.run()


def test_events_referring_to_an_unknown_order_are_rejected() -> None:
    engine = SimulationEngine(_pool(), horizon=100.0)
    engine.schedule(DasherDispatched(time=0.0, dasher_id="d0", order_id="never-arrived"))
    with pytest.raises(UnknownOrderError):
        engine.run()


def test_a_delivery_by_the_wrong_dasher_is_rejected() -> None:
    engine = SimulationEngine(_pool(), horizon=100.0)
    engine.schedule(OrderArrived(time=0.0, order=_order("o1")))
    engine.schedule(DasherDispatched(time=1.0, dasher_id="d0", order_id="o1"))
    engine.schedule(ArrivedAtPickup(time=2.0, dasher_id="d0", order_id="o1"))
    engine.schedule(DeliveryCompleted(time=3.0, dasher_id="d1", order_id="o1"))
    with pytest.raises(ValueError, match="not held by"):
        engine.run()


def test_collecting_an_order_that_was_never_dispatched_is_rejected() -> None:
    engine = SimulationEngine(_pool(), horizon=100.0)
    engine.schedule(OrderArrived(time=0.0, order=_order("o1")))
    engine.schedule(ArrivedAtPickup(time=1.0, dasher_id="d0", order_id="o1"))
    with pytest.raises(ValueError, match="not held by"):
        engine.run()


def test_a_batched_dispatch_naming_an_unknown_companion_is_rejected() -> None:
    engine = SimulationEngine(_pool(), horizon=100.0)
    engine.schedule(OrderArrived(time=0.0, order=_order("o1")))
    engine.schedule(
        DasherDispatched(time=1.0, dasher_id="d0", order_id="o1", extra_order_ids=("ghost",))
    )
    with pytest.raises(UnknownOrderError):
        engine.run()


# -- the index and the pool must not drift ---------------------------------------------------


def test_a_strategy_proposing_a_dasher_the_index_has_dropped_is_caught() -> None:
    """The index holds idle dashers only; proposing one outside it must not slip through."""
    pool = _pool(2)
    index = H3GeoIndex.for_scenario(BOUNDS, 2)
    for dasher in pool:
        index.index_dasher(dasher)
    pool.dispatch("d1", "elsewhere")
    index.remove_dasher("d1")

    strategy = _Misbehaving(lambda orders, pool_, now: [Assignment(orders[0].id, "d1", now, 1.0)])
    engine = SimulationEngine(pool, horizon=1_000.0, strategy=strategy, geo=index)
    engine.schedule(OrderArrived(time=0.0, order=_order("o1")))
    with pytest.raises(ValueError, match="is not idle"):
        engine.run()
