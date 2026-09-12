"""DasherPool bookkeeping and state-machine enforcement."""

from __future__ import annotations

import random

import pytest

from dispatch_sim.config import AreaBounds
from dispatch_sim.dashers import (
    DasherPool,
    InvalidTransitionError,
    UnknownDasherError,
    spawn_dashers,
)
from dispatch_sim.models import Dasher, DasherStatus, Location


def _pool(n: int = 3) -> DasherPool:
    return DasherPool(Dasher(id=f"d{i}", current_location=Location(0.0, 0.0)) for i in range(n))


def test_new_pool_all_idle() -> None:
    pool = _pool(3)
    assert len(pool) == 3
    assert pool.idle_count == 3
    assert pool.busy_count == 0
    assert pool.get_idle_ids() == {"d0", "d1", "d2"}
    assert [d.id for d in pool.idle_dashers()] == ["d0", "d1", "d2"]
    assert pool.status_counts() == {"idle": 3, "en_route_pickup": 0, "en_route_dropoff": 0}


def test_full_lifecycle_bookkeeping() -> None:
    pool = _pool(2)
    pool.dispatch("d0", "o1")
    assert pool.get("d0").status is DasherStatus.EN_ROUTE_PICKUP
    assert pool.get("d0").current_order_ids == ["o1"]
    assert pool.idle_count == 1 and pool.busy_count == 1
    assert not pool.is_idle("d0") and pool.is_idle("d1")
    assert pool.dispatch_count == 1

    pool.arrive_at_pickup("d0")
    assert pool.get("d0").status is DasherStatus.EN_ROUTE_DROPOFF
    assert pool.idle_count == 1

    pool.complete_delivery("d0", new_location=Location(1.0, 2.0))
    assert pool.get("d0").status is DasherStatus.IDLE
    assert pool.get("d0").current_order_ids == []
    assert pool.get("d0").current_location == Location(1.0, 2.0)
    assert pool.idle_count == 2 and pool.busy_count == 0
    assert pool.delivery_count == 1
    # d0 went idle *after* d1, so idle order is now d1, d0.
    assert [d.id for d in pool.idle_dashers()] == ["d1", "d0"]


@pytest.mark.parametrize(
    ("setup", "bad_status"),
    [
        ([], DasherStatus.IDLE),  # idle -> idle
        ([], DasherStatus.EN_ROUTE_DROPOFF),  # idle -> dropoff (skips pickup)
        (["dispatch"], DasherStatus.IDLE),  # pickup -> idle (delivered without collecting)
        (["dispatch", "arrive"], DasherStatus.EN_ROUTE_PICKUP),  # dropoff -> pickup (goes back)
    ],
)
def test_invalid_transitions_raise(setup: list[str], bad_status: DasherStatus) -> None:
    pool = _pool(1)
    for step in setup:
        if step == "dispatch":
            pool.dispatch("d0", "o")
        elif step == "arrive":
            pool.arrive_at_pickup("d0")
    before = (pool.get("d0").status, pool.idle_count)
    with pytest.raises(InvalidTransitionError):
        pool.update_status("d0", bad_status)
    # A rejected transition must leave state untouched.
    assert (pool.get("d0").status, pool.idle_count) == before


def test_convenience_methods_reject_wrong_state() -> None:
    pool = _pool(1)
    with pytest.raises(InvalidTransitionError):
        pool.arrive_at_pickup("d0")
    with pytest.raises(InvalidTransitionError):
        pool.complete_delivery("d0")
    pool.dispatch("d0", "o")
    # Still refused even though pickup -> pickup is a legal transition for batched trips:
    # a dasher already on a trip must not be handed a second one.
    with pytest.raises(InvalidTransitionError, match="only an idle dasher"):
        pool.dispatch("d0", "o2")
    assert pool.get("d0").current_order_ids == ["o"]
    assert pool.dispatch_count == 1


def test_batched_trip_walks_two_pickups_then_two_dropoffs() -> None:
    """The transition sequence a two-order trip actually produces (Milestone 4).

    The dasher must stay out of the idle pool for the whole trip — going idle after the
    first dropoff would let a second trip be assigned on top of the one still in progress.
    """
    pool = _pool(1)
    pool.dispatch("d0", "oA", "oB")
    assert pool.get("d0").current_order_ids == ["oA", "oB"]
    assert pool.dispatch_count == 1, "one trip is one dispatch, however many orders"

    pool.arrive_at_pickup("d0", final=False)
    assert pool.get("d0").status is DasherStatus.EN_ROUTE_PICKUP
    pool.arrive_at_pickup("d0", final=True)
    assert pool.get("d0").status is DasherStatus.EN_ROUTE_DROPOFF

    pool.complete_delivery("d0", new_location=Location(1.0, 1.0), order_id="oA", final=False)
    assert pool.get("d0").status is DasherStatus.EN_ROUTE_DROPOFF
    assert pool.get("d0").current_order_ids == ["oB"]
    assert pool.idle_count == 0, "still carrying oB"

    pool.complete_delivery("d0", new_location=Location(2.0, 2.0), order_id="oB", final=True)
    assert pool.get("d0").status is DasherStatus.IDLE
    assert pool.get("d0").current_order_ids == []
    assert pool.get("d0").current_location == Location(2.0, 2.0)
    assert pool.idle_count == 1


def test_dispatch_rejects_empty_and_duplicate_orders() -> None:
    pool = _pool(1)
    with pytest.raises(ValueError, match="at least one order"):
        pool.dispatch("d0")
    with pytest.raises(ValueError, match="duplicate order"):
        pool.dispatch("d0", "oA", "oA")
    assert pool.get("d0").status is DasherStatus.IDLE


def test_dropping_an_order_the_dasher_is_not_carrying_raises() -> None:
    pool = _pool(1)
    pool.dispatch("d0", "oA", "oB")
    pool.arrive_at_pickup("d0", final=False)
    pool.arrive_at_pickup("d0")
    with pytest.raises(ValueError, match="not carrying"):
        pool.complete_delivery("d0", order_id="oZ", final=False)


def test_unknown_and_duplicate_ids() -> None:
    pool = _pool(1)
    with pytest.raises(UnknownDasherError):
        pool.get("nope")
    with pytest.raises(UnknownDasherError):
        pool.dispatch("nope", "o")
    with pytest.raises(ValueError, match="duplicate"):
        pool.add(Dasher(id="d0", current_location=Location(0.0, 0.0)))
    assert "d0" in pool and "zz" not in pool


def test_randomized_transition_sequences_match_reference_model() -> None:
    """Drive many random valid transitions and check idle bookkeeping against a naive model."""
    r = random.Random(2024)
    n = 25
    pool = _pool(n)
    ref: dict[str, DasherStatus] = {f"d{i}": DasherStatus.IDLE for i in range(n)}
    nxt = {
        DasherStatus.IDLE: DasherStatus.EN_ROUTE_PICKUP,
        DasherStatus.EN_ROUTE_PICKUP: DasherStatus.EN_ROUTE_DROPOFF,
        DasherStatus.EN_ROUTE_DROPOFF: DasherStatus.IDLE,
    }
    # Mirrors the real table: the self-transitions are the intermediate stops of a batched
    # trip. Deriving "bad" from this rather than from `nxt` alone keeps the test honest now
    # that advancing is not the only legal move.
    legal = {
        DasherStatus.IDLE: {DasherStatus.EN_ROUTE_PICKUP},
        DasherStatus.EN_ROUTE_PICKUP: {DasherStatus.EN_ROUTE_PICKUP, DasherStatus.EN_ROUTE_DROPOFF},
        DasherStatus.EN_ROUTE_DROPOFF: {DasherStatus.EN_ROUTE_DROPOFF, DasherStatus.IDLE},
    }
    for step in range(5000):
        did = f"d{r.randrange(n)}"
        cur = ref[did]
        roll = r.random()
        if roll < 0.15:
            # Attempt an invalid transition: must raise and change nothing.
            bad = r.choice([s for s in DasherStatus if s not in legal[cur]])
            with pytest.raises(InvalidTransitionError):
                pool.update_status(did, bad)
        elif roll < 0.30 and cur is not DasherStatus.IDLE:
            # An intermediate stop on a batched trip: legal, and must not change idle status.
            pool.update_status(did, cur)
        else:
            if cur is DasherStatus.IDLE:
                pool.dispatch(did, f"o{step}")
            elif cur is DasherStatus.EN_ROUTE_PICKUP:
                pool.arrive_at_pickup(did)
            else:
                pool.complete_delivery(did)
            ref[did] = nxt[cur]
        expected_idle = {k for k, v in ref.items() if v is DasherStatus.IDLE}
        assert pool.get_idle_ids() == expected_idle
        assert pool.idle_count == len(expected_idle)
        assert pool.busy_count == n - len(expected_idle)
        assert {d.id for d in pool.idle_dashers()} == expected_idle
    assert pool.dispatch_count >= pool.delivery_count
    for did, status in ref.items():
        assert pool.get(did).status is status
        assert len(pool.get(did).current_order_ids) == (0 if status is DasherStatus.IDLE else 1)


def test_spawn_dashers(bounds: AreaBounds, rng: random.Random) -> None:
    dashers = spawn_dashers(12, bounds, rng)
    assert [d.id for d in dashers] == [f"dasher-{i:04d}" for i in range(12)]
    assert all(bounds.contains(d.current_location) for d in dashers)
    assert all(d.status is DasherStatus.IDLE for d in dashers)
    assert spawn_dashers(0, bounds, rng) == []
    with pytest.raises(ValueError):
        spawn_dashers(-1, bounds, rng)
    # Same seed -> same locations.
    a = spawn_dashers(5, bounds, random.Random(1))
    b = spawn_dashers(5, bounds, random.Random(1))
    assert a == b
