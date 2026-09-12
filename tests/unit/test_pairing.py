"""The batching heuristic: which two orders belong on one dasher (spec M6)."""

from __future__ import annotations

import random

import pytest

from dispatch_sim.batching.pairing import (
    DEFAULT_MAX_DETOUR_M,
    evaluate_pair,
    pair_orders,
)
from dispatch_sim.geo.distance import haversine
from dispatch_sim.models import Location, Order, StopKind

# A north-south corridor. Pickups near the bottom, dropoffs near the top.
PICKUP = Location(37.750, -122.450)
DROPOFF = Location(37.790, -122.410)


def _order(oid: str, pickup: Location, dropoff: Location) -> Order:
    return Order(id=oid, created_at=0.0, pickup_location=pickup, dropoff_location=dropoff)


def _nudge(location: Location, dlat: float = 0.0, dlon: float = 0.0) -> Location:
    return Location(location.lat + dlat, location.lon + dlon)


# -- the acceptance test -------------------------------------------------------------------


def test_accepts_the_obviously_good_pairing_and_rejects_the_obviously_bad_one() -> None:
    """Spec §11 M6 acceptance: a hand-built good and bad candidate, correctly sorted.

    Good: two orders collected within ~100m of each other and delivered within ~100m of each
    other. One dasher can carry both with almost no detour, saving a whole second journey.

    Bad: the same two pickups, but the dropoffs are in opposite directions. Whichever order
    is delivered second is dragged the length of the city first.
    """
    good_a = _order("A", PICKUP, DROPOFF)
    good_b = _order("B", _nudge(PICKUP, 0.001, -0.001), _nudge(DROPOFF, 0.001, -0.001))
    good = evaluate_pair(good_a, good_b)

    bad_a = _order("A", PICKUP, Location(37.815, -122.370))
    bad_b = _order("B", _nudge(PICKUP, 0.001, -0.001), Location(37.705, -122.515))
    bad = evaluate_pair(bad_a, bad_b)

    assert good.accepted, good.reason
    assert good.saving > 0
    assert good.worst_detour < 500, "near-identical journeys should barely detour"
    assert good.combined_distance < good.sequential_distance
    # Both pickups first: that is what carrying two orders at once means.
    assert [s.kind for s in good.stops[:2]] == [StopKind.PICKUP, StopKind.PICKUP]

    assert not bad.accepted
    assert bad.worst_detour > DEFAULT_MAX_DETOUR_M
    assert "detour" in bad.reason


def test_the_threshold_is_what_decides_a_marginal_pairing() -> None:
    """The same pair flips from rejected to accepted as the tolerance is raised."""
    a = _order("A", PICKUP, DROPOFF)
    b = _order("B", _nudge(PICKUP, 0.004), _nudge(DROPOFF, 0.030))
    measured = evaluate_pair(a, b, max_detour_m=1e9).worst_detour
    assert measured > 0

    assert not evaluate_pair(a, b, max_detour_m=measured * 0.5).accepted
    assert evaluate_pair(a, b, max_detour_m=measured * 1.5).accepted
    # Exactly at the threshold is allowed; the test is "exceeds", not "reaches".
    assert evaluate_pair(a, b, max_detour_m=measured).accepted


def test_the_saving_gate_is_not_redundant_with_the_detour_gate() -> None:
    """Both gates are load-bearing: neither implies the other.

    A pair can detour barely at all and still drive further interleaved than sequentially,
    so dropping the saving check would accept pairings that strictly lose distance. Sampling
    a fixed seed rather than hand-placing coordinates, because the geometry that produces
    this is fiddly; the assertion is on the population, so it cannot silently pass by
    finding nothing.
    """
    rng = random.Random(0)
    within_detour_but_losing = []
    for _ in range(4000):
        a = _order(
            "A",
            Location(rng.uniform(37.70, 37.82), rng.uniform(-122.52, -122.36)),
            Location(rng.uniform(37.70, 37.82), rng.uniform(-122.52, -122.36)),
        )
        b = _order(
            "B",
            Location(rng.uniform(37.70, 37.82), rng.uniform(-122.52, -122.36)),
            Location(rng.uniform(37.70, 37.82), rng.uniform(-122.52, -122.36)),
        )
        unbounded = evaluate_pair(a, b, max_detour_m=1e9)
        if unbounded.saving <= 0 and unbounded.worst_detour <= DEFAULT_MAX_DETOUR_M:
            within_detour_but_losing.append((a, b, unbounded))

    assert within_detour_but_losing, (
        "sample should contain pairs the detour gate alone lets through"
    )
    for a, b, unbounded in within_detour_but_losing:
        verdict = evaluate_pair(a, b)
        assert not verdict.accepted, f"accepted a pairing that loses {-unbounded.saving:.0f}m"
        assert "more than two trips in sequence" in verdict.reason


def test_saving_is_measured_against_one_dasher_doing_both_trips() -> None:
    """The baseline must be sequential trips, not two independent dashers.

    Measuring against two dashers would credit batching with a deadhead it never saves, and
    make almost every pair look worthwhile.
    """
    a = _order("A", PICKUP, DROPOFF)
    b = _order("B", _nudge(PICKUP, 0.002), _nudge(DROPOFF, 0.002))
    evaluation = evaluate_pair(a, b)

    solo_a = haversine(a.pickup_location, a.dropoff_location)
    solo_b = haversine(b.pickup_location, b.dropoff_location)
    connector = min(
        haversine(a.dropoff_location, b.pickup_location),
        haversine(b.dropoff_location, a.pickup_location),
    )
    assert evaluation.sequential_distance == pytest.approx(solo_a + solo_b + connector)
    # Strictly more than the two deliveries alone — the connecting drive is real.
    assert evaluation.sequential_distance > solo_a + solo_b


def test_evaluation_is_symmetric_in_its_arguments() -> None:
    a = _order("A", PICKUP, DROPOFF)
    b = _order("B", _nudge(PICKUP, 0.002), _nudge(DROPOFF, 0.003))
    forward, backward = evaluate_pair(a, b), evaluate_pair(b, a)
    assert forward.accepted == backward.accepted
    assert forward.combined_distance == pytest.approx(backward.combined_distance)
    assert forward.saving == pytest.approx(backward.saving)
    assert sorted(forward.detours) == pytest.approx(sorted(backward.detours))


def test_routes_are_always_valid_trips() -> None:
    """Every route considered must collect an order before delivering it."""
    rng = random.Random(5)
    for _ in range(200):
        a = _order(
            "A",
            Location(rng.uniform(37.70, 37.82), rng.uniform(-122.52, -122.36)),
            Location(rng.uniform(37.70, 37.82), rng.uniform(-122.52, -122.36)),
        )
        b = _order(
            "B",
            Location(rng.uniform(37.70, 37.82), rng.uniform(-122.52, -122.36)),
            Location(rng.uniform(37.70, 37.82), rng.uniform(-122.52, -122.36)),
        )
        stops = evaluate_pair(a, b, max_detour_m=1e9).stops
        assert len(stops) == 4
        seen: set[str] = set()
        for stop in stops:
            if stop.kind is StopKind.PICKUP:
                seen.add(stop.order_id)
            else:
                assert stop.order_id in seen
        assert seen == {"A", "B"}


# -- batch-level pairing ---------------------------------------------------------------------


def test_pair_orders_partitions_the_batch_without_losing_anyone() -> None:
    rng = random.Random(21)
    orders = [
        _order(
            f"o{i}",
            Location(rng.uniform(37.74, 37.77), rng.uniform(-122.47, -122.43)),
            Location(rng.uniform(37.78, 37.81), rng.uniform(-122.42, -122.38)),
        )
        for i in range(24)
    ]
    pairs, singles = pair_orders(orders)

    paired_ids = [o.id for pair in pairs for o in pair[:2]]
    assert len(set(paired_ids)) == len(paired_ids), "no order in two pairs"
    assert set(paired_ids) | {o.id for o in singles} == {o.id for o in orders}
    assert len(paired_ids) + len(singles) == len(orders)
    assert pairs, "this layout should produce some pairings"


def test_every_pair_formed_would_be_accepted_on_its_own() -> None:
    rng = random.Random(33)
    orders = [
        _order(
            f"o{i}",
            Location(rng.uniform(37.73, 37.78), rng.uniform(-122.48, -122.42)),
            Location(rng.uniform(37.78, 37.82), rng.uniform(-122.42, -122.37)),
        )
        for i in range(20)
    ]
    for first, second, _ in pair_orders(orders)[0]:
        assert evaluate_pair(first, second).accepted


def test_pairing_is_deterministic() -> None:
    rng = random.Random(8)
    orders = [
        _order(
            f"o{i}",
            Location(rng.uniform(37.74, 37.77), rng.uniform(-122.47, -122.43)),
            Location(rng.uniform(37.78, 37.81), rng.uniform(-122.42, -122.38)),
        )
        for i in range(16)
    ]
    first = pair_orders(orders)
    for _ in range(3):
        again = pair_orders(orders)
        assert [(a.id, b.id, s) for a, b, s in again[0]] == [
            (a.id, b.id, s) for a, b, s in first[0]
        ]
        assert [o.id for o in again[1]] == [o.id for o in first[1]]


def test_a_zero_tolerance_pairs_nothing() -> None:
    orders = [
        _order("A", PICKUP, DROPOFF),
        _order("B", _nudge(PICKUP, 0.002), _nudge(DROPOFF, 0.002)),
    ]
    pairs, singles = pair_orders(orders, max_detour_m=0.0)
    assert pairs == []
    assert [o.id for o in singles] == ["A", "B"]


def test_degenerate_batches() -> None:
    assert pair_orders([]) == ([], [])
    single = _order("solo", PICKUP, DROPOFF)
    assert pair_orders([single]) == ([], [single])


def test_the_pairing_cap_bounds_a_quadratic_search() -> None:
    """Pairing compares every order with every other, so an unbounded queue is quadratic.

    Capping is safe here in a way that capping the solver is not: a heuristic may consider
    fewer candidates, and orders past the cap are still assigned — just on their own.
    """
    orders = [
        _order(f"o{i}", _nudge(PICKUP, i * 1e-5), _nudge(DROPOFF, i * 1e-5)) for i in range(40)
    ]
    pairs, singles = pair_orders(orders, max_orders_to_pair=10)

    paired_ids = {o.id for pair in pairs for o in pair[:2]}
    assert paired_ids <= {f"o{i}" for i in range(10)}, "only the oldest ten were considered"
    # Everyone is still accounted for, capped or not.
    assert paired_ids | {o.id for o in singles} == {o.id for o in orders}
    assert len(singles) == 40 - len(paired_ids)


def test_the_pairing_cap_prefers_the_longest_waiting_orders() -> None:
    orders = [
        _order(f"o{i}", _nudge(PICKUP, i * 1e-5), _nudge(DROPOFF, i * 1e-5)) for i in range(8)
    ]
    pairs, _ = pair_orders(orders, max_orders_to_pair=4)
    assert {o.id for pair in pairs for o in pair[:2]} <= {"o0", "o1", "o2", "o3"}
