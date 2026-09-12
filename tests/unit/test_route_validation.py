"""``Assignment`` route validation (Milestone 6).

A malformed route would have the engine deliver an order it never collected, or strand one
on a dasher forever — and it would do so halfway through a run, far from the strategy that
caused it. The checks run at construction so the blame lands where the mistake was made.
Every rejection path is provoked here; an unreachable guard is not a safety net.
"""

from __future__ import annotations

import pytest

from dispatch_sim.models import Assignment, Location, RouteStop, StopKind

A, B = Location(37.750, -122.450), Location(37.790, -122.410)
C, D = Location(37.751, -122.451), Location(37.791, -122.411)


def _pickup(order_id: str, at: Location = A) -> RouteStop:
    return RouteStop(StopKind.PICKUP, order_id, at)


def _dropoff(order_id: str, at: Location = B) -> RouteStop:
    return RouteStop(StopKind.DROPOFF, order_id, at)


def _assignment(*stops: RouteStop, order_id: str = "A") -> Assignment:
    return Assignment(
        order_id=order_id, dasher_id="d0", assigned_at=0.0, projected_distance=1.0, route=stops
    )


# -- valid routes ----------------------------------------------------------------------------


def test_a_solo_trip_needs_no_route_at_all() -> None:
    """An empty route means the obvious thing: collect this order, then deliver it."""
    plain = Assignment(order_id="A", dasher_id="d0", assigned_at=0.0, projected_distance=1.0)
    assert plain.route == ()
    assert plain.order_ids == ("A",)
    assert not plain.is_batched


def test_a_two_order_route_is_accepted_and_reports_its_orders_in_pickup_order() -> None:
    trip = _assignment(_pickup("A"), _pickup("B", C), _dropoff("A"), _dropoff("B", D))
    assert trip.order_ids == ("A", "B")
    assert trip.is_batched


def test_a_route_that_delivers_in_the_other_order_is_equally_valid() -> None:
    trip = _assignment(_pickup("A"), _pickup("B", C), _dropoff("B", D), _dropoff("A"))
    assert trip.order_ids == ("A", "B")


def test_a_sequential_route_is_structurally_valid_even_though_no_strategy_builds_one() -> None:
    """Validation checks well-formedness, not whether the route is a good idea."""
    trip = _assignment(_pickup("A"), _dropoff("A"), _pickup("B", C), _dropoff("B", D))
    assert trip.order_ids == ("A", "B")


# -- rejections ------------------------------------------------------------------------------


def test_delivering_before_collecting_is_rejected() -> None:
    with pytest.raises(ValueError, match="drops off 'A' before picking it up"):
        _assignment(_dropoff("A"), _pickup("A"))


def test_collecting_the_same_order_twice_is_rejected() -> None:
    with pytest.raises(ValueError, match="picks up 'A' twice"):
        _assignment(_pickup("A"), _pickup("A"), _dropoff("A"))


def test_delivering_the_same_order_twice_is_rejected() -> None:
    with pytest.raises(ValueError, match="drops off 'A' twice"):
        _assignment(_pickup("A"), _dropoff("A"), _dropoff("A"))


def test_an_order_collected_but_never_delivered_is_rejected() -> None:
    """The order would ride on the dasher forever and never reach a terminal state."""
    with pytest.raises(ValueError, match=r"never delivers \['B'\]"):
        _assignment(_pickup("A"), _pickup("B", C), _dropoff("A"))


def test_a_route_that_does_not_begin_with_the_named_order_is_rejected() -> None:
    """``order_id`` is the trip's lead order, and the engine schedules from the first stop."""
    with pytest.raises(ValueError, match="must begin by picking up 'A'"):
        _assignment(_pickup("B", C), _pickup("A"), _dropoff("B", D), _dropoff("A"))


def test_a_route_beginning_with_a_dropoff_is_rejected() -> None:
    with pytest.raises(ValueError, match="drops off 'A' before picking it up"):
        _assignment(_dropoff("A"), _pickup("A"), order_id="A")


def test_every_missing_delivery_is_named_not_just_the_first() -> None:
    with pytest.raises(ValueError, match=r"never delivers \['B', 'C'\]"):
        _assignment(
            _pickup("A"),
            _pickup("B", C),
            _pickup("C", D),
            _dropoff("A"),
        )


# -- serialization ---------------------------------------------------------------------------


def test_a_batched_assignment_serializes_its_route() -> None:
    trip = _assignment(_pickup("A"), _pickup("B", C), _dropoff("A"), _dropoff("B", D))
    record = trip.to_record()
    assert record["order_id"] == "A"
    assert [stop["kind"] for stop in record["route"]] == [
        "pickup",
        "pickup",
        "dropoff",
        "dropoff",
    ]
    assert record["route"][0] == {"kind": "pickup", "order_id": "A", "location": [A.lat, A.lon]}


def test_a_solo_assignment_serializes_an_empty_route() -> None:
    plain = Assignment(order_id="A", dasher_id="d0", assigned_at=0.0, projected_distance=1.0)
    assert plain.to_record()["route"] == []
