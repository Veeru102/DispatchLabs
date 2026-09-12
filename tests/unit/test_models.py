from __future__ import annotations

from dispatch_sim.models import Assignment, Dasher, Location, Order, OrderStatus, RunSummary


def test_order_record_round_trip_shape() -> None:
    o = Order(
        id="o1",
        created_at=1.5,
        pickup_location=Location(1.0, 2.0),
        dropoff_location=Location(3.0, 4.0),
    )
    assert o.to_record() == {
        "id": "o1",
        "created_at": 1.5,
        "pickup_location": [1.0, 2.0],
        "dropoff_location": [3.0, 4.0],
        "status": "pending",
        "dasher_id": None,
        "assigned_at": None,
        "delivered_at": None,
    }
    assert OrderStatus("pending") is OrderStatus.PENDING


def test_dasher_and_assignment_records() -> None:
    d = Dasher(id="d1", current_location=Location(0.5, 0.25))
    assert d.to_record() == {
        "id": "d1",
        "current_location": [0.5, 0.25],
        "status": "idle",
        "current_order_ids": [],
    }
    a = Assignment(order_id="o1", dasher_id="d1", assigned_at=2.0, projected_distance=3.5)
    assert a.to_record() == {
        "order_id": "o1",
        "dasher_id": "d1",
        "assigned_at": 2.0,
        "projected_distance": 3.5,
        "route": [],
    }
    s = RunSummary("naive", "sid", 1, 1, 0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert s.to_record()["strategy_name"] == "naive"
