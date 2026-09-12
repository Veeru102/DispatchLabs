"""MetricsCollector aggregation and the percentile helper."""

from __future__ import annotations

import pytest

from dispatch_sim.metrics.collector import MetricsCollector
from dispatch_sim.metrics.summary import mean, percentile
from dispatch_sim.models import Assignment, Location, Order


def _order(oid: str, created_at: float) -> Order:
    return Order(
        id=oid,
        created_at=created_at,
        pickup_location=Location(37.75, -122.45),
        dropoff_location=Location(37.76, -122.44),
    )


def _assign(oid: str, did: str, at: float, distance: float) -> Assignment:
    return Assignment(order_id=oid, dasher_id=did, assigned_at=at, projected_distance=distance)


# -- helpers ---------------------------------------------------------------------------


def test_mean_and_empty_cases() -> None:
    assert mean([]) == 0.0
    assert mean([2.0]) == 2.0
    assert mean([1.0, 2.0, 6.0]) == 3.0


def test_percentile_matches_numpy_linear_interpolation() -> None:
    np = pytest.importorskip("numpy")
    data = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0, 5.0, 3.0, 5.0]
    for q in (0.0, 0.1, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0):
        assert percentile(data, q) == pytest.approx(float(np.percentile(data, q * 100)))


def test_percentile_edge_cases() -> None:
    assert percentile([], 0.95) == 0.0
    assert percentile([7.0], 0.95) == 7.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.5
    assert percentile([1.0, 2.0], 0.0) == 1.0
    assert percentile([1.0, 2.0], 1.0) == 2.0
    with pytest.raises(ValueError):
        percentile([1.0], 1.5)


# -- collector -------------------------------------------------------------------------


def test_empty_collector_reports_zeros() -> None:
    m = MetricsCollector(num_dashers=4)
    m.close(now=600.0)
    s = m.summary(strategy_name="naive", scenario_id="sid", total_orders=0, elapsed=600.0)
    assert (s.total_assigned, s.unassigned_count, s.total_orders) == (0, 0, 0)
    assert s.avg_assignment_latency == 0.0
    assert s.p95_assignment_latency == 0.0
    assert s.avg_delivery_distance == 0.0
    assert s.avg_dasher_utilization == 0.0
    assert s.throughput_per_min == 0.0


def test_assignment_and_delivery_are_counted_separately() -> None:
    """An assigned-but-undelivered order must not inflate deliveries."""
    m = MetricsCollector(num_dashers=2)
    m.record_assignment([_order("o1", 0.0)], _assign("o1", "d0", 10.0, 1000.0), deadhead=0.0)
    m.record_assignment([_order("o2", 5.0)], _assign("o2", "d1", 25.0, 3000.0), deadhead=0.0)
    # Only o1 actually lands.
    m.record_delivery(_order("o1", 0.0), dasher_id="d0", at=110.0, distance=1000.0)
    m.close(now=200.0)

    s = m.summary(strategy_name="naive", scenario_id="sid", total_orders=3, elapsed=200.0)
    assert s.total_assigned == 2
    assert s.unassigned_count == 1  # the third order never got a dasher
    assert m.total_delivered == 1
    assert s.avg_assignment_latency == pytest.approx((10.0 + 20.0) / 2)
    assert s.avg_delivery_distance == pytest.approx(2000.0)
    extra = m.extra_stats(elapsed=200.0)
    assert extra["total_delivered"] == 1
    assert extra["fulfillment_rate"] == pytest.approx(0.5)
    assert extra["avg_fulfillment_time"] == pytest.approx(110.0)


def test_utilization_counts_busy_time_and_never_exceeds_one() -> None:
    m = MetricsCollector(num_dashers=2)
    # d0 busy 0 -> 100, d1 busy 50 -> 150, over a 200s run with 2 dashers = 400 dasher-seconds.
    m.record_assignment([_order("o1", 0.0)], _assign("o1", "d0", 0.0, 0.0), deadhead=0.0)
    m.record_delivery(_order("o1", 0.0), dasher_id="d0", at=100.0, distance=0.0)
    m.record_assignment([_order("o2", 50.0)], _assign("o2", "d1", 50.0, 0.0), deadhead=0.0)
    m.record_delivery(_order("o2", 50.0), dasher_id="d1", at=150.0, distance=0.0)
    m.close(now=200.0)

    assert m.total_busy_time == pytest.approx(200.0)
    assert m.utilization(elapsed=200.0) == pytest.approx(0.5)


def test_close_charges_dashers_still_mid_trip() -> None:
    """A trip cut off by the horizon still counts the time actually spent on it."""
    m = MetricsCollector(num_dashers=1)
    m.record_assignment([_order("o1", 0.0)], _assign("o1", "d0", 40.0, 0.0), deadhead=0.0)
    m.close(now=100.0)  # never delivered
    assert m.total_busy_time == pytest.approx(60.0)
    assert m.utilization(elapsed=100.0) == pytest.approx(0.6)
    assert m.total_delivered == 0


def test_fully_busy_pool_saturates_at_one() -> None:
    m = MetricsCollector(num_dashers=3)
    for i in range(3):
        m.record_assignment(
            [_order(f"o{i}", 0.0)], _assign(f"o{i}", f"d{i}", 0.0, 0.0), deadhead=0.0
        )
    m.close(now=500.0)
    assert m.utilization(elapsed=500.0) == pytest.approx(1.0)


def test_utilization_degenerate_inputs() -> None:
    assert MetricsCollector(num_dashers=0).utilization(elapsed=100.0) == 0.0
    assert MetricsCollector(num_dashers=5).utilization(elapsed=0.0) == 0.0
    assert MetricsCollector(num_dashers=5).throughput_per_min(elapsed=0.0) == 0.0


def test_throughput_is_deliveries_per_minute() -> None:
    m = MetricsCollector(num_dashers=1)
    for i in range(30):
        m.record_assignment(
            [_order(f"o{i}", 0.0)], _assign(f"o{i}", f"d{i}", 0.0, 0.0), deadhead=0.0
        )
        m.record_delivery(_order(f"o{i}", 0.0), dasher_id=f"d{i}", at=1.0, distance=0.0)
    assert m.throughput_per_min(elapsed=600.0) == pytest.approx(3.0)  # 30 over 10 minutes


def _latency_summary(latencies: list[float]) -> tuple[float, float]:
    m = MetricsCollector(num_dashers=1)
    for i, latency in enumerate(latencies):
        m.record_assignment(
            [_order(f"o{i}", 0.0)], _assign(f"o{i}", f"d{i}", latency, 0.0), deadhead=0.0
        )
    s = m.summary(
        strategy_name="naive", scenario_id="sid", total_orders=len(latencies), elapsed=1000.0
    )
    return s.avg_assignment_latency, s.p95_assignment_latency


def test_p95_reports_the_tail_and_ignores_a_lone_outlier() -> None:
    """The two numbers answer different questions, and the distinction is the point.

    One pathological order drags the mean up but leaves p95 where the bulk of the
    distribution actually is; a genuinely slow 10% tail moves p95 and barely moves nothing
    else. Reporting only a mean would hide the first case and understate the second — which
    is exactly why the spec's throughput claim insists on an explicit p95.
    """
    # 99 instant assignments, one very slow: 95% of orders really were instant.
    avg, p95 = _latency_summary([0.0] * 99 + [1000.0])
    assert avg == pytest.approx(10.0)
    assert p95 == pytest.approx(0.0)

    # A real 10% tail: now p95 sits up in the tail, well above the mean.
    avg, p95 = _latency_summary([0.0] * 90 + [100.0] * 10)
    assert avg == pytest.approx(10.0)
    assert p95 == pytest.approx(100.0)


def test_negative_latency_is_rejected() -> None:
    """A latency below zero means the clock or the assignment stamp is wrong — fail loudly."""
    m = MetricsCollector(num_dashers=1)
    with pytest.raises(ValueError, match="negative assignment latency"):
        m.record_assignment([_order("o1", 50.0)], _assign("o1", "d0", 10.0, 0.0), deadhead=0.0)


def test_double_assigning_a_busy_dasher_is_rejected() -> None:
    m = MetricsCollector(num_dashers=1)
    m.record_assignment([_order("o1", 0.0)], _assign("o1", "d0", 0.0, 0.0), deadhead=0.0)
    with pytest.raises(ValueError, match="already busy"):
        m.record_assignment([_order("o2", 0.0)], _assign("o2", "d0", 0.0, 0.0), deadhead=0.0)


def test_summary_shape_is_serializable() -> None:
    m = MetricsCollector(num_dashers=1)
    m.record_assignment([_order("o1", 0.0)], _assign("o1", "d0", 1.0, 500.0), deadhead=0.0)
    m.record_delivery(_order("o1", 0.0), dasher_id="d0", at=60.0, distance=500.0)
    m.close(now=60.0)
    record = m.summary(
        strategy_name="naive", scenario_id="sid", total_orders=1, elapsed=60.0
    ).to_record()
    assert set(record) == {
        "strategy_name",
        "scenario_id",
        "total_orders",
        "total_assigned",
        "unassigned_count",
        "avg_assignment_latency",
        "p95_assignment_latency",
        "avg_delivery_distance",
        "avg_dasher_utilization",
        "throughput_per_min",
    }


def test_a_batched_trip_makes_the_dasher_busy_once_not_once_per_order() -> None:
    """One dasher, one trip, two orders: utilization must not double-count the stretch.

    Recording an assignment per order would trip the already-busy guard and, if it did not,
    would charge the dasher twice for one trip and push utilization above 100%.
    """
    m = MetricsCollector(num_dashers=1)
    orders = [_order("oA", 0.0), _order("oB", 2.0)]
    trip = _assign("oA", "d0", 10.0, 5000.0)

    m.record_assignment(orders, trip, deadhead=250.0)
    assert m.total_assigned == 2, "both orders were committed"
    assert m.total_trips == 1, "but only one trip was dispatched"
    assert m.assignment_latencies == [10.0, 8.0]
    assert m.assigned_distances == [5000.0], "route distance is per trip, not per passenger"
    assert m.deadhead_distances == [250.0]

    # The first dropoff does not free the dasher.
    m.record_delivery(orders[0], dasher_id="d0", at=40.0, distance=3000.0, final=False)
    assert m.total_delivered == 1
    assert m.total_busy_time == 0.0, "still mid-trip, nothing closed yet"

    m.record_delivery(orders[1], dasher_id="d0", at=60.0, distance=5000.0, final=True)
    assert m.total_delivered == 2
    assert m.total_busy_time == 50.0, "one stretch, 10 -> 60"
    assert m.utilization(elapsed=100.0) == pytest.approx(0.5)


def test_fleet_distance_counts_a_shared_leg_once() -> None:
    """Per-order distances double-count a batched trip's shared legs; fleet distance does not."""
    m = MetricsCollector(num_dashers=1)
    orders = [_order("oA", 0.0), _order("oB", 0.0)]
    m.record_assignment(orders, _assign("oA", "d0", 0.0, 900.0), deadhead=100.0)
    for leg in (100.0, 200.0, 300.0, 300.0):
        m.record_leg(leg)
    m.record_delivery(orders[0], dasher_id="d0", at=50.0, distance=600.0, final=False)
    m.record_delivery(orders[1], dasher_id="d0", at=80.0, distance=900.0, final=True)

    stats = m.extra_stats(elapsed=100.0)
    assert stats["total_fleet_distance"] == 900.0, "what the dasher actually drove"
    assert stats["total_delivered_distance"] == 1500.0, "per-order, shared legs counted twice"
    assert stats["avg_orders_per_trip"] == 2.0
    assert stats["total_trips"] == 1


def test_an_assignment_with_no_orders_is_rejected() -> None:
    m = MetricsCollector(num_dashers=1)
    with pytest.raises(ValueError, match="at least one order"):
        m.record_assignment([], _assign("o", "d0", 0.0, 0.0), deadhead=0.0)
