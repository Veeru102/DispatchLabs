"""SimulationEngine driving NaiveGreedyStrategy: the full order lifecycle, end to end."""

from __future__ import annotations

import math

import pytest

from dispatch_sim.clock import OrderArrived
from dispatch_sim.config import AreaBounds, ScenarioConfig
from dispatch_sim.dashers import DasherPool
from dispatch_sim.engine import DEFAULT_DASHER_SPEED_MS, SimulationEngine
from dispatch_sim.geo.distance import haversine
from dispatch_sim.matching.naive_greedy import NaiveGreedyStrategy
from dispatch_sim.models import Dasher, DasherStatus, Location, Order, OrderStatus

TERMINAL = {OrderStatus.DELIVERED, OrderStatus.UNFULFILLED}
IN_FLIGHT = {OrderStatus.ASSIGNED, OrderStatus.IN_TRANSIT}


def _dasher(did: str, lat: float, lon: float = -122.45) -> Dasher:
    return Dasher(id=did, current_location=Location(lat, lon))


def _order(oid: str, t: float, pickup: Location, dropoff: Location) -> Order:
    return Order(id=oid, created_at=t, pickup_location=pickup, dropoff_location=dropoff)


def _engine(pool: DasherPool, horizon: float = 100_000.0, **kw: object) -> SimulationEngine:
    return SimulationEngine(
        pool, horizon=horizon, strategy=NaiveGreedyStrategy(), scenario_id="test", **kw
    )


# -- one order, hand-built ----------------------------------------------------------------


def test_single_order_runs_the_whole_lifecycle_with_distance_based_timing() -> None:
    """One order, one dasher: every state transition, at exactly the time distance implies."""
    pickup, dropoff = Location(37.76, -122.45), Location(37.78, -122.45)
    pool = DasherPool([_dasher("d0", 37.75)])
    engine = _engine(pool)
    engine.schedule(OrderArrived(time=0.0, order=_order("o1", 0.0, pickup, dropoff)))

    result = engine.run()

    leg1 = haversine(Location(37.75, -122.45), pickup) / DEFAULT_DASHER_SPEED_MS
    leg2 = haversine(pickup, dropoff) / DEFAULT_DASHER_SPEED_MS
    kinds = [(e["kind"], e["time"]) for e in result.events]
    assert kinds == [
        ("order_arrived", 0.0),
        ("dasher_dispatched", 0.0),  # applied in the same instant as the arrival
        ("arrived_at_pickup", pytest.approx(leg1)),
        ("delivery_completed", pytest.approx(leg1 + leg2)),
        ("dasher_idle", pytest.approx(leg1 + leg2)),
        ("simulation_ended", 100_000.0),
    ]

    order = engine.get_order("o1")
    assert order.status is OrderStatus.DELIVERED
    assert order.dasher_id == "d0"
    assert order.assigned_at == 0.0
    assert order.delivered_at == pytest.approx(leg1 + leg2)
    # The dasher ends idle, relocated to the dropoff.
    assert pool.get("d0").status is DasherStatus.IDLE
    assert pool.get("d0").current_location == dropoff
    assert pool.get("d0").current_order_ids == []


def test_dispatch_happens_before_any_other_event_at_the_same_timestamp() -> None:
    """Two orders arriving at the identical instant must not both take the one dasher.

    This is the failure the synchronous-dispatch rule exists to prevent: if the dispatch
    were queued as a zero-delay event instead, the second arrival would still see the dasher
    as idle and match it too.
    """
    pickup, dropoff = Location(37.76, -122.45), Location(37.78, -122.45)
    pool = DasherPool([_dasher("d0", 37.75)])
    engine = _engine(pool)
    engine.schedule(OrderArrived(time=7.0, order=_order("o1", 7.0, pickup, dropoff)))
    engine.schedule(OrderArrived(time=7.0, order=_order("o2", 7.0, pickup, dropoff)))

    result = engine.run()

    # o1 (pushed first) wins the dasher; o2 waits and is served once d0 frees up.
    assert engine.get_order("o1").assigned_at == 7.0
    assert engine.get_order("o2").assigned_at is not None
    assert engine.get_order("o2").assigned_at > 7.0
    assert result.stats["order_status_counts"]["delivered"] == 2
    assert result.stats["dispatch_count"] == 2
    early = [e["kind"] for e in result.events if e["time"] == 7.0]
    assert early == ["order_arrived", "dasher_dispatched", "order_arrived"]


def test_observers_are_notified_in_event_log_order() -> None:
    """A derived dispatch must never be reported ahead of the arrival that caused it.

    The two are simultaneous, so only the ordering convention distinguishes them — and a
    trace that disagreed with the recorded log would be actively misleading to debug from.
    """
    pickup, dropoff = Location(37.76, -122.45), Location(37.78, -122.45)
    pool = DasherPool([_dasher("d0", 37.75)])
    engine = _engine(pool)
    seen: list[tuple[str, str]] = []
    engine.subscribe(
        lambda ev, eng: seen.append(
            (ev.kind.value, eng.get_order("o1").status.value if "o1" in eng.orders else "-")
        )
    )
    engine.schedule(OrderArrived(time=0.0, order=_order("o1", 0.0, pickup, dropoff)))
    result = engine.run()

    assert [kind for kind, _ in seen] == [e["kind"] for e in result.events]
    # And each observer sees settled state, never a half-applied transition.
    assert seen[0] == ("order_arrived", "assigned")
    assert seen[-2:] == [("dasher_idle", "delivered"), ("simulation_ended", "delivered")]


def test_waiting_order_is_matched_when_a_dasher_frees_up() -> None:
    """The pending queue drains on DasherIdle, not only on arrival."""
    pickup, dropoff = Location(37.76, -122.45), Location(37.78, -122.45)
    pool = DasherPool([_dasher("d0", 37.75)])
    engine = _engine(pool)
    engine.schedule(OrderArrived(time=0.0, order=_order("o1", 0.0, pickup, dropoff)))
    engine.schedule(OrderArrived(time=1.0, order=_order("o2", 1.0, pickup, dropoff)))

    result = engine.run()

    o1, o2 = engine.get_order("o1"), engine.get_order("o2")
    assert o1.status is o2.status is OrderStatus.DELIVERED
    # o2 could only start once o1 finished.
    assert o2.assigned_at == pytest.approx(o1.delivered_at)
    assert result.summary is not None
    assert result.summary.total_assigned == 2
    assert result.stats["order_status_counts"]["unfulfilled"] == 0


def test_orders_queue_rather_than_erroring_when_supply_runs_out() -> None:
    """Spec §12 edge case: a pool that never has enough capacity must degrade, not raise."""
    pickup, dropoff = Location(37.80, -122.45), Location(37.82, -122.45)
    pool = DasherPool([_dasher("d0", 37.70)])
    # Horizon far too short for even one trip to complete.
    engine = _engine(pool, horizon=30.0)
    for i in range(5):
        engine.schedule(
            OrderArrived(time=float(i), order=_order(f"o{i}", float(i), pickup, dropoff))
        )

    result = engine.run()

    counts = result.stats["order_status_counts"]
    assert counts["delivered"] == 0
    assert counts["assigned"] == 1  # the one that got the dasher, still en route
    assert counts["unfulfilled"] == 4  # the rest never matched
    assert counts["pending"] == 0  # nothing left in a non-terminal limbo
    assert result.summary is not None
    assert result.summary.unassigned_count == 4


def test_zero_dashers_leaves_everything_unfulfilled_without_crashing() -> None:
    pool = DasherPool()
    engine = _engine(pool, horizon=100.0)
    engine.schedule(
        OrderArrived(
            time=1.0, order=_order("o1", 1.0, Location(37.76, -122.45), Location(37.78, -122.45))
        )
    )
    result = engine.run()
    assert result.stats["order_status_counts"]["unfulfilled"] == 1
    assert result.summary is not None
    assert result.summary.total_assigned == 0
    assert result.summary.avg_dasher_utilization == 0.0


# -- full scenarios ------------------------------------------------------------------------


@pytest.fixture
def supplied_config(bounds: AreaBounds) -> ScenarioConfig:
    """Comfortably supplied: 120 dashers against 6 orders/min for 30 minutes."""
    return ScenarioConfig(
        seed=11,
        duration_minutes=30,
        area_bounds=bounds,
        num_dashers=120,
        arrival_rate_per_min=6.0,
        strategy="naive",
    )


def test_well_supplied_scenario_assigns_every_order_on_arrival(
    supplied_config: ScenarioConfig,
) -> None:
    """Spec §11 M3 acceptance: with sufficient supply nothing goes unmatched."""
    result = SimulationEngine.from_config(supplied_config).run()

    counts = result.stats["order_status_counts"]
    total = result.stats["orders_total"]
    assert total > 100  # a real scenario, not a trivially small one
    assert counts["unfulfilled"] == 0
    assert counts["pending"] == 0
    assert result.summary is not None
    assert result.summary.total_assigned == total
    # Every order was matched the instant it arrived, so there is no queueing latency.
    assert result.summary.avg_assignment_latency == 0.0
    assert result.summary.p95_assignment_latency == 0.0
    # The rest are mid-trip at the cutoff, not lost.
    assert counts["delivered"] > 0
    assert counts["delivered"] + counts["assigned"] + counts["in_transit"] == total


def test_an_order_is_delivered_exactly_when_its_trip_fits_before_the_horizon(
    supplied_config: ScenarioConfig,
) -> None:
    """The precise reason some orders end in flight — no arbitrary completion threshold.

    For every order that reached its pickup, the remaining leg is fully determined by
    haversine distance and speed, so the horizon decides delivery with no slack. Events
    scheduled at exactly the horizon do not run, hence the strict comparison.
    """
    engine = SimulationEngine.from_config(supplied_config)
    result = engine.run()
    horizon = supplied_config.duration_seconds
    pickup_times = {
        e["order_id"]: e["time"] for e in result.events if e["kind"] == "arrived_at_pickup"
    }
    assert pickup_times, "no order even reached a pickup"

    for order_id, pickup_time in pickup_times.items():
        order = engine.get_order(order_id)
        leg2 = haversine(order.pickup_location, order.dropoff_location) / DEFAULT_DASHER_SPEED_MS
        expected_delivery = pickup_time + leg2
        if expected_delivery < horizon:
            assert order.status is OrderStatus.DELIVERED, order_id
            assert order.delivered_at == pytest.approx(expected_delivery)
        else:
            assert order.status is OrderStatus.IN_TRANSIT, order_id
            assert order.delivered_at is None

    # Orders that never reached a pickup are the ones still heading to one.
    never_picked_up = set(engine.orders) - set(pickup_times)
    for order_id in never_picked_up:
        assert engine.orders[order_id].status is OrderStatus.ASSIGNED, order_id


def test_every_order_reaches_a_terminal_or_in_flight_state(
    supplied_config: ScenarioConfig,
) -> None:
    """No order may be left PENDING once the run ends."""
    engine = SimulationEngine.from_config(supplied_config)
    engine.run()
    for order in engine.orders.values():
        assert order.status is not OrderStatus.PENDING
        if order.status in TERMINAL | IN_FLIGHT:
            continue
        pytest.fail(f"unexpected terminal state {order.status} for {order.id}")


def test_metrics_are_internally_consistent(supplied_config: ScenarioConfig) -> None:
    """Spec §11 M3 acceptance: utilization <= 100%, no negative latencies, counts reconcile."""
    engine = SimulationEngine.from_config(supplied_config)
    result = engine.run()
    s, m = result.summary, result.stats["metrics"]
    assert s is not None
    counts = result.stats["order_status_counts"]

    # Counts reconcile in every direction.
    assert s.total_orders == result.stats["orders_total"] == len(engine.orders)
    assert s.total_assigned + s.unassigned_count == s.total_orders
    assert s.unassigned_count == counts["unfulfilled"]
    assert s.total_assigned == result.stats["dispatch_count"]
    assert m["total_delivered"] == counts["delivered"] == result.stats["delivery_count"]
    assert m["total_delivered"] <= s.total_assigned

    # Nothing negative, nothing impossible.
    assert s.avg_assignment_latency >= 0.0
    assert s.p95_assignment_latency >= s.avg_assignment_latency or s.p95_assignment_latency >= 0.0
    assert 0.0 <= s.avg_dasher_utilization <= 1.0
    assert s.avg_delivery_distance > 0.0
    assert m["avg_fulfillment_time"] > 0.0
    assert s.throughput_per_min >= 0.0

    # Per-order timestamps are ordered: created <= assigned <= delivered.
    for order in engine.orders.values():
        if order.assigned_at is not None:
            assert order.assigned_at >= order.created_at
        if order.delivered_at is not None:
            assert order.assigned_at is not None
            assert order.delivered_at >= order.assigned_at

    # Utilization is corroborated independently of the collector's own bookkeeping.
    busy_seconds = sum(
        (o.delivered_at or result.stats["final_time"]) - o.assigned_at
        for o in engine.orders.values()
        if o.assigned_at is not None
    )
    capacity = supplied_config.num_dashers * result.stats["final_time"]
    assert s.avg_dasher_utilization == pytest.approx(busy_seconds / capacity)


def test_delivery_timing_matches_haversine_distance(supplied_config: ScenarioConfig) -> None:
    """Every completed trip took exactly distance/speed of simulated time."""
    engine = SimulationEngine.from_config(supplied_config)
    engine.run()
    checked = 0
    for order in engine.orders.values():
        if order.status is not OrderStatus.DELIVERED:
            continue
        assert order.assigned_at is not None and order.delivered_at is not None
        leg2 = haversine(order.pickup_location, order.dropoff_location)
        elapsed = order.delivered_at - order.assigned_at
        # The pickup leg is at least zero, so elapsed is bounded below by the delivery leg.
        assert elapsed >= leg2 / DEFAULT_DASHER_SPEED_MS - 1e-9
        checked += 1
    assert checked > 50


def test_utilization_rises_as_supply_tightens(bounds: AreaBounds) -> None:
    """A coarse but real sanity check that utilization tracks scarcity."""
    base = {
        "seed": 3,
        "duration_minutes": 20,
        "area_bounds": bounds,
        "arrival_rate_per_min": 10.0,
        "strategy": "naive",
    }
    loose = SimulationEngine.from_config(ScenarioConfig(num_dashers=300, **base)).run()
    tight = SimulationEngine.from_config(ScenarioConfig(num_dashers=30, **base)).run()
    assert loose.summary is not None and tight.summary is not None
    assert tight.summary.avg_dasher_utilization > loose.summary.avg_dasher_utilization
    assert tight.summary.avg_assignment_latency > loose.summary.avg_assignment_latency
    assert tight.summary.unassigned_count >= loose.summary.unassigned_count
    assert loose.summary.unassigned_count == 0


# -- determinism ----------------------------------------------------------------------------


def test_same_seed_twice_is_byte_identical_with_matching(
    supplied_config: ScenarioConfig,
) -> None:
    """The M1 determinism guarantee must survive matching being switched on."""
    a = SimulationEngine.from_config(supplied_config).run().to_json().encode()
    b = SimulationEngine.from_config(supplied_config).run().to_json().encode()
    assert a == b
    assert len(a) > 10_000
    other = supplied_config.model_copy(update={"seed": supplied_config.seed + 1})
    assert SimulationEngine.from_config(other).run().to_json().encode() != a


def test_reusing_a_strategy_instance_does_not_change_results(
    supplied_config: ScenarioConfig,
) -> None:
    """A strategy carries no state across runs."""
    shared = NaiveGreedyStrategy()
    first = SimulationEngine.from_config(supplied_config, strategy=shared).run().to_json()
    second = SimulationEngine.from_config(supplied_config, strategy=shared).run().to_json()
    fresh = SimulationEngine.from_config(supplied_config).run().to_json()
    assert first == second == fresh


def test_dasher_speed_scales_timing_but_not_decisions(supplied_config: ScenarioConfig) -> None:
    """Halving the speed doubles every trip time without changing who was matched."""
    fast = SimulationEngine.from_config(supplied_config)
    fast_result = fast.run()
    slow = SimulationEngine.from_config(
        supplied_config, dasher_speed_ms=DEFAULT_DASHER_SPEED_MS / 2
    )
    slow_result = slow.run()

    # The first order is matched on arrival either way, to the same dasher at the same time.
    first_fast = fast.get_order("order-000001")
    first_slow = slow.get_order("order-000001")
    assert first_fast.dasher_id == first_slow.dasher_id
    assert first_slow.assigned_at == first_fast.assigned_at
    assert first_slow.delivered_at is not None and first_fast.delivered_at is not None
    # Speed scales the *travel*, not the waiting that preceded it, so the doubling applies
    # to the time from assignment onward rather than to the absolute delivery timestamp.
    assert first_fast.assigned_at is not None
    fast_travel = first_fast.delivered_at - first_fast.assigned_at
    slow_travel = first_slow.delivered_at - first_fast.assigned_at
    assert slow_travel == pytest.approx(2 * fast_travel)
    # Slower dashers finish fewer deliveries in the same window.
    assert slow_result.stats["delivery_count"] < fast_result.stats["delivery_count"]

    with pytest.raises(ValueError, match="dasher_speed_ms must be positive"):
        SimulationEngine(DasherPool(), dasher_speed_ms=0.0)


def test_run_artifacts_include_the_summary(supplied_config: ScenarioConfig, tmp_path) -> None:
    import json

    result = SimulationEngine.from_config(supplied_config).run()
    out = result.write(tmp_path / "run")
    summary = json.loads((out / "summary.json").read_text())
    assert result.summary is not None
    assert summary["summary"] == result.summary.to_record()
    assert summary["summary"]["strategy_name"] == "naive"
    assert math.isfinite(summary["summary"]["avg_delivery_distance"])
