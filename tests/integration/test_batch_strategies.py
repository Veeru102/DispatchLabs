"""SimulationEngine driving the batch strategies: windows, and multi-order trips."""

from __future__ import annotations

import pytest

from dispatch_sim.clock import Event, OrderArrived
from dispatch_sim.config import AreaBounds, ScenarioConfig
from dispatch_sim.dashers import DasherPool
from dispatch_sim.engine import SimulationEngine
from dispatch_sim.geo.h3_index import H3GeoIndex
from dispatch_sim.matching import build_strategy
from dispatch_sim.models import Dasher, DasherStatus, Location, Order, OrderStatus

SPEED = 10.0


def _config(bounds: AreaBounds, **overrides: object) -> ScenarioConfig:
    base = {
        "seed": 7,
        "duration_minutes": 20,
        "area_bounds": bounds,
        "num_dashers": 150,
        "arrival_rate_per_min": 30.0,
        "strategy": "hungarian_batch",
        "batch_window_seconds": 5.0,
    }
    return ScenarioConfig(**{**base, **overrides})  # type: ignore[arg-type]


def _engine(dashers: list[Dasher], strategy: str, window: float = 5.0) -> SimulationEngine:
    bounds = AreaBounds(min_lat=37.70, max_lat=37.82, min_lon=-122.52, max_lon=-122.36)
    index = H3GeoIndex.for_scenario(bounds, max(len(dashers), 1))
    return SimulationEngine(
        DasherPool(dashers),
        horizon=100_000.0,
        strategy=build_strategy(strategy),
        geo=index,
        batch_window_seconds=window,
        dasher_speed_ms=SPEED,
    )


def _order(oid: str, at: float, pickup: Location, dropoff: Location) -> Order:
    return Order(id=oid, created_at=at, pickup_location=pickup, dropoff_location=dropoff)


# -- the window ------------------------------------------------------------------------------


def test_an_order_waits_for_its_window_instead_of_being_matched_on_arrival() -> None:
    """Flow C step 1: the whole point of a batch strategy."""
    engine = _engine([Dasher("d0", Location(37.750, -122.450))], "hungarian_batch", window=5.0)
    engine.schedule(
        OrderArrived(
            time=3.0, order=_order("o1", 3.0, Location(37.751, -122.451), Location(37.79, -122.41))
        )
    )
    engine.run()

    order = engine.get_order("o1")
    assert order.assigned_at == pytest.approx(8.0), (
        "assigned when the window closed, not on arrival"
    )
    kinds = [(e["time"], e["kind"]) for e in engine._state.event_log]
    assert (8.0, "batch_window_closed") in kinds
    assert (8.0, "dasher_dispatched") in kinds


def test_orders_arriving_inside_one_window_are_solved_together() -> None:
    engine = _engine(
        [Dasher("d0", Location(37.750, -122.450)), Dasher("d1", Location(37.760, -122.460))],
        "hungarian_batch",
        window=10.0,
    )
    for i, at in enumerate((0.0, 2.0, 9.0)):
        engine.schedule(
            OrderArrived(
                time=at,
                order=_order(
                    f"o{i}", at, Location(37.750 + i * 0.001, -122.450), Location(37.79, -122.41)
                ),
            )
        )
    engine.run()

    assert engine.batch_window.windows_closed >= 1
    assert engine.batch_window.batch_sizes[0] == 3, "all three orders in the first window"
    # Two dashers, three orders: the third waits for a later window.
    assigned_first = [o for o in engine.orders.values() if o.assigned_at == pytest.approx(10.0)]
    assert len(assigned_first) == 2


def test_a_window_opens_when_a_dasher_frees_up_with_orders_waiting() -> None:
    """Otherwise a backlog would sit untouched until the next arrival happened along."""
    engine = _engine([Dasher("d0", Location(37.750, -122.450))], "hungarian_batch", window=5.0)
    pickup, dropoff = Location(37.751, -122.451), Location(37.752, -122.452)
    for i, at in enumerate((0.0, 1.0)):
        engine.schedule(OrderArrived(time=at, order=_order(f"o{i}", at, pickup, dropoff)))
    engine.run()

    # One dasher, two orders: the second can only go once the first trip finishes.
    assert all(o.status is OrderStatus.DELIVERED for o in engine.orders.values())
    first, second = engine.get_order("o0"), engine.get_order("o1")
    assert second.assigned_at is not None and first.delivered_at is not None
    assert second.assigned_at >= first.delivered_at
    assert engine.batch_window.windows_closed >= 2


def test_no_window_events_are_scheduled_when_nothing_arrives() -> None:
    engine = _engine([Dasher("d0", Location(37.75, -122.45))], "hungarian_batch")
    engine.run()
    assert engine.batch_window.windows_closed == 0
    assert not any(e["kind"] == "batch_window_closed" for e in engine._state.event_log)


def test_greedy_strategies_open_no_windows_at_all() -> None:
    engine = _engine([Dasher("d0", Location(37.750, -122.450))], "h3_greedy")
    engine.schedule(
        OrderArrived(
            time=1.0, order=_order("o1", 1.0, Location(37.751, -122.451), Location(37.79, -122.41))
        )
    )
    engine.run()
    assert engine.get_order("o1").assigned_at == pytest.approx(1.0)
    assert engine.batch_window.windows_closed == 0


# -- batched trips ----------------------------------------------------------------------------


def test_a_batched_trip_runs_two_pickups_then_two_dropoffs_on_one_dasher() -> None:
    """The end-to-end shape of a shared trip, with the timing checked leg by leg."""
    dasher = Dasher("d0", Location(37.7490, -122.4490))
    engine = _engine([dasher], "batched", window=5.0)
    a = _order("A", 0.0, Location(37.7500, -122.4500), Location(37.7900, -122.4100))
    b = _order("B", 1.0, Location(37.7510, -122.4510), Location(37.7910, -122.4110))
    engine.schedule(OrderArrived(time=0.0, order=a))
    engine.schedule(OrderArrived(time=1.0, order=b))
    engine.run()

    log = [(e["time"], e["kind"], e.get("order_id")) for e in engine._state.event_log]
    dispatches = [e for e in log if e[1] == "dasher_dispatched"]
    assert len(dispatches) == 1, "one trip, not two"

    pickups = [e for e in log if e[1] == "arrived_at_pickup"]
    dropoffs = [e for e in log if e[1] == "delivery_completed"]
    assert len(pickups) == 2 and len(dropoffs) == 2
    # Both collected before either delivered — that is what carrying two orders means.
    assert max(t for t, _, _ in pickups) <= min(t for t, _, _ in dropoffs)
    assert {o for _, _, o in pickups} == {"A", "B"}

    assert all(o.status is OrderStatus.DELIVERED for o in engine.orders.values())
    assert engine.pool.dispatch_count == 1
    assert engine.pool.get("d0").current_order_ids == []
    assert engine.pool.get("d0").status is DasherStatus.IDLE


def test_a_dasher_on_a_batched_trip_stays_busy_and_unindexed_throughout() -> None:
    """A mid-trip dropoff must not return the dasher to the idle pool or the index.

    If it did, a second trip could be assigned on top of the one still in progress.
    """
    dasher = Dasher("d0", Location(37.7490, -122.4490))
    engine = _engine([dasher], "batched", window=5.0)
    index = engine.geo
    assert isinstance(index, H3GeoIndex)
    engine.schedule(
        OrderArrived(
            time=0.0, order=_order("A", 0.0, Location(37.750, -122.450), Location(37.790, -122.410))
        )
    )
    engine.schedule(
        OrderArrived(
            time=1.0, order=_order("B", 1.0, Location(37.751, -122.451), Location(37.791, -122.411))
        )
    )

    seen_busy_after_first_dropoff = False

    def check(event: Event, eng: SimulationEngine) -> None:
        nonlocal seen_busy_after_first_dropoff
        assert index.indexed_ids() == eng.pool.get_idle_ids(), f"drifted after {event.kind.value}"
        if event.kind.value == "delivery_completed" and getattr(event, "final", True) is False:
            assert eng.pool.get("d0").status is DasherStatus.EN_ROUTE_DROPOFF
            assert "d0" not in index
            seen_busy_after_first_dropoff = True

    engine.subscribe(check)
    engine.run()
    assert seen_busy_after_first_dropoff, "the scenario should produce a mid-trip dropoff"


def test_batched_trip_timing_follows_the_route_at_the_configured_speed() -> None:
    from dispatch_sim.geo.distance import haversine

    dasher = Dasher("d0", Location(37.7490, -122.4490))
    # Captured before the run: the dasher object is mutated as it drives, so reading its
    # location afterwards would measure from the final dropoff rather than the start.
    origin = dasher.current_location
    engine = _engine([dasher], "batched", window=5.0)
    a = _order("A", 0.0, Location(37.7500, -122.4500), Location(37.7900, -122.4100))
    b = _order("B", 0.0, Location(37.7510, -122.4510), Location(37.7910, -122.4110))
    engine.schedule(OrderArrived(time=0.0, order=a))
    engine.schedule(OrderArrived(time=0.0, order=b))
    engine.run()

    stops = [
        (e["time"], e["order_id"], e["kind"])
        for e in engine._state.event_log
        if e["kind"] in ("arrived_at_pickup", "delivery_completed")
    ]
    locations = {
        ("A", "arrived_at_pickup"): a.pickup_location,
        ("B", "arrived_at_pickup"): b.pickup_location,
        ("A", "delivery_completed"): a.dropoff_location,
        ("B", "delivery_completed"): b.dropoff_location,
    }
    here, at = origin, 5.0  # dispatched when the window closed
    for time, order_id, kind in stops:
        there = locations[(order_id, kind)]
        at += haversine(here, there) / SPEED
        here = there
        assert time == pytest.approx(at), f"{kind} of {order_id} is off the route timing"


def test_fleet_distance_counts_the_shared_route_once(bounds: AreaBounds) -> None:
    """Batching's whole purpose, measured at run level rather than per order."""
    config = _config(bounds, strategy="batched")
    batched = SimulationEngine.from_config(config).run()
    plain = SimulationEngine.from_config(
        config.model_copy(update={"strategy": "hungarian_batch"})
    ).run()

    batched_metrics, plain_metrics = batched.stats["metrics"], plain.stats["metrics"]
    assert batched.summary is not None and plain.summary is not None
    assert batched_metrics["avg_orders_per_trip"] > 1.0
    assert plain_metrics["avg_orders_per_trip"] == 1.0

    # Counting only trips that finished. Dividing *all* metres driven by deliveries made
    # would penalise batching for a horizon artefact: its trips are longer, so more of them
    # are still in flight at the cutoff, having driven metres that delivered nothing yet.
    batched_per_order = batched_metrics["distance_per_completed_order"]
    plain_per_order = plain_metrics["distance_per_completed_order"]
    assert batched_per_order < plain_per_order, (
        f"sharing legs should cut metres per delivery: {batched_per_order:.0f} vs "
        f"{plain_per_order:.0f}"
    )
    # The shared legs are real: per-order distances sum to more than the fleet drove.
    assert batched_metrics["orders_on_completed_trips"] > batched_metrics["completed_trips"]
    assert plain_metrics["orders_on_completed_trips"] == plain_metrics["completed_trips"]


# -- whole-run consistency ---------------------------------------------------------------------


@pytest.mark.parametrize("strategy", ["hungarian_batch", "batched"])
def test_metrics_are_internally_consistent(strategy: str, bounds: AreaBounds) -> None:
    result = SimulationEngine.from_config(_config(bounds, strategy=strategy)).run()
    assert result.summary is not None
    metrics = result.stats["metrics"]
    counts = result.stats["order_status_counts"]

    assert result.summary.total_assigned == (
        counts["assigned"] + counts["in_transit"] + counts["delivered"]
    )
    assert result.summary.unassigned_count == counts["unfulfilled"] + counts["pending"]
    assert metrics["total_delivered"] == counts["delivered"]
    assert 0.0 <= result.summary.avg_dasher_utilization <= 1.0
    assert metrics["total_trips"] == result.stats["trips"]
    assert metrics["total_trips"] <= result.summary.total_assigned
    assert metrics["avg_orders_per_trip"] >= 1.0
    assert result.stats["batching"]["windows_closed"] > 0

    # Completed-trip figures are a subset of all deliveries, never equal to them in general:
    # a batched trip can deliver its first order and then be cut off before its second.
    assert metrics["completed_trips"] <= metrics["total_trips"]
    assert metrics["orders_on_completed_trips"] <= metrics["total_delivered"]
    assert metrics["orders_delivered_on_unfinished_trips"] == (
        metrics["total_delivered"] - metrics["orders_on_completed_trips"]
    )
    assert metrics["orders_delivered_on_unfinished_trips"] >= 0


@pytest.mark.parametrize("strategy", ["hungarian_batch", "batched"])
def test_every_order_reaches_a_terminal_or_in_flight_state(
    strategy: str, bounds: AreaBounds
) -> None:
    engine = SimulationEngine.from_config(_config(bounds, strategy=strategy))
    engine.run()
    assert engine.pending == []
    assert not any(o.status is OrderStatus.PENDING for o in engine.orders.values())


@pytest.mark.parametrize("strategy", ["hungarian_batch", "batched"])
def test_a_dasher_is_never_on_two_trips_at_once(strategy: str, bounds: AreaBounds) -> None:
    """Checked continuously: the engine raises on a double dispatch, this proves it never tries."""
    engine = SimulationEngine.from_config(_config(bounds, strategy=strategy))
    carrying: dict[str, set[str]] = {}

    def check(event: Event, eng: SimulationEngine) -> None:
        for dasher in eng.pool:
            if dasher.status is DasherStatus.IDLE:
                assert not dasher.current_order_ids
            else:
                assert 1 <= len(dasher.current_order_ids) <= 2
                carrying.setdefault(dasher.id, set()).update(dasher.current_order_ids)

    engine.subscribe(check)
    engine.run()
    assert carrying, "some dasher should have carried something"


@pytest.mark.parametrize("strategy", ["hungarian_batch", "batched"])
def test_same_seed_twice_is_byte_identical(strategy: str, bounds: AreaBounds) -> None:
    config = _config(bounds, strategy=strategy)
    assert (
        SimulationEngine.from_config(config).run().to_json()
        == SimulationEngine.from_config(config).run().to_json()
    )


@pytest.mark.parametrize("strategy", ["hungarian_batch", "batched"])
def test_reusing_a_strategy_instance_does_not_change_results(
    strategy: str, bounds: AreaBounds
) -> None:
    config = _config(bounds, strategy=strategy)
    shared = build_strategy(strategy)
    first = SimulationEngine.from_config(config, strategy=shared).run()
    second = SimulationEngine.from_config(config, strategy=shared).run()
    assert first.to_json() == second.to_json()


def test_solver_timings_stay_out_of_the_serialized_output(bounds: AreaBounds) -> None:
    """Wall-clock timing is reported, but never anywhere that must be byte-reproducible."""
    engine = SimulationEngine.from_config(_config(bounds, strategy="hungarian_batch"))
    result = engine.run()
    assert engine.strategy is not None
    assert engine.strategy.solve_seconds > 0.0  # type: ignore[attr-defined]
    assert "solve_seconds" not in result.to_json()
    assert "solve_time" not in result.to_json()


def test_a_zero_length_window_adds_no_delay_of_its_own(bounds: AreaBounds) -> None:
    """Degenerate but legal: the window closes at the same instant it opened.

    Run well supplied, so that any latency observed would have to come from the window
    rather than from orders queueing for a free dasher.
    """
    config = _config(bounds, strategy="hungarian_batch", batch_window_seconds=0.0, num_dashers=600)
    result = SimulationEngine.from_config(config).run()
    assert result.summary is not None
    assert result.summary.avg_assignment_latency == 0.0
    assert result.summary.p95_assignment_latency == 0.0
    assert result.stats["order_status_counts"]["pending"] == 0
    assert result.stats["order_status_counts"]["unfulfilled"] == 0


def test_a_batched_trip_cut_off_mid_delivery_is_accounted_for(bounds: AreaBounds) -> None:
    """The horizon can land between a batched trip's two dropoffs.

    That order is genuinely delivered, but its trip never completed, so it must be counted
    as a delivery and excluded from the completed-trip figures — otherwise
    ``distance_per_completed_order`` would divide a completed trip's distance by orders from
    trips that never finished. Found by a wide configuration sweep; the earlier consistency
    test happened to use a scenario where no trip straddled the cutoff.
    """
    config = _config(bounds, strategy="batched", num_dashers=50, arrival_rate_per_min=45.0)
    engine = SimulationEngine.from_config(config)
    result = engine.run()
    metrics = result.stats["metrics"]

    straddling = metrics["orders_delivered_on_unfinished_trips"]
    assert straddling > 0, "this scenario is chosen to produce mid-delivery cutoffs"
    assert metrics["orders_on_completed_trips"] == metrics["total_delivered"] - straddling

    # Every straddling order is on a dasher still carrying its companion at the cutoff.
    still_delivering = [
        d for d in engine.pool if d.status is DasherStatus.EN_ROUTE_DROPOFF and d.current_order_ids
    ]
    assert still_delivering
    # The efficiency figure divides completed distance by completed orders — both restricted
    # to finished trips, so the straddlers cannot skew it in either direction.
    assert metrics["distance_per_completed_order"] == pytest.approx(
        metrics["completed_trip_distance"] / metrics["orders_on_completed_trips"]
    )


def test_unbatched_strategies_never_strand_a_delivery(bounds: AreaBounds) -> None:
    """Only a multi-order trip can be cut off between deliveries; a solo trip cannot."""
    for strategy in ("naive", "h3_greedy", "hungarian_batch"):
        result = SimulationEngine.from_config(
            _config(bounds, strategy=strategy, num_dashers=50, arrival_rate_per_min=45.0)
        ).run()
        metrics = result.stats["metrics"]
        assert metrics["orders_delivered_on_unfinished_trips"] == 0, strategy
        assert metrics["orders_on_completed_trips"] == metrics["total_delivered"], strategy
