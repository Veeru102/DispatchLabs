"""Properties that must hold for every strategy in every scenario (Milestone 6).

The earlier suites test behaviour a person thought to check. These sweep configurations
instead and assert the things that can never be true, which is how the batched-trip
accounting bug in this milestone was found: a scenario nobody had written a test for.

Two techniques carry most of the weight:

**Replay.** The event log is rebuilt into final state and metrics by code that shares
nothing with the engine, and the two must agree. An accounting slip in the collector, or an
event the engine forgot to emit, shows up as a disagreement.

**Sweeping.** Degenerate and extreme configurations are generated rather than hand-picked,
so the coverage does not depend on imagination.
"""

from __future__ import annotations

import itertools
from typing import Any

import pytest

from dispatch_sim.clock import EventKind
from dispatch_sim.config import AreaBounds, ScenarioConfig
from dispatch_sim.engine import RunResult, SimulationEngine

STRATEGIES = ("naive", "h3_greedy", "hungarian_batch", "batched")


def _config(bounds: AreaBounds, **overrides: Any) -> ScenarioConfig:
    base: dict[str, Any] = {
        "seed": 11,
        "area_bounds": bounds,
        "num_dashers": 60,
        "arrival_rate_per_min": 30.0,
        "duration_minutes": 6,
        "strategy": "naive",
        "batch_window_seconds": 5.0,
    }
    return ScenarioConfig(**{**base, **overrides})


# -- the universal invariants ------------------------------------------------------------------


def assert_invariants(result: RunResult, config: ScenarioConfig) -> None:
    """Everything that must hold regardless of strategy, supply or load."""
    summary, metrics = result.summary, result.stats["metrics"]
    assert summary is not None
    counts = result.stats["order_status_counts"]
    horizon = config.duration_seconds

    # Bookkeeping adds up.
    assert sum(counts.values()) == result.stats["orders_total"]
    assert counts["pending"] == 0, "every order reaches a terminal or in-flight state"
    assert summary.total_assigned + summary.unassigned_count == summary.total_orders
    assert summary.total_assigned == counts["assigned"] + counts["in_transit"] + counts["delivered"]
    assert metrics["total_delivered"] == counts["delivered"]

    # Nothing is impossible.
    assert 0.0 <= summary.avg_dasher_utilization <= 1.0
    assert 0.0 <= metrics["fulfillment_rate"] <= 1.0
    assert metrics["total_trips"] <= max(summary.total_assigned, 1)

    # The reported p95 must sit inside the distribution it came from. Note it can legitimately
    # fall *below* the mean: when well over 95% of orders are assigned instantly, the mean is
    # dragged up by a small tail while the 95th percentile is still zero.
    latencies = [
        o["assigned_at"] - o["created_at"] for o in result.orders if o["assigned_at"] is not None
    ]
    if latencies:
        assert min(latencies) >= -1e-9, "an order assigned before it existed"
        assert -1e-9 <= summary.p95_assignment_latency <= max(latencies) + 1e-9
        assert summary.avg_assignment_latency <= max(latencies) + 1e-9
        assert summary.avg_assignment_latency == pytest.approx(sum(latencies) / len(latencies))
    if metrics["total_trips"]:
        assert metrics["avg_orders_per_trip"] >= 1.0

    # Completed-trip figures are a subset of all deliveries: a batched trip can deliver its
    # first order and be cut off before the second.
    assert metrics["orders_on_completed_trips"] <= metrics["total_delivered"]
    assert metrics["completed_trips"] <= metrics["total_trips"]
    assert metrics["orders_delivered_on_unfinished_trips"] == (
        metrics["total_delivered"] - metrics["orders_on_completed_trips"]
    )

    # Per-order timelines run forwards and stay inside the horizon.
    for order in result.orders:
        created, assigned, delivered = (
            order["created_at"],
            order["assigned_at"],
            order["delivered_at"],
        )
        if assigned is not None:
            assert created - 1e-9 <= assigned <= horizon + 1e-9, order["id"]
        if delivered is not None:
            assert assigned is not None and assigned - 1e-9 <= delivered <= horizon + 1e-9
        if order["status"] == "delivered":
            assert order["dasher_id"] and delivered is not None, order["id"]
        if order["status"] == "unfulfilled":
            assert order["dasher_id"] is None and assigned is None, order["id"]

    # Dashers hold exactly what their status implies.
    for dasher in result.dashers:
        carrying = dasher["current_order_ids"]
        assert len(carrying) == len(set(carrying)), dasher["id"]
        if dasher["status"] == "idle":
            assert not carrying, f"{dasher['id']} is idle holding {carrying}"
        else:
            assert 1 <= len(carrying) <= 2, f"{dasher['id']} holds {len(carrying)}"


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize(
    ("label", "overrides"),
    [
        ("no dashers at all", {"num_dashers": 0}),
        ("a single dasher", {"num_dashers": 1}),
        ("no orders at all", {"arrival_rate_per_min": 0.0}),
        ("one dasher drowning", {"num_dashers": 1, "arrival_rate_per_min": 600.0}),
        ("heavily undersupplied", {"num_dashers": 3, "arrival_rate_per_min": 120.0}),
        ("heavily oversupplied", {"num_dashers": 1500, "arrival_rate_per_min": 1.0}),
        ("instant batch window", {"batch_window_seconds": 0.0}),
        ("window longer than the run", {"batch_window_seconds": 900.0}),
        ("a one-minute run", {"duration_minutes": 1}),
        ("clustered demand", {"demand": "clustered"}),
        ("clustered, undersupplied", {"demand": "clustered", "num_dashers": 3}),
        (
            "clustered, one tight hotspot",
            {"demand": "clustered", "demand_profile": {"pickup_hotspots": 1, "pickup_sigma_m": 50}},
        ),
    ],
)
def test_invariants_hold_in_degenerate_scenarios(
    strategy: str, label: str, overrides: dict[str, Any], bounds: AreaBounds
) -> None:
    """The edge cases spec Day 6 names, crossed with every strategy."""
    config = _config(bounds, strategy=strategy, **overrides)
    assert_invariants(SimulationEngine.from_config(config).run(), config)


def test_invariants_hold_across_a_configuration_sweep(bounds: AreaBounds) -> None:
    """Generated rather than hand-picked, so coverage does not depend on imagination."""
    grid = itertools.product(
        (0, 2, 40, 400),  # dashers
        (1.0, 40.0, 200.0),  # arrival rate
        STRATEGIES,
    )
    for dashers, rate, strategy in grid:
        config = _config(
            bounds,
            num_dashers=dashers,
            arrival_rate_per_min=rate,
            strategy=strategy,
            duration_minutes=3,
        )
        assert_invariants(SimulationEngine.from_config(config).run(), config)


# -- replay ------------------------------------------------------------------------------------


def replay_event_log(result: RunResult, config: ScenarioConfig) -> dict[str, Any]:
    """Rebuild final state and metrics from the event log, sharing nothing with the engine."""
    status: dict[str, str] = {}
    busy_since: dict[str, float] = {}
    busy_total: dict[str, float] = {}
    trips = delivered = 0
    problems: list[str] = []

    for event in result.events:
        kind, at = event["kind"], event["time"]
        if kind == "dasher_dispatched":
            dasher = event["dasher_id"]
            if dasher in busy_since:
                problems.append(f"t={at}: {dasher} dispatched while already on a trip")
            busy_since[dasher] = at
            trips += 1
            for order_id in (event["order_id"], *event.get("extra_order_ids", [])):
                if status.get(order_id, "pending") != "pending":
                    problems.append(f"t={at}: {order_id} dispatched from {status.get(order_id)}")
                status[order_id] = "assigned"
        elif kind == "arrived_at_pickup":
            if status.get(event["order_id"]) != "assigned":
                problems.append(f"t={at}: collected {event['order_id']} that was not assigned")
            status[event["order_id"]] = "in_transit"
        elif kind == "delivery_completed":
            if status.get(event["order_id"]) != "in_transit":
                problems.append(f"t={at}: delivered {event['order_id']} that was not in transit")
            status[event["order_id"]] = "delivered"
            delivered += 1
            if event.get("final", True):
                dasher = event["dasher_id"]
                if dasher not in busy_since:
                    problems.append(f"t={at}: {dasher} finished a trip it never began")
                else:
                    busy_total[dasher] = busy_total.get(dasher, 0.0) + at - busy_since.pop(dasher)
        elif kind == "dasher_idle" and event["dasher_id"] in busy_since:
            problems.append(f"t={at}: {event['dasher_id']} went idle mid-trip")

    # Whatever is still out at the horizon is charged for its open stretch, as the engine does.
    for dasher, started in busy_since.items():
        busy_total[dasher] = busy_total.get(dasher, 0.0) + max(
            0.0, config.duration_seconds - started
        )

    return {
        "status": status,
        "trips": trips,
        "delivered": delivered,
        "busy_time": sum(busy_total.values()),
        "problems": problems,
    }


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_the_event_log_replays_to_the_final_state(strategy: str, bounds: AreaBounds) -> None:
    """The log is the record of what happened, so it must reproduce what the engine reports.

    An event the engine forgot to emit, or a metric it counted twice, shows up here as a
    disagreement between two independent accounts of the same run.
    """
    config = _config(bounds, strategy=strategy)
    result = SimulationEngine.from_config(config).run()
    replay = replay_event_log(result, config)
    metrics = result.stats["metrics"]

    assert replay["problems"] == []
    for order in result.orders:
        assert order["status"] == replay["status"].get(order["id"], "unfulfilled"), order["id"]
    assert replay["trips"] == metrics["total_trips"]
    assert replay["delivered"] == metrics["total_delivered"]
    assert replay["busy_time"] == pytest.approx(metrics["total_busy_time"])


@pytest.mark.parametrize(
    ("label", "overrides"),
    [
        ("undersupplied", {"num_dashers": 4, "arrival_rate_per_min": 120.0}),
        ("oversupplied", {"num_dashers": 800, "arrival_rate_per_min": 5.0}),
        ("instant window", {"batch_window_seconds": 0.0}),
    ],
)
def test_the_event_log_replays_under_pressure(
    label: str, overrides: dict[str, Any], bounds: AreaBounds
) -> None:
    for strategy in ("h3_greedy", "batched"):
        config = _config(bounds, strategy=strategy, duration_minutes=4, **overrides)
        result = SimulationEngine.from_config(config).run()
        replay = replay_event_log(result, config)
        assert replay["problems"] == [], f"{strategy}/{label}"
        assert replay["delivered"] == result.stats["metrics"]["total_delivered"]


# -- determinism under stress --------------------------------------------------------------------


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_degenerate_scenarios_are_still_byte_deterministic(
    strategy: str, bounds: AreaBounds
) -> None:
    """Ties and zero distances are where a tie-break might quietly become arbitrary."""
    for overrides in (
        {"num_dashers": 0},
        {"num_dashers": 1, "arrival_rate_per_min": 300.0},
        {"num_dashers": 200, "arrival_rate_per_min": 200.0},
    ):
        config = _config(bounds, strategy=strategy, duration_minutes=3, **overrides)
        first = SimulationEngine.from_config(config).run().to_json()
        second = SimulationEngine.from_config(config).run().to_json()
        assert first == second, f"{strategy} {overrides}"


# -- the event-log escape hatch ------------------------------------------------------------------


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_switching_the_event_log_off_changes_nothing_but_the_log(
    strategy: str, bounds: AreaBounds
) -> None:
    """The log grows with every event, so long runs need a way to not keep it.

    That escape hatch is only useful if it is free: turning it off must not perturb a single
    metric, order or dasher. Nothing is derived from the log at runtime, and this is what
    says so.
    """
    config = _config(bounds, strategy=strategy, arrival_rate_per_min=120.0, num_dashers=120)
    logged = SimulationEngine.from_config(config).run()
    unlogged = SimulationEngine.from_config(config, record_events=False).run()

    assert logged.events, "the logging run should have recorded something"
    assert unlogged.events == []
    assert unlogged.orders == logged.orders
    assert unlogged.dashers == logged.dashers
    assert unlogged.summary == logged.summary
    assert unlogged.stats == logged.stats, "stats must not depend on the log either"


def test_an_unlogged_run_still_writes_usable_artifacts(
    bounds: AreaBounds, tmp_path: object
) -> None:
    from pathlib import Path

    config = _config(bounds, strategy="h3_greedy")
    result = SimulationEngine.from_config(config, record_events=False).run()
    out = result.write(Path(str(tmp_path)) / "run")
    assert (out / "summary.json").read_text().strip()
    assert (out / "events.jsonl").read_text() == "", "no events, but the file still exists"
    assert (out / "final_state.json").read_text().strip()


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_a_finished_trip_drove_exactly_what_was_projected(
    strategy: str, bounds: AreaBounds
) -> None:
    """What a strategy promised and what the engine charged must be the same number.

    ``Assignment.projected_distance`` is computed by the *strategy*, from its own travel
    model; the distance the engine accumulates comes from walking the route with the
    engine's. They agree only because ``from_config`` hands both the same model instance.
    Let those drift and ``RunSummary.avg_delivery_distance`` starts reporting a journey
    nobody took, while every internal consistency check still passes.

    Restricted to trips that actually finished: one cut off by the horizon has legitimately
    driven less than its projection, which is a different fact and already reported as
    ``orders_delivered_on_unfinished_trips``.

    Read through an observer rather than the event log, because ``trip_distance_so_far`` is
    engine bookkeeping and deliberately not serialized.
    """
    config = _config(bounds, strategy=strategy, num_dashers=200, duration_minutes=30.0)
    engine = SimulationEngine.from_config(config)

    projected: dict[tuple[str, float], float] = {}
    original = engine._apply_assignment

    def record(assignment: Any) -> Any:
        projected[(assignment.dasher_id, assignment.assigned_at)] = assignment.projected_distance
        return original(assignment)

    engine._apply_assignment = record  # type: ignore[method-assign]

    dispatched_at: dict[str, float] = {}
    compared = 0

    def observe(event: Any, _engine: SimulationEngine) -> None:
        nonlocal compared
        if event.kind is EventKind.DASHER_DISPATCHED:
            dispatched_at[event.dasher_id] = event.time
        elif event.kind is EventKind.DELIVERY_COMPLETED and event.final:
            started = dispatched_at.pop(event.dasher_id, None)
            if started is None:
                return
            promised = projected[(event.dasher_id, started)]
            assert event.trip_distance_so_far == pytest.approx(promised, rel=1e-9), (
                f"{strategy}: dasher {event.dasher_id} was assigned a {promised:.3f} m trip "
                f"but drove {event.trip_distance_so_far:.3f} m"
            )
            compared += 1

    engine.subscribe(observe)
    engine.run()
    assert compared > 0, "the scenario produced no completed trips to check"
