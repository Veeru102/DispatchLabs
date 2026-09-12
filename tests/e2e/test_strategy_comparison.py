"""Four-way comparison on one fixed seed (spec §12 end-to-end tests, Flow D, M6 demo).

A regression guard on the benchmark claims: if a refactor makes the indexed path disagree
with the full scan, or stops the solver paying for itself, or makes batching stop batching,
it fails here rather than quietly changing the numbers in a later write-up.

Two loads are used deliberately. Under light load the batch strategies have nothing to work
with — a window holds one or two orders, and the optimum over a batch of one *is* greedy —
so their advantage only exists under pressure. Asserting it at a load where it does not hold
would be the cherry-picking spec §10.4 warns about, in reverse.
"""

from __future__ import annotations

import pytest

from dispatch_sim.config import AreaBounds, ScenarioConfig
from dispatch_sim.engine import RunResult, SimulationEngine
from dispatch_sim.matching import available_strategies

IMPLEMENTED = ("naive", "h3_greedy", "hungarian_batch", "batched")
GREEDY = ("naive", "h3_greedy")


def _run(config: ScenarioConfig, strategy: str) -> RunResult:
    return SimulationEngine.from_config(config.model_copy(update={"strategy": strategy})).run()


def _deadhead_per_assignment(result: RunResult) -> float:
    assert result.summary is not None
    return result.stats["metrics"]["total_deadhead"] / max(result.summary.total_assigned, 1)


@pytest.fixture
def light(bounds: AreaBounds) -> ScenarioConfig:
    """Comfortably supplied: a dasher is almost always free the moment an order lands."""
    return ScenarioConfig(
        seed=2024,
        duration_minutes=20,
        area_bounds=bounds,
        num_dashers=400,
        arrival_rate_per_min=15.0,
        strategy="naive",
        batch_window_seconds=5.0,
    )


@pytest.fixture
def loaded(bounds: AreaBounds) -> ScenarioConfig:
    """Demand outruns supply, so which dasher takes which order actually matters."""
    return ScenarioConfig(
        seed=2024,
        duration_minutes=20,
        area_bounds=bounds,
        num_dashers=400,
        arrival_rate_per_min=40.0,
        strategy="naive",
        batch_window_seconds=5.0,
    )


def test_every_implemented_strategy_is_covered_here() -> None:
    """A new strategy must be added to this comparison, not silently skipped."""
    assert sorted(IMPLEMENTED) == available_strategies()


def test_the_two_greedy_strategies_remain_byte_identical(light: ScenarioConfig) -> None:
    """Indexing is still only a lookup optimisation, even now that other strategies differ."""
    naive, indexed = _run(light, "naive"), _run(light, "h3_greedy")
    assert naive.orders == indexed.orders
    assert naive.dashers == indexed.dashers
    assert naive.events == indexed.events
    assert indexed.stats["candidates_scanned"] < naive.stats["candidates_scanned"]


def test_optimal_assignment_beats_greedy_on_deadhead_under_load(loaded: ScenarioConfig) -> None:
    """Spec §11 M5 acceptance: same seed, the solver's assignments are shorter.

    Deadhead *per assignment*, not total: the strategies serve slightly different numbers of
    orders, and a total would let one look better merely by doing less work.
    """
    greedy = _run(loaded, "h3_greedy")
    optimal = _run(loaded, "hungarian_batch")

    greedy_cost = _deadhead_per_assignment(greedy)
    optimal_cost = _deadhead_per_assignment(optimal)
    assert optimal_cost < greedy_cost * 0.75, (
        f"expected a clear win under load, got {optimal_cost:.0f}m vs {greedy_cost:.0f}m"
    )
    # And it is not buying that by serving far fewer orders.
    assert optimal.summary is not None and greedy.summary is not None
    assert optimal.summary.total_assigned >= greedy.summary.total_assigned * 0.95


def test_batching_cuts_trips_without_unbounded_delay(loaded: ScenarioConfig) -> None:
    """Spec §11 M6 acceptance: fewer trips, with a concrete bound on the added delay."""
    plain = _run(loaded, "hungarian_batch")
    batched = _run(loaded, "batched")
    assert plain.summary is not None and batched.summary is not None
    plain_metrics, batched_metrics = plain.stats["metrics"], batched.stats["metrics"]

    assert batched_metrics["avg_orders_per_trip"] > 1.0
    assert plain_metrics["avg_orders_per_trip"] == 1.0
    # Trips per order actually served — the trip-count reduction, normalised.
    plain_rate = plain_metrics["total_trips"] / plain.summary.total_assigned
    batched_rate = batched_metrics["total_trips"] / batched.summary.total_assigned
    assert batched_rate < plain_rate * 0.97, (
        f"batching should need fewer trips per order: {batched_rate:.3f} vs {plain_rate:.3f}"
    )
    assert batched_metrics["total_fleet_distance"] < plain_metrics["total_fleet_distance"]
    assert batched.stats["batching"]["pairs_proposed"] > 0

    # The delay bound: batching may not make an order wait materially longer than the
    # window-only strategy it is built on.
    assert batched.summary.p95_assignment_latency <= plain.summary.p95_assignment_latency * 1.25
    assert batched_metrics["p95_fulfillment_time"] <= plain_metrics["p95_fulfillment_time"] * 1.25


def test_the_optimal_solver_earns_nothing_at_light_load(light: ScenarioConfig) -> None:
    """The honest limit of the M5 result, pinned so the write-up cannot overclaim it.

    With roughly two orders per window there is almost nothing to optimise — the optimum
    over a batch of one is exactly what greedy already picked — so the solver buys no
    distance at all here, and pays the window's latency for it regardless. Asserting the
    absence of a win is what stops the loaded-scenario number being quoted as universal.
    """
    greedy = _run(light, "h3_greedy")
    optimal = _run(light, "hungarian_batch")
    assert optimal.stats["batching"]["avg_batch_size"] < 3.0

    greedy_cost = _deadhead_per_assignment(greedy)
    optimal_cost = _deadhead_per_assignment(optimal)
    assert optimal_cost == pytest.approx(greedy_cost, rel=0.02), (
        "at this load the solver should be indistinguishable from greedy, not better"
    )
    assert optimal.summary is not None and greedy.summary is not None
    assert optimal.summary.avg_assignment_latency > greedy.summary.avg_assignment_latency


def test_batching_still_pairs_a_little_at_light_load(light: ScenarioConfig) -> None:
    """Batching degrades gently rather than switching off, unlike the solver above.

    Two compatible orders occasionally land in the same window even when windows are small,
    so the effect shrinks with load instead of disappearing.
    """
    batched = _run(light, "batched")
    orders_per_trip = batched.stats["metrics"]["avg_orders_per_trip"]
    assert 1.0 < orders_per_trip < 1.15, "some pairing, but far less than under load"
    assert batched.stats["batching"]["pairs_proposed"] > 0


@pytest.mark.parametrize("strategy", IMPLEMENTED)
def test_every_strategy_is_deterministic(strategy: str, light: ScenarioConfig) -> None:
    assert _run(light, strategy).to_json() == _run(light, strategy).to_json()


@pytest.mark.parametrize("strategy", IMPLEMENTED)
def test_no_order_is_left_in_limbo(strategy: str, light: ScenarioConfig) -> None:
    """Everything reaches a terminal state, and anything unfulfilled has a concrete reason.

    Under a batch strategy that reason is precise: an order arriving within one window of
    the horizon has its window close after the cutoff, so it is never offered to the solver.
    """
    result = _run(light, strategy)
    counts = result.stats["order_status_counts"]
    assert counts["pending"] == 0
    assert counts["delivered"] > 0

    if strategy in GREEDY:
        assert counts["unfulfilled"] == 0
        return

    cutoff = light.duration_seconds - light.batch_window_seconds
    late = [
        order
        for order in result.orders
        if order["status"] == "unfulfilled" and order["created_at"] > cutoff
    ]
    assert len(late) == counts["unfulfilled"], (
        "every unfulfilled order should be one whose window closed past the horizon"
    )


@pytest.mark.parametrize("strategy", IMPLEMENTED)
def test_batch_strategies_pay_a_bounded_latency_price(strategy: str, light: ScenarioConfig) -> None:
    """The window's cost is real, and capped by the window itself."""
    result = _run(light, strategy)
    assert result.summary is not None
    if strategy in GREEDY:
        assert result.summary.avg_assignment_latency == 0.0
    else:
        assert 0.0 < result.summary.avg_assignment_latency <= light.batch_window_seconds
        assert result.summary.p95_assignment_latency <= light.batch_window_seconds
