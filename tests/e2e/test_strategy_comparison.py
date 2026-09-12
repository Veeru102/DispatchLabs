"""Cross-strategy comparison on one fixed seed (spec §12 "End-to-end tests", Flow D).

This doubles as a regression guard on the benchmark claims: if a refactor ever makes the
indexed path disagree with the full scan, or stops it being cheaper, it fails here rather
than quietly changing the numbers in a later write-up.
"""

from __future__ import annotations

import pytest

from dispatch_sim.config import AreaBounds, ScenarioConfig
from dispatch_sim.engine import SimulationEngine
from dispatch_sim.matching import available_strategies

IMPLEMENTED = ("naive", "h3_greedy")


def _run(config: ScenarioConfig, strategy: str) -> object:
    return SimulationEngine.from_config(config.model_copy(update={"strategy": strategy})).run()


@pytest.fixture
def scenario(bounds: AreaBounds) -> ScenarioConfig:
    return ScenarioConfig(
        seed=2024,
        duration_minutes=30,
        area_bounds=bounds,
        num_dashers=400,
        arrival_rate_per_min=15.0,
        strategy="naive",
    )


def test_every_implemented_strategy_is_covered_here() -> None:
    """A new strategy must be added to this comparison, not silently skipped."""
    assert sorted(IMPLEMENTED) == available_strategies()


def test_all_strategies_agree_on_the_same_seed(scenario: ScenarioConfig) -> None:
    """Both current strategies pick the nearest dasher, so both must produce the same run.

    When Milestone 4 adds batch strategies this will need to relax into an inequality on
    total distance — the point today is that *lookup method* alone must change nothing.
    """
    results = {name: _run(scenario, name) for name in IMPLEMENTED}
    reference = results["naive"]
    for name, result in results.items():
        assert result.orders == reference.orders, name  # type: ignore[attr-defined]
        assert result.dashers == reference.dashers, name  # type: ignore[attr-defined]
        assert result.summary.avg_delivery_distance == pytest.approx(  # type: ignore[attr-defined]
            reference.summary.avg_delivery_distance  # type: ignore[attr-defined]
        )


def test_indexed_lookup_is_cheaper_than_the_full_scan(scenario: ScenarioConfig) -> None:
    naive = _run(scenario, "naive")
    indexed = _run(scenario, "h3_greedy")
    naive_scans = naive.stats["candidates_scanned"]  # type: ignore[attr-defined]
    indexed_scans = indexed.stats["candidates_scanned"]  # type: ignore[attr-defined]
    assert indexed_scans < naive_scans / 10
    # Neither strategy left anything unmatched, so the saving is not from doing less work.
    for result in (naive, indexed):
        assert result.summary.unassigned_count == 0  # type: ignore[attr-defined]


def test_every_strategy_is_deterministic_and_fulfils_the_same_orders(
    scenario: ScenarioConfig,
) -> None:
    for name in IMPLEMENTED:
        first, second = _run(scenario, name), _run(scenario, name)
        assert first.to_json() == second.to_json(), name  # type: ignore[attr-defined]
        counts = first.stats["order_status_counts"]  # type: ignore[attr-defined]
        assert counts["pending"] == 0 and counts["unfulfilled"] == 0, name
        assert counts["delivered"] > 0, name
