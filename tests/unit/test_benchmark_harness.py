"""The reduction logic behind every published number (spec M7)."""

from __future__ import annotations

import math
from dataclasses import replace
from unittest import mock

import pytest

from dispatch_sim.api.presets import get_city
from dispatch_sim.benchmark.harness import (
    MIN_SPECS_FOR_A_POOL,
    RunRecord,
    RunSpec,
    aggregate,
    paired_comparison,
    run_many,
    run_one,
)
from dispatch_sim.benchmark.suites import FULL, QUICK


def _record(strategy: str, seed: int, **metrics: float) -> RunRecord:
    return RunRecord(
        spec=RunSpec(strategy=strategy, seed=seed, num_dashers=10, arrival_rate_per_min=5.0),
        metrics=metrics,
    )


# -- aggregation -------------------------------------------------------------------------


def test_aggregate_reports_mean_and_spread() -> None:
    agg = aggregate([1.0, 2.0, 3.0, 4.0])
    assert agg.n == 4
    assert agg.mean == pytest.approx(2.5)
    assert agg.stdev == pytest.approx(1.2909944, rel=1e-6)
    assert (agg.minimum, agg.maximum) == (1.0, 4.0)


def test_a_single_sample_has_no_spread_to_report() -> None:
    """Zero is honest for one observation; anything else would be invented."""
    agg = aggregate([7.0])
    assert (agg.n, agg.mean, agg.stdev) == (1, 7.0, 0.0)


def test_aggregate_of_nothing_is_empty_not_an_error() -> None:
    agg = aggregate([])
    assert agg.n == 0 and agg.mean == 0.0
    assert agg.to_record()["n"] == 0


def test_aggregate_formats_with_scale() -> None:
    agg = aggregate([5000.0, 6000.0])
    assert agg.format(2, scale=0.001) == "5.50 ± 0.71"
    assert str(agg) == "5500.0 ± 707.1"


# -- paired comparison -------------------------------------------------------------------


def test_pairing_cancels_variation_that_swamps_the_effect() -> None:
    """The reason comparisons are paired at all, as a worked example.

    Each seed is a wildly different scenario, but within every seed the candidate is 10%
    better. Unpaired, the effect is invisible under the scenario spread; paired, it is
    exact and has no spread at all.
    """
    scales = [100.0, 500.0, 900.0, 1300.0]
    records = [_record("base", i, cost=s) for i, s in enumerate(scales)]
    records += [_record("cand", i, cost=s * 0.9) for i, s in enumerate(scales)]

    unpaired_spread = aggregate([r.metrics["cost"] for r in records[:4]]).stdev
    pc = paired_comparison(records, "cost", "base", "cand")

    assert pc.improvement_percent == pytest.approx(10.0)
    assert pc.percent_change.stdev == pytest.approx(0.0, abs=1e-9)
    assert unpaired_spread > 400.0, "scenario spread dwarfs the 10% effect"
    assert pc.wins == 4 and pc.is_consistent


def test_a_split_decision_is_visible_rather_than_averaged_away() -> None:
    """An effect that only holds on some seeds must not look unanimous."""
    records = [
        _record("base", 0, cost=100.0),
        _record("cand", 0, cost=90.0),
        _record("base", 1, cost=100.0),
        _record("cand", 1, cost=110.0),
    ]
    pc = paired_comparison(records, "cost", "base", "cand")
    assert pc.wins == 1
    assert not pc.is_consistent
    assert pc.improvement_percent == pytest.approx(0.0)


def test_pairing_uses_only_shared_seeds() -> None:
    records = [
        _record("base", 1, cost=100.0),
        _record("base", 2, cost=200.0),
        _record("cand", 2, cost=150.0),
        _record("cand", 3, cost=999.0),
    ]
    pc = paired_comparison(records, "cost", "base", "cand")
    assert pc.seeds == (2,)
    assert pc.baseline_mean == 200.0 and pc.candidate_mean == 150.0


def test_no_shared_seeds_is_an_error_not_a_silent_zero() -> None:
    records = [_record("base", 1, cost=1.0), _record("cand", 2, cost=1.0)]
    with pytest.raises(ValueError, match="no shared seeds"):
        paired_comparison(records, "cost", "base", "cand")


def test_improvement_sign_convention() -> None:
    """Positive improvement always means the metric went down."""
    worse = paired_comparison(
        [_record("base", 0, cost=100.0), _record("cand", 0, cost=120.0)],
        "cost",
        "base",
        "cand",
    )
    assert worse.improvement_percent == pytest.approx(-20.0)
    assert worse.wins == 0


# -- running -----------------------------------------------------------------------------


SMALL = RunSpec(
    strategy="h3_greedy",
    seed=5,
    num_dashers=40,
    arrival_rate_per_min=10.0,
    duration_minutes=3.0,
)


def test_run_one_produces_finite_comparable_metrics() -> None:
    record = run_one(SMALL)
    assert record.spec == SMALL
    assert record.metrics["total_orders"] > 0
    for name, value in record.metrics.items():
        assert math.isfinite(value), name
    # Per-order ratios, which is what makes runs of different sizes comparable.
    assert record.metrics["deadhead_per_order"] > 0
    assert record.metrics["trips_per_order"] <= 1.0
    assert record.metrics["orders_per_trip"] >= 1.0
    assert 0.0 <= record.metrics["utilization"] <= 1.0
    assert 0.0 <= record.metrics["fulfillment_rate"] <= 1.0


def test_the_same_spec_gives_the_same_simulated_metrics() -> None:
    """Wall-clock fields will differ run to run; nothing simulated may."""
    first, second = run_one(SMALL), run_one(SMALL)
    timing = {"wall_seconds", "solve_seconds"}
    for name, value in first.metrics.items():
        if name not in timing:
            assert second.metrics[name] == value, name


def test_run_many_preserves_input_order() -> None:
    """A report built from these must not depend on which run happened to finish first."""
    specs = [
        RunSpec(
            strategy=s,
            seed=seed,
            num_dashers=30,
            arrival_rate_per_min=8.0,
            duration_minutes=2.0,
        )
        for s in ("naive", "h3_greedy")
        for seed in (1, 2)
    ]
    records = run_many(specs, parallel=False)
    assert [r.spec for r in records] == specs


def test_parallel_and_serial_agree() -> None:
    specs = [
        RunSpec(
            strategy="naive",
            seed=seed,
            num_dashers=30,
            arrival_rate_per_min=8.0,
            duration_minutes=2.0,
        )
        for seed in (1, 2, 3)
    ]
    serial = run_many(specs, parallel=False)
    parallel = run_many(specs, workers=2, parallel=True)
    assert [r.spec for r in parallel] == [r.spec for r in serial]
    for a, b in zip(serial, parallel, strict=True):
        assert a.metrics["deadhead_per_order"] == b.metrics["deadhead_per_order"]
        assert a.metrics["total_assigned"] == b.metrics["total_assigned"]


def test_running_nothing_returns_nothing() -> None:
    assert run_many([]) == []


def test_spec_builds_a_matching_config() -> None:
    config = SMALL.to_config()
    assert config.strategy == "h3_greedy"
    assert config.num_dashers == 40
    assert config.duration_seconds == pytest.approx(180.0)


# -- when to spread work across cores -------------------------------------------------------


def test_a_tiny_workload_is_not_handed_to_a_process_pool() -> None:
    """Starting a pool costs seconds; a handful of short runs costs milliseconds.

    Measured on the small profile: 7.2s spread across cores against 1.3s on one, because
    every worker re-imports the package before doing any work.
    """
    specs = [
        RunSpec(
            strategy="naive",
            seed=seed,
            num_dashers=5,
            arrival_rate_per_min=2.0,
            duration_minutes=1.0,
        )
        for seed in range(MIN_SPECS_FOR_A_POOL)
    ]
    with mock.patch("dispatch_sim.benchmark.harness.ProcessPoolExecutor") as pool:
        records = run_many(specs, parallel=True)
    pool.assert_not_called()
    assert len(records) == len(specs)


def test_a_substantial_workload_does_use_a_pool() -> None:
    specs = [
        RunSpec(
            strategy="naive",
            seed=seed,
            num_dashers=5,
            arrival_rate_per_min=2.0,
            duration_minutes=1.0,
        )
        for seed in range(MIN_SPECS_FOR_A_POOL + 4)
    ]
    records = run_many(specs, workers=2, parallel=True)
    assert [r.spec for r in records] == specs


def test_the_full_profile_is_parallelised_and_the_quick_one_is_not() -> None:
    """Pinned because getting this backwards is expensive and silent.

    An earlier version inferred the choice by timing the first spec. Both suites happen to
    list their cheapest configurations first, so it consistently under-estimated and ran the
    full benchmark serially — nine times slower, with nothing to indicate anything was wrong.
    """
    assert FULL.parallel is True
    assert QUICK.parallel is False


def test_spec_defaults_to_the_straight_line_baseline() -> None:
    """Specs written before road mode existed must still describe the same run."""
    config = SMALL.to_config()
    assert config.travel_model == "haversine"
    assert config.world == "uniform_box"
    assert config.city is None


def test_a_city_spec_takes_that_citys_bounds() -> None:
    spec = replace(SMALL, travel_model="haversine", world="road", city="madison")
    config = spec.to_config()
    assert config.city == "madison"
    assert config.world == "road"
    assert config.area_bounds == get_city("madison").bounds
