"""The sweep definitions: that they cover what the claims need, at both profile sizes."""

from __future__ import annotations

from dataclasses import replace

import pytest

from dispatch_sim.benchmark.suites import (
    ALL_STRATEGIES,
    FULL,
    LOAD_GROUPS,
    PROFILES,
    QUICK,
    ROAD_CITY,
    ROAD_CLUSTERED_SIZES,
    BenchmarkResults,
    Profile,
    load_specs,
    measure_lookup,
    road_specs,
    run_lookup_suite,
    scaling_specs,
    strategy_specs,
)
from dispatch_sim.matching import available_strategies


def test_the_benchmark_covers_every_implemented_strategy() -> None:
    """A new strategy must appear in the comparison rather than be quietly omitted."""
    assert sorted(ALL_STRATEGIES) == available_strategies()


@pytest.mark.parametrize("profile", [FULL, QUICK], ids=lambda p: p.name)
def test_strategy_sweep_is_a_complete_grid(profile: Profile) -> None:
    """Every strategy must run on every seed, or the comparison stops being paired."""
    specs = strategy_specs(profile)
    for group, _rate in LOAD_GROUPS:
        for strategy in ALL_STRATEGIES:
            seeds = {s.seed for s in specs if s.group == group and s.strategy == strategy}
            assert seeds == set(profile.seeds), f"{group}/{strategy}"
    assert len(specs) == len(LOAD_GROUPS) * len(ALL_STRATEGIES) * len(profile.seeds)


@pytest.mark.parametrize("profile", [FULL, QUICK], ids=lambda p: p.name)
def test_every_arm_of_a_group_shares_its_scenario(profile: Profile) -> None:
    """Same seeds, same fleet, same arrival rate — only the strategy may differ."""
    for specs in (strategy_specs(profile), load_specs(profile), scaling_specs(profile)):
        by_group: dict[str, set[tuple[float, int, float]]] = {}
        for spec in specs:
            by_group.setdefault(f"{spec.suite}/{spec.group}", set()).add(
                (spec.arrival_rate_per_min, spec.num_dashers, spec.duration_minutes)
            )
        for group, scenarios in by_group.items():
            assert len(scenarios) == 1, f"{group} mixes scenarios: {scenarios}"


def test_full_profile_meets_the_specs_methodology_requirements() -> None:
    """Spec §10.4: 5-10 seeds per headline number, and a 100-10,000 dasher range."""
    assert 5 <= len(FULL.seeds) <= 10
    assert min(FULL.lookup_sizes) <= 100
    assert max(FULL.lookup_sizes) >= 10_000
    assert max(FULL.scaling_sizes) >= 10_000
    # A load sweep has to reach past saturation or it shows nothing interesting.
    assert max(FULL.load_rates) >= 4 * min(FULL.load_rates)


def test_quick_profile_is_the_same_shape_only_smaller() -> None:
    """Quick exists to exercise the whole pipeline in tests; it must not skip stages."""
    assert set(PROFILES) == {"full", "quick"}
    assert len(QUICK.seeds) >= 2, "a spread needs at least two samples"
    for specs in (strategy_specs, load_specs, scaling_specs):
        assert specs(QUICK), specs.__name__
        assert len(specs(QUICK)) < len(specs(FULL))
    assert QUICK.duration_minutes < FULL.duration_minutes


def test_load_sweep_covers_every_strategy_at_every_rate() -> None:
    specs = load_specs(FULL)
    for rate in FULL.load_rates:
        strategies = {s.strategy for s in specs if s.group == f"{rate:g}"}
        assert strategies == set(ALL_STRATEGIES)


def test_scaling_sweep_compares_only_the_two_lookup_strategies() -> None:
    """Batch strategies would confound a sweep that exists to isolate lookup cost."""
    assert {s.strategy for s in scaling_specs(FULL)} == {"naive", "h3_greedy"}


# -- the lookup microbenchmark ---------------------------------------------------------------


def test_measure_lookup_counts_a_full_scan_for_naive() -> None:
    measurement = measure_lookup("naive", num_dashers=50, queries=10, trials=2)
    assert measurement.candidates_per_query == pytest.approx(50.0)
    assert measurement.microseconds.n == 2
    assert measurement.microseconds.mean > 0


def test_measure_lookup_shows_the_index_examining_far_fewer() -> None:
    naive = measure_lookup("naive", num_dashers=400, queries=20, trials=2)
    indexed = measure_lookup("h3_greedy", num_dashers=400, queries=20, trials=2)
    assert indexed.candidates_per_query < naive.candidates_per_query / 5
    assert naive.candidates_per_query == pytest.approx(400.0)


def test_lookup_suite_pairs_both_strategies_at_every_size() -> None:
    measurements = run_lookup_suite(QUICK)
    for size in QUICK.lookup_sizes:
        strategies = {m.strategy for m in measurements if m.num_dashers == size}
        assert strategies == {"naive", "h3_greedy"}, f"size {size}"


# -- the road sweep ----------------------------------------------------------------------


@pytest.mark.parametrize("profile", [FULL, QUICK], ids=lambda p: p.name)
def test_road_sweep_pairs_both_travel_models_on_identical_geography(profile: Profile) -> None:
    """Both arms must use the road *world*, or the comparison is also a different-orders one."""
    specs = [s for s in road_specs(profile) if s.demand == "uniform"]
    if not specs:
        pytest.skip("madison road graph not built")
    assert len(specs) == 2 * len(profile.road_sizes) * len(profile.road_seeds)
    for spec in specs:
        assert spec.world == "road"
        assert spec.city == ROAD_CITY
        assert spec.strategy == "h3_greedy"
    for size in profile.road_sizes:
        for travel in ("haversine", "road"):
            seeds = {s.seed for s in specs if s.group == str(size) and s.travel_model == travel}
            assert seeds == set(profile.road_seeds), f"{size}/{travel}"


def test_road_sweep_stays_well_below_the_scaling_sweep() -> None:
    """A road run is ~100x a straight-line one; the sweep is capped and says so."""
    assert max(FULL.road_sizes) < max(FULL.scaling_sizes)
    assert max(QUICK.road_sizes) <= max(FULL.road_sizes)


def test_road_sweep_is_skipped_without_the_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    from dispatch_sim.geo.road import RoadGraph

    monkeypatch.setattr(RoadGraph, "available", staticmethod(lambda data_dir=None: []))
    assert road_specs(QUICK) == []


# -- the clustered sweep -----------------------------------------------------------------


@pytest.mark.parametrize("profile", [FULL, QUICK], ids=lambda p: p.name)
def test_clustered_sweep_is_the_uniform_sweep_on_a_different_workload(profile: Profile) -> None:
    """Same seeds, same fleet, same rates, same strategies — only ``demand`` differs, so
    every uniform conclusion has a paired clustered counterpart."""
    uniform = strategy_specs(profile)
    clustered = strategy_specs(profile, "clustered")
    assert len(uniform) == len(clustered)
    for u, c in zip(uniform, clustered, strict=True):
        assert c.demand == "clustered" and u.demand == "uniform"
        assert replace(c, demand="uniform", suite="strategies") == u


def test_clustered_load_sweep_mirrors_the_uniform_one() -> None:
    uniform = load_specs(FULL)
    clustered = load_specs(FULL, "clustered")
    assert [replace(c, demand="uniform", suite="load") for c in clustered] == uniform


def test_road_sweep_gets_clustered_arms_only_at_the_small_sizes() -> None:
    specs = road_specs(FULL)
    if not specs:
        pytest.skip("madison road graph not built")
    clustered_sizes = {s.num_dashers for s in specs if s.demand == "clustered"}
    assert clustered_sizes == set(FULL.road_sizes[:ROAD_CLUSTERED_SIZES])
    # Still paired: every clustered cell has both travel arms on the same seeds.
    for size in clustered_sizes:
        for travel in ("haversine", "road"):
            seeds = {
                s.seed
                for s in specs
                if s.demand == "clustered" and s.num_dashers == size and s.travel_model == travel
            }
            assert seeds == set(FULL.road_seeds)


def test_total_runs_counts_every_suite() -> None:
    results = BenchmarkResults(profile="x")
    for suite in BenchmarkResults.SUITES:
        getattr(results, suite).append(object())  # type: ignore[arg-type]
    assert results.total_runs == len(BenchmarkResults.SUITES)
