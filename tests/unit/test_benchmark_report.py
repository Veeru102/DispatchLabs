"""The generated write-up: that it is well formed, and that it says what the data says."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from dispatch_sim.benchmark.harness import Aggregate, PairedComparison, paired_comparison
from dispatch_sim.benchmark.report import (
    COMPARISONS,
    PLOT_FILES,
    build_markdown,
    clustered_section,
    conclusions,
    lookup_section,
    paired_findings,
    road_section,
    strategy_section,
    write_report,
)
from dispatch_sim.benchmark.suites import QUICK, BenchmarkResults, LookupMeasurement, run_all
from dispatch_sim.presets import LOAD_PRESETS


@pytest.fixture(scope="module")
def results() -> BenchmarkResults:
    """One quick benchmark, shared: it is the same shape as the real thing, just smaller."""
    return run_all(QUICK, parallel=False)


def _rows(markdown: str, header_fragment: str) -> list[list[str]]:
    """Pull the rows of the first table whose header contains ``header_fragment``."""
    rows: list[list[str]] = []
    collecting = False
    for line in markdown.splitlines():
        if line.startswith("|") and header_fragment in line:
            collecting = True
            continue
        if collecting:
            if not line.startswith("|"):
                break
            cells = [c.strip() for c in line.strip("|").split("|")]
            if set("".join(cells)) <= set("-: "):
                continue
            rows.append(cells)
    return rows


# -- structure ---------------------------------------------------------------------------


def test_every_section_is_present(results: BenchmarkResults) -> None:
    markdown, _ = build_markdown(results, plots_written=False)
    for heading in (
        "# Benchmark results",
        "## Method",
        "### Dasher lookup cost",
        "### Whole-run cost at scale",
        "### Strategy comparison",
        "#### Paired, seed by seed",
        "### Throughput and delay under increasing load",
        "### Compute cost per decision",
        "## Summary of results",
        "## Reproducing",
    ):
        assert heading in markdown, heading


def test_tables_are_rectangular(results: BenchmarkResults) -> None:
    """A ragged markdown table renders as garbage, and is easy to produce by accident."""
    markdown, _ = build_markdown(results, plots_written=False)
    block: list[str] = []
    for line in [*markdown.splitlines(), ""]:
        if line.startswith("|"):
            block.append(line)
            continue
        if block:
            widths = {line.count("|") for line in block}
            assert len(widths) == 1, "ragged table:\n" + "\n".join(block)
            assert len(block) >= 3, "a table needs a header, a rule and a row"
            block = []


def test_plots_are_only_linked_when_written(results: BenchmarkResults) -> None:
    without, _ = build_markdown(results, plots_written=False)
    assert "## Plots" not in without
    with_plots, _ = build_markdown(results, plots_written=True)
    for name in PLOT_FILES:
        assert f"plots/{name}" in with_plots


# -- the numbers match the data ------------------------------------------------------------


def test_lookup_table_matches_the_measurements() -> None:
    """The report must restate the data, not recompute it differently."""
    measurements = [
        LookupMeasurement(
            strategy="naive",
            num_dashers=1000,
            microseconds=Aggregate(n=3, mean=400.0, stdev=10.0, minimum=390.0, maximum=410.0),
            candidates_per_query=1000.0,
        ),
        LookupMeasurement(
            strategy="h3_greedy",
            num_dashers=1000,
            microseconds=Aggregate(n=3, mean=20.0, stdev=1.0, minimum=19.0, maximum=21.0),
            candidates_per_query=12.0,
        ),
    ]
    text, facts = lookup_section(measurements)
    assert facts["largest_speedup"] == pytest.approx(20.0)
    assert facts["largest_pool"] == 1000
    (row,) = _rows(text, "dashers")
    assert row == ["1,000", "400.0 ± 10.0", "20.0 ± 1.0", "20.0x", "1,000", "12.0"]


def test_paired_rows_match_a_recomputed_comparison(results: BenchmarkResults) -> None:
    _, findings = strategy_section(results.strategies)
    for group, comparisons in findings.items():
        group_records = [r for r in results.strategies if r.spec.group == group]
        recomputed = paired_comparison(
            group_records, "deadhead_per_order", "h3_greedy", "hungarian_batch"
        )
        reported = comparisons["optimal_vs_greedy_deadhead"]
        assert reported.baseline_mean == pytest.approx(recomputed.baseline_mean)
        assert reported.candidate_mean == pytest.approx(recomputed.candidate_mean)
        assert reported.wins == recomputed.wins


def test_the_claims_table_never_states_a_100_percent_reduction() -> None:
    """A 100% reduction would mean zero time; it can only come from rounding.

    Guarded because the first version of this report did exactly that, turning a genuine
    239x speed-up into an impossible claim.
    """
    measurements = [
        LookupMeasurement(
            strategy="naive",
            num_dashers=10_000,
            microseconds=Aggregate(n=3, mean=3500.0, stdev=50.0, minimum=0.0, maximum=0.0),
            candidates_per_query=10_000.0,
        ),
        LookupMeasurement(
            strategy="h3_greedy",
            num_dashers=10_000,
            microseconds=Aggregate(n=3, mean=14.0, stdev=1.0, minimum=0.0, maximum=0.0),
            candidates_per_query=11.0,
        ),
    ]
    _, facts = lookup_section(measurements)
    from dispatch_sim.benchmark.report import claims_section

    text = claims_section(facts, {}, {})
    assert "100%" not in text
    assert "250x faster" in text
    assert "99.6% less time" in text


def test_the_report_states_the_condition_on_the_assignment_result(
    results: BenchmarkResults,
) -> None:
    """The solver's win is load-dependent, and the write-up has to say so unprompted."""
    markdown, _ = build_markdown(results, plots_written=False)
    assert "**No effect:**" in markdown
    assert "under load" in markdown.lower()


def test_report_quotes_a_spread_everywhere_it_quotes_a_mean(results: BenchmarkResults) -> None:
    markdown, _ = build_markdown(results, plots_written=False)
    seeds = len({r.spec.seed for r in results.strategies})
    assert f"mean over {seeds} seeds" in markdown
    # Every strategy-comparison row carries ± on its measured columns.
    for row in _rows(markdown, "deadhead/order"):
        assert "±" in row[1], row


# -- writing to disk -----------------------------------------------------------------------


def test_write_report_produces_document_records_and_plots(
    results: BenchmarkResults, tmp_path: Path
) -> None:
    docs = tmp_path / "docs" / "benchmark_results.md"
    runs = tmp_path / "runs"
    facts = write_report(results, docs_path=docs, runs_dir=runs, plots=True)

    assert docs.exists() and docs.read_text().startswith("# Benchmark results")
    assert (runs / "report.md").read_text() == docs.read_text()

    raw = json.loads((runs / "results.json").read_text())
    assert raw["profile"] == "quick"
    assert len(raw["strategies"]) == len(results.strategies)
    assert raw["lookup"] and raw["load"]

    for name in PLOT_FILES:
        plot = docs.parent / "plots" / name
        assert plot.exists() and plot.stat().st_size > 1000, name

    assert facts["lookup"]["largest_speedup"] > 1.0
    assert set(facts["strategies"]) == {p.id for p in LOAD_PRESETS}


def test_plots_can_be_skipped(results: BenchmarkResults, tmp_path: Path) -> None:
    docs = tmp_path / "docs" / "report.md"
    write_report(results, docs_path=docs, runs_dir=tmp_path / "runs", plots=False)
    assert not (docs.parent / "plots").exists()
    assert "## Plots" not in docs.read_text()


def test_no_placeholder_text_survives_into_the_document(results: BenchmarkResults) -> None:
    markdown, _ = build_markdown(results, plots_written=True)
    for bad in ("TODO", "FIXME", "XXX", "nan", "None", "{}"):
        assert bad not in markdown, bad
    # Formatting slots must all have been filled.
    assert not re.search(r"\{[a-z_]+\}", markdown)


# -- the road section --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ratios", "expected"),
    [
        ({"100": 1.1, "300": 1.3, "1000": 1.5}, "It grows with the fleet"),
        ({"100": 1.5, "300": 1.3, "1000": 1.1}, "It shrinks as the fleet grows"),
        ({"100": 1.2, "300": 1.7, "1000": 1.4}, "peaks at 300 dashers"),
    ],
)
def test_the_trend_sentence_describes_the_data_not_a_template(
    ratios: dict[str, float], expected: str
) -> None:
    """The road write-up once asserted "the ratio grows with the fleet" as fixed prose; when
    a graph fix made the data peak instead, the text silently contradicted its own table."""
    from dispatch_sim.benchmark.report import _trend_sentence

    sentence = _trend_sentence(ratios, list(ratios))
    assert expected in sentence
    for group, value in ratios.items():
        assert f"{value:.2f}x at {int(group):,}" in sentence


def test_road_section_is_empty_without_road_runs() -> None:
    text, facts = road_section([])
    assert text == "" and facts == {}


def test_road_ratio_is_paired_by_seed(results: BenchmarkResults) -> None:
    """The quoted ratio is the mean of per-seed road÷straight, not a ratio of means."""
    if not results.road:
        pytest.skip("madison road graph not built")
    text, facts = road_section(results.road)
    assert "identical geography" in text
    for group, quoted in facts["road_over_straight_ratio"].items():
        by_seed: dict[int, dict[str, float]] = {}
        for r in results.road:
            if r.spec.group == group and r.spec.demand == "uniform":
                by_seed.setdefault(r.spec.seed, {})[r.spec.travel_model] = r.metrics[
                    "deadhead_per_order"
                ]
        expected = [v["road"] / v["haversine"] for v in by_seed.values()]
        assert quoted == pytest.approx(sum(expected) / len(expected))
        assert quoted >= 1.0, "a road path cannot undercut the straight line"


# -- clustered demand: do the conclusions hold? ------------------------------------------


def _pc(improvement: float, wins: int, n: int = 10) -> PairedComparison:
    seeds = tuple(range(n))
    return PairedComparison(
        metric="m",
        baseline="a",
        candidate="b",
        seeds=seeds,
        baseline_mean=100.0,
        candidate_mean=100.0 - improvement,
        percent_change=Aggregate(n=n, mean=-improvement, stdev=1.0, minimum=0, maximum=0),
        wins=wins,
    )


def test_a_consistent_win_holds_only_if_it_stays_a_consistent_win() -> None:
    u = {"loaded": {"optimal_vs_greedy_deadhead": _pc(46.0, 10)}}
    assert conclusions(u, {"loaded": {"optimal_vs_greedy_deadhead": _pc(30.0, 9)}})[0].holds
    assert not conclusions(u, {"loaded": {"optimal_vs_greedy_deadhead": _pc(30.0, 6)}})[0].holds
    assert not conclusions(u, {"loaded": {"optimal_vs_greedy_deadhead": _pc(1.0, 10)}})[0].holds
    assert not conclusions(u, {"loaded": {"optimal_vs_greedy_deadhead": _pc(-20.0, 0)}})[0].holds


def test_an_absence_of_effect_holds_only_if_it_stays_absent() -> None:
    u = {"light": {"optimal_vs_greedy_deadhead": _pc(0.3, 6)}}
    assert conclusions(u, {"light": {"optimal_vs_greedy_deadhead": _pc(-0.8, 4)}})[0].holds
    verdict = conclusions(u, {"light": {"optimal_vs_greedy_deadhead": _pc(12.0, 10)}})[0]
    assert not verdict.holds and "appears" in verdict.note


def test_an_inconsistent_uniform_result_has_nothing_to_hold() -> None:
    u = {"loaded": {"batching_vs_optimal_distance": _pc(15.0, 5)}}
    verdict = conclusions(u, {"loaded": {"batching_vs_optimal_distance": _pc(15.0, 10)}})[0]
    assert not verdict.holds and "not consistent" in verdict.note


def test_conclusions_only_pair_groups_present_on_both_sides() -> None:
    u = {"light": {"optimal_vs_greedy_deadhead": _pc(0.0, 5)}, "loaded": {}}
    assert conclusions(u, {"light": {"optimal_vs_greedy_deadhead": _pc(0.0, 5)}}) != []
    assert conclusions(u, {"overloaded": {"optimal_vs_greedy_deadhead": _pc(0.0, 5)}}) == []


def test_clustered_section_is_empty_without_clustered_runs(results: BenchmarkResults) -> None:
    text, facts = clustered_section(results.strategies, [], results.load, [])
    assert text == "" and facts == {}


def test_clustered_section_reports_a_verdict_per_uniform_conclusion(
    results: BenchmarkResults,
) -> None:
    text, facts = clustered_section(
        results.strategies, results.clustered, results.load, results.clustered_load
    )
    assert "Do the uniform-demand conclusions hold?" in text
    expected = len(paired_findings(results.strategies)) * len(COMPARISONS)
    assert len(facts["conclusions"]) == expected
    assert 0 <= facts["held"] <= expected
    for verdict in facts["conclusions"]:
        assert verdict["holds"] in (True, False)
        assert verdict["note"]


def test_h3_stays_exact_under_clustered_demand(results: BenchmarkResults) -> None:
    """The one line that must never move: indexed and scanned deadhead agree on every seed."""
    _, facts = clustered_section(
        results.strategies, results.clustered, results.load, results.clustered_load
    )
    for group, counts in facts["candidates_per_assignment"].items():
        by_seed: dict[int, dict[str, float]] = {}
        for r in results.clustered:
            if r.spec.group == group and r.spec.strategy in ("naive", "h3_greedy"):
                by_seed.setdefault(r.spec.seed, {})[r.spec.strategy] = r.metrics[
                    "deadhead_per_order"
                ]
        assert all(v["naive"] == v["h3_greedy"] for v in by_seed.values()), group
        assert counts["clustered"] > 0


def test_claims_carry_their_clustered_verdict(results: BenchmarkResults) -> None:
    document, facts = build_markdown(results, plots_written=False)
    if not facts["clustered"]:
        pytest.skip("no clustered runs in this profile")
    claims = document[document.index("## Summary of results") :]
    assert "under clustered demand:" in claims
