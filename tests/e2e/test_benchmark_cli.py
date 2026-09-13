"""`python scripts/run_benchmark.py` (spec §11 M7 acceptance: one command, from scratch)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from dispatch_sim.benchmark.cli import main
from dispatch_sim.benchmark.report import PLOT_FILES
from dispatch_sim.benchmark.suites import BenchmarkResults


def _args(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--profile",
        "quick",
        "--docs",
        str(tmp_path / "docs" / "benchmark_results.md"),
        "--out",
        str(tmp_path / "runs"),
        *extra,
    ]


def test_one_command_produces_the_whole_comparison(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(_args(tmp_path)) == 0
    out = capsys.readouterr().out

    document = tmp_path / "docs" / "benchmark_results.md"
    assert document.exists()
    text = document.read_text()
    assert "# Benchmark results" in text
    assert "## Claims this run supports" in text

    for name in PLOT_FILES:
        assert (tmp_path / "docs" / "plots" / name).exists(), name

    raw = json.loads((tmp_path / "runs" / "results.json").read_text())
    assert raw["total_runs"] == sum(len(raw[k]) for k in BenchmarkResults.SUITES)
    assert raw["lookup"]

    # The console summary names the headline results rather than just declaring success.
    assert "lookup" in out and "faster at" in out
    assert "loaded" in out and "deadhead" in out
    assert str(document) in out


def test_rerunning_overwrites_rather_than_accumulating(tmp_path: Path) -> None:
    assert main([*_args(tmp_path), "--quiet"]) == 0
    first = (tmp_path / "docs" / "benchmark_results.md").read_text()
    assert main([*_args(tmp_path), "--quiet"]) == 0
    second = (tmp_path / "docs" / "benchmark_results.md").read_text()

    assert len(list((tmp_path / "runs").glob("*"))) == 2  # results.json, report.md
    # Simulated results are deterministic; only the timings and the date can move.
    assert first.count("|") == second.count("|")


def test_quiet_suppresses_the_summary(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([*_args(tmp_path), "--quiet"]) == 0
    assert capsys.readouterr().out == ""
    assert (tmp_path / "docs" / "benchmark_results.md").exists()


def test_plots_can_be_skipped(tmp_path: Path) -> None:
    assert main([*_args(tmp_path), "--quiet", "--no-plots"]) == 0
    assert not (tmp_path / "docs" / "plots").exists()


def test_serial_and_parallel_produce_the_same_document(tmp_path: Path) -> None:
    """Parallelism must be an implementation detail, never visible in the results."""
    serial_dir, parallel_dir = tmp_path / "serial", tmp_path / "parallel"
    assert main([*_args(serial_dir), "--quiet", "--no-plots", "--serial"]) == 0
    assert main([*_args(parallel_dir), "--quiet", "--no-plots", "--workers", "2"]) == 0

    serial = json.loads((serial_dir / "runs" / "results.json").read_text())
    parallel = json.loads((parallel_dir / "runs" / "results.json").read_text())
    timing = {"wall_seconds", "solve_seconds"}
    for suite in BenchmarkResults.SUITES:
        assert len(serial[suite]) == len(parallel[suite])
        for a, b in zip(serial[suite], parallel[suite], strict=True):
            for key, value in a.items():
                if key not in timing:
                    assert b[key] == value, f"{suite}.{key}"


def test_the_repository_document_is_current(tmp_path: Path) -> None:
    """The checked-in write-up must be something this code actually produces.

    Only its structure is compared: regenerating the full profile inside a test would take
    far too long, and the numbers legitimately shift with the machine. Plots are generated
    here rather than skipped, so the comparison is like for like — the committed document
    links them, and a no-plots run would differ for that reason alone.
    """
    committed = Path("docs/benchmark_results.md")
    assert committed.exists(), "the report is a deliverable and belongs in the repository"

    assert main([*_args(tmp_path), "--quiet"]) == 0
    generated = (tmp_path / "docs" / "benchmark_results.md").read_text()

    committed_headings = [ln for ln in committed.read_text().splitlines() if ln.startswith("#")]
    generated_headings = [ln for ln in generated.splitlines() if ln.startswith("#")]
    assert committed_headings == generated_headings

    for name in PLOT_FILES:
        assert Path("docs/plots") / name, name
        assert (Path("docs/plots") / name).exists(), f"{name} should be committed with the report"


def test_readme_names_h3_py_and_links_the_evidence() -> None:
    """Spec §16's last claim is only true if the README actually says it.

    The h3-py attribution is the credibility hook, and a README that quotes benchmark
    numbers without pointing at what produced them is the thing this project exists to
    avoid.
    """
    readme = Path("README.md").read_text()
    assert "h3-py" in readme
    assert "DoorDash" in readme
    assert "docs/benchmark_results.md" in readme
    assert "scripts/run_benchmark.py" in readme
    # Every plot it shows must exist.
    for name in PLOT_FILES:
        if f"docs/plots/{name}" in readme:
            assert (Path("docs/plots") / name).exists(), name


def test_readme_strategy_table_lists_exactly_the_implemented_strategies() -> None:
    from dispatch_sim.matching import available_strategies

    readme = Path("README.md").read_text()
    for strategy in available_strategies():
        assert f"`{strategy}`" in readme, strategy


def _largest_speedup_under(heading: str) -> float:
    """The speedup on the last data row of the table following ``heading``.

    Parses the committed report rather than re-running the benchmark, which is the point:
    the README must agree with the document that is actually checked in.
    """
    report = Path("docs/benchmark_results.md").read_text().splitlines()
    start = next(i for i, line in enumerate(report) if line.strip() == heading)
    rows = []
    for line in report[start + 1 :]:
        if line.startswith("#") and rows:
            break
        if line.startswith("|"):
            rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    data = [r for r in rows if r and r[0][0].isdigit()]
    assert data, f"no data rows under {heading!r}"
    speedup = next(cell for cell in data[-1] if cell.endswith("x"))
    return float(speedup.removesuffix("x"))


def test_readme_speedups_match_the_generated_report() -> None:
    """The README's two headline multiples must be the ones the harness produced.

    These are different measurements and the difference matters: one is the cost of a single
    matching decision, the other is a whole simulation. Quoting the per-decision figure as if
    it described the run is the specific overstatement this guards against, so the README has
    to carry both and both have to be current.
    """
    readme = Path("README.md").read_text()

    per_decision = round(_largest_speedup_under("### Dasher lookup cost"))
    whole_run = round(_largest_speedup_under("### Whole-run cost at scale"))
    assert per_decision != whole_run, "the contrast is the point; if these converge, reword"

    # The README writes these with a real multiplication sign; accept a plain "x" too so a
    # later edit that reaches for the ASCII form does not fail for the wrong reason.
    times = "\u00d7"  # MULTIPLICATION SIGN, spelled out so it is unambiguous in source
    for value, label in ((per_decision, "per-decision"), (whole_run, "whole-run")):
        assert f"{value}{times}" in readme or f"{value}x" in readme, (
            f"README does not quote the current {label} speedup of {value}x - "
            "re-run scripts/run_benchmark.py and update the README together"
        )


def test_readme_clustered_verdict_matches_the_generated_report() -> None:
    """The README's "N of M hold" and its clustered percentages come from the report."""
    readme = Path("README.md").read_text()
    report = Path("docs/benchmark_results.md").read_text()
    held = re.search(r"\*\*(\d+) of\n?(\d+) hold\.\*\*", report)
    assert held, "the report should state how many conclusions hold"
    assert f"**{held.group(1)} of {held.group(2)}**" in readme
    for group, expected_uniform in (("loaded", 46), ("overloaded", 72)):
        row = next(
            ln
            for ln in report.splitlines()
            if ln.startswith(f"| {group} | optimal vs greedy deadhead | +")
        )
        cells = [c.strip() for c in row.strip("|").split("|")]
        uniform = round(float(cells[2].split("%")[0]))
        clustered = round(float(cells[3].split("%")[0]))
        assert uniform == expected_uniform
        assert f"**{uniform}% → {clustered}%**" in readme, (group, uniform, clustered)


def test_readme_deadhead_reductions_match_the_generated_report() -> None:
    """The load regimes are measured presets, so the README's percentages must be the ones
    the committed report shows for exactly those regimes."""
    readme = Path("README.md").read_text()
    report = Path("docs/benchmark_results.md").read_text()
    for group in ("loaded", "overloaded"):
        row = next(
            ln for ln in report.splitlines() if ln.startswith(f"| {group} | optimal vs greedy")
        )
        percent = round(float(row.split("|")[5].strip().rstrip("%")))
        assert f"**{percent}%**" in readme, f"README does not quote {percent}% for {group}"
