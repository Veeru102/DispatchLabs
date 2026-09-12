"""`python scripts/run_benchmark.py` (spec §11 M7 acceptance: one command, from scratch)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dispatch_sim.benchmark.cli import main
from dispatch_sim.benchmark.report import PLOT_FILES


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
    assert raw["total_runs"] == len(raw["strategies"]) + len(raw["load"]) + len(raw["scaling"])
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
    for suite in ("strategies", "load", "scaling"):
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
