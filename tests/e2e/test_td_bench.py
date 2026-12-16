"""The time-dependent routing benchmark runs, guards its own correctness, and keeps the
blend honest.

The quick profile runs here for real (Madison, a second or two). The guards are tested by
breaking things: a router whose A* and Dijkstra disagree, and a drive that does not arrive
when perfect foresight said it would, must each fail the benchmark rather than be reported.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from dispatch_sim.benchmark.routing import td as bench
from dispatch_sim.geo.road import RoadGraph, native
from dispatch_sim.traffic import td
from dispatch_sim.travel.traffic import Drive, TrafficTravelModel

pytestmark = [
    pytest.mark.skipif("madison" not in RoadGraph.available(), reason="no graph"),
    pytest.mark.skipif(not native.available(), reason="needs the native routing core"),
]


def _quick(tmp_path: Path) -> str:
    spec = importlib.util.spec_from_file_location("bench_td", "scripts/bench_td.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main(["--profile", "quick", "--out-dir", str(tmp_path), "--quiet"]) == 0
    return (tmp_path / "docs" / "routing_td.md").read_text()


def test_the_quick_profile_runs_and_writes_every_section(tmp_path: Path) -> None:
    doc = _quick(tmp_path)
    for heading in (
        "## 1. How good is each forecast?",
        "## 2. Do better forecasts plan better routes?",
        "## 3. What does it cost?",
        "## 4. In dispatch",
        "## Method and limits",
    ):
        assert heading in doc
    assert "synthetic (simulated)" in doc


def test_disagreeing_searches_fail_the_benchmark(monkeypatch: pytest.MonkeyPatch) -> None:
    real = td.Router.time_queries

    def off_by_one(self: td.Router, *args: Any) -> Any:
        arrivals, ns, settled = real(self, *args)
        if args[-1] == "dijkstra":
            arrivals = arrivals.copy()
            arrivals[0] += 1
        return arrivals, ns, settled

    monkeypatch.setattr(td.Router, "time_queries", off_by_one)
    with pytest.raises(bench.BenchmarkMismatch, match="disagree"):
        bench.bench_speed("madison", bench.PROFILES["quick"], lambda _: None)


def test_a_drive_that_misses_the_oracles_prediction_fails_the_benchmark(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = TrafficTravelModel.drive

    def late(self: TrafficTravelModel, arcs: np.ndarray, started_at: float) -> Drive:
        d = real(self, arcs, started_at)
        return Drive(d.arcs, d.until + 0.01, d.blocked)

    monkeypatch.setattr(TrafficTravelModel, "drive", late)
    p = bench.PROFILES["quick"]
    graph = RoadGraph.for_city(p.quality_graph, metric="time")
    with pytest.raises(bench.BenchmarkMismatch, match="oracle"):
        bench.bench_quality(graph, bench.synthetic_source(graph, p), 15.0, p, lambda _: None)


def test_the_blend_is_tuned_without_looking_at_test_days() -> None:
    """Tuning sees the training factors only: changing a test day changes nothing."""
    rng = np.random.default_rng(0)
    train = 1 + rng.random((4, 12, 6))
    seen = np.ones((4, 6), dtype=bool)
    minutes, scores = bench.tune_blend(train, seen)
    assert minutes in bench.BLEND_MINUTES and min(scores.values()) == scores[f"{minutes:g}"]
    # A day whose traffic never changes: holding now (a long fade) beats any profile.
    flat = np.repeat(1 + rng.random((4, 1, 6)), 12, axis=1)
    assert bench.tune_blend(flat, seen)[0] == max(bench.BLEND_MINUTES)


# -- the README quotes the current write-up -----------------------------------------------------

DOC = Path("docs/routing_td.md")
needs_doc = pytest.mark.skipif(not DOC.exists(), reason="time-dependent report not generated")


def _quality() -> dict[tuple[str, str], dict[str, dict[str, str]]]:
    """Route-quality tables by (source, trip class), rows by planner."""
    out: dict[tuple[str, str], dict[str, dict[str, str]]] = {}
    source = kind = ""
    header: list[str] | None = None
    for line in DOC.read_text().splitlines():
        if line.startswith("**synthetic") or line.startswith("**recorded"):
            source = line.split(" ")[0].strip("*")
        elif line.startswith(("*Local", "*Long")):
            kind = line.split(" ")[0].strip("*").lower()
        if not line.startswith("|"):
            header = None
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if header is None:
            header = cells
        elif not set(line) <= set("|-") and header[0] == "planner":
            out.setdefault((source, kind), {})[cells[0]] = dict(zip(header, cells, strict=True))
    return out


def _speed(graph: str, trips: str) -> dict[str, str]:
    lines = DOC.read_text().splitlines()
    header = next(line for line in lines if line.startswith("| graph, trips"))
    row = next(line for line in lines if line.startswith(f"| {graph}, {trips}"))

    def cells(text: str) -> list[str]:
        return [c.strip() for c in text.strip("|").split("|")]

    return dict(zip(cells(header), cells(row), strict=True))


@needs_doc
def test_readme_quotes_the_current_time_dependent_results() -> None:
    readme = Path("README.md").read_text()
    q = _quality()

    def pair(source: str, kind: str, planner: str) -> str:
        row = q[(source, kind)][planner]
        return f"{row['extra time: mean']} / {row['ETA error: mean abs']}"

    for label, source, kind in (
        ("simulated, ~70-minute trips", "synthetic", "long"),
        ("simulated, ~10-minute trips", "synthetic", "local"),
        ("real Chicago Tuesdays, ~9-minute trips", "recorded", "local"),
    ):
        expected = (
            f"| {label}: extra drive time / ETA error | {pair(source, kind, 'snapshot (live)')} "
            f"| {pair(source, kind, 'blend')} | 0 / 0 |"
        )
        assert expected in readme
    long = _speed("Chicago metro", "long")
    cch = long["static CCH (snapshot): p50 / p95"].split(" / ")[0]
    astar = long["TD A*: p50 / p95"].split(" / ")[0]
    assert f"| query p50, long trips: static CCH / time-dependent A* | {cch} | {astar} |" in readme

    def us(text: str) -> float:
        value, unit = text.split()
        return float(value) * (1000 if unit == "ms" else 1)

    assert us(astar) / us(cch) > 100  # "over 100x a static one"


@needs_doc
def test_the_published_minutes_match_the_readme_labels() -> None:
    q = _quality()
    for source, kind, minutes in (("synthetic", "long", 70), ("synthetic", "local", 10)):
        text = DOC.read_text()
        caption = next(
            line
            for line in text.splitlines()
            if line.startswith(f"*{kind.capitalize()} trips*")
            and text.index(line) > text.index(f"**{source}")
        )
        median = float(caption.split("median ")[1].split(" minutes")[0])
        assert abs(median - minutes) / minutes < 0.1
    assert q[("recorded", "local")]
