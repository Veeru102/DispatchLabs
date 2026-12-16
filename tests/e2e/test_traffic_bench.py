"""The traffic benchmark runs, guards its own correctness, and matches its write-up.

The quick profile runs here for real (Madison, about a second). The guards are tested by
breaking things: a RoutingKit answer that differs from ours, and a traffic model whose
free-flow predictions are off, must each fail the benchmark rather than be reported.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from dispatch_sim.benchmark.routing import report_traffic, traffic
from dispatch_sim.geo.road import RoadGraph, native
from dispatch_sim.travel.traffic import Drive, TrafficTravelModel

pytestmark = [
    pytest.mark.skipif("madison" not in RoadGraph.available(), reason="no graph"),
    pytest.mark.skipif(not native.available(), reason="needs the native routing core"),
]

DOC = Path("docs/routing_traffic.md")
needs_routingkit = pytest.mark.skipif(traffic.routingkit() is None, reason="no RoutingKit")


def _quick(tmp_path: Path) -> str:
    spec = importlib.util.spec_from_file_location("bench_traffic", "scripts/bench_traffic.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main(["--profile", "quick", "--out-dir", str(tmp_path), "--quiet"]) == 0
    return (tmp_path / "docs" / "routing_traffic.md").read_text()


@needs_routingkit
def test_the_quick_profile_runs_and_writes_every_section(tmp_path: Path) -> None:
    doc = _quick(tmp_path)
    for heading in (
        "## Applying a change",
        "### Partial or full",
        "## Preprocessing",
        "## Queries after a change",
        "## Keeping the road indexes current",
        "## Dispatch under traffic",
        "### Where the traffic comes from",
        "## Limitations",
    ):
        assert heading in doc
    assert "(simulated)" in doc


@needs_routingkit
def test_a_routingkit_answer_that_differs_fails_the_benchmark(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = traffic.routingkit()

    class Off:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def time_distances(self, s: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, Any]:
            dist, ns = self._inner.time_distances(s, t)
            return np.asarray(dist) + 1, ns

    class Module:
        def __getattr__(self, name: str) -> Any:
            return getattr(real, name)

        def RoutingKitCCH(self, *args: Any) -> Off:
            return Off(real.RoutingKitCCH(*args))

    monkeypatch.setattr(traffic, "routingkit", lambda: Module())
    with pytest.raises(traffic.BenchmarkMismatch, match="disagree"):
        traffic.bench_routing("madison", traffic.PROFILES["quick"], lambda _: None)


def test_inexact_free_flow_predictions_fail_the_benchmark(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    drive = TrafficTravelModel.drive

    def late(self: TrafficTravelModel, arcs: np.ndarray, started_at: float) -> Drive:
        out = drive(self, arcs, started_at)
        return Drive(out.arcs, out.until + 1.0, out.blocked)

    monkeypatch.setattr(TrafficTravelModel, "drive", late)
    profile = traffic.PROFILES["quick"]
    with pytest.raises(traffic.BenchmarkMismatch, match="not exact"):
        traffic.bench_dispatch(profile.dispatch[0], profile, lambda _: None)


def test_live_and_free_flow_are_paired_by_seed() -> None:
    def run(seed: int, planning: str, delivered: int) -> dict[str, Any]:
        row: dict[str, Any] = dict.fromkeys(
            (m for m, _, _ in report_traffic.METRICS), float(delivered)
        )
        return row | {
            "source": "synthetic",
            "strategy": "batched",
            "seed": seed,
            "planning": planning,
            "reroutes": 0,
            "update_ms_mean": 1.0,
            "run_s": 1.0,
        }

    runs = [run(1, "live", 10), run(1, "free-flow", 7), run(2, "live", 4), run(2, "free-flow", 5)]
    summary = report_traffic.paired(runs)[("synthetic", "batched")]
    assert summary["seeds"] == 2
    assert summary["delivered"]["delta"] == pytest.approx(1.0)  # (3 + -1) / 2
    assert (summary["delivered"]["min"], summary["delivered"]["max"]) == (-1.0, 3.0)


# -- the READMEs quote the current write-up -----------------------------------------------


def _tables() -> dict[str, list[dict[str, str]]]:
    """Every table in the doc, keyed by the bold or heading line above it."""
    tables: dict[str, list[dict[str, str]]] = {}
    title, header = "", None
    for line in DOC.read_text().splitlines():
        if not line.startswith("|"):
            header = None
            if line.startswith(("**", "#")):
                title = line.strip("#* ").split("**")[0].strip()
            continue
        cells = [c.strip().strip("*").replace("`", "") for c in line.strip("|").split("|")]
        if header is None:
            header = cells
            tables[title] = []
        elif not set(line) <= set("|-"):
            tables[title].append(dict(zip(header, cells, strict=True)))
    return tables


def _cell(rows: list[dict[str, str]], first: str, column: str) -> str:
    return next(r[column] for r in rows if r[next(iter(r))].startswith(first))


needs_doc = pytest.mark.skipif(not DOC.exists(), reason="traffic report not generated")


@needs_doc
def test_readme_quotes_the_current_update_costs() -> None:
    tables, readme = _tables(), Path("README.md").read_text()
    metro, states = tables["Chicago metro"], tables["Illinois + Indiana + Wisconsin"]
    rebuild = [
        f"{_cell(t, 'traffic epoch', 'static CH rebuild')} → "
        f"{_cell(t, 'traffic epoch', 'our CCH').removesuffix(' (full)')} "
        f"(**{_cell(t, 'traffic epoch', 'vs rebuild')}**)"
        for t in (metro, states)
    ]
    assert f"| {rebuild[0]} | {rebuild[1]} |" in readme
    rk = [_cell(t, "traffic epoch", "RoutingKit CCH") for t in (metro, states)]
    assert f"| the same on RoutingKit's CCH | {rk[0]} | {rk[1]} |" in readme
    closed = [
        _cell(t, "one road closed", "our CCH").removesuffix(" (partial)") for t in (metro, states)
    ]
    assert f"| one road closed | {closed[0]} | {closed[1]} |" in readme


@needs_doc
def test_readme_quotes_the_current_query_times() -> None:
    queries, readme = _tables()["Queries after a change"], Path("README.md").read_text()
    pairs = [
        "{} / {} µs".format(
            *(
                _cell(queries, graph, f"{engine} (p50 / p95 µs)").split(" / ")[0]
                for engine in ("our CCH", "static CH, rebuilt")
            )
        )
        for graph in ("Chicago metro", "Illinois")
    ]
    assert f"| query p50 afterwards: CCH / static CH | {pairs[0]} | {pairs[1]} |" in readme
    native_readme = Path("native/README.md").read_text()
    ours = _cell(queries, "Illinois", "our CCH (p50 / p95 µs)").split(" / ")[0]
    static = _cell(queries, "Illinois", "static CH, rebuilt (p50 / p95 µs)").split(" / ")[0]
    assert f"({ours} µs against {static} µs p50)" in native_readme


@needs_doc
def test_native_readme_quotes_the_current_epoch_and_bucket_costs() -> None:
    tables, native_readme = _tables(), Path("native/README.md").read_text()
    epoch = [
        _cell(tables[g], "traffic epoch", "our CCH").removesuffix(" (full)")
        for g in ("Chicago metro", "Illinois + Indiana + Wisconsin")
    ]
    assert f"{epoch[0]} and {epoch[1]} (" in native_readme
    buckets = _cell(
        tables["Keeping the road indexes current"],
        "Chicago metro",
        "buckets: rebuild over 3,000 dashers",
    )
    assert f"({buckets} for 3,000" in native_readme
