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
