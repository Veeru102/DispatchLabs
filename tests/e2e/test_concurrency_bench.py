"""The concurrency benchmark runs, and refuses to report numbers behind a wrong answer.

The quick profile runs for real (Madison, native and over HTTP). The guards are tested by
breaking answers: one wrong distance, or a right distance reported under the wrong version,
must fail the benchmark rather than be reported.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from dispatch_sim.benchmark.routing import concurrency, serving
from dispatch_sim.geo.road import RoadGraph, native

#: graph, order, free weights, ops, writer log, records, sources, targets
Run = tuple[
    RoadGraph, np.ndarray, np.ndarray, list[Any], list[Any], dict[str, Any], np.ndarray, np.ndarray
]

pytestmark = [
    pytest.mark.skipif("madison" not in RoadGraph.available(), reason="no graph"),
    pytest.mark.skipif(not native.available(), reason="needs the native routing core"),
]


def test_the_quick_profile_runs_and_writes_every_section(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "bench_concurrency", "scripts/bench_concurrency.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main(["--profile", "quick", "--out-dir", str(tmp_path), "--quiet"]) == 0
    doc = (tmp_path / "docs" / "routing_concurrency.md").read_text()
    for heading in (
        "## 1. Many readers, no writes",
        "## 2. Readers while the traffic changes",
        "## 3. Memory",
        "## 4. Time-dependent routes",
        "## 5. End to end, over HTTP",
        "## 6. What this decides",
        "## Correctness",
        "## Method and limits",
    ):
        assert heading in doc


def test_coordinated_omission_adds_the_queries_a_stall_held_back() -> None:
    steady = np.array([10, 9, 11])
    assert np.array_equal(concurrency.corrected(steady, 10.0), steady)
    # One 55-unit stall at a 10-unit pace hid queries that would have waited 45 ... 15.
    got = sorted(concurrency.corrected(np.array([10, 10, 55]), 10.0).tolist())
    assert got == [10, 10, 15, 25, 35, 45, 55]


@pytest.fixture(scope="module")
def run() -> Run:
    """A short load with closures racing it, and everything needed to verify it."""
    dn = native.module()
    graph = RoadGraph.for_city("madison", metric="time")
    free = np.ascontiguousarray(graph.routing.weights(np.asarray(graph.free_flow)), np.uint32)
    order = np.ascontiguousarray(graph.dissection_order(), dtype=np.uint32)
    rng = np.random.default_rng(1)
    starts = rng.integers(0, len(graph), 500).astype(np.uint32)
    goals = graph.target_nodes(rng.integers(0, len(graph), 500)).astype(np.uint32)
    service = dn.RoutingService(graph.native_graph(), order, free, "snapshot")
    ops = concurrency._closures(graph, free, rng, 20)
    writer = concurrency.Writer(concurrency._static_apply(service), ops, 0.001)
    writer.start()
    records = service.load(starts, goals, 2, 0.2, 3)
    writer.stop.set()
    writer.join()
    return graph, order, free, ops, writer.log, records, starts, goals


def test_verification_passes_an_honest_run_over_many_versions(run: Run) -> None:
    graph, order, free, ops, log, records, starts, goals = run
    checked = concurrency._verify(graph, order, free, ops, log, records, starts, goals)
    assert checked["answers"] == len(records["answer"])
    assert checked["versions"] > 5


def test_a_wrong_distance_fails_the_benchmark(run: Run) -> None:
    graph, order, free, ops, log, records, starts, goals = run
    broken = dict(records)
    broken["answer"] = records["answer"].copy()
    broken["answer"][len(broken["answer"]) // 2] += 1
    with pytest.raises(AssertionError, match="the replay says"):
        concurrency._verify(graph, order, free, ops, log, broken, starts, goals)


def test_an_answer_under_the_wrong_version_fails_the_benchmark(run: Run) -> None:
    """Closures change distances, so some answer differs between consecutive versions;
    claiming the next version for it must be caught."""
    graph, order, free, ops, log, records, starts, goals = run
    versions = records["version"]
    honest = concurrency._verify(graph, order, free, ops, log, records, starts, goals)
    assert honest["answers"]
    caught = 0
    for v in np.unique(versions)[:-1].tolist():
        broken = dict(records)
        broken["version"] = np.where(versions == v, v + 1, versions).astype(versions.dtype)
        try:
            concurrency._verify(graph, order, free, ops, log, broken, starts, goals)
        except AssertionError:
            caught += 1
    assert caught > 0


def test_the_http_reference_catches_a_wrong_route() -> None:
    graph = RoadGraph.for_city("madison", metric="time")
    pairs = [(1, 2000), (5, 3000), (40, 100)]
    reference = serving._Reference(graph, pairs)
    honest = [
        (i, 200, 1, float(reference.cost[0][i]), 1000)
        for i in range(len(pairs))
        if reference.cost[0][i] >= 0
    ]
    assert reference.check(honest, {1: 0}) == len(honest)
    i, status, version, seconds, ns = honest[0]
    with pytest.raises(AssertionError):
        reference.check([(i, status, version, seconds + 0.01, ns)], {1: 0})
    # The same cost claimed under an epoch where it differs.
    assert reference.cost[1][i] != reference.cost[0][i]
    with pytest.raises(AssertionError):
        reference.check([(i, status, 2, seconds, ns)], {1: 0, 2: 1})
