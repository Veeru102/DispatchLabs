"""Run a workload against a backend and measure it honestly.

- **Correctness first.** Every answer is compared with the reference for exact integer
  equality. A fast wrong answer is reported as a failure, never as a speed-up.
- **Per-query latency**, not just a mean: dispatch cares about the tail, and a cache makes
  the distribution bimodal (array lookup vs. full search), which a mean would hide.
- **Preprocessing and memory** measured separately from queries, since a technique that
  buys fast queries with minutes of preprocessing or gigabytes of index has to show both.
- **The harness's own cost** is measured with a backend that does nothing, and reported, so
  a sub-microsecond result can be read against the floor it sits on.
- Serial, one process: timings from a machine running other work are not comparable.
"""

from __future__ import annotations

import gc
import platform
import subprocess
import sys
import time
import tracemalloc
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from dispatch_sim.benchmark.routing.backends import RoutingBackend
from dispatch_sim.benchmark.routing.workloads import Workload

PERCENTILES = (50.0, 95.0, 99.0, 99.9)


@dataclass(slots=True)
class LatencySummary:
    mean_us: float
    p50_us: float
    p95_us: float
    p99_us: float
    p999_us: float
    max_us: float

    @classmethod
    def of(cls, nanoseconds: np.ndarray) -> LatencySummary:
        us = nanoseconds / 1e3
        p50, p95, p99, p999 = (float(np.percentile(us, q)) for q in PERCENTILES)
        return cls(float(us.mean()), p50, p95, p99, p999, float(us.max()))


@dataclass(slots=True)
class RunMeasurement:
    backend: str
    workload: str
    queries: int
    prepare_seconds: float
    prepare_peak_bytes: int
    memory_bytes: int
    total_seconds: float
    throughput_qps: float
    latency: LatencySummary
    mismatches: int
    #: Backend-specific counters (cache hits and misses, settled nodes, ...).
    counters: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def prepare(backend: RoutingBackend) -> tuple[float, int]:
    """Run preprocessing; return (seconds, peak traced allocation in bytes)."""
    gc.collect()
    tracemalloc.start()
    started = time.perf_counter()
    backend.prepare()
    seconds = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return seconds, peak


def run_workload(
    backend: RoutingBackend,
    workload: Workload,
    reference: np.ndarray,
    *,
    prepare_seconds: float = 0.0,
    prepare_peak_bytes: int = 0,
) -> tuple[RunMeasurement, np.ndarray]:
    """Replay ``workload`` in order against a cold backend. Returns the measurement and the
    per-query latencies in nanoseconds."""
    backend.reset()
    sources = workload.sources.tolist()
    targets = workload.targets.tolist()
    n = len(sources)
    answers = [0] * n
    latency = [0] * n
    query = backend.distance
    clock = time.perf_counter_ns

    gc.collect()
    gc_was_enabled = gc.isenabled()
    gc.disable()  # a collection mid-run would land on whichever query happened to trigger it
    try:
        started = clock()
        for i in range(n):
            t0 = clock()
            answers[i] = query(sources[i], targets[i])
            latency[i] = clock() - t0
        total_ns = clock() - started
    finally:
        if gc_was_enabled:
            gc.enable()

    got = np.array(answers, dtype=np.int64)
    lat = np.array(latency, dtype=np.int64)
    mismatches = int(np.count_nonzero(got != reference)) if backend.name != "null" else 0
    counters = {
        k: getattr(backend, k)
        for k in ("hits", "misses")
        if isinstance(getattr(backend, k, None), int)
    }
    return (
        RunMeasurement(
            backend=backend.name,
            workload=workload.name,
            queries=n,
            prepare_seconds=prepare_seconds,
            prepare_peak_bytes=prepare_peak_bytes,
            memory_bytes=backend.memory_bytes(),
            total_seconds=total_ns / 1e9,
            throughput_qps=n / (total_ns / 1e9) if total_ns else float("inf"),
            latency=LatencySummary.of(lat),
            mismatches=mismatches,
            counters=counters,
        ),
        lat,
    )


def environment() -> dict[str, Any]:
    """What the timings were taken on. Times mean nothing without it."""
    import scipy

    cpu = platform.processor()
    try:
        if sys.platform == "darwin":
            cpu = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        elif sys.platform.startswith("linux"):
            with open("/proc/cpuinfo") as handle:
                cpu = next(
                    (ln.split(":", 1)[1].strip() for ln in handle if ln.startswith("model name")),
                    cpu,
                )
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
            ).stdout.strip()
        )
    except (OSError, subprocess.SubprocessError):
        commit, dirty = "unknown", False
    return {
        "cpu": cpu,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "commit": commit + ("+dirty" if dirty else ""),
    }
