"""Benchmark harness: runs the strategy comparison and writes up the results (spec M7)."""

from __future__ import annotations

from dispatch_sim.benchmark.harness import (
    Aggregate,
    PairedComparison,
    RunRecord,
    RunSpec,
    aggregate,
    paired_comparison,
    run_many,
    run_one,
)

__all__ = [
    "Aggregate",
    "PairedComparison",
    "RunRecord",
    "RunSpec",
    "aggregate",
    "paired_comparison",
    "run_many",
    "run_one",
]
