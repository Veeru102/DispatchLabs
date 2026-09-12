"""Where a run actually spends its time.

The benchmark harness answers "which strategy is better". This answers "what would be worth
optimising", which is a different question and the one that decides whether an optimisation
is worth building at all.

Two views, because neither is sufficient alone:

**Buckets** attribute cumulative time to the parts of the system a person would name — H3
lookup, cost construction, the solver, event processing, metrics, serialisation. Built from
``cProfile``'s per-function totals, so the numbers come from the interpreter rather than from
instrumentation the profiler itself would distort.

**Counts** are deterministic: candidates examined, solver calls, matrix cells. A timing tells
you what is slow on this machine today; a count tells you what will be slow on any machine as
the scenario grows. Where the two disagree, the count is usually the more useful number — and
unlike the timing it can be asserted in a test.

Profiling overhead is real and is not corrected for: ``cProfile`` inflates call-heavy code
more than it inflates arithmetic, so a bucket's *share* is more trustworthy than its absolute
milliseconds. Comparisons within one profile are sound; comparisons against an unprofiled run
are not.
"""

from __future__ import annotations

import cProfile
import pstats
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from typing import Any

from dispatch_sim.config import AreaBounds, ScenarioConfig, StrategyName
from dispatch_sim.engine import SimulationEngine

#: The same box the benchmark harness uses, so profiles and benchmarks describe one world.
DEFAULT_BOUNDS = AreaBounds(min_lat=37.70, max_lat=37.82, min_lon=-122.52, max_lon=-122.36)

#: Substrings matched against ``file:line(function)`` entries, in priority order. First match
#: wins, so more specific patterns must come first. Anything unmatched lands in "other",
#: which is reported rather than hidden — a large "other" means these buckets are wrong.
#
# ``tottime`` attributes a C builtin's cost to the builtin, not to its caller, so the trig
# functions inside haversine and the heap operations inside the event queue would otherwise
# pile up in "other" rather than in the bucket that is actually responsible for them. They
# are routed by name below. This is an attribution choice, not a measurement: it is sound
# only because each of these builtins has effectively one caller in this codebase.
BUCKETS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("h3 lookup", ("geo/h3_index.py", "h3/api", "_h3", "h3shim")),
    (
        "distance",
        (
            "geo/distance.py",
            "travel/haversine.py",
            "travel/base.py",
            "math.radians",
            "math.sin",
            "math.cos",
            "math.asin",
            "math.sqrt",
        ),
    ),
    ("cost construction", ("_build_cost_matrix", "_trip_cost_matrix", "k_nearest")),
    ("solver", ("linear_sum_assignment", "_lsap")),
    ("batching", ("batching/pairing.py", "batching/batch_window.py", "_build_trips")),
    ("matching (other)", ("matching/",)),
    ("event processing", ("clock.py", "engine.py", "_heapq")),
    ("metrics", ("metrics/",)),
    ("generation", ("generator.py", "dashers.py", "world.py", "rng.py", "random.py")),
    ("serialisation", ("json", "to_record", "to_dict", "_dumps")),
)


@dataclass(frozen=True, slots=True)
class ProfileSpec:
    """One scenario to profile."""

    label: str
    strategy: StrategyName
    num_dashers: int
    arrival_rate_per_min: float
    duration_minutes: float

    def to_config(self) -> ScenarioConfig:
        return ScenarioConfig(
            seed=101,
            duration_minutes=self.duration_minutes,
            area_bounds=DEFAULT_BOUNDS,
            num_dashers=self.num_dashers,
            arrival_rate_per_min=self.arrival_rate_per_min,
            strategy=self.strategy,
        )


#: Small, medium and large, across the strategies whose costs differ. `naive` and `h3_greedy`
#: are both profiled at the large size on purpose: that pair is the whole scaling argument,
#: and seeing the scan's cost move into "distance" while the index's stays flat is the point.
DEFAULT_SPECS: tuple[ProfileSpec, ...] = (
    ProfileSpec("small / h3_greedy", "h3_greedy", 100, 15.0, 10.0),
    ProfileSpec("medium / h3_greedy", "h3_greedy", 1_000, 40.0, 10.0),
    ProfileSpec("large / h3_greedy", "h3_greedy", 10_000, 80.0, 10.0),
    ProfileSpec("large / naive", "naive", 10_000, 80.0, 10.0),
    ProfileSpec("medium / hungarian_batch", "hungarian_batch", 1_000, 40.0, 10.0),
    ProfileSpec("medium / batched", "batched", 1_000, 40.0, 10.0),
)


@dataclass
class ProfileResult:
    """What one profiled run cost, by bucket and by count."""

    spec: ProfileSpec
    wall_seconds: float
    profiled_seconds: float
    buckets: dict[str, float] = field(default_factory=dict)
    counts: dict[str, float] = field(default_factory=dict)
    top_functions: list[tuple[str, float]] = field(default_factory=list)

    def shares(self) -> dict[str, float]:
        """Bucket times as fractions of the profiled total."""
        total = sum(self.buckets.values())
        if total <= 0:
            return dict.fromkeys(self.buckets, 0.0)
        return {name: value / total for name, value in self.buckets.items()}

    def to_record(self) -> dict[str, Any]:
        return {
            "label": self.spec.label,
            "strategy": self.spec.strategy,
            "num_dashers": self.spec.num_dashers,
            "arrival_rate_per_min": self.spec.arrival_rate_per_min,
            "duration_minutes": self.spec.duration_minutes,
            "wall_seconds": self.wall_seconds,
            "profiled_seconds": self.profiled_seconds,
            "buckets": self.buckets,
            "shares": self.shares(),
            "counts": self.counts,
            "top_functions": self.top_functions,
        }


def _bucket_for(entry: str) -> str:
    for name, patterns in BUCKETS:
        if any(pattern in entry for pattern in patterns):
            return name
    return "other"


def profile_run(spec: ProfileSpec, *, top: int = 12) -> ProfileResult:
    """Run one scenario twice: once clean for honest wall time, once under the profiler."""
    config = spec.to_config()

    # Unprofiled first, so the headline wall time is not the inflated one.
    engine = SimulationEngine.from_config(config)
    started = time.perf_counter()
    clean = engine.run()
    wall_seconds = time.perf_counter() - started

    profiler = cProfile.Profile()
    profiler.enable()
    SimulationEngine.from_config(config).run()
    profiler.disable()

    stats = pstats.Stats(profiler, stream=StringIO())
    buckets: dict[str, float] = {name: 0.0 for name, _ in BUCKETS}
    buckets["other"] = 0.0
    per_function: list[tuple[str, float]] = []
    for (filename, line, function), entry in stats.stats.items():  # type: ignore[attr-defined]
        total_time = entry[2]  # tottime: excludes sub-calls, so buckets never double-count
        label = f"{filename}:{line}({function})"
        buckets[_bucket_for(label)] += total_time
        per_function.append((f"{Path(filename).name}:{line}({function})", total_time))

    per_function.sort(key=lambda item: -item[1])
    strategy = engine.strategy
    counts: dict[str, float] = {
        "orders": float(clean.stats["orders_total"]),
        "events": float(clean.stats["events_processed"]),
        "trips": float(clean.stats["metrics"]["total_trips"]),
        "candidates_scanned": float(clean.stats["candidates_scanned"]),
    }
    if strategy is not None:
        for name in ("solver_calls", "solver_rows", "solver_cols", "pairs_formed"):
            value = getattr(strategy, name, None)
            if value is not None:
                counts[name] = float(value)
    batching = clean.stats.get("batching")
    if isinstance(batching, dict) and "avg_batch_size" in batching:
        counts["avg_batch_size"] = float(batching["avg_batch_size"])

    return ProfileResult(
        spec=spec,
        wall_seconds=wall_seconds,
        profiled_seconds=stats.total_tt,  # type: ignore[attr-defined]
        buckets={name: value for name, value in buckets.items() if value > 0.0},
        counts=counts,
        top_functions=per_function[:top],
    )


def profile_all(specs: Sequence[ProfileSpec] = DEFAULT_SPECS) -> list[ProfileResult]:
    """Profile every spec, serially.

    Serial on purpose, for the same reason the benchmark's timing suites are: a profile taken
    while every other core is busy is not comparable to one taken on an idle machine.
    """
    return [profile_run(spec) for spec in specs]
