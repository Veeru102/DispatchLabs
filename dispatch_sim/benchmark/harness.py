"""Running many scenarios and reducing them to numbers with error bars (spec M7).

The methodology spec §10.4 asks for is enforced here rather than left to the caller:

* **Every headline number is a mean over several seeds with its spread**, never a single
  run. One lucky scenario can make any strategy look good.
* **Strategies are compared on identical seeds.** Same seed means the same orders arriving
  at the same times at the same places, so a difference between two strategies is the
  strategy and nothing else. :func:`paired_comparison` exploits that by differencing per
  seed before averaging, which cancels the scenario-to-scenario variation that otherwise
  swamps the effect.
* **Ratios are computed per order, not on totals.** Strategies serve different numbers of
  orders, and a total lets one look better simply by doing less work.

Wall-clock measurements are kept out of the parallel path. Simulation results are pure
functions of their spec, so those runs can be spread across cores freely; a timing measured
while every other core is busy is not comparable to one measured on an idle machine, so
anything being timed runs serially.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass, field
from typing import Any

from dispatch_sim.api.presets import get_city
from dispatch_sim.config import AreaBounds, ScenarioConfig
from dispatch_sim.engine import SimulationEngine

#: Below this many runs, a process pool cannot pay for its own startup whatever they cost.
MIN_SPECS_FOR_A_POOL = 4

#: The city-sized box every benchmark scenario uses, so numbers are comparable across suites.
DEFAULT_BOUNDS = AreaBounds(min_lat=37.70, max_lat=37.82, min_lon=-122.52, max_lon=-122.36)


@dataclass(frozen=True, slots=True)
class RunSpec:
    """One simulation to run. Hashable, so results can be keyed and cached by it."""

    strategy: str
    seed: int
    num_dashers: int
    arrival_rate_per_min: float
    duration_minutes: float = 20.0
    batch_window_seconds: float = 5.0
    #: Which cell of which sweep this belongs to, for grouping in the report.
    suite: str = ""
    group: str = ""
    #: Defaults are the straight-line baseline, so every spec written before road mode
    #: existed still describes exactly the run it always did.
    travel_model: str = "haversine"
    world: str = "uniform_box"
    city: str | None = None
    demand: str = "uniform"

    def to_config(self, bounds: AreaBounds | None = None) -> ScenarioConfig:
        if bounds is None:
            bounds = get_city(self.city).bounds if self.city else DEFAULT_BOUNDS
        return ScenarioConfig(
            seed=self.seed,
            duration_minutes=self.duration_minutes,
            area_bounds=bounds,
            num_dashers=self.num_dashers,
            arrival_rate_per_min=self.arrival_rate_per_min,
            strategy=self.strategy,  # type: ignore[arg-type]
            batch_window_seconds=self.batch_window_seconds,
            travel_model=self.travel_model,  # type: ignore[arg-type]
            world=self.world,  # type: ignore[arg-type]
            city=self.city,
            demand=self.demand,  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class RunRecord:
    """What one run produced: its spec, plus every metric the report might want."""

    spec: RunSpec
    metrics: dict[str, float] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        return {**asdict(self.spec), **self.metrics}


def run_one(spec: RunSpec) -> RunRecord:
    """Run one scenario and flatten it into comparable per-order metrics."""
    started = time.perf_counter()
    engine = SimulationEngine.from_config(spec.to_config())
    result = engine.run()
    wall = time.perf_counter() - started

    summary = result.summary
    assert summary is not None, "benchmark runs always configure a strategy"
    stats, metrics = result.stats, result.stats["metrics"]
    assigned = max(summary.total_assigned, 1)
    delivered = max(metrics["total_delivered"], 1)
    batching = stats.get("batching") or {}
    strategy = engine.strategy

    return RunRecord(
        spec=spec,
        metrics={
            "total_orders": float(summary.total_orders),
            "total_assigned": float(summary.total_assigned),
            "unassigned": float(summary.unassigned_count),
            "fulfillment_rate": summary.total_assigned / max(summary.total_orders, 1),
            "delivered": float(metrics["total_delivered"]),
            # Assignment quality. Per order, because runs serve different numbers of them.
            "deadhead_per_order": metrics["total_deadhead"] / assigned,
            "distance_per_completed_order": metrics["distance_per_completed_order"],
            "fleet_distance_per_delivery": metrics["total_fleet_distance"] / delivered,
            # Trips: what batching is meant to reduce.
            "trips": float(metrics["total_trips"]),
            "trips_per_order": metrics["total_trips"] / assigned,
            "orders_per_trip": metrics["avg_orders_per_trip"],
            "shared_trips": float(metrics["shared_trips"]),
            # Delay, in simulated seconds — distinct from the compute cost below.
            "avg_assignment_latency_s": summary.avg_assignment_latency,
            "p95_assignment_latency_s": summary.p95_assignment_latency,
            "avg_fulfillment_time_s": metrics["avg_fulfillment_time"],
            "p95_fulfillment_time_s": metrics["p95_fulfillment_time"],
            "utilization": summary.avg_dasher_utilization,
            "throughput_per_min": summary.throughput_per_min,
            # Compute cost. Candidate counts are deterministic; wall time is not, and is
            # only meaningful from a serial run.
            "candidates_per_assignment": stats["candidates_scanned"] / assigned,
            "wall_seconds": wall,
            "solve_seconds": float(getattr(strategy, "solve_seconds", 0.0)),
            "avg_batch_size": float(batching.get("avg_batch_size", 0.0)),
            "windows_closed": float(batching.get("windows_closed", 0.0)),
        },
    )


def run_many(
    specs: Sequence[RunSpec], *, workers: int | None = None, parallel: bool = True
) -> list[RunRecord]:
    """Run every spec, returning records in the order the specs were given.

    Results are ordered by input rather than by completion, so a report built from them is
    identical whether or not the runs were parallelised.
    """
    # Starting a process pool costs several seconds — every worker re-imports the package —
    # so it only pays on a substantial workload. The caller decides, because the caller knows
    # the size: an earlier version tried to infer it by timing the first spec, which guessed
    # badly whenever the cheapest configurations happened to come first, as they do in these
    # suites. A predictable rule beats a clever one when being wrong costs minutes.
    if not specs:
        return []
    if not parallel or workers == 1 or len(specs) <= MIN_SPECS_FOR_A_POOL:
        return [run_one(spec) for spec in specs]
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(run_one, specs))
    except BrokenProcessPool:
        # Spawn-based start methods need an importable ``__main__``, which a REPL or a
        # piped script does not have. Falling back keeps the benchmark usable there, and
        # hides nothing: a genuine crash in a worker reappears on the serial path.
        return [run_one(spec) for spec in specs]


# -- reduction -------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Aggregate:
    """A metric summarised over seeds: what gets quoted, always with its spread."""

    n: int
    mean: float
    stdev: float
    minimum: float
    maximum: float

    def __str__(self) -> str:
        return f"{self.mean:.1f} ± {self.stdev:.1f}"

    def format(self, places: int = 1, scale: float = 1.0) -> str:
        return f"{self.mean * scale:.{places}f} ± {self.stdev * scale:.{places}f}"

    def to_record(self) -> dict[str, float | int]:
        return {
            "n": self.n,
            "mean": self.mean,
            "stdev": self.stdev,
            "min": self.minimum,
            "max": self.maximum,
        }


def aggregate(values: Iterable[float]) -> Aggregate:
    data = list(values)
    if not data:
        return Aggregate(n=0, mean=0.0, stdev=0.0, minimum=0.0, maximum=0.0)
    return Aggregate(
        n=len(data),
        mean=statistics.fmean(data),
        # One sample has no spread to report; saying 0.0 is honest, guessing is not.
        stdev=statistics.stdev(data) if len(data) > 1 else 0.0,
        minimum=min(data),
        maximum=max(data),
    )


@dataclass(frozen=True, slots=True)
class PairedComparison:
    """One strategy against another on the *same* seeds (spec Flow D)."""

    metric: str
    baseline: str
    candidate: str
    seeds: tuple[int, ...]
    baseline_mean: float
    candidate_mean: float
    #: Per-seed percentage change, summarised. Differencing within a seed first removes the
    #: scenario-to-scenario variation, which is usually far larger than the effect.
    percent_change: Aggregate
    #: Seeds where the candidate improved (reduced) the metric.
    wins: int

    @property
    def improvement_percent(self) -> float:
        """Positive means the candidate reduced the metric."""
        return -self.percent_change.mean

    @property
    def is_consistent(self) -> bool:
        """True when every seed moved the same way — the claim is not one lucky run."""
        return self.wins in (0, len(self.seeds))


def paired_comparison(
    records: Sequence[RunRecord], metric: str, baseline: str, candidate: str
) -> PairedComparison:
    """Compare two strategies seed by seed on ``metric`` (lower is better)."""
    by_strategy: dict[str, dict[int, float]] = {}
    for record in records:
        by_strategy.setdefault(record.spec.strategy, {})[record.spec.seed] = record.metrics[metric]
    base, cand = by_strategy.get(baseline, {}), by_strategy.get(candidate, {})
    seeds = tuple(sorted(set(base) & set(cand)))
    if not seeds:
        raise ValueError(f"no shared seeds between {baseline!r} and {candidate!r} for {metric!r}")

    changes = []
    wins = 0
    for seed in seeds:
        before, after = base[seed], cand[seed]
        if before == 0:
            continue
        changes.append(100.0 * (after - before) / before)
        wins += after < before
    return PairedComparison(
        metric=metric,
        baseline=baseline,
        candidate=candidate,
        seeds=seeds,
        baseline_mean=statistics.fmean(base[s] for s in seeds),
        candidate_mean=statistics.fmean(cand[s] for s in seeds),
        percent_change=aggregate(changes),
        wins=wins,
    )
