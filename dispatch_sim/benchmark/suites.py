"""The sweeps that produce each claim in spec §16's evidence table.

One suite per question, because the questions need different experiments:

``lookup``      Wall-clock cost of finding a dasher, naive scan versus H3 index, swept over
                pool size. Measured as a microbenchmark of the matching call itself — the
                claim is about lookup latency, so timing a whole simulation around it would
                bury the signal in event-loop overhead.
``scaling``     The same comparison end to end, confirming the microbenchmark's result
                survives in a full run.
``strategies``  All four strategies on identical seeds at two load levels: assignment
                quality, trip counts and delay.
``load``        Arrival rate swept upward, for throughput and the p95 latency at which the
                system stops keeping up.

Sizes come from a :class:`Profile` so the whole thing can run small in tests and full for
the real report without the suite definitions forking.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Any, ClassVar

from dispatch_sim.benchmark.harness import (
    DEFAULT_BOUNDS,
    Aggregate,
    RunRecord,
    RunSpec,
    aggregate,
    run_many,
)
from dispatch_sim.dashers import DasherPool, spawn_dashers
from dispatch_sim.geo.h3_index import H3GeoIndex
from dispatch_sim.matching import build_strategy
from dispatch_sim.models import Location, Order
from dispatch_sim.presets import LOAD_PRESETS, REFERENCE_DASHERS, get_load

ALL_STRATEGIES = ("naive", "h3_greedy", "hungarian_batch", "batched")
#: The strategy sweep runs one cell per load preset, so the regimes the report names are
#: the measured ones in ``docs/presets.md`` and the ones the UI offers — not a separate set.
LOAD_GROUPS: tuple[tuple[str, float], ...] = tuple(
    (p.id, p.arrival_rate_per_min) for p in LOAD_PRESETS
)
LIGHT_RATE = get_load("light").arrival_rate_per_min
LOADED_RATE = get_load("loaded").arrival_rate_per_min


@dataclass(frozen=True, slots=True)
class Profile:
    """How big to run. ``full`` is the report; ``quick`` is the same shape, smaller."""

    name: str
    seeds: tuple[int, ...]
    lookup_sizes: tuple[int, ...]
    lookup_queries: int
    lookup_trials: int
    scaling_sizes: tuple[int, ...]
    scaling_seeds: tuple[int, ...]
    scaling_minutes: float
    duration_minutes: float
    load_rates: tuple[float, ...]
    load_seeds: tuple[int, ...]
    num_dashers: int = REFERENCE_DASHERS
    #: The road sweep: fleet sizes and seeds for the paired straight-line vs road runs.
    #: Deliberately capped well below the scaling sweep's 10,000 — a road run is roughly
    #: 100x the cost of a straight-line one, and the claim it supports is about *what*
    #: straight-line distance gets wrong, not about how far the index scales.
    road_sizes: tuple[int, ...] = (100, 300, 1_000)
    road_seeds: tuple[int, ...] = (101, 102, 103)
    road_minutes: float = 15.0
    road_rate: float = 20.0
    #: Whether the simulation suites are worth spreading across cores. The small profile is
    #: measured in seconds, and starting a pool for it takes longer than running it.
    parallel: bool = True


FULL = Profile(
    name="full",
    # Ten seeds: the upper end of spec §10.4's 5-10, since the runs are cheap.
    seeds=tuple(range(101, 111)),
    lookup_sizes=(100, 300, 1_000, 3_000, 10_000),
    lookup_queries=200,
    lookup_trials=5,
    scaling_sizes=(100, 1_000, 10_000),
    scaling_seeds=tuple(range(101, 106)),
    scaling_minutes=10.0,
    duration_minutes=20.0,
    load_rates=(10.0, 20.0, 40.0, 80.0, 160.0),
    load_seeds=tuple(range(101, 106)),
    road_sizes=(100, 300, 1_000, 2_000),
    road_seeds=tuple(range(101, 106)),
)

QUICK = Profile(
    name="quick",
    seeds=(101, 102, 103),
    lookup_sizes=(100, 1_000),
    lookup_queries=25,
    lookup_trials=2,
    scaling_sizes=(100, 1_000),
    scaling_seeds=(101,),
    scaling_minutes=3.0,
    duration_minutes=5.0,
    load_rates=(10.0, 40.0),
    load_seeds=(101, 102),
    road_sizes=(100, 300),
    road_seeds=(101,),
    road_minutes=4.0,
    parallel=False,
)

PROFILES = {FULL.name: FULL, QUICK.name: QUICK}


# -- lookup microbenchmark ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LookupMeasurement:
    """Cost of one matching decision against a pool of a given size."""

    strategy: str
    num_dashers: int
    microseconds: Aggregate
    candidates_per_query: float

    def to_record(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "num_dashers": self.num_dashers,
            "microseconds": self.microseconds.to_record(),
            "candidates_per_query": self.candidates_per_query,
        }


def measure_lookup(
    strategy_name: str, num_dashers: int, queries: int, trials: int
) -> LookupMeasurement:
    """Time ``queries`` matching decisions against ``num_dashers`` idle dashers.

    Every trial re-draws the layout from its own seed, so the figure is not an artefact of
    one arrangement of dashers. The pool is left entirely idle: that is the worst case for
    the naive scan and the fairest one for the index, since neither gets to skip anybody.
    """
    per_trial: list[float] = []
    candidates = 0.0
    for trial in range(trials):
        rng = random.Random(9_000 + trial)
        dashers = spawn_dashers(num_dashers, DEFAULT_BOUNDS, rng)
        pool = DasherPool(dashers)
        index = H3GeoIndex.for_scenario(DEFAULT_BOUNDS, num_dashers)
        for dasher in dashers:
            index.index_dasher(dasher)
        orders = [
            Order(
                id=f"o{i}",
                created_at=0.0,
                pickup_location=Location(
                    rng.uniform(DEFAULT_BOUNDS.min_lat, DEFAULT_BOUNDS.max_lat),
                    rng.uniform(DEFAULT_BOUNDS.min_lon, DEFAULT_BOUNDS.max_lon),
                ),
                dropoff_location=Location(37.80, -122.40),
            )
            for i in range(queries)
        ]
        strategy = build_strategy(strategy_name)
        geo = index if strategy.requires_geo else None

        started = time.perf_counter()
        for order in orders:
            strategy.assign([order], pool, geo, now=0.0)
        elapsed = time.perf_counter() - started

        per_trial.append(1e6 * elapsed / queries)
        candidates = strategy.candidates_scanned / queries
    return LookupMeasurement(
        strategy=strategy_name,
        num_dashers=num_dashers,
        microseconds=aggregate(per_trial),
        candidates_per_query=candidates,
    )


def run_lookup_suite(profile: Profile) -> list[LookupMeasurement]:
    """Serial on purpose: these are wall-clock numbers, and contention would distort them."""
    return [
        measure_lookup(strategy, size, profile.lookup_queries, profile.lookup_trials)
        for size in profile.lookup_sizes
        for strategy in ("naive", "h3_greedy")
    ]


# -- simulation suites ---------------------------------------------------------------------------


def scaling_specs(profile: Profile) -> list[RunSpec]:
    return [
        RunSpec(
            strategy=strategy,
            seed=seed,
            num_dashers=size,
            arrival_rate_per_min=20.0,
            duration_minutes=profile.scaling_minutes,
            suite="scaling",
            group=str(size),
        )
        for size in profile.scaling_sizes
        for strategy in ("naive", "h3_greedy")
        for seed in profile.scaling_seeds
    ]


def strategy_specs(profile: Profile, demand: str = "uniform") -> list[RunSpec]:
    """One cell per load preset and strategy. ``demand`` selects the workload; every other
    field is identical, so the clustered sweep is paired with the uniform one seed for seed."""
    return [
        RunSpec(
            strategy=strategy,
            seed=seed,
            num_dashers=profile.num_dashers,
            arrival_rate_per_min=rate,
            duration_minutes=profile.duration_minutes,
            suite="strategies" if demand == "uniform" else "clustered",
            group=label,
            demand=demand,
        )
        for label, rate in LOAD_GROUPS
        for strategy in ALL_STRATEGIES
        for seed in profile.seeds
    ]


def load_specs(profile: Profile, demand: str = "uniform") -> list[RunSpec]:
    return [
        RunSpec(
            strategy=strategy,
            seed=seed,
            num_dashers=profile.num_dashers,
            arrival_rate_per_min=rate,
            duration_minutes=profile.duration_minutes,
            suite="load" if demand == "uniform" else "clustered_load",
            group=f"{rate:g}",
            demand=demand,
        )
        for rate in profile.load_rates
        for strategy in ALL_STRATEGIES
        for seed in profile.load_seeds
    ]


#: The one city with a committed road graph. Other presets run straight-line only.
ROAD_CITY = "madison"


#: How many of the road sizes also get a clustered-demand arm. Road runs are the expensive
#: ones, and the question clustering asks of road travel — does circuity change when demand
#: concentrates — is answered at the small sizes.
ROAD_CLUSTERED_SIZES = 2


def road_specs(profile: Profile) -> list[RunSpec]:
    """Straight-line and road travel on *identical* geography, for each size and seed.

    Both arms use the road world, so dashers and orders sit on the same junctions in both.
    Only the cost of moving between them differs, which is the whole point: any difference
    in the numbers is the travel model and nothing else. Skipped entirely when the graph is
    not built, so the benchmark still runs from a checkout without the artifact.
    """
    from dispatch_sim.geo.road import RoadGraph

    if ROAD_CITY not in RoadGraph.available():
        return []
    clustered_sizes = profile.road_sizes[:ROAD_CLUSTERED_SIZES]
    return [
        RunSpec(
            strategy="h3_greedy",
            seed=seed,
            num_dashers=size,
            arrival_rate_per_min=profile.road_rate,
            duration_minutes=profile.road_minutes,
            suite="road",
            group=f"{size}",
            travel_model=travel,
            world="road",
            city=ROAD_CITY,
            demand=demand,
        )
        for demand in ("uniform", "clustered")
        for size in (profile.road_sizes if demand == "uniform" else clustered_sizes)
        for travel in ("haversine", "road")
        for seed in profile.road_seeds
    ]


@dataclass(slots=True)
class BenchmarkResults:
    """Everything one benchmark invocation produced."""

    profile: str
    lookup: list[LookupMeasurement] = field(default_factory=list)
    scaling: list[RunRecord] = field(default_factory=list)
    strategies: list[RunRecord] = field(default_factory=list)
    load: list[RunRecord] = field(default_factory=list)
    road: list[RunRecord] = field(default_factory=list)
    #: The strategy and load sweeps again, on clustered demand, so every conclusion drawn
    #: from the uniform sweeps can be checked against a more realistic workload.
    clustered: list[RunRecord] = field(default_factory=list)
    clustered_load: list[RunRecord] = field(default_factory=list)
    wall_seconds: float = 0.0

    SUITES: ClassVar[tuple[str, ...]] = (
        "scaling",
        "strategies",
        "load",
        "road",
        "clustered",
        "clustered_load",
    )

    @property
    def total_runs(self) -> int:
        return sum(len(getattr(self, suite)) for suite in self.SUITES)

    def to_record(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "wall_seconds": self.wall_seconds,
            "total_runs": self.total_runs,
            "lookup": [m.to_record() for m in self.lookup],
            "scaling": [r.to_record() for r in self.scaling],
            "strategies": [r.to_record() for r in self.strategies],
            "load": [r.to_record() for r in self.load],
            "road": [r.to_record() for r in self.road],
            "clustered": [r.to_record() for r in self.clustered],
            "clustered_load": [r.to_record() for r in self.clustered_load],
        }


def run_all(
    profile: Profile, *, workers: int | None = None, parallel: bool = True
) -> BenchmarkResults:
    """Run every suite. Timed suites stay serial; simulated-metric suites parallelise."""
    started = time.perf_counter()
    results = BenchmarkResults(profile=profile.name)
    results.lookup = run_lookup_suite(profile)
    # Wall-clock is the point of the scaling sweep too, so it also runs serially.
    results.scaling = run_many(scaling_specs(profile), parallel=False)
    spread = parallel and profile.parallel
    results.strategies = run_many(strategy_specs(profile), workers=workers, parallel=spread)
    results.load = run_many(load_specs(profile), workers=workers, parallel=spread)
    results.road = run_many(road_specs(profile), workers=workers, parallel=spread)
    results.clustered = run_many(
        strategy_specs(profile, "clustered"), workers=workers, parallel=spread
    )
    results.clustered_load = run_many(
        load_specs(profile, "clustered"), workers=workers, parallel=spread
    )
    results.wall_seconds = time.perf_counter() - started
    return results
