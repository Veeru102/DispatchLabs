"""Benchmark time-dependent routing (Phase 4): forecasts, route quality, speed, dispatch.

Four parts, each on a *simulated* (synthetic) source and, where the data exists, a *recorded*
one (City of Chicago segment speeds, every spring-2023 Tuesday 15:00-19:00):

**Forecast error.** How well each forecast predicts a road group's travel time some minutes
ahead, on days it was not built from: the snapshot (conditions now, held), the profile (the
mean of training days), and the blend (now fading into the profile). The blend's fade time
is chosen on the training days alone, leaving one day out at a time.

**Route quality.** Trips planned with each forecast are driven in the day's actual traffic.
A planner with perfect foresight (the oracle) bounds them all: the benchmark fails unless the
oracle's prediction is exactly its realized arrival and no planner ever beats it.

**Speed.** Time-dependent A* (CH-Potentials) against time-dependent Dijkstra and a static
customizable-hierarchy query on the snapshot; installing a forecast; memory. Every A*
arrival must equal Dijkstra's, or the benchmark fails.

**Dispatch.** Whole runs planning legs with each forecast, driven in the same traffic.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from dispatch_sim.config import TrafficConfig
from dispatch_sim.geo.road import RoadGraph
from dispatch_sim.traffic import TrafficSchedule, synthetic_profile, synthetic_schedule, td
from dispatch_sim.travel import TrafficTravelModel

Log = Callable[[str], None]

PLANNERS = ("free-flow", "snapshot", "profile", "blend", "oracle")
#: Candidate fade times for the blend, minutes.
BLEND_MINUTES = (5.0, 10.0, 15.0, 30.0, 60.0, 120.0)
#: Forecast horizons reported, in epochs (of ten minutes).
HORIZONS = (1, 3, 6, 9)


@dataclass(frozen=True, slots=True)
class Profile:
    quality_graph: str
    speed_graphs: tuple[str, ...]
    city_seed: int
    train_seeds: tuple[int, ...]
    test_seeds: tuple[int, ...]
    hours: float
    start_hour: float
    departure_epochs: tuple[int, ...]
    local_trips: int
    long_trips: int
    speed_queries: int
    recording: str | None
    recorded_train: int
    dispatch_graph: str | None
    dispatch: tuple[int, float, float]  # dashers, orders per minute, minutes
    dispatch_seeds: tuple[int, ...]


PROFILES: dict[str, Profile] = {
    "full": Profile(
        quality_graph="chicago_metro",
        speed_graphs=("chicago_metro", "il_in_wi"),
        city_seed=7,
        train_seeds=tuple(range(1, 11)),
        test_seeds=(101, 102, 103),
        hours=4.0,
        start_hour=15.0,
        departure_epochs=(0, 2, 4, 6, 8, 10),
        local_trips=25,
        long_trips=10,
        speed_queries=300,
        recording="chicago_tuesdays_1500",
        recorded_train=8,
        dispatch_graph="chicago_metro",
        dispatch=(1500, 75.0, 60.0),
        dispatch_seeds=(1, 2, 3),
    ),
    "quick": Profile(
        quality_graph="madison",
        speed_graphs=("madison",),
        city_seed=7,
        train_seeds=(1, 2, 3, 4),
        test_seeds=(101,),
        hours=2.0,
        start_hour=16.0,
        departure_epochs=(0, 3),
        local_trips=8,
        long_trips=4,
        speed_queries=40,
        recording=None,
        recorded_train=0,
        dispatch_graph="madison",
        dispatch=(60, 3.0, 30.0),
        dispatch_seeds=(1,),
    ),
}


class BenchmarkMismatch(AssertionError):
    """An exactness guard failed: nothing measured on that run can be reported."""


# -- days, profiles and the blend's fade time ------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Source:
    """Training and test days of one traffic source, as group factors and schedules."""

    name: str
    simulated: bool
    train: np.ndarray  # (days, epochs, groups)
    train_seen: np.ndarray  # (days, groups)
    test: list[TrafficSchedule]
    test_seen: list[np.ndarray]
    profile: TrafficSchedule
    label: str


def _mean_profile(factors: np.ndarray, seen: np.ndarray) -> np.ndarray:
    w = seen[:, None, :].astype(np.float64)
    count = w.sum(axis=0)
    return np.where(count > 0, (factors * w).sum(axis=0) / np.maximum(count, 1), 1.0)


def _blend(now: np.ndarray, profile_now: np.ndarray, profile_then: np.ndarray, w: float) -> Any:
    return profile_then * (now / profile_now) ** w


def forecast_errors(
    day: np.ndarray, seen: np.ndarray, profile: np.ndarray, blend_s: float
) -> dict[str, dict[int, list[float]]]:
    """Per forecast and horizon, the absolute relative error of every (epoch, group)
    forecast on one day: |forecast / actual - 1|, over the groups that reported that day."""
    groups = np.flatnonzero(seen)  # recorded: group 0 (no segment) never reports
    out: dict[str, dict[int, list[float]]] = {k: {h: [] for h in HORIZONS} for k in PLANNERS[1:4]}
    epochs = day.shape[0]
    for h in HORIZONS:
        w = math.exp(-h * 600.0 / blend_s)
        for e in range(epochs - h):
            actual = day[e + h, groups]
            snap = day[e, groups]
            prof = profile[e + h, groups]
            blend = _blend(snap, profile[e, groups], prof, w)
            for name, guess in (("snapshot", snap), ("profile", prof), ("blend", blend)):
                out[name][h].extend(np.abs(guess / actual - 1).tolist())
    return out


def tune_blend(train: np.ndarray, seen: np.ndarray) -> tuple[float, dict[str, float]]:
    """The fade time (minutes) with the least blend error, leaving each training day out
    in turn and profiling the rest. Never looks at a test day."""
    scores: dict[str, float] = {}
    for minutes in BLEND_MINUTES:
        errors: list[float] = []
        for j in range(len(train)):
            rest = [i for i in range(len(train)) if i != j]
            profile = _mean_profile(train[rest], seen[rest])
            by_h = forecast_errors(train[j], seen[j], profile, minutes * 60)["blend"]
            errors.extend(float(np.mean(v)) for v in by_h.values() if v)
        scores[f"{minutes:g}"] = float(np.mean(errors))
    best = min(BLEND_MINUTES, key=lambda m: scores[f"{m:g}"])
    return best, scores


def synthetic_source(graph: RoadGraph, p: Profile) -> Source:
    common = {"duration_s": p.hours * 3600, "start_hour": p.start_hour}
    train = [
        synthetic_schedule(
            graph,
            seed=s,
            city_seed=p.city_seed,
            incidents_per_hour=0,
            closures_per_hour=0,
            **common,  # type: ignore[arg-type]
        )
        for s in p.train_seeds
    ]
    test = [
        synthetic_schedule(graph, seed=s, city_seed=p.city_seed, closures_per_hour=0, **common)  # type: ignore[arg-type]
        for s in p.test_seeds
    ]
    groups = train[0].factor.shape[1]
    return Source(
        name="synthetic",
        simulated=True,
        train=np.stack([d.factor for d in train]),
        train_seen=np.ones((len(train), groups), dtype=bool),
        test=test,
        test_seen=[np.ones(groups, dtype=bool) for _ in test],
        profile=synthetic_profile(
            graph,
            city_seed=p.city_seed,
            day_seeds=list(p.train_seeds),
            **common,  # type: ignore[arg-type]
        ),
        label=f"synthetic (simulated): city seed {p.city_seed}, {len(train)} training days, "
        f"{len(test)} test day{'s' if len(test) != 1 else ''}",
    )


def recorded_source(graph: RoadGraph, p: Profile) -> Source | None:
    from dispatch_sim.traffic.recorded import load_days

    if p.recording is None:
        return None
    try:
        days = load_days(p.recording, graph)
    except FileNotFoundError:
        return None
    train = list(range(p.recorded_train))
    test = list(range(p.recorded_train, len(days.dates)))
    return Source(
        name="recorded",
        simulated=False,
        train=days.factor[train],
        train_seen=days.seen[train],
        test=[days.day(i) for i in test],
        test_seen=[days.seen[i] for i in test],
        profile=days.profile(train),
        label=f"recorded (real): City of Chicago bus-GPS arterial speeds, Tuesdays "
        f"{days.report['local_start']}; trained on {days.dates[0]} to {days.dates[train[-1]]}, "
        f"tested on {days.dates[test[0]]} to {days.dates[test[-1]]}",
    )


def bench_forecasts(source: Source, log: Log) -> dict[str, Any]:
    minutes, scores = tune_blend(source.train, source.train_seen)
    log(f"  [{source.name}] blend fade {minutes:g} min (leave-one-day-out on training days)")
    profile = source.profile.factor
    pooled: dict[str, dict[int, list[float]]] = {
        k: {h: [] for h in HORIZONS} for k in PLANNERS[1:4]
    }
    for day, seen in zip(source.test, source.test_seen, strict=True):
        errs = forecast_errors(day.factor, seen, profile, minutes * 60)
        for k, by_h in errs.items():
            for h, v in by_h.items():
                pooled[k][h].extend(v)
    return {
        "blend_minutes": minutes,
        "tuning": scores,
        "mae_pct": {
            k: {str(h * 10): 100 * float(np.mean(v)) for h, v in by_h.items()}
            for k, by_h in pooled.items()
        },
    }


# -- route quality ---------------------------------------------------------------------------------


def _trips(
    graph: RoadGraph, rng: np.random.Generator, n: int, km: tuple[float, float], pool: np.ndarray
) -> list[tuple[int, int]]:
    lat, lon = graph.lat, graph.lon
    out: list[tuple[int, int]] = []
    while len(out) < n:
        s, t = (int(v) for v in rng.choice(pool, 2))
        d = math.hypot(
            (lat[s] - lat[t]) * 111.2, (lon[s] - lon[t]) * 111.2 * math.cos(math.radians(lat[s]))
        )
        if km[0] < d < km[1]:
            out.append((s, t))
    return out


def _metrics(
    schedule: TrafficSchedule,
    profile: TrafficSchedule,
    free: np.ndarray,
    now: float,
    blend_s: float,
) -> dict[str, td.TimeDependentMetric]:
    snap = td.snapshot(schedule, free, now)
    return {
        "free-flow": td.TimeDependentMetric(
            "free-flow", np.zeros(1, dtype=np.int64), free[None, :].astype(np.uint32), snap.closed
        ),
        "snapshot": snap,
        "profile": td.profiled(schedule, profile, free, now),
        "blend": td.blended(schedule, profile, free, now, blend_s),
        "oracle": td.oracle(schedule, free, now),
    }


def bench_quality(
    graph: RoadGraph, source: Source, blend_minutes: float, p: Profile, log: Log
) -> dict[str, Any]:
    """Each planner's routes, driven in the actual traffic, against the oracle's."""
    free = np.asarray(graph.free_flow)
    router = td.Router(graph)
    rng = np.random.default_rng(p.city_seed)
    if source.simulated:
        pool = np.arange(len(graph))
        classes = {"local": (1.0, 6.0, p.local_trips), "long": (0.0, 1e9, p.long_trips)}
    else:
        # Real data covers City arterials only: trips start and end on them.
        pool = np.unique(graph.arc_tails()[source.test[0].group > 0])
        classes = {"local": (2.0, 8.0, p.local_trips), "long": (10.0, 25.0, p.long_trips)}
    rows: list[dict[str, Any]] = []
    for day in source.test:
        travel = TrafficTravelModel(graph=graph, schedule=day)
        covered = day.group > 0
        for epoch in p.departure_epochs:
            now = float(day.starts[epoch])
            trips = [
                (s, t, kind)
                for kind, (lo, hi, n) in classes.items()
                for s, t in _trips(graph, rng, n, (lo, hi), pool)
            ]
            departs = now + rng.uniform(0, 600, len(trips))
            got: dict[str, list[tuple[int, int]]] = {}
            shares: list[float] = []  # of the oracle route's free-flow time on recorded roads
            for name, metric in _metrics(
                day, source.profile, free, now, blend_minutes * 60
            ).items():
                router.use(metric)
                got[name] = []
                for (s, t, _), when in zip(trips, departs.tolist(), strict=True):
                    predicted, arcs = router.route(s, t, td.to_cs(when))
                    got[name].append((predicted, round(travel.drive(arcs, when).until * td.CS)))
                    if name == "oracle":
                        total = max(1, int(free[arcs].astype(np.int64).sum()))
                        shares.append(int(free[arcs[covered[arcs]]].astype(np.int64).sum()) / total)
            for i, ((_, _, kind), when) in enumerate(zip(trips, departs.tolist(), strict=True)):
                depart = td.to_cs(when)
                best_pred, best = got["oracle"][i]
                if best_pred != best:
                    raise BenchmarkMismatch(f"oracle predicted {best_pred}, drove {best}")
                for name in PLANNERS:
                    predicted, actual = got[name][i]
                    if actual < best:
                        raise BenchmarkMismatch(f"{name} beat the oracle: {actual} < {best}")
                    rows.append(
                        {
                            "kind": kind,
                            "planner": name,
                            "minutes": (best - depart) / td.CS / 60,
                            "extra_pct": 100 * ((actual - depart) / (best - depart) - 1),
                            "eta_error_s": (predicted - actual) / td.CS,
                            "covered": shares[i],
                        }
                    )
        log(f"  [{source.name}] {day.label}: {len(rows)} planned trips so far")
    out: dict[str, Any] = {}
    for kind in classes:
        mine = [r for r in rows if r["kind"] == kind]
        oracle = [r for r in mine if r["planner"] == "oracle"]
        entry: dict[str, Any] = {
            "trips": len(oracle),
            "minutes_median": float(np.median([r["minutes"] for r in oracle])),
            "recorded_share_median": float(np.median([r["covered"] for r in oracle])),
        }
        for name in PLANNERS:
            sel = [r for r in mine if r["planner"] == name]
            extra = np.array([r["extra_pct"] for r in sel])
            err = np.array([r["eta_error_s"] for r in sel])
            entry[name] = {
                "optimal_share": float((extra < 1e-9).mean()),
                "extra_mean_pct": float(extra.mean()),
                "extra_p95_pct": float(np.percentile(extra, 95)),
                "extra_max_pct": float(extra.max()),
                "eta_mae_s": float(np.abs(err).mean()),
                "eta_p95_s": float(np.percentile(np.abs(err), 95)),
                "eta_bias_s": float(err.mean()),
            }
        out[kind] = entry
    return out


# -- speed -----------------------------------------------------------------------------------------


def _latency(ns: np.ndarray) -> dict[str, float]:
    us = np.asarray(ns, dtype=np.float64) / 1e3
    return {"p50_us": float(np.median(us)), "p95_us": float(np.percentile(us, 95))}


def bench_speed(name: str, p: Profile, log: Log) -> dict[str, Any]:
    graph = RoadGraph.for_city(name, metric="time")
    free = np.asarray(graph.free_flow)
    day = synthetic_schedule(
        graph,
        seed=p.test_seeds[0],
        city_seed=p.city_seed,
        closures_per_hour=0,
        duration_s=p.hours * 3600,
        start_hour=p.start_hour,
    )
    rng = np.random.default_rng(1)
    now = float(day.starts[p.departure_epochs[len(p.departure_epochs) // 2]])
    metric = td.oracle(day, free, now)
    router = td.Router(graph)
    router.use(metric)  # first install also builds the lower-bound hierarchy
    first_install = router.install_seconds
    installs = []
    for _ in range(3):
        router.metric = None
        router.use(metric)
        installs.append(router.install_seconds)
    graph.set_weights(day.weights(day.epoch_at(now), free))  # the snapshot, for the CCH baseline
    query = graph._native_query()
    pool = np.arange(len(graph))
    out: dict[str, Any] = {
        "graph": name,
        "junctions": len(graph),
        "routing_arcs": len(graph.routing.heads),
        "epochs": metric.epochs,
        "install_first_s": first_install,
        "install_s": float(np.median(installs)),
        "memory_mb": {
            "arc_times": metric.epochs * len(graph.routing.heads) * 4 / 2**20,
            "router_total": router.memory_bytes / 2**20,
        },
    }
    for kind, km in (("local", (1.0, 6.0)), ("long", (0.0, 1e9))):
        trips = _trips(graph, rng, p.speed_queries, km, pool)
        s = np.array([a for a, _ in trips])
        t = np.array([b for _, b in trips])
        departs = np.full(len(trips), td.to_cs(now)) + rng.integers(0, 60000, len(trips))
        a_arr, a_ns, a_settled = router.time_queries(s, t, departs, "astar")
        d_arr, d_ns, d_settled = router.time_queries(s, t, departs, "dijkstra")
        if not np.array_equal(a_arr, d_arr):
            raise BenchmarkMismatch(f"[{name}] A* and Dijkstra disagree on {kind} queries")
        _, c_ns = query.time_distances(s.astype(np.uint32), graph.target_nodes(t).astype(np.uint32))
        out[kind] = {
            "queries": len(trips),
            "td_astar": {**_latency(a_ns), "settled_p50": float(np.median(a_settled))},
            "td_dijkstra": {**_latency(d_ns), "settled_p50": float(np.median(d_settled))},
            "static_cch": _latency(np.asarray(c_ns)),
        }
        log(
            f"  [{name}] {kind}: A* {out[kind]['td_astar']['p50_us']:.0f} us, "
            f"Dijkstra {out[kind]['td_dijkstra']['p50_us']:.0f} us, "
            f"static CCH {out[kind]['static_cch']['p50_us']:.0f} us"
        )
    return out


# -- dispatch --------------------------------------------------------------------------------------


def bench_dispatch(
    p: Profile, sources: dict[str, Source], tuned: dict[str, float], log: Log
) -> list[dict[str, Any]]:
    from dispatch_sim.benchmark.routing.traffic import DispatchScenario, _config, run_dispatch

    if p.dispatch_graph is None or p.dispatch_graph not in RoadGraph.available():
        return []
    dashers, rate, minutes = p.dispatch
    scenario = DispatchScenario("td", p.dispatch_graph, dashers, rate, minutes)
    runs: list[dict[str, Any]] = []
    settings: list[tuple[str, int | str, dict[str, Any]]] = [
        (
            "synthetic",
            seed,
            {
                "city_seed": p.city_seed,
                "start_hour": p.start_hour,
                "profile_days": len(p.train_seeds),
            },
        )
        for seed in p.dispatch_seeds
    ]
    if "recorded" in sources and p.recording is not None:
        dates = [d.info["date"] for d in sources["recorded"].test]
        settings += [
            ("recorded", date, {"source": "recorded", "recording": p.recording, "day": date})
            for date in dates
        ]
    for source, key, extra in settings:
        for planning in ("live", "profile", "blend", "oracle"):
            traffic = TrafficConfig(
                planning=planning,
                blend_minutes=tuned[source],
                **extra,
            )
            seed = key if isinstance(key, int) else 1
            result = run_dispatch(_config(scenario, "hungarian_batch", seed, traffic))
            runs.append({"source": source, "day": key, "planning": planning, **result})
            # Without a reroute (closures are unforeseeable) the oracle is exact.
            exact = planning == "oracle" and result["reroutes"] == 0
            if exact and result["eta_max_s"] > 1e-6:
                raise BenchmarkMismatch("perfect foresight mispredicted a leg")
        log(f"  [dispatch] {source} {key}: done")
    return runs


def run(profile_name: str, log: Log) -> dict[str, Any]:
    p = PROFILES[profile_name]
    started = time.perf_counter()
    graph = RoadGraph.for_city(p.quality_graph, metric="time")
    sources = {"synthetic": synthetic_source(graph, p)}
    recorded = recorded_source(graph, p) if p.quality_graph == "chicago_metro" else None
    if recorded is not None:
        sources["recorded"] = recorded
    else:
        log("recorded days not prepared (scripts/prepare_chicago_days.py); real-data parts skipped")
    forecasts, quality, tuned = {}, {}, {}
    for name, source in sources.items():
        log(f"[forecasts] {name}")
        forecasts[name] = bench_forecasts(source, log)
        tuned[name] = forecasts[name]["blend_minutes"]
        log(f"[quality] {name}")
        quality[name] = bench_quality(graph, source, tuned[name], p, log)
    speed = []
    for name in p.speed_graphs:
        if name in RoadGraph.available():
            log(f"[speed] {name}")
            speed.append(bench_speed(name, p, log))
    log("[dispatch]")
    dispatch = bench_dispatch(p, sources, tuned, log)
    return {
        "profile": profile_name,
        "quality_graph": p.quality_graph,
        "sources": {k: {"label": s.label, "simulated": s.simulated} for k, s in sources.items()},
        "forecasts": forecasts,
        "quality": quality,
        "speed": speed,
        "dispatch": dispatch,
        "dispatch_scenario": {
            "graph": p.dispatch_graph,
            "dashers": p.dispatch[0],
            "orders_per_min": p.dispatch[1],
            "minutes": p.dispatch[2],
            "strategy": "hungarian_batch",
        },
        "bench_seconds": time.perf_counter() - started,
    }
