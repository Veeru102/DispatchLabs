"""Benchmark concurrent routing (Phase 5): many readers while traffic changes the metric.

Every query pins one published version of the metric and reports it. Two publication modes
are measured on the same workloads: a reader-writer lock (the writer customizes in place
while readers wait) and snapshot publication (the writer customizes a private copy and
swaps it in; readers never wait, at the cost of a second hierarchy in memory).

**Scaling.** Queries per second and latency from 1 to 11 reader threads, no writes.

**Under writes.** Readers run while a writer closes and reopens roads every few milliseconds
(partial re-customization), or replaces every weight (a traffic epoch) twice a second, or
back to back (no real feed is that fast: the saturation case). Reported: reader latency
(p50/p99/p99.9/max, and for the queries that overlapped a write), throughput, write cost and
*freshness*: how long from asking for a change until new queries see it.

**Time-dependent.** The same for leave-at queries on ``TDService`` while forecasts are
replaced, and the cost of an arrive-by query against a leave-at one.

Guarded: after each run a single-threaded reference service replays the same writes in
version order, and every concurrent answer must equal the reference's answer for the version
it reports (Dijkstra spot-checks the reference). A wrong answer fails the benchmark.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from statistics import median
from typing import Any

import numpy as np

from dispatch_sim.geo.road import RoadGraph, native
from dispatch_sim.geo.road.graph import CLOSED
from dispatch_sim.traffic import synthetic_schedule, td
from dispatch_sim.traffic.schedule import reverse_arcs

Log = Callable[[str], None]
MODES = ("lock", "snapshot")


@dataclass(frozen=True, slots=True)
class Profile:
    graphs: tuple[str, ...]
    readers: tuple[int, ...]
    seconds: float
    write_readers: tuple[int, ...]
    closure_interval_s: float
    epoch_interval_s: float
    pairs: int
    td_graph: str
    td_readers: tuple[int, ...]
    td_seconds: float
    install_interval_s: float
    td_checks: int
    arrive_by_queries: int


PROFILES: dict[str, Profile] = {
    "full": Profile(
        graphs=("chicago_metro", "il_in_wi"),
        readers=(1, 2, 4, 5, 8, 11),
        seconds=2.0,
        write_readers=(4, 10),
        closure_interval_s=0.02,
        epoch_interval_s=0.5,
        pairs=100_000,
        td_graph="chicago_metro",
        td_readers=(1, 2, 4, 5, 8, 11),
        td_seconds=3.0,
        install_interval_s=0.5,
        td_checks=40,
        arrive_by_queries=200,
    ),
    "quick": Profile(
        graphs=("madison",),
        readers=(1, 2),
        seconds=0.2,
        write_readers=(2,),
        closure_interval_s=0.005,
        epoch_interval_s=0.05,
        pairs=2000,
        td_graph="madison",
        td_readers=(1, 2),
        td_seconds=0.3,
        install_interval_s=0.05,
        td_checks=10,
        arrive_by_queries=20,
    ),
}


def corrected(ns: np.ndarray, interval: float) -> np.ndarray:
    """Latencies corrected for coordinated omission (as HdrHistogram does). A closed-loop
    reader held up for ``L`` sends nothing meanwhile, so a stall shows as one slow query;
    had queries kept arriving every ``interval``, the ones it skipped would have waited
    ``L - interval``, ``L - 2 interval``, ... Those are added."""
    ns = ns.astype(np.float64)
    k = np.maximum(np.floor(ns / interval).astype(np.int64) - 1, 0)
    total = int(k.sum())
    if total == 0:
        return ns
    owner = np.repeat(np.arange(len(ns)), k)
    step = np.arange(total) - np.repeat(np.cumsum(k) - k, k) + 1
    return np.concatenate([ns, ns[owner] - step * interval])


def _latency(ns: np.ndarray, interval: float | None = None) -> dict[str, float]:
    """Percentiles in microseconds; with ``interval`` (ns), also corrected for coordinated
    omission (``co_``)."""
    if len(ns) == 0:
        return {"queries": 0}
    us = ns.astype(np.float64) / 1e3
    out = {
        "queries": len(ns),
        "p50_us": float(np.percentile(us, 50)),
        "p99_us": float(np.percentile(us, 99)),
        "p999_us": float(np.percentile(us, 99.9)),
        "max_us": float(us.max()),
    }
    if interval is not None:
        co = corrected(ns, interval) / 1e3
        out["co_p99_us"] = float(np.percentile(co, 99))
        out["co_p999_us"] = float(np.percentile(co, 99.9))
        out["interval_us"] = interval / 1e3
    return out


# -- writes -----------------------------------------------------------------------------------

#: One write: ("update", routing arcs, their weights) or ("customize", every routing weight).
Op = tuple[str, np.ndarray, np.ndarray]


class Writer(threading.Thread):
    """Applies ``ops`` in a loop, ``interval`` apart, until stopped; logs which op made
    which version."""

    def __init__(self, apply: Callable[[Op], dict[str, Any]], ops: list[Op], interval: float):
        super().__init__(daemon=True)
        self.apply, self.ops, self.interval = apply, ops, interval
        self.stop = threading.Event()
        self.log: list[tuple[int, int, dict[str, Any]]] = []  # (version, op index, report)

    def run(self) -> None:
        i = 0
        while not self.stop.is_set():
            k = i % len(self.ops)
            report = self.apply(self.ops[k])
            self.log.append((int(report["version"]), k, report))
            i += 1
            if self.interval > 0:
                self.stop.wait(self.interval)


def _static_apply(service: Any) -> Callable[[Op], dict[str, Any]]:
    def apply(op: Op) -> dict[str, Any]:
        kind, arcs, weights = op
        if kind == "update":
            report: dict[str, Any] = service.update(arcs, weights)
        else:
            report = service.customize(weights)
        return report

    return apply


def _closures(graph: RoadGraph, free: np.ndarray, rng: np.random.Generator, k: int) -> list[Op]:
    """Close a road (both ways), then reopen it: ``k`` roads, so the metric stays near free
    flow and every version differs from the last."""
    routing = graph.routing
    ops: list[Op] = []
    for road in rng.choice(len(graph.free_flow), k, replace=False):
        roads = np.union1d([int(road)], reverse_arcs(graph, np.array([int(road)])))
        arcs = routing.routing_arcs_of(roads).astype(np.uint32)
        ops.append(("update", arcs, np.full(len(arcs), CLOSED, dtype=np.uint32)))
        ops.append(("update", arcs, free[arcs].copy()))
    return ops


def _epochs(graph: RoadGraph, rng: np.random.Generator, k: int) -> list[Op]:
    """``k`` traffic epochs: every road re-timed (closures included)."""
    free_roads = np.asarray(graph.free_flow)
    ops: list[Op] = []
    for _ in range(k):
        schedule = synthetic_schedule(
            graph, seed=int(rng.integers(2**31)), duration_s=1200, closures_per_hour=20
        )
        weights = graph.routing.weights(schedule.weights(1, free_roads))
        ops.append(
            (
                "customize",
                np.empty(0, dtype=np.uint32),
                np.ascontiguousarray(weights, dtype=np.uint32),
            )
        )
    return ops


def _open_graph(graph: RoadGraph, weights: np.ndarray) -> Any:
    routing = graph.routing
    keep = weights != CLOSED
    tails = np.repeat(np.arange(routing.nodes), np.diff(routing.indptr))[keep]
    indptr = np.zeros(routing.nodes + 1, dtype=np.int64)
    np.cumsum(np.bincount(tails, minlength=routing.nodes), out=indptr[1:])
    return native.native_graph(indptr, routing.heads[keep], weights[keep])


def _verify(
    graph: RoadGraph,
    order: np.ndarray,
    free: np.ndarray,
    ops: list[Op],
    log: list[tuple[int, int, dict[str, Any]]],
    records: dict[str, np.ndarray],
    starts: np.ndarray,
    goals: np.ndarray,
) -> dict[str, int]:
    """Replay the writes single-threaded; every answer must equal the replay's for its
    version. Returns how many answers and versions were checked."""
    dn = native.module()
    reference = dn.RoutingService(graph.native_graph(), order, free, "snapshot")
    weights = free.copy()
    by_version = {v: k for v, k, _ in log}
    versions = records["version"].astype(np.int64)
    order_ = np.argsort(versions, kind="stable")
    sorted_v = versions[order_]
    present = np.unique(sorted_v)
    spot = set(present[:3].tolist()) | {int(present[-1])}
    checked = 0
    for v in range(1, int(present[-1]) + 1):
        if v > 1:
            kind, arcs, w = ops[by_version[v]]
            report = reference.update(arcs, w) if kind == "update" else reference.customize(w)
            assert report["version"] == v
            if kind == "update":
                weights[arcs] = w
            else:
                weights = w.copy()
        lo, hi = np.searchsorted(sorted_v, [v, v + 1])
        if lo == hi:
            continue
        idx = order_[lo:hi]
        pairs = records["pair"][idx]
        want, got_v = reference.distances(starts[pairs], goals[pairs], 8)
        assert got_v == v
        wrong = np.flatnonzero(want != records["answer"][idx])
        if len(wrong):
            i = int(idx[wrong[0]])
            raise AssertionError(
                f"version {v}: pair {int(records['pair'][i])} answered "
                f"{int(records['answer'][i])}, the replay says {int(want[wrong[0]])}"
            )
        checked += len(idx)
        if v in spot:
            dijkstra = dn.Dijkstra(_open_graph(graph, weights))
            for j in idx[:2].tolist():
                p = int(records["pair"][j])
                d = dijkstra.distance(int(starts[p]), int(goals[p]))
                assert d == int(records["answer"][j]), (v, p, d)
    return {"answers": checked, "versions": len(present)}


def _overlapping(records: dict[str, np.ndarray], log: list[Any]) -> np.ndarray:
    """Which queries ran while a write was between being asked for and becoming visible."""
    if not log:
        return np.zeros(len(records["start_ns"]), dtype=bool)
    asked = np.array([r["asked_ns"] for _, _, r in log], dtype=np.int64)
    visible = np.array([r["visible_ns"] for _, _, r in log], dtype=np.int64)
    sort = np.argsort(asked)
    asked, visible = asked[sort], visible[sort]
    start = records["start_ns"].astype(np.int64)
    end = start + records["latency_ns"].astype(np.int64)
    i = np.searchsorted(visible, start, side="right")
    ok = i < len(asked)
    hit = np.zeros(len(start), dtype=bool)
    hit[ok] = asked[i[ok]] < end[ok]
    return hit


def _writes(log: list[tuple[int, int, dict[str, Any]]]) -> dict[str, Any]:
    if not log:
        return {"count": 0}
    reports = [r for _, _, r in log]
    fresh = np.array([(r["visible_ns"] - r["asked_ns"]) / 1e6 for r in reports])
    return {
        "count": len(reports),
        "wait_ms": 1e3 * median(r["wait_seconds"] for r in reports),
        "wait_max_ms": 1e3 * max(r["wait_seconds"] for r in reports),
        "apply_ms": 1e3 * median(r["apply_seconds"] for r in reports),
        "publish_ms": 1e3 * median(r["publish_seconds"] for r in reports),
        "fresh_p50_ms": float(np.percentile(fresh, 50)),
        "fresh_p99_ms": float(np.percentile(fresh, 99)),
        "fresh_max_ms": float(fresh.max()),
        "pinned_max": max(int(r["pinned_versions"]) for r in reports),
    }


def bench_static(name: str, profile: Profile, log: Log) -> dict[str, Any]:
    dn = native.module()
    graph = RoadGraph.for_city(name, metric="time")
    routing = graph.routing
    free = np.ascontiguousarray(routing.weights(np.asarray(graph.free_flow)), dtype=np.uint32)
    order = np.ascontiguousarray(graph.dissection_order(), dtype=np.uint32)
    topology = graph.native_graph()
    rng = np.random.default_rng(5)
    n = len(graph)
    starts = rng.integers(0, n, profile.pairs).astype(np.uint32)
    goals = graph.target_nodes(rng.integers(0, n, profile.pairs)).astype(np.uint32)
    out: dict[str, Any] = {"graph": name, "junctions": n, "routing_arcs": len(free)}
    log(f"[{name}] {n:,} junctions, {len(free):,} routing arcs")

    def service(mode: str) -> Any:
        return dn.RoutingService(topology, order, free, mode)

    out["memory_mb"] = {m: service(m).memory_bytes / 2**20 for m in MODES}

    # Scaling, no writes: one service per mode, kept warm across thread counts.
    services = {m: service(m) for m in MODES}
    base, _ = services["snapshot"].distances(starts, goals, 8)
    scaling: dict[str, list[dict[str, Any]]] = {m: [] for m in MODES}
    for readers in profile.readers:
        for mode in MODES:
            rec = services[mode].load(starts, goals, readers, profile.seconds, readers)
            assert np.array_equal(rec["answer"], base[rec["pair"]]), (mode, readers)
            row: dict[str, Any] = {"readers": readers, "qps": len(rec["answer"]) / profile.seconds}
            row.update(_latency(rec["latency_ns"]))
            scaling[mode].append(row)
            log(
                f"  {mode:8} {readers:2} readers: {row['qps']:,.0f} q/s, p99 {row['p99_us']:.1f} us"
            )
    out["scaling"] = scaling
    del services

    # Under writes.
    epochs = _epochs(graph, rng, 4)
    workloads = {
        "none": ([], 0.0),
        "closures": (_closures(graph, free, rng, 50), profile.closure_interval_s),
        "epochs": (epochs, profile.epoch_interval_s),
        "epochs back to back": (epochs, 0.0),
    }
    runs: list[dict[str, Any]] = []
    calm: dict[tuple[int, str], float] = {}  # median query time with no writes
    for scenario, (ops, interval) in workloads.items():
        for readers in profile.write_readers:
            for mode in MODES:
                svc = service(mode)
                writer = Writer(_static_apply(svc), ops, interval) if ops else None
                if writer is not None:
                    writer.start()
                rec = svc.load(starts, goals, readers, profile.seconds, 17 + readers)
                if writer is not None:
                    writer.stop.set()
                    writer.join()
                wlog = writer.log if writer is not None else []
                if scenario == "none":
                    calm[readers, mode] = float(np.median(rec["latency_ns"]))
                checked = _verify(graph, order, free, ops, wlog, rec, starts, goals)
                overlap = _overlapping(rec, wlog)
                run: dict[str, Any] = {
                    "scenario": scenario,
                    "readers": readers,
                    "mode": mode,
                    "qps": len(rec["answer"]) / profile.seconds,
                    "latency": _latency(rec["latency_ns"], calm[readers, mode]),
                    "during_writes": _latency(rec["latency_ns"][overlap]),
                    "writes": _writes(wlog),
                    "checked": checked,
                }
                runs.append(run)
                lat = run["latency"]
                log(
                    f"  {scenario:8} {mode:8} {readers:2} readers: {run['qps']:,.0f} q/s, "
                    f"p99 {lat['p99_us']:.1f} us, p99.9 {lat['p999_us']:.1f} us, "
                    f"max {lat['max_us'] / 1e3:.1f} ms, {run['writes']['count']} writes, "
                    f"{checked['answers']:,} answers checked"
                )
    out["writes"] = runs
    return out


# -- time-dependent ---------------------------------------------------------------------------


def bench_td(profile: Profile, log: Log) -> dict[str, Any]:
    dn = native.module()
    graph = RoadGraph.for_city(profile.td_graph, metric="time")
    free = np.asarray(graph.free_flow)
    order = np.ascontiguousarray(graph.dissection_order(), dtype=np.uint32)
    topology = graph.native_graph()
    hours = 2.0
    forecasts = []
    for seed in (11, 12, 13):
        day = synthetic_schedule(graph, seed=seed, city_seed=7, duration_s=hours * 3600)
        forecasts.append(td.routing_metric(graph, td.oracle(day, free, 0.0)))
    rng = np.random.default_rng(9)
    n, k = len(graph), max(2000, profile.td_checks * 50)
    starts = rng.integers(0, n, k).astype(np.uint32)
    goals = graph.target_nodes(rng.integers(0, n, k)).astype(np.uint32)
    departs = rng.integers(0, int(hours * 3600 * 100 * 0.75), k).astype(np.int64)
    out: dict[str, Any] = {"graph": profile.td_graph}
    log(f"[TD {profile.td_graph}]")

    def reference(f: int) -> Any:
        r = dn.TDRouter(topology)
        r.set_metric(*forecasts[f])
        return r

    refs = [reference(f) for f in range(len(forecasts))]

    def check(rec: dict[str, np.ndarray], forecast_of: dict[int, int]) -> int:
        """Sampled answers against Dijkstra on the forecast their version published."""
        picks = np.random.default_rng(3).choice(
            len(rec["answer"]), min(profile.td_checks, len(rec["answer"])), replace=False
        )
        for i in picks.tolist():
            p, v = int(rec["pair"][i]), int(rec["version"][i])
            want = refs[forecast_of[v]].dijkstra(int(starts[p]), int(goals[p]), int(departs[p]))
            assert want == int(rec["answer"][i]), (v, p, want, int(rec["answer"][i]))
        return len(picks)

    services = {m: dn.TDService(topology, order, m) for m in MODES}
    installs = {m: services[m].install(*forecasts[0]) for m in MODES}
    out["install_ms"] = {m: 1e3 * installs[m]["apply_seconds"] for m in MODES}
    out["memory_mb"] = {m: services[m].memory_bytes / 2**20 for m in MODES}
    scaling: dict[str, list[dict[str, Any]]] = {m: [] for m in MODES}
    for readers in profile.td_readers:
        for mode in MODES:
            rec = services[mode].load(
                starts, goals, departs, readers, profile.td_seconds, readers, True
            )
            checked = check(rec, {2: 0})
            row: dict[str, Any] = {
                "readers": readers,
                "qps": len(rec["answer"]) / profile.td_seconds,
            }
            row.update(_latency(rec["latency_ns"]))
            row["checked"] = checked
            scaling[mode].append(row)
            p99 = row["p99_us"] / 1e3
            log(f"  {mode:8} {readers:2} readers: {row['qps']:,.0f} q/s, p99 {p99:.2f} ms")
    out["scaling"] = scaling

    # Forecasts replaced while the most readers run.
    td_calm = {(row["readers"], m): 1e3 * row["p50_us"] for m in MODES for row in scaling[m]}
    readers = profile.td_readers[-1]
    replaced = []
    for mode in MODES:
        svc = dn.TDService(topology, order, mode)
        svc.install(*forecasts[0])
        forecast_of = {2: 0}

        def install(op: Op, svc: Any = svc) -> dict[str, Any]:
            f = int(op[1][0])
            report: dict[str, Any] = svc.install(*forecasts[f])
            return report

        ops: list[Op] = [("install", np.array([f]), np.empty(0)) for f in (1, 2, 0)]
        writer = Writer(install, ops, profile.install_interval_s)
        writer.start()
        rec = svc.load(starts, goals, departs, readers, profile.td_seconds, 5, True)
        writer.stop.set()
        writer.join()
        for v, i, _ in writer.log:
            forecast_of[v] = int(ops[i][1][0])
        overlap = _overlapping(rec, writer.log)
        installed: dict[str, Any] = {
            "mode": mode,
            "readers": readers,
            "qps": len(rec["answer"]) / profile.td_seconds,
            "latency": _latency(rec["latency_ns"], td_calm[readers, mode]),
            "during_writes": _latency(rec["latency_ns"][overlap]),
            "writes": _writes(writer.log),
            "versions_seen": len(np.unique(rec["version"])),
            "checked": check(rec, forecast_of),
        }
        replaced.append(installed)
        log(
            f"  installs {mode:8}: {installed['qps']:,.0f} q/s, p99.9 "
            f"{installed['latency']['p999_us'] / 1e3:.2f} ms, "
            f"{installed['writes']['count']} installs"
        )
    out["installs"] = replaced

    # Arrive-by against leave-at, one thread, A*: duality checked on every pair.
    svc = services["snapshot"]
    leave_s, arrive_s, leave_settled, arrive_settled = [], [], [], []
    for i in range(profile.arrive_by_queries):
        s, t, d = int(starts[i]), int(goals[i]), int(departs[i])
        t0 = time.perf_counter()
        arrival, _, _, settled = svc.leave_at(s, t, d, True)
        t1 = time.perf_counter()
        if arrival is None:
            continue
        leave, _, _, settled_back = svc.arrive_by(s, t, arrival, True)
        t2 = time.perf_counter()
        assert leave is not None and leave >= d, (s, t, d, arrival, leave)
        assert svc.leave_at(s, t, leave, True)[0] <= arrival
        leave_s.append(t1 - t0)
        arrive_s.append(t2 - t1)
        leave_settled.append(settled)
        arrive_settled.append(settled_back)
    out["arrive_by"] = {
        "queries": len(leave_s),
        "leave_at_ms": 1e3 * median(leave_s),
        "arrive_by_ms": 1e3 * median(arrive_s),
        "leave_at_settled": median(leave_settled),
        "arrive_by_settled": median(arrive_settled),
    }
    log(
        f"  leave at {out['arrive_by']['leave_at_ms']:.2f} ms, arrive by "
        f"{out['arrive_by']['arrive_by_ms']:.2f} ms (median, A*)"
    )
    return out


def cores() -> dict[str, int]:
    """Cores by kind: on Apple silicon, performance and efficiency cores differ in speed,
    which bends any thread-scaling curve once the fast ones are taken."""
    import os
    import subprocess
    import sys

    out = {"logical": os.cpu_count() or 0}
    if sys.platform == "darwin":
        for key, level in (("performance", 0), ("efficiency", 1)):
            try:
                value = subprocess.run(
                    ["sysctl", "-n", f"hw.perflevel{level}.physicalcpu"],
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout.strip()
                out[key] = int(value)
            except (OSError, subprocess.SubprocessError, ValueError):
                pass
    return out


def run(profile_name: str, log: Log) -> dict[str, Any]:
    if not native.available():
        raise RuntimeError("the concurrency benchmark needs the native routing core")
    profile = PROFILES[profile_name]
    missing = [g for g in {*profile.graphs, profile.td_graph} if g not in RoadGraph.available()]
    if missing:
        raise RuntimeError(f"missing graphs: {', '.join(sorted(missing))}")
    return {
        "profile": profile_name,
        "cores": cores(),
        "static": [bench_static(name, profile, log) for name in profile.graphs],
        "td": bench_td(profile, log),
    }
