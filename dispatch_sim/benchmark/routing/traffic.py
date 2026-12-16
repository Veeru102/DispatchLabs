"""Benchmark routing and dispatch under changing traffic (Phase 3).

Two parts, both guarded: a number is only reported once the answers behind it agree.

**Routing.** On each graph: preprocessing for our customizable hierarchy (nested-dissection
order, chordal structure, customization) against RoutingKit's CCH and a static contraction
hierarchy built from scratch; then metric updates of increasing reach, from one closed road
to a whole traffic epoch, each applied to both CCHs, while a static hierarchy would be
rebuilt; then query latency after an update, for both CCHs, a rebuilt static hierarchy and
Dijkstra. After every update the two CCHs must give identical distances on sampled pairs,
and Dijkstra must agree with them, or the benchmark fails.

**Dispatch.** Whole runs under traffic on the metro graph: planning with live traffic against
planning with free-flow times, each driven in the same actual traffic, under a seeded
*synthetic* schedule and a *recorded* one (real City of Chicago segment speeds). A run under
free-flow traffic must predict every arrival exactly, or the benchmark fails.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from statistics import median
from typing import Any

import numpy as np

from dispatch_sim.config import ScenarioConfig, TrafficConfig
from dispatch_sim.geo.road import RoadGraph, native
from dispatch_sim.geo.road.graph import CLOSED
from dispatch_sim.traffic import synthetic_schedule
from dispatch_sim.traffic.schedule import reverse_arcs

Log = Callable[[str], None]


@dataclass(frozen=True, slots=True)
class DispatchScenario:
    name: str
    graph: str
    dashers: int
    orders_per_min: float
    minutes: float
    demand: str = "local"
    strategies: tuple[str, ...] = ("h3_greedy", "hungarian_batch", "batched")


@dataclass(frozen=True, slots=True)
class Profile:
    graphs: tuple[str, ...]
    query_pairs: int
    dijkstra_pairs: int
    repeats: int
    crossover: tuple[int, ...]
    dispatch: tuple[DispatchScenario, ...]
    seeds: tuple[int, ...]
    recording: str | None


PROFILES: dict[str, Profile] = {
    "full": Profile(
        graphs=("chicago_metro", "il_in_wi"),
        query_pairs=2000,
        dijkstra_pairs=40,
        repeats=5,
        crossover=(10, 100, 300, 1000, 3000, 10000),
        dispatch=(DispatchScenario("metro-evening", "chicago_metro", 3000, 150.0, 60.0),),
        seeds=(1, 2, 3),
        recording="chicago_2023-05-16_1700",
    ),
    "quick": Profile(
        graphs=("madison",),
        query_pairs=200,
        dijkstra_pairs=20,
        repeats=2,
        crossover=(10, 100),
        dispatch=(
            DispatchScenario(
                "madison", "madison", 80, 5.0, 30.0, demand="uniform", strategies=("batched",)
            ),
        ),
        seeds=(1,),
        recording=None,
    ),
}


class BenchmarkMismatch(AssertionError):
    """Two engines disagreed: nothing measured on that update can be reported."""


def _seconds(fn: Callable[[], Any]) -> tuple[float, Any]:
    started = time.perf_counter()
    out = fn()
    return time.perf_counter() - started, out


# -- routing ------------------------------------------------------------------------------------


def _updates(graph: RoadGraph, rng: np.random.Generator, repeats: int) -> dict[str, list[Any]]:
    """Metric changes of increasing reach: (arcs, new weights) pairs, ``repeats`` of each."""
    free = np.asarray(graph.free_flow)
    heads, offsets = graph.arc_heads(), graph.arc_offsets()
    m = len(free)
    kinds: dict[str, list[Any]] = {}

    def closure() -> tuple[np.ndarray, np.ndarray]:
        arc = np.array([int(rng.integers(m))], dtype=np.int64)
        arcs = np.union1d(arc, reverse_arcs(graph, arc))
        return arcs, np.full(len(arcs), CLOSED, dtype=np.uint32)

    def incident() -> tuple[np.ndarray, np.ndarray]:
        centre = int(rng.integers(len(graph)))
        seen = {centre}
        frontier = {centre}
        for _hop in range(2):
            nxt = {int(w) for v in frontier for w in heads[offsets[v] : offsets[v + 1]]}
            frontier = nxt - seen
            seen |= nxt
        arcs = np.array(
            [
                a
                for v in sorted(seen)
                for a in range(int(offsets[v]), int(offsets[v + 1]))
                if int(heads[a]) in seen
            ],
            dtype=np.int64,
        )
        return arcs, (free[arcs] * 4).astype(np.uint32)

    def scattered(k: int) -> Callable[[], tuple[np.ndarray, np.ndarray]]:
        def make() -> tuple[np.ndarray, np.ndarray]:
            arcs = np.sort(rng.choice(m, min(k, m), replace=False))
            return arcs, (free[arcs] * rng.uniform(1.2, 2.5, len(arcs))).astype(np.uint32)

        return make

    def epoch() -> tuple[np.ndarray, np.ndarray]:
        schedule = synthetic_schedule(
            graph,
            seed=int(rng.integers(2**31)),
            duration_s=1200,
            incidents_per_hour=0,
            closures_per_hour=0,
        )
        return np.arange(m, dtype=np.int64), schedule.weights(1, free)

    makers = {
        "one road closed (both ways)": closure,
        "incident: every road within 2 hops, 4x slower": incident,
        "100 scattered roads slower": scattered(100),
        "1,000 scattered roads slower": scattered(1000),
        "traffic epoch: every road re-timed": epoch,
    }
    for name, make in makers.items():
        kinds[name] = [make() for _ in range(repeats)]
    return kinds


def routingkit() -> Any:
    """RoutingKit's bindings, built only when RoutingKit was fetched (fetch_routingkit.sh)."""
    try:
        from dispatch_native import _routingkit
    except ImportError:
        return None
    return _routingkit


def bench_routing(name: str, profile: Profile, log: Log) -> dict[str, Any]:
    dn = native.module()
    graph = RoadGraph.for_city(name, metric="time")
    routing = graph.routing
    # Changes are made to roads (original arcs); the engines search the routing graph,
    # where a road at a restricted junction can be several arcs.
    free_roads = np.asarray(graph.free_flow)
    free = np.ascontiguousarray(routing.weights(free_roads), dtype=np.uint32)
    topology = graph.native_graph()
    n, m = len(graph), len(free_roads)
    lat, lon = graph.routing_coordinates()

    def to_routing(arcs: np.ndarray, weights: np.ndarray) -> tuple[Any, Any, Any]:
        roads = free_roads.copy()
        roads[arcs] = weights
        metric = np.ascontiguousarray(routing.weights(roads), dtype=np.uint32)
        routed = routing.routing_arcs_of(arcs).astype(np.uint32)
        return routed, metric[routed], metric

    rng = np.random.default_rng(7)
    out: dict[str, Any] = {"graph": name, "junctions": n, "arcs": m}
    log(f"[{name}] {n:,} junctions, {m:,} arcs")

    # Preprocessing.
    x = lon * np.cos(np.radians(float(np.mean(lat))))
    order_s, (order, nd) = _seconds(
        lambda: dn.nested_dissection_order(topology, x.astype(np.float64), lat.astype(np.float64))
    )
    order = np.asarray(order, dtype=np.uint32)
    structure_s, cch = _seconds(lambda: dn.CustomizableCH(topology, order))
    customize = []
    for _ in range(profile.repeats):
        cch.customize(free)
        customize.append(cch.last["seconds"])
    rk = routingkit()
    rk_order_s, (rk_order, _) = _seconds(
        lambda: rk.inertial_flow_order(topology, lat.astype(np.float32), lon.astype(np.float32))
    )
    rk_structure_s, rkcch = _seconds(lambda: rk.RoutingKitCCH(topology, np.asarray(rk_order)))
    rk_customize = [rkcch.customize(free) for _ in range(profile.repeats)]
    ch_s, static = _seconds(lambda: dn.ContractionHierarchy.build(topology))
    out["preprocessing"] = {
        "ours": {
            "order_s": order_s,
            "structure_s": structure_s,
            "customize_ms": 1e3 * median(customize),
            "arcs": cch.arc_count,
            "triangles": cch.triangle_count,
            "memory_mb": cch.memory_bytes / 2**20,
            "top_separator": nd.get("top_separator"),
        },
        "routingkit": {
            "order_s": rk_order_s,
            "structure_s": rk_structure_s,
            "customize_ms": 1e3 * median(rk_customize),
            "arcs": rkcch.arc_count,
        },
        "static_ch": {"build_s": ch_s, "memory_mb": static.memory_bytes / 2**20},
    }
    log(
        f"  order {order_s:.2f}s (RoutingKit {rk_order_s:.2f}s), customize "
        f"{1e3 * median(customize):.1f} ms (RoutingKit {1e3 * median(rk_customize):.1f} ms), "
        f"static CH build {ch_s:.1f}s"
    )

    # Updates.
    query = dn.CHQuery(cch.hierarchy)
    sources = rng.integers(0, n, profile.query_pairs).astype(np.uint32)
    # A route to a junction ends at its target node (itself, unless it has restrictions).
    targets = graph.target_nodes(rng.integers(0, n, profile.query_pairs)).astype(np.uint32)

    def check(weights: np.ndarray, label: str) -> None:
        ours, _ = query.time_distances(sources[:200], targets[:200])
        theirs, _ = rkcch.time_distances(sources[:200], targets[:200])
        if not np.array_equal(np.asarray(ours), np.asarray(theirs)):
            raise BenchmarkMismatch(f"{name} {label}: our CCH and RoutingKit's disagree")
        dijkstra = dn.Dijkstra(_open_graph(graph, weights))
        truth, _ = dijkstra.time_distances(sources[:10], targets[:10])
        if not np.array_equal(np.asarray(truth), np.asarray(ours)[:10]):
            raise BenchmarkMismatch(f"{name} {label}: the CCH disagrees with Dijkstra")

    updates: list[dict[str, Any]] = []
    for kind, changes in _updates(graph, rng, profile.repeats).items():
        ours_ms, rk_ms, full, triangles, sizes = [], [], [], [], []
        for arcs, weights in changes:
            cch.customize(free)
            rkcch.customize(free)
            routed, routed_weights, metric = to_routing(arcs, weights)
            stats = cch.update(routed, routed_weights)
            if len(arcs) == m:  # RoutingKit's update is for a few arcs; a new metric is customize
                rk_s = rkcch.customize(metric)
            else:
                rk_s = rkcch.update(routed, routed_weights)
            check(metric, kind)
            ours_ms.append(1e3 * stats["seconds"])
            rk_ms.append(1e3 * rk_s)
            full.append(bool(stats["full"]))
            triangles.append(stats["triangles"])
            sizes.append(len(arcs))
        row = {
            "kind": kind,
            "arcs": int(median(sizes)),
            "ours_ms": median(ours_ms),
            "routingkit_ms": median(rk_ms),
            "full_share": sum(full) / len(full),
            "triangles_share": median(triangles) / cch.triangle_count,
            "static_rebuild_s": ch_s,
        }
        updates.append(row)
        log(
            f"  {kind}: {row['arcs']:,} arcs, ours {row['ours_ms']:.2f} ms, "
            f"RoutingKit {row['routingkit_ms']:.2f} ms"
        )
    out["updates"] = updates

    # Partial against full, by reach: what the switch-over constants rest on.
    crossover = []
    cch.set_partial_cost(0)
    roads = np.flatnonzero(routing.origin >= 0)  # not the zero-cost arrival arcs
    for k in profile.crossover:
        times = []
        for _ in range(profile.repeats):
            cch.customize(free)
            arcs = np.sort(rng.choice(roads, min(k, len(roads)), replace=False)).astype(np.uint32)
            stats = cch.update(
                arcs, (free[arcs] * rng.uniform(1.2, 2.5, len(arcs))).astype(np.uint32)
            )
            times.append((stats["seconds"], stats["triangles"]))
        seconds = median(t for t, _ in times)
        tri = median(t for _, t in times)
        crossover.append(
            {
                "arcs": k,
                "partial_ms": 1e3 * seconds,
                "vs_full": seconds / median(customize),
                "ns_per_triangle": 1e9 * seconds / tri if tri else 0.0,
            }
        )
    cch.set_partial_cost(5)
    out["crossover"] = {
        "full_ns_per_triangle": 1e9 * median(customize) / cch.triangle_count,
        "rows": crossover,
    }

    # Queries after a traffic epoch, on every engine.
    epoch_arcs, epoch_weights = _updates(graph, rng, 1)["traffic epoch: every road re-timed"][0]
    weights = to_routing(epoch_arcs, epoch_weights)[2]
    cch.customize(weights)
    rkcch.customize(weights)
    rebuilt = dn.ContractionHierarchy.build(_open_graph(graph, weights))
    engines = {
        "our CCH": dn.CHQuery(cch.hierarchy),
        "RoutingKit CCH": rkcch,
        "static CH, rebuilt": dn.CHQuery(rebuilt),
    }
    answers = {}
    queries: dict[str, Any] = {}
    for label, engine in engines.items():
        dist, ns = engine.time_distances(sources, targets)
        answers[label] = np.asarray(dist)
        queries[label] = _latency(np.asarray(ns))
    dijkstra = dn.Dijkstra(_open_graph(graph, weights))
    k = profile.dijkstra_pairs
    dist, ns = dijkstra.time_distances(sources[:k], targets[:k])
    queries["Dijkstra"] = _latency(np.asarray(ns))
    first = answers["our CCH"]
    for label, got in answers.items():
        if not np.array_equal(got, first):
            raise BenchmarkMismatch(f"{name}: {label} disagrees after a traffic epoch")
    if not np.array_equal(np.asarray(dist), first[:k]):
        raise BenchmarkMismatch(f"{name}: Dijkstra disagrees after a traffic epoch")
    out["queries"] = queries
    log("  queries: " + ", ".join(f"{k} {v['p50_us']:.1f} us" for k, v in queries.items()))

    # Road kNN indexes after a change of metric.
    ine = dn.NetworkExpansionKNN(topology)
    set_s = median(_seconds(lambda: ine.set_weights(weights))[0] for _ in range(profile.repeats))
    dashers = rng.integers(0, n, 3000).astype(np.uint32)

    def rebuild() -> None:
        buckets = dn.BucketKNN(cch.hierarchy)
        buckets.add_many(dashers)

    bucket_s = median(_seconds(rebuild)[0] for _ in range(profile.repeats))
    out["indexes"] = {
        "expansion_set_weights_ms": 1e3 * set_s,
        "buckets_rebuild_3000_ms": 1e3 * bucket_s,
    }
    return out


def _open_graph(graph: RoadGraph, weights: np.ndarray) -> Any:
    """The routing graph under routing-arc ``weights``, closed arcs left out (the reference
    for Dijkstra)."""
    routing = graph.routing
    keep = weights != CLOSED
    tails = np.repeat(np.arange(routing.nodes), np.diff(routing.indptr))[keep]
    indptr = np.zeros(routing.nodes + 1, dtype=np.int64)
    np.cumsum(np.bincount(tails, minlength=routing.nodes), out=indptr[1:])
    return native.native_graph(indptr, routing.heads[keep], weights[keep])


def _latency(ns: np.ndarray) -> dict[str, float]:
    return {
        "p50_us": float(np.percentile(ns, 50)) / 1e3,
        "p95_us": float(np.percentile(ns, 95)) / 1e3,
        "queries": len(ns),
    }


# -- dispatch -----------------------------------------------------------------------------------


def _config(
    scenario: DispatchScenario, strategy: str, seed: int, traffic: TrafficConfig
) -> ScenarioConfig:
    from dispatch_sim.benchmark.routing.suite import graph_bounds

    return ScenarioConfig(
        seed=seed,
        duration_minutes=scenario.minutes,
        area_bounds=graph_bounds(scenario.graph),
        num_dashers=scenario.dashers,
        arrival_rate_per_min=scenario.orders_per_min,
        strategy=strategy,  # type: ignore[arg-type]
        batch_window_seconds=5.0,
        travel_model="traffic",
        world="road",
        city=scenario.graph,
        demand=scenario.demand,  # type: ignore[arg-type]
        traffic=traffic,
    )


def run_dispatch(config: ScenarioConfig) -> dict[str, Any]:
    from dispatch_sim.engine import SimulationEngine

    started = time.perf_counter()
    engine = SimulationEngine.from_config(config)
    built = time.perf_counter()
    result = engine.run()
    finished = time.perf_counter()
    metrics = result.stats["metrics"]
    traffic = metrics["traffic"]
    updates = [u["seconds"] for u in getattr(engine.travel, "updates", [])[1:]]
    delivered = metrics["total_delivered"]
    return {
        "delivered": delivered,
        "assigned": metrics.get("total_trips", 0),
        "avg_fulfillment_s": metrics["avg_fulfillment_time"],
        "p95_fulfillment_s": metrics["p95_fulfillment_time"],
        "drive_s_per_delivery": traffic["drive_time_s"] / delivered if delivered else 0.0,
        "eta_mae_s": traffic["eta_mae_s"],
        "eta_bias_s": traffic["eta_mean_error_s"],
        "eta_p95_s": traffic["eta_p95_abs_error_s"],
        "eta_max_s": traffic["eta_max_abs_error_s"],
        "legs": traffic["legs"],
        "reroutes": traffic["reroutes"],
        "epochs": traffic["epochs_applied"],
        "update_ms_mean": 1e3 * float(np.mean(updates)) if updates else 0.0,
        "run_s": finished - built,
        "setup_s": built - started,
        "schedule": traffic["schedule"],
    }


def bench_dispatch(scenario: DispatchScenario, profile: Profile, log: Log) -> dict[str, Any]:
    from dispatch_sim.traffic.recorded import recordings_dir

    sources: dict[str, dict[str, Any]] = {
        "synthetic": {"source": "synthetic", "start_hour": 17.0},
        # Far more closures and incidents than any real hour: exercises rerouting at scale.
        "synthetic, disrupted": {
            "source": "synthetic",
            "start_hour": 17.0,
            "closures_per_hour": 150.0,
            "incidents_per_hour": 60.0,
        },
    }
    if profile.recording and (recordings_dir() / f"{profile.recording}.npz").is_file():
        sources["recorded"] = {"source": "recorded", "recording": profile.recording}
    elif profile.recording:
        log(f"  no recording {profile.recording!r}; run scripts/fetch_chicago_traffic.py")
    runs: list[dict[str, Any]] = []
    for strategy in scenario.strategies:
        # Guard: with no traffic, every prediction is exact.
        guard = run_dispatch(
            _config(scenario, strategy, profile.seeds[0], TrafficConfig(source="free-flow"))
        )
        if guard["eta_max_s"] > 1e-6 or guard["reroutes"]:
            raise BenchmarkMismatch(
                f"{scenario.name} {strategy}: free-flow predictions are not exact"
            )
        for source, settings in sources.items():
            for seed in profile.seeds:
                for planning in ("live", "free-flow"):
                    traffic = TrafficConfig(planning=planning, **settings)
                    row = run_dispatch(_config(scenario, strategy, seed, traffic))
                    row.update(strategy=strategy, source=source, seed=seed, planning=planning)
                    runs.append(row)
                    log(
                        f"  {strategy} {source} seed {seed} {planning}: delivered "
                        f"{row['delivered']}, fulfil {row['avg_fulfillment_s']:.0f}s, ETA MAE "
                        f"{row['eta_mae_s']:.1f}s, {row['run_s']:.1f}s"
                    )
    return {
        "scenario": {
            "name": scenario.name,
            "graph": scenario.graph,
            "dashers": scenario.dashers,
            "orders_per_min": scenario.orders_per_min,
            "minutes": scenario.minutes,
            "demand": scenario.demand,
        },
        "runs": runs,
    }


def run(profile_name: str, log: Log) -> dict[str, Any]:
    profile = PROFILES[profile_name]
    routing = []
    if routingkit() is None:
        log("RoutingKit bindings not built; routing comparison skipped")
    for name in profile.graphs if routingkit() is not None else ():
        if name not in RoadGraph.available():
            log(f"[{name}] not built; skipped")
            continue
        routing.append(bench_routing(name, profile, log))
    dispatch = []
    for scenario in profile.dispatch:
        if scenario.graph not in RoadGraph.available():
            continue
        log(f"[dispatch] {scenario.name}")
        dispatch.append(bench_dispatch(scenario, profile, log))
    return {"profile": profile_name, "routing": routing, "dispatch": dispatch}
