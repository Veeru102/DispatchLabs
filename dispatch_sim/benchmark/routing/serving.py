"""Benchmark routing end to end: HTTP requests to the FastAPI service while traffic changes.

The native benchmark (:mod:`~dispatch_sim.benchmark.routing.concurrency`) measures the
routing core. This measures what a client sees: a uvicorn process serving
``/api/routing/route`` from its thread pool, driven by load-generator *processes* (so the
client's own GIL is not the bottleneck) over keep-alive connections, closed loop, with and
without traffic epochs published every half second through ``/api/routing/traffic``. Both
publication modes.

Guarded like the native benchmark: every response's cost must equal a reference's for the
version the response reports (the epochs are seeded, so each version's weights are known).
"""

from __future__ import annotations

import http.client
import json
import multiprocessing as mp
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from statistics import median
from typing import Any

import numpy as np

from dispatch_sim.api.routing import epoch_weights
from dispatch_sim.geo.road import RoadGraph, native
from dispatch_sim.geo.road.build import WEIGHT_SCALE

Log = Callable[[str], None]
MODES = ("lock", "snapshot")
EPOCH_SEEDS = (1, 2)


@dataclass(frozen=True, slots=True)
class Profile:
    graph: str
    clients: tuple[int, ...]
    seconds: float
    epoch_interval_s: float
    pairs: int


PROFILES = {
    "full": Profile("chicago_metro", (1, 4, 16, 32), 4.0, 0.5, 5000),
    "quick": Profile("madison", (1, 4), 0.5, 0.1, 200),
}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class Server:
    """``uvicorn dispatch_sim.api.app:app`` in a child process, one worker."""

    def __init__(self, city: str, mode: str) -> None:
        self.port = _free_port()
        env = dict(os.environ, DISPATCH_ROUTING_CITY=city, DISPATCH_ROUTING_MODE=mode)
        self.process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "dispatch_sim.api.app:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
                "--log-level",
                "warning",
                "--no-access-log",
            ],
            env=env,
        )
        deadline = time.monotonic() + 600
        while True:
            try:
                status = self.request("GET", "/api/routing")  # builds the service
                break
            except OSError:
                if self.process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("the server did not start") from None
                time.sleep(0.2)
        assert status["mode"] == mode, status

    def request(self, method: str, path: str, body: Any = None) -> Any:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=600)
        try:
            payload = json.dumps(body) if body is not None else None
            conn.request(method, path, payload, {"Content-Type": "application/json"})
            response = conn.getresponse()
            data = json.loads(response.read())
            if response.status != 200:
                raise RuntimeError(f"{method} {path}: {response.status} {data}")
            return data
        finally:
            conn.close()

    def close(self) -> None:
        self.process.terminate()
        self.process.wait(timeout=30)


def _client(
    port: int, pairs: list[tuple[int, int]], seconds: float, threads: int, seed: int, floor: bool
) -> Any:
    """One load-generator process: ``threads`` closed-loop clients, one connection each.
    ``floor``: ask ``/api/health`` instead, which does no routing (the cost of HTTP alone)."""
    out: list[tuple[int, int, int, float, int]] = []  # pair, status, version, seconds, ns
    lock = threading.Lock()
    start = threading.Barrier(threads)

    def run(k: int) -> None:
        rng = np.random.default_rng(seed * 1000 + k)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        mine = []
        start.wait()
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            i = int(rng.integers(len(pairs)))
            s, t = pairs[i]
            t0 = time.perf_counter_ns()
            path = "/api/health" if floor else f"/api/routing/route?source={s}&target={t}"
            conn.request("GET", path + ("" if floor else "&geometry=false"))
            response = conn.getresponse()
            body = json.loads(response.read())
            ns = time.perf_counter_ns() - t0
            if floor:
                mine.append((i, response.status, 0, 0.0, ns))
            elif response.status == 200:
                mine.append((i, 200, int(body["version"]), float(body["seconds"]), ns))
            else:
                mine.append((i, response.status, -1, -1.0, ns))
        conn.close()
        with lock:
            out.extend(mine)

    workers = [threading.Thread(target=run, args=(k,)) for k in range(threads)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    return out


def _load(
    port: int, pairs: list[tuple[int, int]], clients: int, seconds: float, floor: bool = False
) -> list[tuple[int, int, int, float, int]]:
    processes = min(clients, 8)
    per = [clients // processes + (1 if p < clients % processes else 0) for p in range(processes)]
    with mp.get_context("spawn").Pool(processes) as pool:
        parts = pool.starmap(
            _client, [(port, pairs, seconds, n, p, floor) for p, n in enumerate(per)]
        )
    return [row for part in parts for row in part]


class _Reference:
    """Exact costs per epoch seed (0: free flow), by a native service of our own."""

    def __init__(self, graph: RoadGraph, pairs: list[tuple[int, int]]) -> None:
        dn = native.module()
        routing = graph.routing
        self.starts = np.array([routing.start_node(s) for s, _ in pairs], dtype=np.uint32)
        self.goals = graph.target_nodes(np.array([t for _, t in pairs])).astype(np.uint32)
        free = np.ascontiguousarray(graph.routing_weights, dtype=np.uint32)
        order = np.ascontiguousarray(graph.dissection_order(), dtype=np.uint32)
        service = dn.RoutingService(graph.native_graph(), order, free, "snapshot")
        self.cost: dict[int, np.ndarray] = {}
        for seed in (0, *EPOCH_SEEDS):
            if seed:
                service.customize(epoch_weights(graph, seed))
            cm, _ = service.distances(self.starts, self.goals, 8)
            self.cost[seed] = np.where(cm >= 0, cm / WEIGHT_SCALE, -1.0)

    def check(self, rows: list[tuple[int, int, int, float, int]], seed_of: dict[int, int]) -> int:
        for i, status, version, seconds, _ in rows:
            if status == 404:
                continue  # unreachable: the version is not reported, but every version agrees
            assert status == 200, status
            want = self.cost[seed_of[version]][i]
            assert seconds == want, (i, version, seconds, want)
        # A 404 carries no version; it must at least be unreachable under some epoch.
        for i in {i for i, status, *_ in rows if status == 404}:
            assert any(cost[i] < 0 for cost in self.cost.values()), i
        return len(rows)


def _summary(rows: list[tuple[int, int, int, float, int]], seconds: float) -> dict[str, Any]:
    ns = np.array([r[4] for r in rows], dtype=np.float64)
    ms = ns / 1e6
    return {
        "requests": len(rows),
        "rps": len(rows) / seconds,
        "p50_ms": float(np.percentile(ms, 50)),
        "p99_ms": float(np.percentile(ms, 99)),
        "p999_ms": float(np.percentile(ms, 99.9)),
        "max_ms": float(ms.max()),
        "not_found": sum(1 for r in rows if r[1] == 404),
        "versions": len({r[2] for r in rows if r[2] > 0}),
    }


def run(profile_name: str, log: Log) -> dict[str, Any]:
    if not native.available():
        raise RuntimeError("the serving benchmark needs the native routing core")
    profile = PROFILES[profile_name]
    graph = RoadGraph.for_city(profile.graph, metric="time")
    rng = np.random.default_rng(13)
    pairs = [(int(s), int(t)) for s, t in rng.integers(0, len(graph), (profile.pairs, 2))]
    reference = _Reference(graph, pairs)
    out: dict[str, Any] = {
        "profile": profile_name,
        "graph": profile.graph,
        "junctions": len(graph),
        "runs": [],
        "floor": [],
    }
    log(f"[serving {profile.graph}]")
    for mode in MODES:
        server = Server(profile.graph, mode)
        try:
            if not out["floor"]:  # HTTP and FastAPI alone, on the same clients
                for clients in profile.clients:
                    rows = _load(server.port, pairs, clients, profile.seconds, floor=True)
                    assert all(r[1] == 200 for r in rows)
                    floor = {"clients": clients, **_summary(rows, profile.seconds)}
                    out["floor"].append(floor)
                    log(
                        f"  health   {clients:2} clients: {floor['rps']:,.0f} req/s, "
                        f"p50 {floor['p50_ms']:.2f} ms, p99 {floor['p99_ms']:.2f} ms"
                    )
            seed_of = {1: 0}
            for seed in EPOCH_SEEDS:  # build (and cache) the epochs before timing anything
                r = server.request("POST", "/api/routing/traffic", {"epoch_seed": seed})
                seed_of[r["version"]] = seed
            for writes in (False, True):
                for clients in profile.clients:
                    posts: list[dict[str, Any]] = []
                    stop = threading.Event()

                    def writer(
                        server: Server = server,
                        stop: threading.Event = stop,
                        posts: list[dict[str, Any]] = posts,
                        seed_of: dict[int, int] = seed_of,
                    ) -> None:
                        k = 0
                        while not stop.wait(profile.epoch_interval_s):
                            seed = EPOCH_SEEDS[k % 2]
                            t0 = time.perf_counter()
                            r = server.request("POST", "/api/routing/traffic", {"epoch_seed": seed})
                            r["post_ms"] = 1e3 * (time.perf_counter() - t0)
                            seed_of[r["version"]] = seed
                            posts.append(r)
                            k += 1

                    thread = threading.Thread(target=writer) if writes else None
                    if thread is not None:
                        thread.start()
                    rows = _load(server.port, pairs, clients, profile.seconds)
                    if thread is not None:
                        stop.set()
                        thread.join()
                    checked = reference.check(rows, seed_of)
                    row = {
                        "mode": mode,
                        "writes": writes,
                        "clients": clients,
                        **_summary(rows, profile.seconds),
                        "checked": checked,
                    }
                    if posts:
                        row["epochs"] = len(posts)
                        row["fresh_ms"] = median(p["freshness_ms"] for p in posts)
                        row["fresh_max_ms"] = max(p["freshness_ms"] for p in posts)
                        row["post_ms"] = median(p["post_ms"] for p in posts)
                    out["runs"].append(row)
                    log(
                        f"  {mode:8} {'epochs' if writes else 'static':6} {clients:2} clients: "
                        f"{row['rps']:,.0f} req/s, p50 {row['p50_ms']:.2f} ms, "
                        f"p99 {row['p99_ms']:.2f} ms, p99.9 {row['p999_ms']:.2f} ms, "
                        f"{row['versions']} versions, {checked:,} checked"
                    )
        finally:
            server.close()
    return out
