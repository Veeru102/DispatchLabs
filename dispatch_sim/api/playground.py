"""Navigation playground: the routing engine behind an interactive map.

One :class:`Playground` per city, built on first use. It holds a simulated traffic day (an
evening from :data:`WINDOW_START_HOUR`, :data:`WINDOW_HOURS` long, in 10-minute epochs:
rush hour and incidents, no closures of its own) and three concurrent route services:

* **forecast**: time-dependent, with the whole day installed: leave-at and arrive-by
  routes. The forecast is the simulated day itself, perfect foresight, so its times are
  exact by construction; ``docs/routing_td.md`` measures realistic forecasts.
* **live**: static, holding the traffic *in force at one moment*: what a router without a
  forecast plans on. The moment follows the trip asked about; a new one is published as a
  new version, as a traffic feed would.
* **free flow**: static, with no traffic at all.

Routes from the live and free-flow services are then driven through the day as it happens,
to see when they really arrive. Closures are the user's: a road closes in both directions,
in all three services (a partial update for the static ones, a new forecast for the other),
unless closing it would cut a junction off. Every answer reports the version it came from
and what that version held.

:func:`contention` runs the lock-against-snapshot experiment of
``docs/routing_concurrency.md`` live, briefly, on fresh services.
"""

from __future__ import annotations

import gzip
import json
import os
import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field

from dispatch_sim.geo.road import RoadGraph, native, turns
from dispatch_sim.geo.road.graph import CLOSED, DATA_DIR, UnreachableError
from dispatch_sim.geo.road.service import RouteService
from dispatch_sim.models import Location
from dispatch_sim.traffic import synthetic_schedule
from dispatch_sim.traffic.schedule import reverse_arcs, strongly_connected_without
from dispatch_sim.traffic.synthetic import BAND_NAMES, speed_bands
from dispatch_sim.traffic.td import TimeDependentMetric, epoch_of, exit_time

router = APIRouter(prefix="/api/playground", tags=["playground"])

WINDOW_START_HOUR = 15.0
WINDOW_HOURS = 5.0
TRAFFIC_SEED = 2026
#: Graphs larger than this are left out: their traffic layer would not fit in a browser.
MAX_JUNCTIONS = 300_000
#: Shape points the traffic layer may carry: road classes are added, fastest first, while
#: they fit.
LAYER_POINT_BUDGET = 300_000
PROFILE_STEP_S = 600.0
PROFILE_THREADS = 4
#: Recent writes reported with every answer, newest last.
HISTORY = 12
MAX_GROWTH = 120  # most further arcs a closure may take in to keep every junction reachable
NAMES = {"chicago_metro": "Chicago metro", "madison": "Madison, Wisconsin"}


# -- cities -----------------------------------------------------------------------------------


@cache
def _junctions(city: str) -> int:
    with np.load(DATA_DIR / f"{city}.roadgraph.npz") as blob:
        return int(blob["lat"].shape[0])


def cities() -> list[str]:
    """Graphs small enough to explore, largest first."""
    found = [c for c in RoadGraph.available() if _junctions(c) <= MAX_JUNCTIONS]
    return sorted(found, key=lambda c: -_junctions(c))


def _hhmm(seconds: float) -> str:
    minutes = round(WINDOW_START_HOUR * 60 + seconds / 60)
    return f"{minutes // 60 % 24:02d}:{minutes % 60:02d}"


# -- the playground ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Meaning:
    """What one published version held."""

    epoch: int  # the traffic epoch in force; -1 for free flow
    closures: int  # how many arcs were closed


def _publication(what: str, report: dict[str, Any]) -> dict[str, Any]:
    c = report.get("customization", {})
    return {
        "what": what,
        "version": int(report["version"]),
        "wait_ms": 1e3 * report["wait_seconds"],
        "apply_ms": 1e3 * report["apply_seconds"],
        "publish_ms": 1e3 * report["publish_seconds"],
        "visible_ms": (report["visible_ns"] - report["asked_ns"]) / 1e6,
        "full": bool(c.get("full", True)),
        "at": time.time(),
    }


class Playground:
    """One city's traffic day, closures and route services. Queries run in parallel from
    any number of threads; writes (another epoch in force, closures) are serialized."""

    def __init__(self, city: str, mode: str) -> None:
        self.city = city
        graph = self.graph = RoadGraph.for_city(city, metric="time")
        self.mode = mode
        self.free_flow = np.asarray(graph.free_flow)
        self.day = synthetic_schedule(
            graph,
            seed=TRAFFIC_SEED,
            duration_s=WINDOW_HOURS * 3600,
            start_hour=WINDOW_START_HOUR,
            closures_per_hour=0,
        )
        times = np.stack([self.day.traversal(e, self.free_flow) for e in range(self.day.epochs)])
        #: The day as it happens: routes are driven on it to see when they really arrive.
        self.reality = TimeDependentMetric(
            "simulated day", self.day.starts_cs, times, np.zeros(times.shape[1], dtype=bool)
        )
        self.live = RouteService(graph, mode=mode, time_dependent=True)
        self.free = RouteService(graph, mode=mode)
        self.closed = np.zeros(times.shape[1], dtype=bool)
        self.epoch = -1
        self._write = threading.Lock()
        self._meaning: dict[str, OrderedDict[int, Meaning]] = {
            "live": OrderedDict({1: Meaning(-1, 0)}),
            "free": OrderedDict({1: Meaning(-1, 0)}),
            "forecast": OrderedDict(),
        }
        self.last: dict[str, dict[str, Any]] = {}
        self.history: deque[dict[str, Any]] = deque(maxlen=HISTORY)
        self.bands = speed_bands(graph)
        self.pool = ThreadPoolExecutor(PROFILE_THREADS, thread_name_prefix=f"profile-{city}")
        with self._write:
            self._install_forecast("the simulated day")
        self.set_epoch(0)
        graph.nearest_node(Location(float(graph.lat[0]), float(graph.lon[0])))  # k-d tree
        self.examples = self._find_examples()
        # Built now, not on first request: building it holds the GIL for a while, which a
        # trip query timed meanwhile would report as its own.
        self.layer_gz = gzip.compress(json.dumps(layer(self), separators=(",", ":")).encode(), 6)

    # -- versions ----------------------------------------------------------------------------

    def _record(self, service: str, version: int, meaning: Meaning) -> None:
        table = self._meaning[service]
        table[version] = meaning
        while len(table) > 64:
            table.popitem(last=False)

    def meaning(self, service: str, version: int) -> Meaning | None:
        return self._meaning[service].get(version)

    def _published(self, service: str, publication: dict[str, Any], kind: str | None) -> None:
        """Remember a write to ``service``: the last few of all, and the latest of ``kind``
        (``live``, ``closure`` or ``forecast``; ``None`` for none)."""
        if kind is not None:
            self.last[kind] = publication
        self.history.append({"service": service, **publication})

    @property
    def versions(self) -> dict[str, int]:
        return {
            "live": self.live.version,
            "forecast": self.live.forecast_version,
            "free": self.free.version,
        }

    # -- writes ------------------------------------------------------------------------------

    def _install_forecast(self, what: str) -> None:
        metric = TimeDependentMetric(
            "forecast", self.reality.starts, self.reality.times, self.closed.copy()
        )
        expected = self.live.forecast_version + 1
        self._record("forecast", expected, Meaning(-1, int(self.closed.sum())))
        report = self.live.install_forecast(metric)
        if int(report["version"]) != expected:
            raise RuntimeError("the forecast was installed from outside the playground")
        self._published("forecast", _publication(what, report), "forecast")

    def set_epoch(self, epoch: int) -> None:
        """Put ``epoch``'s traffic in force on the live service (no-op if it is)."""
        with self._write:
            if epoch == self.epoch:
                return
            weights = self.reality.times[epoch].copy()
            weights[self.closed] = CLOSED
            routing = np.ascontiguousarray(self.graph.routing.weights(weights), dtype=np.uint32)
            expected = self.live.version + 1
            self._record("live", expected, Meaning(epoch, int(self.closed.sum())))
            report = self.live.set_all_weights(routing)
            if int(report["version"]) != expected:
                raise RuntimeError("the live service was written to from outside the playground")
            self.epoch = epoch
            start = float(self.day.starts[epoch])
            self._published("live", _publication(f"traffic at {_hhmm(start)}", report), "live")

    def change_closures(self, close: np.ndarray, reopen: np.ndarray) -> None:
        """Close and reopen roads, both directions of each, in every service."""
        close = np.union1d(close, reverse_arcs(self.graph, close)).astype(np.int64)
        reopen = np.union1d(reopen, reverse_arcs(self.graph, reopen)).astype(np.int64)
        with self._write:
            closed = self.closed.copy()
            closed[reopen] = False
            closed[close] = True
            if len(close):
                closed = self._whole_road(closed)
            changed = np.flatnonzero(closed != self.closed)
            if not len(changed):
                return
            self.closed = closed
            count = int(closed.sum())
            shut = closed[changed]
            updates = (
                ("live", self.live, self.reality.times[self.epoch][changed], self.epoch),
                ("free", self.free, self.free_flow[changed], -1),
            )
            for name, service, open_weights, epoch in updates:
                values = np.where(shut, np.uint32(CLOSED), open_weights).astype(np.uint32)
                expected = service.version + 1
                self._record(name, expected, Meaning(epoch, count))
                report = service.set_weights(changed, values)
                if int(report["version"]) != expected:
                    raise RuntimeError(f"the {name} service was written to from outside")
                verb = "closed" if shut.all() else "reopened" if not shut.any() else "changed"
                publication = _publication(f"{len(changed)} arcs {verb}", report)
                self._published(name, publication, "closure" if name == "live" else None)
            self._install_forecast(f"{count} arcs closed")

    def _whole_road(self, closed: np.ndarray) -> np.ndarray:
        """``closed`` (a mask) grown to whole roads, so no junction is left cut off.

        Closing one arc of a highway strands the stretch of it behind, back to the last exit,
        and the ramps that only feed it: those are closed too, as a real closure would be,
        until every junction still open can reach every other. A closure that would need more than
        ``MAX_GROWTH`` further arcs is refused (409)."""
        graph = self.graph
        offsets, tails, heads = graph.arc_offsets(), graph.arc_tails(), graph.arc_heads()
        routing = graph.routing
        arrival = routing.origin < 0  # arrival arcs stand for no road and never close
        closed = closed.copy()
        start = int(closed.sum())
        while True:
            lost = turns.stranded(routing, arrival | ~closed[np.maximum(routing.origin, 0)])
            # A junction with every road at it closed is on the closure itself: unreachable
            # while it lasts, as a closed road's junctions are. Any other is cut off.
            touched = np.bincount(tails[~closed], minlength=len(graph))
            touched += np.bincount(heads[~closed], minlength=len(graph))
            lost = lost[touched[lost] > 0]
            if not len(lost):
                return closed
            out = np.concatenate([np.arange(offsets[j], offsets[j + 1]) for j in lost])
            into = np.flatnonzero(np.isin(heads, lost))
            touching = np.union1d(out, into).astype(np.int64)
            touching = np.union1d(touching, reverse_arcs(graph, touching))
            fresh = touching[~closed[touching]]
            if not len(fresh) or int(closed.sum()) + len(fresh) - start > MAX_GROWTH:
                raise HTTPException(409, "closing that road would cut off part of the map")
            closed[fresh] = True

    # -- reads -------------------------------------------------------------------------------

    def exits(self, arcs: np.ndarray, depart_s: float) -> np.ndarray:
        """When each of ``arcs``, driven in turn from ``depart_s``, is left, as the day
        happens (seconds from the window's start). :func:`exit_time` on each arc in turn,
        with the arcs' times sliced out once and the epoch carried along."""
        arcs = np.asarray(arcs, dtype=np.int64)
        starts = self.reality.starts.tolist()
        times = self.reality.times[:, arcs].T.tolist()  # per arc, its time in each epoch
        t = round(depart_s * 100)
        epoch = epoch_of(t, self.reality.starts)
        out = np.empty(len(arcs), dtype=np.int64)
        for i, row in enumerate(times):
            while epoch + 1 < len(starts) and t >= starts[epoch + 1]:
                epoch += 1
            t = exit_time(t, epoch, starts, row.__getitem__)
            out[i] = t
        return out / 100

    def route_payload(
        self, source: int, arcs: np.ndarray, exits: np.ndarray | None = None
    ) -> dict[str, Any]:
        """Geometry of a route: ``line`` is flat ``[lon, lat, ...]``; ``ends[i]`` is the
        index of the point where ``arcs[i]`` ends; ``times[i]`` when it is left."""
        graph = self.graph
        arcs = np.asarray(arcs, dtype=np.int64)
        lat, lon = graph.geometry_arrays(arcs, source)
        offsets = graph.geometry_offsets
        counts = offsets[arcs + 1] - offsets[arcs]
        skip = ((np.cumsum(counts) - counts > 0) & (counts > 0)).astype(np.int64)
        ends = np.cumsum(counts - skip) - 1
        return {
            "arcs": arcs.tolist(),
            "ends": ends.tolist(),
            "line": np.round(np.column_stack([lon, lat]), 6).ravel().tolist(),
            "km": float(graph.lengths_cm[arcs].sum()) / 1e5,
            "times": [] if exits is None else np.round(exits, 2).tolist(),
        }

    def _static(
        self, name: str, source: int, target: int, epoch: int, arrived_by: int | None = None
    ) -> dict[str, Any]:
        """A static route from a version that held ``epoch``'s traffic (live) or none."""
        service = self.live if name == "live" else self.free
        for _ in range(8):
            if name == "live":
                self.set_epoch(epoch)
            started = time.perf_counter_ns()
            r = service.route(source, target, arrived_by)
            took = time.perf_counter_ns() - started
            meaning = self.meaning(name, r.version)
            if meaning is not None and (name == "free" or meaning.epoch == epoch):
                return {
                    "seconds": r.cost,
                    "arcs": r.arcs,
                    "version": r.version,
                    "closures": meaning.closures,
                    "query_us": took / 1e3,
                }
            # Another request moved the traffic in force between our publish and our query.
        raise HTTPException(503, "the traffic in force kept changing; try again")

    def trip(
        self, source: int, target: int, depart_s: float | None, arrive_by_s: float | None
    ) -> dict[str, Any]:
        """One trip three ways: under the forecast, under the traffic in force when it sets
        off, and under free flow. ``depart_s`` (leave at) or ``arrive_by_s`` (arrive by),
        seconds from the window's start."""
        started = time.perf_counter_ns()
        if depart_s is not None:
            t = self.live.leave_at(source, target, round(depart_s * 100))
            depart, arrive = depart_s, t.time_cs / 100
        else:
            assert arrive_by_s is not None
            t = self.live.arrive_by(source, target, round(arrive_by_s * 100))
            depart, arrive = t.time_cs / 100, arrive_by_s
        took = time.perf_counter_ns() - started
        meaning = self.meaning("forecast", t.version)
        out: dict[str, Any] = {
            "kind": "leave_at" if depart_s is not None else "arrive_by",
            "source": source,
            "target": target,
            "forecast": {
                "depart_s": depart,
                "arrive_s": arrive,
                "predicted_arrive_s": arrive,
                "route": self.route_payload(source, t.arcs, self.exits(t.arcs, depart)),
                "version": t.version,
                "closures": meaning.closures if meaning else None,
                "query_us": took / 1e3,
                "settled": t.settled,
            },
        }
        # The others plan as their router would when the trip sets off, then drive the day.
        epoch = self.day.epoch_at(depart)
        for name in ("live", "free"):
            r = self._static(name, source, target, epoch)
            arcs = r.pop("arcs")
            leave = depart if arrive_by_s is None else arrive_by_s - r["seconds"]
            exits = self.exits(arcs, leave)
            out[name] = {
                "depart_s": leave,
                "predicted_arrive_s": leave + r["seconds"],
                "arrive_s": float(exits[-1]) if len(exits) else leave,
                "route": self.route_payload(source, arcs, exits),
                "traffic_at_s": float(self.day.starts[epoch]) if name == "live" else None,
                **r,
            }
        return out

    def reroute(self, planner: str, via: int, at_s: float, target: int) -> dict[str, Any]:
        """Plan again from a car that leaves arc ``via`` at ``at_s``: from the arc's head,
        obeying the turns allowed off it. ``forecast``: time-dependent, under the forecast;
        ``live``: under the traffic in force at ``at_s`` (published first if need be)."""
        source = int(self.graph.arc_heads()[via])
        if planner == "forecast":
            started = time.perf_counter_ns()
            t = self.live.leave_at(source, target, round(at_s * 100), arrived_by=via)
            took = time.perf_counter_ns() - started
            meaning = self.meaning("forecast", t.version)
            arcs = np.asarray(t.arcs, dtype=np.int64)
            seconds = t.time_cs / 100 - at_s
            info: dict[str, Any] = {
                "version": t.version,
                "closures": meaning.closures if meaning else None,
                "query_us": took / 1e3,
                "settled": t.settled,
            }
        else:
            epoch = self.day.epoch_at(at_s)
            r = self._static("live", source, target, epoch, arrived_by=via)
            arcs = np.asarray(r.pop("arcs"), dtype=np.int64)
            seconds = r.pop("seconds")
            info = {**r, "traffic_at_s": float(self.day.starts[epoch])}
        exits = self.exits(arcs, at_s)
        return {
            "planner": planner,
            "via": via,
            "depart_s": at_s,
            "predicted_arrive_s": at_s + seconds,
            "arrive_s": float(exits[-1]) if len(exits) else at_s,
            "route": self.route_payload(source, arcs, exits),
            "seconds": seconds,
            **info,
        }

    def profile(self, source: int, target: int) -> dict[str, Any]:
        """Trip time by departure across the window, one forecast query per departure, fanned
        out across a thread pool (the native searches release the GIL)."""
        departs = np.arange(0.0, WINDOW_HOURS * 3600 + 1, PROFILE_STEP_S)

        def one(depart: float) -> tuple[float, int, int, int]:
            begun = time.perf_counter_ns()
            t = self.live.leave_at(source, target, round(depart * 100))
            return t.time_cs / 100 - depart, t.version, t.settled, time.perf_counter_ns() - begun

        started = time.perf_counter_ns()
        answers = list(self.pool.map(one, departs.tolist()))
        wall = time.perf_counter_ns() - started
        return {
            "points": [
                {"depart_s": d, "duration_s": a[0]}
                for d, a in zip(departs.tolist(), answers, strict=True)
            ],
            "versions": sorted({a[1] for a in answers}),
            "queries": len(answers),
            "threads": PROFILE_THREADS,
            "wall_ms": wall / 1e6,
            "query_ms_total": sum(a[3] for a in answers) / 1e6,
            "settled_mean": float(np.mean([a[2] for a in answers])),
        }

    def closure_roads(self) -> list[dict[str, Any]]:
        """Closed arcs grouped into roads (both directions together), with geometry."""
        graph = self.graph
        heads, tails = graph.arc_heads(), graph.arc_tails()
        roads: dict[tuple[int, int], list[int]] = {}
        for a in np.flatnonzero(self.closed).tolist():
            u, v = int(tails[a]), int(heads[a])
            roads.setdefault((min(u, v), max(u, v)), []).append(a)
        out = []
        for arcs in roads.values():
            lat, lon = graph.geometry_arrays(np.array(arcs[:1]), int(tails[arcs[0]]))
            out.append(
                {"arcs": arcs, "line": np.round(np.column_stack([lon, lat]), 6).ravel().tolist()}
            )
        return out

    def _find_examples(self) -> list[dict[str, Any]]:
        """Trips worth opening with, found by asking the engine: random pairs across town at
        the height of the evening peak, kept for what the forecast changes about them.

        ``rush``: where planning on live traffic costs most. ``deadline``: arrive by 18:30,
        where trusting the live estimate makes you latest. ``closure``: a long trip on which
        a stretch of the biggest road ahead closes a quarter of the way in."""
        graph = self.graph
        rng = np.random.default_rng(7)
        lat, lon = graph.lat, graph.lon
        span = np.hypot((lat.max() - lat.min()) * 111.0, (lon.max() - lon.min()) * 82.0)
        depart = 2.5 * 3600  # 17:30
        scored: list[dict[str, Any]] = []
        tries = 0
        while len(scored) < 40 and tries < 400:
            tries += 1
            s, t = (int(v) for v in rng.integers(0, len(graph), 2))
            km = np.hypot((lat[s] - lat[t]) * 111.0, (lon[s] - lon[t]) * 82.0)
            if not 0.25 * span <= km <= 0.5 * span:
                continue
            try:
                trip = self.trip(s, t, depart, None)
            except (UnreachableError, HTTPException):
                continue
            live, forecast = trip["live"], trip["forecast"]
            scored.append(
                {
                    "pair": (s, t),
                    "saved": live["arrive_s"] - forecast["arrive_s"],
                    "optimism": live["arrive_s"] - live["predicted_arrive_s"],
                    "duration": forecast["arrive_s"] - depart,
                }
            )
        if not scored:
            return []
        out: list[dict[str, Any]] = []
        best = max(scored, key=lambda x: (x["saved"], x["optimism"]))
        out.append(
            {
                "id": "rush",
                "label": "Rush hour",
                "detail": f"Leave at 17:30: routing on current traffic arrives "
                f"{best['saved'] / 60:.1f} min later",
                "source": best["pair"][0],
                "target": best["pair"][1],
                "depart_s": depart,
            }
        )
        # Arrive by 18:30, where trusting the live estimate makes you latest.
        deadline = 3.5 * 3600
        late: list[tuple[float, float, int, int]] = []
        optimistic = sorted(scored, key=lambda x: -x["optimism"])
        for s, t in [x["pair"] for x in optimistic if x is not best][:8]:
            trip = self.trip(s, t, None, deadline)
            late.append((trip["live"]["arrive_s"] - deadline, trip["live"]["depart_s"], s, t))
        if late:
            worst = max(late)
            detail = (
                f"Leave when current traffic says ({_hhmm(worst[1])}) and arrive "
                f"{worst[0] / 60:.1f} min late"
                if worst[0] > 30
                else "The latest departure that still makes it"
            )
            out.append(
                {
                    "id": "deadline",
                    "label": "Arrive by 18:30",
                    "detail": detail,
                    "source": worst[2],
                    "target": worst[3],
                    "arrive_by_s": deadline,
                }
            )
        used = {best["pair"], *((x[2], x[3]) for x in late[:1])}
        for x in sorted(scored, key=lambda x: -x["duration"]):
            if x["pair"] in used:
                continue
            s, t = x["pair"]
            found = self._closure_ahead(s, t, depart=2.0 * 3600)
            if found is not None:
                out.append(found)
                break
        for example in out:
            for end in ("source", "target"):
                j = example[end]
                example[f"{end}_at"] = [float(graph.lat[j]), float(graph.lon[j])]
        return out

    def _closure_ahead(self, source: int, target: int, depart: float) -> dict[str, Any] | None:
        """A drive from ``source`` leaving at ``depart``, and a stretch of the biggest road
        on its route (0.3 to 1.5 km, a single road class) to close a quarter of the way in,
        well ahead of the car, without cutting any junction off."""
        graph = self.graph
        t = self.live.leave_at(source, target, round(depart * 100))
        arcs = np.asarray(t.arcs, dtype=np.int64)
        exits = self.exits(arcs, depart)
        duration = exits[-1] - depart
        announce = depart + 0.25 * duration
        first = int(np.searchsorted(exits, announce + 0.15 * duration))
        last = int(0.85 * len(arcs))
        if first >= last:
            return None
        bands, lengths = self.bands[arcs], graph.lengths_cm[arcs]
        top = int(bands[first:last].max())
        i = first
        while i < last:
            if bands[i] != top:
                i += 1
                continue
            j, cm = i, 0
            while j < len(arcs) and bands[j] == top and cm < 150_000:
                cm += int(lengths[j])
                j += 1
            stretch = arcs[i:j]
            closed = np.union1d(stretch, reverse_arcs(graph, stretch))
            if cm >= 30_000 and strongly_connected_without(graph, closed):
                minutes = (exits[i - 1] - depart) / 60
                return {
                    "id": "closure",
                    "label": "Road closes ahead",
                    "detail": f"{cm / 1e5:.1f} km of {BAND_NAMES[top].lower()} closes "
                    f"{(announce - depart) / 60:.0f} min into the drive, "
                    f"{minutes - (announce - depart) / 60:.0f} min ahead of the car",
                    "source": source,
                    "target": target,
                    "depart_s": depart,
                    "closure": {"at_s": float(announce), "arcs": stretch.tolist()},
                }
            i = j
        return None


# -- the traffic layer --------------------------------------------------------------------------


def layer(p: Playground) -> dict[str, Any]:
    """Roads to draw, both directions as one, with their slowdown in every epoch (percent of
    free-flow time, the slower direction). Road classes from the fastest down, while the
    shape points fit :data:`LAYER_POINT_BUDGET`."""
    graph = p.graph
    bands = speed_bands(graph)
    offsets = graph.geometry_offsets
    points = np.diff(offsets)
    lowest = 3
    while lowest > 0 and points[bands >= lowest - 1].sum() / 2 <= LAYER_POINT_BUDGET:
        lowest -= 1
    heads, tails = graph.arc_heads(), graph.arc_tails()
    lengths = graph.lengths_cm
    roads: dict[tuple[int, int, int], list[int]] = {}
    for a in np.flatnonzero(bands >= lowest).tolist():
        u, v = int(tails[a]), int(heads[a])
        roads.setdefault((min(u, v), max(u, v), int(lengths[a])), []).append(a)
    free = np.maximum(p.free_flow.astype(np.float64), 1.0)
    slow = np.round(100 * p.reality.times / free).astype(np.int64)  # (epochs, arcs)
    lat, lon = graph.geometry_lat, graph.geometry_lon
    out: dict[str, list[Any]] = {"arcs": [], "band": [], "line": [], "slow": []}
    for arcs in roads.values():
        a = arcs[0]
        lo, hi = int(offsets[a]), int(offsets[a + 1])
        out["arcs"].append(arcs)
        out["band"].append(int(bands[arcs].max()))
        out["line"].append(np.round(np.column_stack([lon[lo:hi], lat[lo:hi]]), 5).ravel().tolist())
        out["slow"].append(slow[:, arcs].max(axis=1).tolist())
    return {
        "city": p.city,
        "epochs": p.day.epochs,
        "epoch_s": float(p.day.starts[1] - p.day.starts[0]),
        "start_hour": WINDOW_START_HOUR,
        "classes": list(BAND_NAMES[lowest:]),
        "roads": len(roads),
        **out,
    }


# -- lock against snapshot, live -------------------------------------------------------------

_contention_lock = threading.Lock()


def contention(
    p: Playground, seconds: float, interval_s: float, readers: int, bin_ms: float = 10.0
) -> dict[str, Any]:
    """Readers query fresh services in both publication modes for ``seconds`` while a writer
    re-customizes the whole metric every ``interval_s``; every answer is then checked
    against a single-threaded replay of the writes. Reuses the benchmark's machinery."""
    from dispatch_sim.benchmark.routing import concurrency as bench

    dn = native.module()
    graph = p.graph
    order = np.ascontiguousarray(graph.dissection_order(), dtype=np.uint32)
    free = np.ascontiguousarray(graph.routing_weights, dtype=np.uint32)
    topology = graph.native_graph()
    rng = np.random.default_rng(11)
    starts = rng.integers(0, len(graph), 20_000).astype(np.uint32)
    goals = graph.target_nodes(rng.integers(0, len(graph), 20_000)).astype(np.uint32)
    ops: list[bench.Op] = []
    for e in np.linspace(0, p.day.epochs - 1, 4).astype(int).tolist():
        weights = graph.routing.weights(p.reality.times[e])
        ops.append(
            ("customize", np.empty(0, np.uint32), np.ascontiguousarray(weights, dtype=np.uint32))
        )
    bins = int(np.ceil(seconds * 1e3 / bin_ms))
    out: dict[str, Any] = {
        "seconds": seconds,
        "interval_ms": interval_s * 1e3,
        "readers": readers,
        "bin_ms": bin_ms,
        "modes": {},
    }
    for mode in ("lock", "snapshot"):
        service = dn.RoutingService(topology, order, free, mode)
        service.distances(starts[:100], goals[:100], 1)  # warm
        writer = bench.Writer(bench._static_apply(service), ops, interval_s)
        t0 = int(dn.steady_ns())
        writer.start()
        rec = service.load(starts, goals, readers, seconds, 3)
        writer.stop.set()
        writer.join()
        checked = bench._verify(graph, order, free, ops, writer.log, rec, starts, goals)
        latency = rec["latency_ns"].astype(np.int64)
        at = (rec["start_ns"].astype(np.int64) + latency - t0) / 1e6  # when each finished, ms
        slot = np.clip((at / bin_ms).astype(np.int64), 0, bins - 1)
        worst = np.zeros(bins, dtype=np.int64)
        np.maximum.at(worst, slot, latency)
        count = np.bincount(slot, minlength=bins)
        summary = bench._latency(latency)
        out["modes"][mode] = {
            "qps": len(latency) / seconds,
            "p50_us": summary["p50_us"],
            "p99_us": summary["p99_us"],
            "p999_us": summary["p999_us"],
            "max_us": summary["max_us"],
            "stalled": int((latency > 1_000_000).sum()),
            "worst_us": (worst / 1e3).round(1).tolist(),
            "count": count.tolist(),
            "writes": [
                {
                    "asked_ms": (r["asked_ns"] - t0) / 1e6,
                    "visible_ms": (r["visible_ns"] - t0) / 1e6,
                    "apply_ms": 1e3 * r["apply_seconds"],
                    "wait_ms": 1e3 * r["wait_seconds"],
                }
                for _, _, r in writer.log
            ],
            "checked": checked["answers"],
            "versions": checked["versions"],
            "memory_mb": service.memory_bytes / 2**20,
        }
    return out


def _readers() -> int:
    from dispatch_sim.benchmark.routing.concurrency import cores

    c = cores()
    fast = c.get("performance") or max(1, c["logical"] // 2)
    return max(2, min(4, fast - 1))


# -- state ------------------------------------------------------------------------------------

_playgrounds: dict[str, Playground] = {}
_build_lock = threading.Lock()


def playground(city: str) -> Playground:
    """The city's playground, built once even if the first requests race."""
    found = _playgrounds.get(city)
    if found is not None:
        return found
    if city not in cities():
        raise HTTPException(404, f"no playground for {city!r}; try one of {cities()}")
    if not native.available():
        raise HTTPException(503, "the playground needs the native routing core")
    with _build_lock:
        if city not in _playgrounds:
            mode = os.environ.get("DISPATCH_ROUTING_MODE", "snapshot")
            _playgrounds[city] = Playground(city, mode)
    return _playgrounds[city]


def reset() -> None:
    """Forget every playground (tests)."""
    with _build_lock:
        for p in _playgrounds.values():
            p.pool.shutdown()
        _playgrounds.clear()


# -- endpoints --------------------------------------------------------------------------------


def _junction(p: Playground, value: int, name: str) -> int:
    if not 0 <= value < len(p.graph):
        raise HTTPException(422, f"{name} must be a junction id in [0, {len(p.graph)})")
    return value


@router.get("")
def overview() -> dict[str, Any]:
    found = cities()
    return {
        "cities": [
            {"id": c, "name": NAMES.get(c, c.replace("_", " ")), "junctions": _junctions(c)}
            for c in found
        ],
        "default": found[0] if found else None,
        "native": native.available(),
        "window": {"start_hour": WINDOW_START_HOUR, "hours": WINDOW_HOURS},
    }


@router.get("/{city}")
def status(city: str) -> dict[str, Any]:
    p = playground(city)
    g = p.graph
    return {
        "city": city,
        "name": NAMES.get(city, city),
        "junctions": len(g),
        "arcs": len(p.free_flow),
        "routing_arcs": len(g.routing_weights),
        "turn_restrictions": len(g.turn_restrictions) if g.turn_restrictions is not None else 0,
        "mode": p.mode,
        "memory_mb": (p.live.memory_bytes() + p.free.memory_bytes()) / 2**20,
        "bounds": [float(g.lon.min()), float(g.lat.min()), float(g.lon.max()), float(g.lat.max())],
        "window": {
            "start_hour": WINDOW_START_HOUR,
            "hours": WINDOW_HOURS,
            "epoch_s": float(p.day.starts[1] - p.day.starts[0]),
        },
        "traffic_at_s": float(p.day.starts[p.epoch]),
        "versions": p.versions,
        "closures": p.closure_roads(),
        "last": p.last,
        "history": list(p.history),
        "examples": p.examples,
        "readers": _readers(),
    }


@router.get("/{city}/layer")
def traffic_layer(city: str, request: Request) -> Response:
    body = playground(city).layer_gz
    if "gzip" in request.headers.get("accept-encoding", ""):
        return Response(body, media_type="application/json", headers={"content-encoding": "gzip"})
    return Response(gzip.decompress(body), media_type="application/json")


@router.get("/{city}/snap")
def snap(
    city: str, lat: float = Query(ge=-90, le=90), lon: float = Query(ge=-180, le=180)
) -> dict[str, Any]:
    p = playground(city)
    j = p.graph.nearest_node(Location(lat, lon))
    return {"junction": j, "lat": float(p.graph.lat[j]), "lon": float(p.graph.lon[j])}


@router.get("/{city}/trip")
def trip(
    city: str,
    source: int,
    target: int,
    depart_s: float | None = Query(default=None, ge=0, le=WINDOW_HOURS * 3600),
    arrive_by_s: float | None = Query(default=None, ge=0, le=(WINDOW_HOURS + 3) * 3600),
) -> dict[str, Any]:
    p = playground(city)
    source, target = _junction(p, source, "source"), _junction(p, target, "target")
    if (depart_s is None) == (arrive_by_s is None):
        raise HTTPException(422, "give depart_s or arrive_by_s")
    if source == target:
        raise HTTPException(422, "pick two different places")
    try:
        out = p.trip(source, target, depart_s, arrive_by_s)
    except UnreachableError as exc:
        raise HTTPException(404, str(exc)) from exc
    out["service"] = _service(p)
    return out


def _service(p: Playground) -> dict[str, Any]:
    return {"versions": p.versions, "last": p.last, "history": list(p.history)}


@router.get("/{city}/reroute")
def reroute(
    city: str,
    via: int,
    target: int,
    at_s: float = Query(ge=0, le=(WINDOW_HOURS + 3) * 3600),
    planner: str = Query(default="forecast", pattern="^(forecast|live)$"),
) -> dict[str, Any]:
    """Plan again from a car leaving arc ``via`` at ``at_s``: what a navigator does when a
    road ahead closes or the traffic changes."""
    p = playground(city)
    target = _junction(p, target, "target")
    if not 0 <= via < len(p.free_flow):
        raise HTTPException(422, f"via must be an arc id in [0, {len(p.free_flow)})")
    if int(p.graph.arc_heads()[via]) == target:
        raise HTTPException(422, "the car is already there")
    try:
        out = p.reroute(planner, via, at_s, target)
    except UnreachableError as exc:
        raise HTTPException(404, str(exc)) from exc
    out["service"] = _service(p)
    return out


@router.get("/{city}/profile")
def profile(city: str, source: int, target: int) -> dict[str, Any]:
    p = playground(city)
    source, target = _junction(p, source, "source"), _junction(p, target, "target")
    if source == target:
        raise HTTPException(422, "pick two different places")
    try:
        return p.profile(source, target)
    except UnreachableError as exc:
        raise HTTPException(404, str(exc)) from exc


class ClosureChange(BaseModel):
    """Original arc ids; each closes or reopens together with the arcs running the other
    way along the same road."""

    close: list[int] = Field(default_factory=list, max_length=1000)
    reopen: list[int] = Field(default_factory=list, max_length=100_000)


def _closures_reply(p: Playground) -> dict[str, Any]:
    return {"closures": p.closure_roads(), **_service(p)}


@router.post("/{city}/closures")
def change_closures(city: str, change: ClosureChange) -> dict[str, Any]:
    p = playground(city)
    arcs = len(p.free_flow)
    if not all(0 <= a < arcs for a in change.close + change.reopen):
        raise HTTPException(422, f"arc ids must be in [0, {arcs})")
    p.change_closures(
        np.array(change.close, dtype=np.int64), np.array(change.reopen, dtype=np.int64)
    )
    return _closures_reply(p)


@router.delete("/{city}/closures")
def clear_closures(city: str) -> dict[str, Any]:
    p = playground(city)
    p.change_closures(np.empty(0, dtype=np.int64), np.flatnonzero(p.closed))
    return _closures_reply(p)


class ContentionRequest(BaseModel):
    seconds: float = Field(default=1.0, ge=0.1, le=3.0)
    interval_ms: float = Field(default=100.0, ge=10.0, le=1000.0)


@router.post("/{city}/contention")
def run_contention(city: str, request: ContentionRequest) -> dict[str, Any]:
    p = playground(city)
    if not _contention_lock.acquire(blocking=False):
        raise HTTPException(409, "an experiment is already running")
    try:
        return contention(p, request.seconds, request.interval_ms / 1e3, _readers())
    finally:
        _contention_lock.release()
