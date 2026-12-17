"""Routing endpoints: routes from many concurrent requests while traffic changes.

One :class:`~dispatch_sim.geo.road.service.RouteService` per process, built on first use
for the city in ``DISPATCH_ROUTING_CITY`` (default Madison) with the publication mode in
``DISPATCH_ROUTING_MODE`` (``snapshot``, the default, or ``lock``). The endpoints are plain
``def`` functions, so FastAPI runs them on its thread pool, and the native calls release the
GIL: requests are answered in parallel, and a traffic update never blocks them (snapshot) or
blocks them only while it is applied (lock). Every answer says which version of the traffic
it was computed under.

Time-dependent routes use a seeded synthetic forecast of the next two hours (an oracle on a
synthetic day, ``FORECAST_SEED``); times are seconds from the forecast's start.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from dispatch_sim.geo.road import RoadGraph, native
from dispatch_sim.geo.road.graph import CLOSED, UnreachableError
from dispatch_sim.geo.road.service import RouteService

router = APIRouter(prefix="/api/routing", tags=["routing"])

FORECAST_SEED = 2026
FORECAST_HOURS = 2.0
#: Arcs one traffic request may change. A whole epoch goes through ``epoch_seed``.
MAX_CHANGED_ARCS = 10_000


@dataclass
class _State:
    city: str
    graph: RoadGraph
    service: RouteService
    tails: np.ndarray


_state: _State | None = None
_state_lock = threading.Lock()


def state() -> _State:
    """The process's routing service, built once even if the first requests race."""
    global _state
    if _state is None:
        with _state_lock:
            if _state is None:
                _state = _build(
                    os.environ.get("DISPATCH_ROUTING_CITY", "madison"),
                    os.environ.get("DISPATCH_ROUTING_MODE", "snapshot"),
                )
    return _state


def reset() -> None:
    """Forget the service (tests, or to rebuild with another city or mode)."""
    global _state
    with _state_lock:
        _state = None
    _epoch_weights.cache_clear()


def _build(city: str, mode: str) -> _State:
    from dispatch_sim.traffic import synthetic_schedule, td

    if not native.available():
        raise HTTPException(503, "routing needs the native routing core")
    if city not in RoadGraph.available():
        raise HTTPException(503, f"no road graph for {city!r}")
    graph = RoadGraph.for_city(city, metric="time")
    service = RouteService(graph, mode=mode, time_dependent=True)
    day = synthetic_schedule(graph, seed=FORECAST_SEED, duration_s=FORECAST_HOURS * 3600)
    service.install_forecast(td.oracle(day, np.asarray(graph.free_flow), 0.0))
    return _State(city, graph, service, graph.arc_tails())


def epoch_weights(graph: RoadGraph, seed: int) -> np.ndarray:
    """Routing weights for one synthetic traffic epoch: every road re-timed, a few closed."""
    from dispatch_sim.traffic import synthetic_schedule

    schedule = synthetic_schedule(graph, seed=seed, duration_s=1200, closures_per_hour=20)
    roads = schedule.weights(1, np.asarray(graph.free_flow))
    return np.ascontiguousarray(graph.routing.weights(roads), dtype=np.uint32)


@lru_cache(maxsize=8)
def _epoch_weights(seed: int) -> np.ndarray:
    """:func:`epoch_weights` for the service's graph (cached: building one takes a while)."""
    return epoch_weights(state().graph, seed)


def _junction(s: _State, value: int, name: str) -> int:
    if not 0 <= value < len(s.graph):
        raise HTTPException(422, f"{name} must be a junction id in [0, {len(s.graph)})")
    return value


def _path(s: _State, source: int, arcs: np.ndarray) -> list[list[float]]:
    nodes = [source, *s.graph.arc_heads()[arcs].tolist()] if len(arcs) else [source]
    return [[round(float(s.graph.lat[v]), 6), round(float(s.graph.lon[v]), 6)] for v in nodes]


@router.get("")
def status() -> dict[str, Any]:
    s = state()
    return {
        "city": s.city,
        "mode": s.service.mode,
        "junctions": len(s.graph),
        "arcs": len(s.tails),
        "version": s.service.version,
        "forecast_version": s.service.forecast_version,
        "forecast_hours": FORECAST_HOURS,
        "memory_mb": s.service.memory_bytes() / 2**20,
    }


@router.get("/route")
def route(
    source: int,
    target: int,
    depart_s: float | None = Query(default=None, ge=0),
    arrive_by_s: float | None = Query(default=None, ge=0),
    geometry: bool = True,
) -> dict[str, Any]:
    """The fastest route under the traffic in force; or, given ``depart_s``, the earliest
    arrival under the forecast; or, given ``arrive_by_s``, the latest departure that makes
    it."""
    s = state()
    source, target = _junction(s, source, "source"), _junction(s, target, "target")
    if depart_s is not None and arrive_by_s is not None:
        raise HTTPException(422, "give depart_s or arrive_by_s, not both")
    out: dict[str, Any] = {"source": source, "target": target}
    try:
        if depart_s is None and arrive_by_s is None:
            r = s.service.route(source, target)
            arcs, version = r.arcs, r.version
            out |= {"kind": "fastest", "seconds": r.cost}
        elif depart_s is not None:
            t = s.service.leave_at(source, target, round(depart_s * 100))
            arcs, version = t.arcs, t.version
            out |= {"kind": "leave_at", "depart_s": depart_s, "arrive_s": t.time_cs / 100}
        else:
            assert arrive_by_s is not None
            t = s.service.arrive_by(source, target, round(arrive_by_s * 100))
            arcs, version = t.arcs, t.version
            out |= {"kind": "arrive_by", "depart_s": t.time_cs / 100, "arrive_by_s": arrive_by_s}
    except UnreachableError as exc:
        raise HTTPException(404, str(exc)) from exc
    out |= {"version": version, "roads": len(arcs)}
    if geometry:
        out["path"] = _path(s, source, arcs)
    return out


class TrafficUpdate(BaseModel):
    """Close or reopen roads (arc ids; reopening restores free flow), or replace every
    road's time with a synthetic traffic epoch."""

    close: list[int] = Field(default_factory=list, max_length=MAX_CHANGED_ARCS)
    reopen: list[int] = Field(default_factory=list, max_length=MAX_CHANGED_ARCS)
    epoch_seed: int | None = Field(default=None, ge=0)


@router.post("/traffic")
def traffic(update: TrafficUpdate) -> dict[str, Any]:
    s = state()
    roads = update.close + update.reopen
    if update.epoch_seed is not None and roads:
        raise HTTPException(422, "an epoch replaces every road: send closures separately")
    if update.epoch_seed is None and not roads:
        raise HTTPException(422, "nothing to change")
    if roads and not all(0 <= a < len(s.tails) for a in roads):
        raise HTTPException(422, f"arc ids must be in [0, {len(s.tails)})")
    if update.epoch_seed is not None:
        report = s.service.set_all_weights(_epoch_weights(update.epoch_seed))
    else:
        arcs = np.array(roads, dtype=np.int64)
        base = np.asarray(s.graph.weights, dtype=np.uint32)[arcs]
        weights = np.where(np.arange(len(arcs)) < len(update.close), CLOSED, base)
        # An arc both closed and reopened ends reopened: the last word wins.
        last = {int(a): int(w) for a, w in zip(arcs, weights, strict=True)}
        report = s.service.set_weights(
            np.array(list(last), dtype=np.int64), np.array(list(last.values()), dtype=np.uint32)
        )
    return {
        "version": int(report["version"]),
        "freshness_ms": (report["visible_ns"] - report["asked_ns"]) / 1e6,
        "wait_ms": 1e3 * report["wait_seconds"],
        "apply_ms": 1e3 * report["apply_seconds"],
        "publish_ms": 1e3 * report["publish_seconds"],
        "full_customization": bool(report["customization"]["full"]),
    }
