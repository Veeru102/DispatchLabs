"""Travel times that depend on when a road is entered, and stay FIFO.

A :class:`~dispatch_sim.traffic.schedule.TrafficSchedule` gives each arc one travel time
per epoch. The obvious way to drive it, an arc takes the time of the epoch it is *entered*
in, is not FIFO: a car entering a road one second before the evening peak lifts can leave it
after a car that entered one second later, at the faster speed. A router cannot be exact on
such a network (waiting would sometimes pay), and on the Phase 3 schedules it was measurably
beaten by its own snapshot route.

Here a car moves along an arc at the *speed* of the epoch it is in, and changes speed at
the epoch boundary mid-arc (Ichoua, Gendreau and Potvin, 2003). Arriving later never means
leaving earlier, so earliest-arrival search (time-dependent Dijkstra, and A* with a
lower-bound potential) is exact.

The arithmetic is integer centiseconds, the unit of every arc time, so Python and the
native router agree to the centisecond. An arc of ``T0`` cs entered at ``t`` with an epoch
boundary at ``end < t + T0`` has ``T0 - (end - t)`` cs of epoch-0 driving left, which is
``ceil((T0 - (end - t)) * T1 / T0)`` cs at the next epoch's speed; repeat at each boundary.
Every step is non-decreasing in ``t``, so the whole is (FIFO), and rounding up means no arc
is ever quicker than its fastest epoch allows (so a per-arc minimum is a valid lower bound).
"""

from __future__ import annotations

import heapq
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from dispatch_sim.geo.road import RoadGraph
    from dispatch_sim.traffic.schedule import TrafficSchedule

#: Centiseconds per second: arc times, and every time in this module, are centiseconds.
CS = 100


def to_cs(seconds: float) -> int:
    """A simulated time in whole centiseconds, rounded up: nobody sets off early."""
    return math.ceil(round(seconds * CS, 6))


def exit_time(t: int, epoch: int, starts: np.ndarray, time_in: Callable[[int], int]) -> int:
    """When an arc entered at ``t`` (cs, in ``epoch``) is left, under IGP.

    ``starts``: epoch start times in cs, the last epoch running for ever. ``time_in(e)``:
    the arc's time at epoch ``e``'s speed, cs. An arc with time 0 (the expanded graph's
    arrival arcs) is left as it is entered.
    """
    rem = time_in(epoch)
    while True:
        end = int(starts[epoch + 1]) if epoch + 1 < len(starts) else None
        if end is None or t + rem <= end:
            return t + rem
        whole = time_in(epoch)
        epoch += 1
        nxt = time_in(epoch)
        rem = -((rem - (end - t)) * nxt // -whole)  # ceil, exactly, in integers
        t = end


def epoch_of(t: int, starts: np.ndarray) -> int:
    """The epoch in force at ``t`` (cs)."""
    return max(0, int(np.searchsorted(starts, t, side="right")) - 1)


# -- a time-dependent metric ------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class TimeDependentMetric:
    """Arc times epoch by epoch, as one planner foresees them, and the arcs it knows to be
    closed. ``times[e, arc]`` is the arc's time at epoch ``e``'s speed (cs, finite, at
    least 1); the last epoch holds for ever. Arcs are the graph's original arcs.

    Closures are not forecast: a planner treats the closures in force when it plans as
    lasting the whole trip, and knows nothing of later ones. Nobody predicts a crash.
    """

    label: str
    starts: np.ndarray  # int64 cs
    times: np.ndarray  # (epochs, arcs) uint32 cs
    closed: np.ndarray  # bool per arc

    def __post_init__(self) -> None:
        if self.times.ndim != 2 or self.times.shape[0] != len(self.starts):
            raise ValueError("one row of arc times per epoch")
        if self.times.shape[1] != len(self.closed):
            raise ValueError("one closed flag per arc")
        if (self.times == 0).any() or (self.times.astype(np.uint64) >= 2**32 - 1).any():
            raise ValueError("arc times must be finite and at least 1 cs")

    @property
    def epochs(self) -> int:
        return len(self.starts)

    def exit(self, t: int, arc: int) -> int:
        times = self.times
        return exit_time(t, epoch_of(t, self.starts), self.starts, lambda e: int(times[e, arc]))

    def arrival(self, arcs: np.ndarray, t: int) -> int:
        """When ``arcs``, entered in turn from ``t`` (cs), are done. Ignores closures."""
        for arc in np.asarray(arcs).tolist():
            t = self.exit(t, arc)
        return t

    def lower_bounds(self) -> np.ndarray:
        """Per arc, no traversal under this metric is quicker (uint32; CLOSED if closed)."""
        out = self.times.min(axis=0).astype(np.uint32)
        out[self.closed] = np.uint32(2**32 - 1)
        return out

    def static(self) -> bool:
        return self.epochs == 1


def _closed_now(schedule: TrafficSchedule, epoch: int, arcs: int) -> np.ndarray:
    closed = np.zeros(arcs, dtype=bool)
    closed[schedule.closed(epoch)] = True
    return closed


def snapshot(schedule: TrafficSchedule, free_flow: np.ndarray, now: float) -> TimeDependentMetric:
    """Conditions in force now, held for ever: what a live-traffic router plans with."""
    e = epoch_of(to_cs(now), schedule.starts_cs)
    return TimeDependentMetric(
        label="snapshot",
        starts=np.zeros(1, dtype=np.int64),
        times=schedule.traversal(e, free_flow)[None, :],
        closed=_closed_now(schedule, e, len(free_flow)),
    )


def oracle(schedule: TrafficSchedule, free_flow: np.ndarray, now: float) -> TimeDependentMetric:
    """The traffic that will actually happen, every epoch of it (closures excepted): an
    upper bound on what any forecast can achieve, not something a planner could have."""
    e = epoch_of(to_cs(now), schedule.starts_cs)
    return TimeDependentMetric(
        label="oracle",
        starts=schedule.starts_cs,
        times=np.stack([schedule.traversal(i, free_flow) for i in range(schedule.epochs)]),
        closed=_closed_now(schedule, e, len(free_flow)),
    )


def profiled(
    schedule: TrafficSchedule, profile: TrafficSchedule, free_flow: np.ndarray, now: float
) -> TimeDependentMetric:
    """A typical day's traffic (``profile``: same epochs, built from *other* days), plus
    the closures in force now: a historical forecast."""
    if not np.array_equal(profile.starts, schedule.starts):
        raise ValueError("the profile must have the schedule's epochs")
    e = epoch_of(to_cs(now), schedule.starts_cs)
    return TimeDependentMetric(
        label="profile",
        starts=schedule.starts_cs,
        times=np.stack([profile.traversal(i, free_flow) for i in range(profile.epochs)]),
        closed=_closed_now(schedule, e, len(free_flow)),
    )


def blended(
    schedule: TrafficSchedule,
    profile: TrafficSchedule,
    free_flow: np.ndarray,
    now: float,
    horizon_s: float = 1800.0,
) -> TimeDependentMetric:
    """Now's conditions fading into the profile: each arc's deviation from its profile time
    now (a ratio) decays by ``exp(-dt / horizon_s)`` over the time ``dt`` until an epoch
    starts. Current conditions predict the next few minutes; history predicts the rest."""
    base = profiled(schedule, profile, free_flow, now)
    t = to_cs(now)
    e = epoch_of(t, schedule.starts_cs)
    live = schedule.traversal(e, free_flow).astype(np.float64)
    ratio = live / base.times[e].astype(np.float64)
    times = base.times.astype(np.float64)
    for i in range(e, base.epochs):
        dt = max(0.0, (float(schedule.starts_cs[i]) - t) / CS)
        times[i] *= ratio ** math.exp(-dt / horizon_s)
    times[:e] = times[e]  # never asked for, kept valid
    return TimeDependentMetric(
        label=f"blend ({horizon_s / 60:g} min)",
        starts=base.starts,
        times=np.clip(np.ceil(times), 1, 2**32 - 2).astype(np.uint32),
        closed=base.closed,
    )


# -- earliest arrival, in Python ---------------------------------------------------------------


def routing_times(graph: RoadGraph, metric: TimeDependentMetric) -> np.ndarray:
    """``metric.times`` on the graph's routing arcs (0 on arrival arcs, which take no time)."""
    routing = graph.routing
    if not routing.expanded:
        return metric.times
    out = np.zeros((metric.epochs, len(routing.origin)), dtype=np.uint32)
    real = routing.origin >= 0
    out[:, real] = metric.times[:, routing.origin[real]]
    return out


def earliest_arrival(
    graph: RoadGraph,
    metric: TimeDependentMetric,
    source: int,
    target: int,
    depart: int,
    arrived_by: int | None = None,
) -> tuple[int, np.ndarray]:
    """Time-dependent Dijkstra: the earliest arrival at ``target`` (cs) setting off from
    ``source`` at ``depart``, and the original arcs of a route achieving it. Exact because
    the metric is FIFO. The plain reference implementation the native router is checked
    against; slow (pure Python), so only for small graphs and tests."""
    routing = graph.routing
    times = routing_times(graph, metric)
    closed = np.zeros(len(routing.origin), dtype=bool)
    real = routing.origin >= 0
    closed[real] = metric.closed[routing.origin[real]]
    start, goal = routing.start_node(source, arrived_by), graph.target_node(target)
    if start == goal:
        return depart, np.empty(0, dtype=np.int64)
    indptr, heads, starts = routing.indptr, routing.heads, metric.starts
    best = {start: depart}
    via: dict[int, int] = {}
    heap = [(depart, start)]
    done: set[int] = set()
    while heap:
        t, v = heapq.heappop(heap)
        if v in done:
            continue
        done.add(v)
        if v == goal:
            break
        epoch = epoch_of(t, starts)
        for a in range(int(indptr[v]), int(indptr[v + 1])):
            if closed[a]:
                continue
            w = int(heads[a])
            arrive = exit_time(t, epoch, starts, lambda e, a=a: int(times[e, a]))  # type: ignore[misc]
            if arrive < best.get(w, 2**63):
                best[w] = arrive
                via[w] = a
                heapq.heappush(heap, (arrive, w))
    if goal not in done:
        from dispatch_sim.geo.road.graph import UnreachableError

        raise UnreachableError(f"no route from junction {source} to {target}")
    arcs = []
    v = goal
    while v != start:
        a = via[v]
        arcs.append(a)
        v = int(np.searchsorted(indptr, a, side="right")) - 1
    origin = routing.origin[np.asarray(arcs[::-1], dtype=np.int64)]
    return best[goal], origin[origin >= 0]


# -- earliest arrival, native -------------------------------------------------------------------


def routing_metric(graph: RoadGraph, metric: TimeDependentMetric) -> tuple[Any, Any, Any]:
    """``metric`` on the routing graph's arcs, as the native core takes it: epoch starts,
    epoch-major arc times (flattened) and a closed flag per routing arc."""
    routing = graph.routing
    times = routing_times(graph, metric)
    closed = np.zeros(len(routing.origin), dtype=np.uint8)
    real = routing.origin >= 0
    closed[real] = metric.closed[routing.origin[real]]
    return metric.starts, np.ascontiguousarray(times).ravel(), closed


class Router:
    """The native time-dependent router over one graph, for one metric at a time.

    :meth:`use` installs a metric: its arc times go to the router, and its per-arc lower
    bounds customize a second hierarchy (the graph's own keeps the metric in force for
    everything else), whose distances are the A* potentials. ``algorithm`` "astar" (the
    default) or "dijkstra" give identical arrival times; A* searches less.
    """

    def __init__(self, graph: RoadGraph) -> None:
        from dispatch_sim.geo.road import native

        self.graph = graph
        self._router = native.module().TDRouter(graph.native_graph())
        self._lower: Any = None
        self.metric: TimeDependentMetric | None = None
        self.install_seconds = 0.0

    def use(self, metric: TimeDependentMetric) -> None:
        if metric is self.metric:
            return
        started = time.perf_counter()
        self._router.set_metric(*routing_metric(self.graph, metric))
        lower = self.graph.routing.weights(metric.lower_bounds())
        if self._lower is None:
            self._lower = self.graph.customizable_hierarchy(lower)
        else:
            self._lower.customize(np.ascontiguousarray(lower, dtype=np.uint32))
        self.metric = metric
        self.install_seconds = time.perf_counter() - started

    def route(
        self,
        source: int,
        target: int,
        depart: int,
        arrived_by: int | None = None,
        algorithm: str = "astar",
    ) -> tuple[int, np.ndarray]:
        """Earliest arrival (cs) and the original arcs of a route achieving it."""
        routing = self.graph.routing
        start, goal = routing.start_node(source, arrived_by), self.graph.target_node(target)
        if start == goal:
            return depart, np.empty(0, dtype=np.int64)
        if algorithm == "astar":
            arrive = self._router.astar(start, goal, depart, self._lower.hierarchy)
        elif algorithm == "dijkstra":
            arrive = self._router.dijkstra(start, goal, depart)
        else:
            raise ValueError(f"unknown algorithm {algorithm!r}")
        if arrive < 0:
            from dispatch_sim.geo.road.graph import UnreachableError

            raise UnreachableError(f"no route from junction {source} to {target}")
        arcs = np.asarray(self._router.path_arcs(start, goal), dtype=np.int64)
        origin = routing.origin[arcs]
        return int(arrive), origin[origin >= 0]

    def latest_departure(
        self, source: int, target: int, deadline: int, algorithm: str = "astar"
    ) -> tuple[int, np.ndarray]:
        """Latest departure (cs) that still arrives by ``deadline``, and the original arcs of
        the route to drive: leaving then along them arrives by the deadline (FIFO makes this
        exact; tests/check_ch.cpp checks it against bisection over :meth:`route`)."""
        routing = self.graph.routing
        start, goal = routing.start_node(source), self.graph.target_node(target)
        if start == goal:
            return deadline, np.empty(0, dtype=np.int64)
        if algorithm not in ("astar", "dijkstra"):
            raise ValueError(f"unknown algorithm {algorithm!r}")
        lower = self._lower.hierarchy if algorithm == "astar" else None
        leave = self._router.latest_departure(start, goal, deadline, lower)
        if leave is None:
            from dispatch_sim.geo.road.graph import UnreachableError

            raise UnreachableError(f"no route from junction {source} to {target}")
        arcs = np.asarray(self._router.path_arcs(start, goal), dtype=np.int64)
        origin = routing.origin[arcs]
        return int(leave), origin[origin >= 0]

    def arrivals(self, source: int, depart: int, targets: np.ndarray) -> np.ndarray:
        """Earliest arrival (cs, -1 if none) at each junction of ``targets``."""
        goals = self.graph.target_nodes(targets).astype(np.uint32)
        return np.asarray(self._router.one_to_many(source, depart, goals))

    def time_queries(
        self, sources: np.ndarray, targets: np.ndarray, departs: np.ndarray, algorithm: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Arrivals, nanoseconds and settled nodes per query, timed in C++."""
        lower = self._lower.hierarchy if algorithm == "astar" else None
        out = self._router.time_queries(
            np.asarray(sources, dtype=np.uint32),
            self.graph.target_nodes(targets).astype(np.uint32),
            np.asarray(departs, dtype=np.int64),
            lower,
        )
        return tuple(np.asarray(x) for x in out)  # type: ignore[return-value]

    @property
    def memory_bytes(self) -> int:
        lower = self._lower.memory_bytes if self._lower is not None else 0
        return int(self._router.memory_bytes) + int(lower)
