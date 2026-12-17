"""Routing for many concurrent callers while traffic changes.

:class:`RoadGraph` serves one caller: its native query object and customizable hierarchy are
neither thread-safe nor safe to query while traffic re-customizes them (corrections C11). The
simulation never needs more, since it is a single deterministic thread. A server does: many
requests at once, and traffic updates arriving among them.

:class:`RouteService` wraps the native ``RoutingService`` (static shortest paths under the
metric in force) and, optionally, ``TDService`` (time-dependent leave-at and arrive-by routes
under a forecast). Every answer is computed against one published version of the metric and
carries its number; the native calls release the GIL, so Python threads (a FastAPI thread
pool, for one) run them in parallel. ``mode`` picks how versions are published: ``"snapshot"``
(readers never wait; a write copies the hierarchy) or ``"lock"`` (a reader-writer lock; no
copies, but a write waits for readers and readers wait for it). ``docs/routing_concurrency.md``
measures the two.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from dispatch_sim.geo.road import native
from dispatch_sim.geo.road.build import WEIGHT_SCALE

if TYPE_CHECKING:
    from dispatch_sim.geo.road.graph import RoadGraph
    from dispatch_sim.traffic.td import TimeDependentMetric

MODES = ("snapshot", "lock")


@dataclass(frozen=True, slots=True)
class Route:
    """A static route: cost in the graph's unit (metres or seconds), the original arcs to
    drive, and the metric version it was computed under."""

    cost: float
    arcs: np.ndarray
    version: int


@dataclass(frozen=True, slots=True)
class TimedRoute:
    """A time-dependent route. ``time_cs`` is the arrival (leave at) or the latest
    departure (arrive by), in centiseconds."""

    time_cs: int
    arcs: np.ndarray
    version: int
    settled: int


class RouteService:
    """Concurrent routing over ``graph``'s routing graph (turn restrictions included)."""

    def __init__(
        self,
        graph: RoadGraph,
        *,
        mode: str = "snapshot",
        time_dependent: bool = False,
        history: int = 8,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        dn = native.module()
        self.graph = graph
        self.mode = mode
        order = np.ascontiguousarray(graph.dissection_order(), dtype=np.uint32)
        weights = np.array(graph.routing_weights, dtype=np.uint32)
        topology = graph.native_graph()
        self._static: Any = dn.RoutingService(topology, order, weights, mode)
        self._td: Any = dn.TDService(topology, order, mode) if time_dependent else None
        # The routing weights of recent versions, to pick among parallel arcs exactly as the
        # version that answered would: a route's arcs then cost what it reported. Readers
        # only ever look one up by key or read `_latest`, both single atomic steps.
        self._weights: OrderedDict[int, np.ndarray] = OrderedDict({1: weights})
        self._latest = weights
        self._history = history
        self._write = threading.Lock()

    # -- writers -----------------------------------------------------------------------------

    def set_weights(self, arcs: np.ndarray, weights: np.ndarray) -> dict[str, Any]:
        """Give original arcs new weights (the graph's integer unit; ``2**32 - 1`` closes an
        arc), everywhere they appear in the routing graph."""
        arcs = np.asarray(arcs, dtype=np.int64)
        weights = np.asarray(weights, dtype=np.uint32)
        routing = self.graph.routing
        routed = routing.routing_arcs_of(arcs)
        # Expanded junctions copy an arc; each copy takes its original's weight.
        by_arc = dict(zip(arcs.tolist(), weights.tolist(), strict=True))
        values = np.array([by_arc[int(a)] for a in routing.origin[routed]], dtype=np.uint32)
        with self._write:
            current = self._latest.copy()
            current[routed] = values
            # Known before the write is visible, so no reader ever gets ahead of it.
            report: dict[str, Any] = self._publish(
                current, lambda: self._static.update(routed.astype(np.uint32), values)
            )
        return report

    def set_all_weights(self, routing_weights: np.ndarray) -> dict[str, Any]:
        """Replace every routing arc's weight (a new traffic epoch)."""
        weights = np.ascontiguousarray(routing_weights, dtype=np.uint32)
        with self._write:
            report: dict[str, Any] = self._publish(
                weights.copy(), lambda: self._static.customize(weights)
            )
        return report

    def install_forecast(self, metric: TimeDependentMetric) -> dict[str, Any]:
        """Publish a time-dependent forecast for leave-at and arrive-by routes."""
        from dispatch_sim.traffic.td import routing_metric

        if self._td is None:
            raise RuntimeError("this service was built without time_dependent=True")
        report: dict[str, Any] = self._td.install(*routing_metric(self.graph, metric))
        return report

    def _publish(self, weights: np.ndarray, write: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        """Record the weights of the version ``write`` will publish, then write. Called with
        ``_write`` held, so the version is known in advance and no reader can see it first."""
        expected = self.version + 1
        self._remember(expected, weights)
        report = write()
        if int(report["version"]) != expected:
            raise RuntimeError("the native service was written to from outside RouteService")
        return report

    def _remember(self, version: int, weights: np.ndarray) -> None:
        self._weights[version] = weights
        self._latest = weights
        while len(self._weights) > self._history:
            self._weights.popitem(last=False)

    # -- readers -----------------------------------------------------------------------------

    def route(self, source: int, target: int, arrived_by: int | None = None) -> Route:
        """The shortest route between two junctions under the metric in force.
        ``arrived_by``: the arc a car reached ``source`` along without stopping, so the
        route obeys the turn restrictions at ``source``."""
        from dispatch_sim.geo.road.graph import UnreachableError, _cheapest_arcs

        routing = self.graph.routing
        start, goal = routing.start_node(source, arrived_by), self.graph.target_node(target)
        cm, nodes, version = self._static.path(start, goal)
        if cm < 0:
            raise UnreachableError(f"no route from junction {source} to {target}")
        weights = self._weights.get(int(version))
        if weights is None:  # superseded more than `history` writes ago, mid-query
            weights = self._latest
        arcs = _cheapest_arcs(routing.indptr, routing.heads, weights, np.asarray(nodes))
        origin = routing.origin[arcs]
        return Route(float(cm) / WEIGHT_SCALE, origin[origin >= 0], int(version))

    def cost(self, source: int, target: int) -> tuple[float, int]:
        """Shortest-route cost between two junctions and the version it came from."""
        start = self.graph.routing.start_node(source)
        cm, version = self._static.distance(start, self.graph.target_node(target))
        return (float(cm) / WEIGHT_SCALE if cm >= 0 else float("inf")), int(version)

    def matrix(
        self, sources: np.ndarray, targets: np.ndarray, threads: int = 1
    ) -> tuple[np.ndarray, int]:
        """Cost matrix between junctions, all from one version, on ``threads`` threads."""
        routing = self.graph.routing
        starts = np.array([routing.start_node(int(s)) for s in sources], dtype=np.uint32)
        goals = self.graph.target_nodes(np.asarray(targets)).astype(np.uint32)
        cm, version = self._static.table(starts, goals, threads)
        out = np.where(cm >= 0, cm.astype(np.float64) / WEIGHT_SCALE, np.inf)
        return out, int(version)

    def leave_at(
        self,
        source: int,
        target: int,
        depart_cs: int,
        astar: bool = True,
        arrived_by: int | None = None,
    ) -> TimedRoute:
        """Earliest arrival leaving ``source`` at ``depart_cs``, under the forecast
        (``arrived_by`` as for :meth:`route`)."""
        return self._timed("leave_at", source, target, depart_cs, astar, arrived_by)

    def arrive_by(
        self, source: int, target: int, deadline_cs: int, astar: bool = True
    ) -> TimedRoute:
        """Latest departure from ``source`` that reaches ``target`` by ``deadline_cs``."""
        return self._timed("arrive_by", source, target, deadline_cs, astar)

    def _timed(
        self,
        kind: str,
        source: int,
        target: int,
        when: int,
        astar: bool,
        arrived_by: int | None = None,
    ) -> TimedRoute:
        from dispatch_sim.geo.road.graph import UnreachableError

        if self._td is None:
            raise RuntimeError("this service was built without time_dependent=True")
        routing = self.graph.routing
        start, goal = routing.start_node(source, arrived_by), self.graph.target_node(target)
        time_cs, arcs, version, settled = getattr(self._td, kind)(start, goal, int(when), astar)
        if time_cs is None:
            raise UnreachableError(f"no route from junction {source} to {target}")
        origin = routing.origin[np.asarray(arcs, dtype=np.int64)]
        return TimedRoute(int(time_cs), origin[origin >= 0], int(version), int(settled))

    # -- introspection -----------------------------------------------------------------------

    @property
    def version(self) -> int:
        return int(self._static.version)

    @property
    def forecast_version(self) -> int:
        return int(self._td.version) if self._td is not None else 0

    @property
    def native(self) -> Any:
        """The native static service (benchmarks drive it directly)."""
        return self._static

    @property
    def native_td(self) -> Any:
        return self._td

    def memory_bytes(self) -> int:
        td = int(self._td.memory_bytes) if self._td is not None else 0
        return int(self._static.memory_bytes) + td
