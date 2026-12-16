"""Travel on a road network whose travel times change during the run.

Two metrics are in play, and keeping them apart is the point of the model:

* **What the dispatcher plans with.** ``planning="live"`` sees the traffic in force right
  now (a snapshot of the current epoch). ``planning="free-flow"`` sees free-flow times, plus
  closures, which are public. Every cost a strategy compares (:meth:`cost` and friends),
  every route a leg starts on, and every predicted arrival comes from this metric, through
  the graph's customizable hierarchy.
* **What actually happens.** A leg is driven arc by arc at the speed the schedule gives each
  arc in the epoch in force, changing speed mid-arc at an epoch boundary (FIFO: see
  :mod:`dispatch_sim.traffic.td`). A leg that runs across a boundary is therefore costed
  exactly under the piecewise schedule, not under the snapshot it was planned with. If the
  next arc has closed by the time the dasher reaches it, the dasher stops at that junction
  and the engine plans again from there.

``live`` and ``free-flow`` planning are snapshots: neither foresees the next epoch. That is
how a live-traffic router behaves, and it is what makes the predicted and the actual arrival
differ; the run reports the error. The time-dependent planners (``profile``, ``blend``,
``oracle``; :mod:`dispatch_sim.traffic.td`) plan each leg, and predict its arrival, by
earliest-arrival search on a forecast made at the start of the current epoch. Dispatch
costs (:meth:`cost` and friends) stay on the live snapshot under every planner: on
dispatch-length trips the snapshot is within a fraction of a percent of perfect foresight
(``docs/routing_td.md``), and costing every candidate time-dependently would not pay.

Units: :meth:`cost` is seconds; :meth:`distance` stays metres (the length of the route the
planner would take), so distance metrics keep their meaning. Driving keeps time in whole
centiseconds, the unit of every arc time; a leg sets off at the next whole centisecond.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from dispatch_sim.geo.distance import haversine
from dispatch_sim.geo.road import DATA_DIR, RoadGraph
from dispatch_sim.geo.road.build import WEIGHT_SCALE
from dispatch_sim.geo.road.graph import CLOSED
from dispatch_sim.models import Location
from dispatch_sim.traffic import td
from dispatch_sim.traffic.schedule import TrafficSchedule
from dispatch_sim.travel.base import TravelModel
from dispatch_sim.travel.haversine import DEFAULT_SPEED_MS

PLANNING = ("live", "free-flow", "profile", "blend", "oracle")
#: Planners that route legs on a time-dependent forecast.
FORECASTS = ("profile", "blend", "oracle")


@dataclass(frozen=True, slots=True)
class Drive:
    """How far a dasher got along a planned route, starting at ``started_at``."""

    #: Arcs actually driven, a prefix of the route.
    arcs: np.ndarray
    #: When the dasher reached the end of ``arcs``: the destination, or the junction before
    #: a closed arc.
    until: float
    #: Whether a closed arc stopped it short of the destination.
    blocked: bool


class TrafficTravelModel(TravelModel):
    """Road travel under a :class:`~dispatch_sim.traffic.schedule.TrafficSchedule`."""

    name = "traffic"
    has_routes = True
    cost_unit = "s"
    time_varying = True

    def __init__(
        self,
        *,
        speed_ms: float = DEFAULT_SPEED_MS,
        graph: RoadGraph | None = None,
        city: str = "madison",
        data_dir: Path = DATA_DIR,
        schedule: TrafficSchedule | None = None,
        planning: str = "live",
        profile: TrafficSchedule | None = None,
        blend_s: float = 900.0,
        audit: bool = False,
    ) -> None:
        super().__init__(speed_ms=speed_ms)
        if planning not in PLANNING:
            raise ValueError(f"planning must be one of {PLANNING}, got {planning!r}")
        if graph is None:
            graph = RoadGraph.for_city(city, data_dir=data_dir, metric="time")
        if graph.metric != "time" or not graph.customizable:
            raise ValueError("traffic needs a customizable time-metric graph (metric='time')")
        self.graph = graph
        self._free_flow = np.array(graph.free_flow, copy=True)
        self.schedule = schedule or TrafficSchedule.free_flow(len(self._free_flow))
        if len(self.schedule.group) != len(self._free_flow):
            raise ValueError("the schedule was made for a different graph")
        self.planning = planning
        if planning in ("profile", "blend") and profile is None:
            raise ValueError(f"{planning!r} planning needs a profile schedule")
        self.profile = profile
        self.blend_s = blend_s
        self._router: td.Router | None = None
        self._lengths = graph.lengths_cm
        self.epoch = -1
        self.updates: list[dict[str, Any]] = []
        self._plans: dict[tuple[int, int, int | None], tuple[float, np.ndarray]] = {}
        self._plans_version = -1
        #: Every arc entered and when, if ``audit``: what the closure invariant is checked on.
        self.audit: list[tuple[np.ndarray, np.ndarray]] | None = [] if audit else None
        self.apply_epoch(0)

    # -- the metric in force --------------------------------------------------------------

    def actual(self, epoch: int) -> np.ndarray:
        return self.schedule.weights(epoch, self._free_flow)

    def apply_epoch(self, epoch: int) -> dict[str, Any]:
        """Put the planner's view of ``epoch`` into the graph (and so into every index)."""
        actual = self.actual(epoch)
        if self.planning != "free-flow":  # dispatch costs: the live snapshot
            planned = actual
        else:
            planned = self._free_flow.copy()
            closed = actual == CLOSED
            planned[closed] = CLOSED
        report = self.graph.set_weights(planned)
        report = {"epoch": epoch, **report}
        if self.planning in FORECASTS:
            report["forecast_seconds"] = self._forecast(epoch)
        self.epoch = epoch
        self.updates.append(report)
        return report

    def _forecast(self, epoch: int) -> float:
        """Install the time-dependent forecast made at the start of ``epoch``."""
        now = float(self.schedule.starts[epoch])
        free = self._free_flow
        if self.planning == "oracle":
            metric = td.oracle(self.schedule, free, now)
        elif self.planning == "profile":
            assert self.profile is not None
            metric = td.profiled(self.schedule, self.profile, free, now)
        else:
            assert self.profile is not None
            metric = td.blended(self.schedule, self.profile, free, now, self.blend_s)
        if self._router is None:
            self._router = td.Router(self.graph)
        self._router.use(metric)
        return self._router.install_seconds

    # -- costs: seconds under the planner's metric ----------------------------------------

    def cost(self, a: Location, b: Location) -> float:
        return self.graph.distance(a, b)

    def cost_matrix(
        self, origins: Sequence[Location], destinations: Sequence[Location]
    ) -> list[list[float]]:
        return self.graph.distance_matrix(origins, destinations).tolist()  # type: ignore[no-any-return]

    def costs_to(self, destination: Location, origins: Sequence[Location]) -> list[float]:
        if not origins:
            return []
        return self.graph.distance_matrix(origins, (destination,))[:, 0].tolist()  # type: ignore[no-any-return]

    def cost_floor(self, metres: float) -> float:
        return self.graph.cost_floor(metres)

    def detour_limit(self, metres: float) -> float:
        """A detour allowance in metres, as seconds at the model's reference speed."""
        return metres / self.speed_ms

    # -- distances: metres along the planned route ----------------------------------------

    def distance(self, a: Location, b: Location) -> float:
        _, arcs = self.plan(self.graph.node_for(a), self.graph.node_for(b))
        return self.length_of(arcs)

    def lower_bound(self, a: Location, b: Location) -> float:
        return haversine(a, b)

    def duration_for_distance(self, metres: float) -> float:
        raise NotImplementedError(
            "under traffic a leg's time depends on its route and the clock, not its length; "
            "the engine drives legs with plan() and drive()"
        )

    def path(self, a: Location, b: Location) -> Sequence[Location]:
        source = self.graph.node_for(a)
        _, arcs = self.plan(source, self.graph.node_for(b))
        return self.graph.geometry_of(arcs, source)

    def snap(self, location: Location) -> Location:
        return self.graph.location_of(self.graph.node_for(location))

    # -- legs -----------------------------------------------------------------------------

    def plan(
        self, source: int, target: int, arrived_by: int | None = None
    ) -> tuple[float, np.ndarray]:
        """Predicted seconds and the arcs of the route the planner would take now.

        Remembered until the metric next changes: one dispatch asks for the same route up
        to three times in the same instant (deadhead, projected trip, then the leg itself).
        """
        if self._plans_version != self.graph.metric_version or len(self._plans) >= 8192:
            self._plans.clear()
            self._plans_version = self.graph.metric_version
        key = (source, target, arrived_by)
        plan = self._plans.get(key)
        if plan is None:
            plan = self._plans[key] = self.graph.route_edges(source, target, arrived_by)
            plan[1].flags.writeable = False  # shared by every caller of this plan
        return plan

    def plan_leg(
        self, source: int, target: int, now: float, arrived_by: int | None = None
    ) -> tuple[float, np.ndarray]:
        """Predicted seconds and the arcs of the route a leg setting off ``now`` takes."""
        if self._router is None:
            _, arcs = self.plan(source, target, arrived_by)
            return self.predict(arcs, now), arcs
        depart = td.to_cs(now)
        arrive, arcs = self._router.route(source, target, depart, arrived_by)
        return arrive / td.CS - now, arcs

    def predict(self, arcs: np.ndarray, started_at: float) -> float:
        """Seconds the planner expects ``arcs`` to take, setting off at ``started_at``: the
        route costed under the planner's metric, on the clock :meth:`drive` keeps."""
        total = int(np.asarray(self.graph.weights)[arcs].astype(np.int64).sum())
        return (td.to_cs(started_at) + total) / td.CS - started_at

    def length_of(self, arcs: np.ndarray) -> float:
        return float(self._lengths[arcs].astype(np.int64).sum()) / WEIGHT_SCALE

    def drive(self, arcs: np.ndarray, started_at: float) -> Drive:
        """Drive ``arcs`` from ``started_at`` under the schedule, FIFO. Stops before the
        first arc that is closed when reached."""
        arcs = np.asarray(arcs, dtype=np.int64)
        starts = self.schedule.starts_cs
        t = td.to_cs(started_at)
        done = 0
        while done < len(arcs):
            epoch = td.epoch_of(t, starts)
            end = int(starts[epoch + 1]) if epoch + 1 < len(starts) else None
            times = self.schedule.traversal(epoch, self._free_flow)[arcs[done:]].astype(np.int64)
            # Entry times while this epoch holds: every arc but the last entered before its
            # end is also left before it, at this epoch's speed.
            entry = t + np.concatenate(([0], np.cumsum(times[:-1])))
            inside = len(entry) if end is None else int(np.searchsorted(entry, end, side="left"))
            closed = np.flatnonzero(self.actual(epoch)[arcs[done : done + inside]] == CLOSED)
            if len(closed):
                stop = int(closed[0])
                self._log(arcs[done : done + stop], entry[:stop] / td.CS)
                return Drive(arcs[: done + stop], float(entry[stop]) / td.CS, blocked=True)
            self._log(arcs[done : done + inside], entry[:inside] / td.CS)
            last = int(arcs[done + inside - 1])

            def time_in(e: int, arc: int = last) -> int:
                return int(self.schedule.traversal(e, self._free_flow)[arc])

            t = td.exit_time(int(entry[inside - 1]), epoch, starts, time_in)
            done += inside
        return Drive(arcs, t / td.CS, blocked=False)

    def _log(self, arcs: np.ndarray, entered: np.ndarray) -> None:
        if self.audit is not None and len(arcs):
            self.audit.append((arcs.copy(), np.asarray(entered, dtype=np.float64)))

    def __repr__(self) -> str:
        return (
            f"TrafficTravelModel(city={self.graph.city!r}, planning={self.planning!r}, "
            f"schedule={self.schedule.label!r})"
        )
