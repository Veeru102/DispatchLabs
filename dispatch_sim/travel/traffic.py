"""Travel on a road network whose travel times change during the run.

Two metrics are in play, and keeping them apart is the point of the model:

* **What the dispatcher plans with.** ``planning="live"`` sees the traffic in force right
  now (a snapshot of the current epoch). ``planning="free-flow"`` sees free-flow times, plus
  closures, which are public. Every cost a strategy compares (:meth:`cost` and friends),
  every route a leg starts on, and every predicted arrival comes from this metric, through
  the graph's customizable hierarchy.
* **What actually happens.** A leg is driven arc by arc, each taking the time the schedule
  gives it in the epoch *in force when the dasher enters it*. A leg that runs across an
  epoch boundary is therefore costed exactly under the piecewise schedule, not under the
  snapshot it was planned with. If the next arc has closed by the time the dasher reaches
  it, the dasher stops at that junction and the engine plans again from there.

Planning is snapshot-based, not time-dependent: neither planner foresees the next epoch.
That is how a live-traffic router behaves, and it is what makes the predicted and the
actual arrival differ; the run reports the error.

Units: :meth:`cost` is seconds; :meth:`distance` stays metres (the length of the route the
planner would take), so distance metrics keep their meaning.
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
from dispatch_sim.traffic.schedule import TrafficSchedule
from dispatch_sim.travel.base import TravelModel
from dispatch_sim.travel.haversine import DEFAULT_SPEED_MS

PLANNING = ("live", "free-flow")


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
        if self.planning == "live":
            planned = actual
        else:
            planned = self._free_flow.copy()
            closed = actual == CLOSED
            planned[closed] = CLOSED
        report = self.graph.set_weights(planned)
        report = {"epoch": epoch, **report}
        self.epoch = epoch
        self.updates.append(report)
        return report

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

    def length_of(self, arcs: np.ndarray) -> float:
        return float(self._lengths[arcs].astype(np.int64).sum()) / WEIGHT_SCALE

    def drive(self, arcs: np.ndarray, started_at: float) -> Drive:
        """Drive ``arcs`` from ``started_at``, each at its time in the epoch it is entered
        in. Stops before the first arc that is closed when reached."""
        arcs = np.asarray(arcs, dtype=np.int64)
        at = started_at
        done = 0
        while done < len(arcs):
            epoch = self.schedule.epoch_at(at)
            end = self.schedule.epoch_end(epoch)
            times = self.actual(epoch)[arcs[done:]]
            # Entry time of each remaining arc if this epoch held throughout. Integer
            # centiseconds, then one division: the same arithmetic the router's sums use.
            entry = at + np.concatenate(([0], np.cumsum(times[:-1], dtype=np.int64))) / WEIGHT_SCALE
            this_epoch = int(np.searchsorted(entry, end, side="left"))  # entered before `end`
            closed = np.flatnonzero(times[:this_epoch] == CLOSED)
            if len(closed):
                stop = int(closed[0])
                self._log(arcs[done : done + stop], entry[:stop])
                return Drive(arcs[: done + stop], float(entry[stop]), blocked=True)
            self._log(arcs[done : done + this_epoch], entry[:this_epoch])
            total = int(np.sum(times[:this_epoch], dtype=np.int64))
            at = at + total / WEIGHT_SCALE
            done += this_epoch
        return Drive(arcs, at, blocked=False)

    def _log(self, arcs: np.ndarray, entered: np.ndarray) -> None:
        if self.audit is not None and len(arcs):
            self.audit.append((arcs.copy(), np.asarray(entered, dtype=np.float64)))

    def __repr__(self) -> str:
        return (
            f"TrafficTravelModel(city={self.graph.city!r}, planning={self.planning!r}, "
            f"schedule={self.schedule.label!r})"
        )
