"""SimulationEngine: the discrete-event orchestrator.

Drives the clock from the ``EventQueue``, registers generated orders, runs the configured
``MatchingStrategy``, applies the resulting assignments to the ``DasherPool``, schedules the
travel events that follow, and produces a deterministic, serializable ``RunResult``.

Two rules keep this correct and are worth stating outright:

**Assignments are applied synchronously.** When a strategy returns an assignment, the dasher
transitions to ``EN_ROUTE_PICKUP`` immediately, inside the handler that triggered matching —
not via a zero-delay event queued for later. Deferring it would leave the dasher visibly
idle to any other event at the same timestamp, so two orders arriving simultaneously would
both be matched to it. Only genuinely *future* events (arrival at pickup, delivery) go on
the queue.

**Determinism contract.** Given the same ``ScenarioConfig`` (or the same hand-built event
list), ``run()`` must produce a byte-identical ``RunResult.to_json()``. Nothing in this
module may consult wall-clock time, hash-ordered containers, or unseeded randomness.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from dispatch_sim.batching import BatchWindow
from dispatch_sim.clock import (
    ArrivedAtPickup,
    BatchWindowClosed,
    DasherDispatched,
    DasherIdle,
    DasherRerouted,
    DeliveryCompleted,
    Event,
    EventKind,
    EventQueue,
    OrderArrived,
    SimulationClock,
    SimulationEnded,
    TrafficChanged,
)
from dispatch_sim.config import ScenarioConfig
from dispatch_sim.dashers import DasherPool, spawn_dashers
from dispatch_sim.demand import ClusteredWorld, LocalDeliveryWorld, apply_demand
from dispatch_sim.generator import OrderGenerator
from dispatch_sim.geo import GeoIndex
from dispatch_sim.geo.h3_index import H3GeoIndex
from dispatch_sim.geo.nearest import NearestDasherIndex, build_geo_index
from dispatch_sim.geo.polyline import encode as encode_polyline
from dispatch_sim.geo.polyline import encode_arrays
from dispatch_sim.matching import MatchingStrategy, build_strategy
from dispatch_sim.metrics.collector import MetricsCollector
from dispatch_sim.models import (
    Assignment,
    Location,
    Order,
    OrderStatus,
    RouteStop,
    RunSummary,
    StopKind,
    solo_route,
)
from dispatch_sim.rng import RandomStreams
from dispatch_sim.travel import (
    HaversineTravelModel,
    TrafficTravelModel,
    TravelModel,
    build_travel_model,
)
from dispatch_sim.world import World, build_world

if TYPE_CHECKING:
    from dispatch_sim.geo.road import RoadGraph
    from dispatch_sim.traffic import TrafficSchedule

EventObserver = Callable[[Event, "SimulationEngine"], None]

#: Dasher travel speed in metres/second (~36 km/h), applied to straight-line distance.
#: A single constant stands in for road speed, traffic, and pickup dwell time; the
#: benchmark compares strategies under identical timing, so its absolute value only has
#: to be plausible, not calibrated.
DEFAULT_DASHER_SPEED_MS = 10.0


class UnknownOrderError(KeyError):
    """Raised when an event references an order the engine has never seen."""


def _dumps(obj: Any) -> str:
    """Canonical JSON: sorted keys, no whitespace, so output can be byte-compared."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(slots=True)
class RunResult:
    """Everything a run produced, in plain JSON-friendly structures."""

    scenario_id: str
    config: dict[str, Any] | None
    stats: dict[str, Any]
    events: list[dict[str, Any]]
    orders: list[dict[str, Any]]
    dashers: list[dict[str, Any]]
    summary: RunSummary | None = None
    #: Where every dasher stood at t=0, captured before the first event. Replay needs it:
    #: ``dashers`` holds *final* positions, so without this a viewer cannot place idle
    #: dashers at the start of the run or interpolate the first trip's deadhead leg.
    #: Excluded from ``to_dict`` and written as its own artifact, so the byte-identical
    #: output contract — and every digest asserted against it — is untouched.
    initial_dashers: list[dict[str, Any]] = field(default_factory=list)
    #: Per-assignment H3 search traces, populated only when tracing was switched on (it is
    #: off for the CLI and every benchmark). Excluded from ``to_dict`` for the same reason.
    geo_traces: list[dict[str, Any]] = field(default_factory=list)
    #: One entry per travelled leg, carrying the encoded road polyline. Populated only
    #: under a travel model whose routes are not straight lines. Excluded from
    #: ``to_dict`` for the same reason as the traces: it is a presentation artifact
    #: derived from the run, not part of what determinism is asserted over.
    route_legs: list[dict[str, Any]] = field(default_factory=list)
    #: Solver wall time, for display only. Excluded from ``to_dict`` on purpose: it varies
    #: between machines and would break the byte-identical output contract.
    _solve_seconds: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "config": self.config,
            "stats": self.stats,
            "summary": self.summary.to_record() if self.summary is not None else None,
            "events": self.events,
            "orders": self.orders,
            "dashers": self.dashers,
        }

    def to_json(self) -> str:
        return _dumps(self.to_dict())

    def summary_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "summary": self.summary.to_record() if self.summary is not None else None,
            "stats": self.stats,
        }

    def write(self, out_dir: str | Path) -> Path:
        """Write ``config.json``, ``summary.json``, ``initial_state.json``,
        ``final_state.json`` and ``events.jsonl``."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(_dumps(self.config) + "\n")
        (out / "summary.json").write_text(_dumps(self.summary_dict()) + "\n")
        # Its own file rather than a key in final_state.json, so nothing that already reads
        # these artifacts — or byte-compares them — changes shape.
        (out / "initial_state.json").write_text(_dumps({"dashers": self.initial_dashers}) + "\n")
        if self.route_legs:
            (out / "route_geometry.json").write_text(
                json.dumps({"legs": self.route_legs}, separators=(",", ":")) + "\n"
            )
        (out / "final_state.json").write_text(
            _dumps({"orders": self.orders, "dashers": self.dashers}) + "\n"
        )
        with (out / "events.jsonl").open("w") as fh:
            for record in self.events:
                fh.write(_dumps(record))
                fh.write("\n")
        return out


@dataclass(slots=True)
class _Trip:
    """A trip under traffic, driven one leg at a time (see ``_start_trip``)."""

    stops: tuple[RouteStop, ...]
    #: The junction the dasher is at, or will be at when its next event fires.
    node: int
    pickups_left: int
    dropoffs_left: int
    next_stop: int = 0
    #: Metres driven on finished legs.
    driven: float = 0.0
    # The leg in progress.
    leg_started_at: float = 0.0
    leg_origin: int = 0
    predicted: float = 0.0
    leg_metres: float = 0.0
    leg_arcs: list[np.ndarray] = field(default_factory=list)
    #: The road the dasher reached ``node`` along when a closure stopped it mid-leg.
    arrived_by: int | None = None


@dataclass(slots=True)
class _RunState:
    events_processed: int = 0
    stopped: bool = False
    event_log: list[dict[str, Any]] = field(default_factory=list)


class SimulationEngine:
    """Pops events in ``(time, seq)`` order and dispatches them to handlers."""

    def __init__(
        self,
        pool: DasherPool,
        *,
        horizon: float | None = None,
        generator: OrderGenerator | None = None,
        config: ScenarioConfig | None = None,
        scenario_id: str = "hand-built",
        clock: SimulationClock | None = None,
        queue: EventQueue | None = None,
        record_events: bool = True,
        strategy: MatchingStrategy | None = None,
        geo: GeoIndex | None = None,
        dasher_speed_ms: float = DEFAULT_DASHER_SPEED_MS,
        travel: TravelModel | None = None,
        batch_window_seconds: float = 0.0,
        world: World | None = None,
    ) -> None:
        if dasher_speed_ms <= 0:
            raise ValueError("dasher_speed_ms must be positive")
        if travel is not None and travel.speed_ms != dasher_speed_ms:
            # Two ways to say the same thing. Silently preferring one would mean the timings
            # and the metrics could come from different worlds, and the run would look fine.
            raise ValueError(
                f"dasher_speed_ms={dasher_speed_ms} contradicts travel model speed "
                f"{travel.speed_ms}; pass one or the other"
            )
        self.pool = pool
        self.horizon = horizon
        self.generator = generator
        self.config = config
        self.scenario_id = scenario_id
        self.clock = clock or SimulationClock()
        self.queue = queue or EventQueue()
        self.record_events = record_events
        self.strategy = strategy
        self.geo = geo
        self.dasher_speed_ms = dasher_speed_ms
        #: How the world measures distance and time. Every leg the engine schedules and every
        #: deadhead it records goes through this, so the timings and the metrics cannot come
        #: from different models.
        self.travel = travel or HaversineTravelModel(speed_ms=dasher_speed_ms)
        #: Where the scenario placed things. Only consulted at the end, to report the
        #: realised demand layout; every draw already happened in the pool and generator.
        self.world = world
        self.metrics = MetricsCollector(num_dashers=len(pool))
        #: The travel model, when travel times change during the run. Its trips are driven
        #: leg by leg instead of being laid out in full at dispatch.
        self._traffic = self.travel if isinstance(self.travel, TrafficTravelModel) else None
        self._trips: dict[str, _Trip] = {}
        if self._traffic is not None:
            self.metrics.enable_traffic(self._traffic.schedule.describe(), self._traffic.planning)
        # Captured before anything runs: dashers move, and their records will hold final
        # positions by the time the run ends. Replay needs the starting ones.
        self._initial_dashers: list[dict[str, Any]] = [d.to_record() for d in pool]
        #: Record the shape of each leg only when the travel model has a shape to record.
        #: Under straight-line travel the polyline is its two endpoints, which the viewer
        #: already derives from the stops — storing it would be pure payload.
        self.record_geometry = record_events and self.travel.has_routes
        self._route_legs: list[dict[str, Any]] = []
        self.orders: dict[str, Order] = {}
        #: Orders that have arrived but have no dasher yet, in arrival order. Batch
        #: strategies read the whole list each window, so an order the solver could not
        #: place simply stays here for the next one.
        self.pending: list[Order] = []
        self.batch_window = BatchWindow(batch_window_seconds)
        self._observers: list[EventObserver] = []
        self._state = _RunState()
        self._next_generated: Order | None = None
        self._primed = False
        self._emit_depth = 0
        self._pending_notifications: list[Event] = []
        if self.geo is not None:
            # The index tracks idle dashers only, so it starts as a copy of the idle set and
            # is then kept in step by the dispatch and delivery handlers.
            for dasher in self.pool.idle_dashers():
                self.geo.index_dasher(dasher)
        self._handlers: dict[EventKind, Callable[[Any], None]] = {
            EventKind.ORDER_ARRIVED: self._on_order_arrived,
            EventKind.DASHER_DISPATCHED: self._on_dasher_dispatched,
            EventKind.ARRIVED_AT_PICKUP: self._on_arrived_at_pickup,
            EventKind.DELIVERY_COMPLETED: self._on_delivery_completed,
            EventKind.DASHER_IDLE: self._on_dasher_idle,
            EventKind.BATCH_WINDOW_CLOSED: self._on_batch_window_closed,
            EventKind.SIMULATION_ENDED: self._on_simulation_ended,
            EventKind.TRAFFIC_CHANGED: self._on_traffic_changed,
            EventKind.DASHER_REROUTED: self._on_dasher_rerouted,
        }

    def _record_leg_geometry(
        self,
        dasher_id: str,
        stop: RouteStop,
        origin: Location,
        started_at: float,
        arrives_at: float,
        metres: float,
    ) -> None:
        """Store the polyline the dasher actually drives along this leg.

        Replay interpolates a dasher's position along this, by cumulative distance, instead of
        lerping between the two stops. Without it the viewer would draw a straight line for a
        journey the engine costed as a road route — a picture of something the simulation
        never computed, and one that crosses Madison's lakes.
        """
        path = list(self.travel.path(origin, stop.location))
        self._route_legs.append(
            {
                "dasher_id": dasher_id,
                "order_id": stop.order_id,
                "kind": stop.kind.value,
                "start_time": started_at,
                "end_time": arrives_at,
                "distance_m": metres,
                "polyline": encode_polyline(path),
            }
        )

    # -- construction helpers -----------------------------------------------------------

    @classmethod
    def from_config(cls, config: ScenarioConfig, **kwargs: Any) -> SimulationEngine:
        """Build a pool, generator and strategy from ``config`` using named RNG streams.

        Pass ``strategy=None`` explicitly to run with no matching at all, in which case
        every order ends ``UNFULFILLED``.
        """
        # One model instance, shared by the engine, the strategy and the index. They must
        # agree: a strategy choosing the nearest dasher by one metric while the engine
        # charges travel by another makes every assignment defensible and wrong.
        # Road mode needs a graph, and the travel model and the world must be given the *same*
        # one: two copies would double both the load time and the memory, and — worse — a
        # world sampling from one graph while the model routes on another would place
        # entities at coordinates the router has never heard of.
        graph_kwargs: dict[str, Any] = {}
        streams = RandomStreams(config.seed)
        if config.travel_model == "traffic" and kwargs.get("travel") is None:
            from dispatch_sim.geo.road import RoadGraph

            assert config.city is not None
            given = kwargs.get("road_graph")
            # Traffic changes the graph's weights, so it needs a time-metric graph of its own;
            # the world shares it (same junctions, so the same placements as a road run).
            if given is None or given.metric != "time" or not given.customizable:
                kwargs["road_graph"] = RoadGraph.for_city(config.city, metric="time")
        if "road" in (config.travel_model, config.world) and kwargs.get("road_graph") is None:
            from dispatch_sim.geo.road import RoadGraph

            # ScenarioConfig guarantees a city in road mode; assert it for the type checker.
            assert config.city is not None
            kwargs["road_graph"] = RoadGraph.for_city(config.city)
        road_graph = kwargs.pop("road_graph", None)
        if road_graph is not None:
            graph_kwargs["graph"] = road_graph

        travel = kwargs.get("travel")
        if travel is None:
            # An explicit dasher_speed_ms overrides the config, so callers that only want
            # to change the speed do not have to build a model to do it.
            model_kwargs: dict[str, Any] = {}
            if config.travel_model == "road":
                model_kwargs = graph_kwargs
            elif config.travel_model == "traffic":
                graph = graph_kwargs["graph"]
                schedule, profile = _traffic_schedule(config, graph, streams)
                model_kwargs = {
                    "graph": graph,
                    "schedule": schedule,
                    "profile": profile,
                    "planning": config.traffic_settings.planning,
                    "blend_s": config.traffic_settings.blend_minutes * 60.0,
                }
            travel = build_travel_model(
                config.travel_model,
                speed_ms=kwargs.get("dasher_speed_ms", config.dasher_speed_ms),
                **model_kwargs,
            )
            kwargs["travel"] = travel
        # Left alone when the caller named both: the constructor raises on a conflict
        # rather than quietly picking one.
        kwargs.setdefault("dasher_speed_ms", travel.speed_ms)
        kwargs.setdefault("strategy", build_strategy(config.strategy, travel=travel))
        # One world for the whole scenario: dashers and orders must be placed by the same
        # rules, or a road-backed run would have its fleet in the lake and its orders on
        # the street.
        world = kwargs.pop("world", None) or build_world(
            config.world,
            bounds=config.area_bounds,
            **(graph_kwargs if config.world == "road" else {}),
        )
        # Demand is layered over the world from its own stream, so hotspots depend on the
        # seed alone — not on the fleet size or anything else drawn later.
        world = apply_demand(world, config.demand, streams.fresh("demand"), config.demand_profile)
        kwargs["world"] = world
        pool = DasherPool(
            spawn_dashers(config.num_dashers, config.area_bounds, streams.stream("dashers"), world)
        )
        generator = OrderGenerator(
            rate_per_sec=config.arrival_rate_per_sec,
            bounds=config.area_bounds,
            rng=streams.stream("orders"),
            horizon=config.duration_seconds,
            world=world,
        )
        strategy = kwargs.get("strategy")
        if strategy is not None and strategy.requires_geo and kwargs.get("geo") is None:
            kwargs["geo"] = build_geo_index(config, travel)
        if strategy is not None and strategy.batch_mode:
            kwargs.setdefault("batch_window_seconds", config.batch_window_seconds)
        return cls(
            pool,
            horizon=config.duration_seconds,
            generator=generator,
            config=config,
            scenario_id=config.scenario_id(),
            **kwargs,
        )

    # -- public API ---------------------------------------------------------------------

    @property
    def now(self) -> float:
        return self.clock.now

    def subscribe(self, observer: EventObserver) -> None:
        """Register a callback invoked after every processed event (metrics, tracing, ...)."""
        self._observers.append(observer)

    def schedule(self, event: Event) -> None:
        """Push an event. Events in the past are a bug and raise."""
        if event.time < self.clock.now:
            raise ValueError(
                f"cannot schedule {event.kind.value} at t={event.time} before now={self.clock.now}"
            )
        self.queue.push(event)

    def schedule_many(self, events: Iterable[Event]) -> None:
        for event in events:
            self.schedule(event)

    def get_order(self, order_id: str) -> Order:
        try:
            return self.orders[order_id]
        except KeyError:
            raise UnknownOrderError(order_id) from None

    def step(self) -> Event | None:
        """Process exactly one event. Returns it, or ``None`` if the run is finished.

        With a ``horizon``, the run covers the half-open interval ``[0, horizon)``: the first
        time the next queued event is at or beyond the horizon, a synthetic
        ``SimulationEnded`` fires at ``horizon`` instead and the remaining events are left
        unprocessed. The check is explicit rather than relying on tie-break order, so it
        holds no matter when horizon-time events were scheduled.
        """
        if self._state.stopped:
            return None
        self._prime()
        next_time = self.queue.peek_time()
        if next_time is None:
            return None
        if self.horizon is not None and next_time >= self.horizon:
            event: Event = SimulationEnded(time=self.horizon)
        else:
            event = self.queue.pop()
        self._process(event)
        return event

    def run(self) -> RunResult:
        """Process events until the queue drains or ``SimulationEnded`` fires."""
        self._prime()
        while self.step() is not None:
            pass
        if not self._state.stopped:
            if self.horizon is not None:
                # Queue drained before the horizon: the run still ends *at* the horizon.
                self._process(SimulationEnded(time=self.horizon))
            else:
                # No horizon and nothing left: finalize at the last processed time.
                self._finalize()
        return self._build_result()

    # -- internals ----------------------------------------------------------------------

    def _process(self, event: Event) -> None:
        """Advance the clock to ``event`` and handle it."""
        self.clock.advance_to(event.time)
        self._emit(event)

    def _emit(self, event: Event) -> None:
        """Log and handle ``event`` at the current time, without moving the clock.

        Handlers may call this re-entrantly for consequences that land in the very same
        instant — an arriving order being dispatched, say. Two details keep that legible:

        * The log record is taken *before* the handler runs, so a derived event always
          appears after the event that caused it rather than before it.
        * Observers are notified only once the whole instant has been handled, in that same
          log order. A tracer therefore reads settled state and never sees a dispatch
          reported ahead of the arrival that caused it.
        """
        self._state.events_processed += 1
        if self.record_events:
            self._state.event_log.append({"seq": self._state.events_processed, **event.to_record()})
        self._pending_notifications.append(event)
        self._emit_depth += 1
        try:
            self._handlers[event.kind](event)
        finally:
            self._emit_depth -= 1
        if self._emit_depth == 0:
            notify, self._pending_notifications = self._pending_notifications, []
            for notified in notify:
                for observer in self._observers:
                    observer(notified, self)

    def _prime(self) -> None:
        """Schedule the generator's first arrival exactly once, before the first step."""
        if self._primed:
            return
        self._primed = True
        # Counters belong to a run, not to a strategy instance, so a caller that reuses one
        # instance across runs still gets identical, comparable output.
        if self.strategy is not None:
            self.strategy.reset_stats()
        if self._traffic is not None:
            # Queued first, so a change of traffic at time t is in force before anything
            # else that happens at t (the queue breaks ties by insertion order).
            if self._traffic.epoch != 0:
                self._traffic.apply_epoch(0)
            schedule = self._traffic.schedule
            for epoch in range(1, schedule.epochs):
                at = float(schedule.starts[epoch])
                if self.horizon is not None and at >= self.horizon:
                    break
                self.schedule(TrafficChanged(time=at, epoch=epoch))
        if self.generator is not None:
            self._schedule_next_generated()

    def _schedule_next_generated(self) -> None:
        assert self.generator is not None
        order = self.generator.next_order()
        self._next_generated = order
        if order is not None:
            self.schedule(OrderArrived(time=order.created_at, order=order))

    def _finalize(self) -> None:
        """Mark unassigned orders UNFULFILLED and freeze the run."""
        for order in self.orders.values():
            if order.status is OrderStatus.PENDING:
                order.status = OrderStatus.UNFULFILLED
        self.pending.clear()
        self.metrics.close(self.clock.now)
        self._state.stopped = True

    def _build_result(self) -> RunResult:
        order_counts = dict.fromkeys((s.value for s in OrderStatus), 0)
        for order in self.orders.values():
            order_counts[order.status.value] += 1
        stats: dict[str, Any] = {
            "final_time": self.clock.now,
            "horizon": self.horizon,
            "events_processed": self._state.events_processed,
            "events_pushed": self.queue.total_pushed,
            "events_unprocessed": len(self.queue),
            "orders_generated": self.generator.count if self.generator is not None else 0,
            "orders_total": len(self.orders),
            "order_status_counts": order_counts,
            "dasher_count": len(self.pool),
            "dasher_status_counts": self.pool.status_counts(),
            "dispatch_count": self.pool.dispatch_count,
            "delivery_count": self.pool.delivery_count,
            # Orders left pending are already counted as "unfulfilled" above — by the time
            # a result is built, _finalize has moved every one of them into that status.
            "strategy": self.strategy.name if self.strategy is not None else None,
        }
        summary: RunSummary | None = None
        if self.strategy is not None:
            elapsed = self.clock.now
            stats["metrics"] = self.metrics.extra_stats(elapsed)
            # The headline indexing number: candidates examined to make every decision in
            # this run. Comparable across strategies because the decisions are the same.
            stats["candidates_scanned"] = self.strategy.candidates_scanned
            stats["trips"] = self.pool.dispatch_count
            if self.strategy.batch_mode:
                # Solver *timings* are deliberately absent: wall-clock varies between
                # machines and would break the byte-identical output contract. Shapes and
                # counts are pure functions of the scenario, so they are safe to serialize.
                batching: dict[str, Any] = dict(self.batch_window.stats())
                batching["solver_calls"] = getattr(self.strategy, "solver_calls", 0)
                pairs = getattr(self.strategy, "pairs_formed", None)
                if pairs is not None:
                    # Proposed, not dispatched: a pair the solver could not place is re-formed
                    # in the next window, so this counts attempts. What actually shipped is
                    # metrics["shared_trips"].
                    batching["pairs_proposed"] = pairs
                stats["batching"] = batching
            if isinstance(self.geo, NearestDasherIndex):
                stats["geo"] = self.geo.stats()
            if isinstance(self.world, ClusteredWorld | LocalDeliveryWorld):
                # Seed-derived, so deterministic — safe inside the byte-compared output.
                # Absent for uniform demand, so those runs serialize exactly as before.
                stats["demand"] = self.world.to_record()
            summary = self.metrics.summary(
                strategy_name=self.strategy.name,
                scenario_id=self.scenario_id,
                total_orders=len(self.orders),
                elapsed=elapsed,
            )
        return RunResult(
            scenario_id=self.scenario_id,
            config=self.config.to_record() if self.config is not None else None,
            stats=stats,
            events=list(self._state.event_log),
            orders=[o.to_record() for o in self.orders.values()],
            dashers=[d.to_record() for d in self.pool],
            summary=summary,
            initial_dashers=list(self._initial_dashers),
            geo_traces=list(self.geo.search_traces) if isinstance(self.geo, H3GeoIndex) else [],
            route_legs=list(self._route_legs),
        )

    # -- handlers -----------------------------------------------------------------------

    def _on_order_arrived(self, event: OrderArrived) -> None:
        order = event.order
        if order.id in self.orders:
            raise ValueError(f"duplicate order id {order.id!r}")
        self.orders[order.id] = order
        # Only the generator's own arrivals pull the next draw; hand-built OrderArrived
        # events injected alongside a generator must not perturb its stream.
        if self.generator is not None and order is self._next_generated:
            self._schedule_next_generated()
        if self.strategy is not None:
            self.pending.append(order)
            if self.strategy.batch_mode:
                # Hold the order so the solver sees a batch, not one order.
                self._open_batch_window()
            else:
                self._match()

    def _on_dasher_dispatched(self, event: DasherDispatched) -> None:
        order_ids = (event.order_id, *event.extra_order_ids)
        for order_id in order_ids:
            status = self.get_order(order_id).status
            if status is not OrderStatus.PENDING:
                raise ValueError(f"order {order_id!r} is {status.value}, cannot dispatch")
        self.pool.dispatch(event.dasher_id, *order_ids)
        # The index holds idle dashers only, so it changes in lockstep with the pool. Doing
        # it anywhere else invites the two drifting apart, which would surface as a strategy
        # proposing a dasher that is already busy.
        if self.geo is not None:
            self.geo.remove_dasher(event.dasher_id)
        for order_id in order_ids:
            order = self.get_order(order_id)
            order.status = OrderStatus.ASSIGNED
            order.dasher_id = event.dasher_id
            order.assigned_at = event.time

    def _on_arrived_at_pickup(self, event: ArrivedAtPickup) -> None:
        order = self.get_order(event.order_id)
        if order.dasher_id != event.dasher_id:
            raise ValueError(f"order {order.id!r} is not held by dasher {event.dasher_id!r}")
        self.pool.arrive_at_pickup(event.dasher_id, final=event.final)
        self.metrics.record_leg(event.leg_distance)
        order.status = OrderStatus.IN_TRANSIT
        if self._traffic is not None:
            self._leg_done(event.dasher_id)

    def _on_delivery_completed(self, event: DeliveryCompleted) -> None:
        order = self.get_order(event.order_id)
        if order.dasher_id != event.dasher_id:
            raise ValueError(f"order {order.id!r} is not held by dasher {event.dasher_id!r}")
        self.pool.complete_delivery(
            event.dasher_id,
            new_location=order.dropoff_location,
            order_id=event.order_id,
            final=event.final,
        )
        # Idle again, and at the dropoff rather than where it started — so this is a move,
        # not just a re-add, and the index must learn the new position. A mid-trip stop on a
        # batched trip leaves the dasher busy, so it must stay out of the index.
        if self.geo is not None and event.final:
            self.geo.index_dasher(self.pool.get(event.dasher_id))
        order.status = OrderStatus.DELIVERED
        order.delivered_at = event.time
        if self.strategy is not None:
            # Realised distance: what the dasher actually covered getting here. Under
            # straight-line travel this equals the projection made at assignment time, but
            # recording it separately keeps the two apart if movement ever gains detail.
            self.metrics.record_delivery(
                order=order,
                dasher_id=event.dasher_id,
                at=event.time,
                # Realised, not projected: metres actually driven from the start of the trip
                # up to this dropoff. For a solo trip that is deadhead plus the delivery leg.
                distance=event.trip_distance_so_far,
                final=event.final,
            )
        self.metrics.record_leg(event.leg_distance)
        if self._traffic is not None:
            self._leg_done(event.dasher_id)
        # Completing a delivery emits DasherIdle for strategies to react to — but only
        # once the dasher has actually finished its whole trip.
        if event.final:
            self.schedule(DasherIdle(time=event.time, dasher_id=event.dasher_id))

    def _on_dasher_idle(self, event: DasherIdle) -> None:
        # Validate the referenced dasher so hand-built lists fail loudly on typos.
        self.pool.get(event.dasher_id)
        # A dasher freeing up is the other moment matching can make progress; without it,
        # orders that arrived while every dasher was busy would never be revisited and an
        # undersupplied run would look far worse than it is.
        if self.strategy is not None and self.pending:
            if self.strategy.batch_mode:
                # Without this, orders that arrived while every dasher was busy would wait
                # for the next arrival to trigger a window, and starve if none came.
                self._open_batch_window()
            else:
                self._match()

    def _on_batch_window_closed(self, event: Event) -> None:
        """The window's orders go to the solver as one batch."""
        if not self.batch_window.is_open:
            return
        self.batch_window.close(batch_size=len(self.pending))
        if self.strategy is not None and self.pending:
            self._match()
        # Deliberately not reopened here. Anything still pending was either unreachable or
        # had no dasher left, and neither changes until an order arrives or one frees up —
        # both of which open a window themselves. Reopening unconditionally would spin
        # windows forever against an empty pool.

    def _open_batch_window(self) -> None:
        """Start a window and queue its close, unless one is already running."""
        if self.batch_window.is_open:
            return
        closes_at = self.batch_window.open(self.now)
        self.schedule(BatchWindowClosed(time=closes_at))

    def _on_simulation_ended(self, event: SimulationEnded) -> None:
        self._finalize()

    # -- traffic --------------------------------------------------------------------------

    def _on_traffic_changed(self, event: TrafficChanged) -> None:
        assert self._traffic is not None
        self.metrics.record_traffic_change(self._traffic.apply_epoch(event.epoch))

    def _on_dasher_rerouted(self, event: DasherRerouted) -> None:
        """Plan again from the junction where a closed road stopped the dasher, with the
        traffic in force now. The leg keeps its original prediction, so the detour shows up
        as prediction error."""
        from dispatch_sim.geo.road.graph import UnreachableError

        assert self._traffic is not None
        trip = self._trips[event.dasher_id]
        target = self._traffic.graph.node_for(trip.stops[trip.next_stop].location)
        try:
            # Still moving: the turns allowed from the road it arrived on still apply.
            _, arcs = self._traffic.plan_leg(trip.node, target, self.now, trip.arrived_by)
            self.metrics.record_reroute()
        except UnreachableError:
            # Every permitted turn from that road is closed: the dasher turns around.
            _, arcs = self._traffic.plan_leg(trip.node, target, self.now)
            self.metrics.record_reroute(turned_around=True)
        self._drive(event.dasher_id, trip, arcs)

    def _start_trip(self, dasher_id: str, origin: Location, stops: Sequence[RouteStop]) -> None:
        """Begin a trip whose legs are planned as each starts, not all at dispatch.

        Under traffic a leg planned now would be driven in conditions that do not exist yet,
        so each leg is planned when the dasher sets off on it, with the traffic in force
        then, and driven in the traffic that actually holds as it goes.
        """
        assert self._traffic is not None
        pickups = sum(1 for s in stops if s.kind is StopKind.PICKUP)
        trip = _Trip(
            stops=tuple(stops),
            node=self._traffic.graph.node_for(origin),
            pickups_left=pickups,
            dropoffs_left=len(stops) - pickups,
        )
        self._trips[dasher_id] = trip
        self._begin_leg(dasher_id, trip)

    def _begin_leg(self, dasher_id: str, trip: _Trip) -> None:
        assert self._traffic is not None
        trip.leg_started_at = self.now
        trip.leg_origin = trip.node
        trip.leg_metres = 0.0
        trip.leg_arcs = []
        target = self._traffic.graph.node_for(trip.stops[trip.next_stop].location)
        trip.predicted, arcs = self._traffic.plan_leg(trip.node, target, self.now)
        self._drive(dasher_id, trip, arcs)

    def _drive(self, dasher_id: str, trip: _Trip, arcs: np.ndarray) -> None:
        """Drive ``arcs`` from now: to the stop, or to a closed road and a reroute there."""
        assert self._traffic is not None
        drive = self._traffic.drive(arcs, self.now)
        trip.leg_metres += self._traffic.length_of(drive.arcs)
        trip.leg_arcs.append(drive.arcs)
        if len(drive.arcs):
            trip.node = int(self._traffic.graph.arc_heads()[drive.arcs[-1]])
        if drive.blocked:
            if not len(drive.arcs):
                # The planner never routes through a road closed now, so a block can only
                # come at a later epoch, after at least one arc. Anything else would loop.
                raise RuntimeError(f"dasher {dasher_id!r} was routed onto a closed road")
            trip.arrived_by = int(drive.arcs[-1])
            self.schedule(DasherRerouted(time=drive.until, dasher_id=dasher_id))
            return
        stop = trip.stops[trip.next_stop]
        leg = trip.leg_metres
        if self.record_geometry:
            route = np.concatenate(trip.leg_arcs) if trip.leg_arcs else np.empty(0, np.int64)
            self._route_legs.append(
                {
                    "dasher_id": dasher_id,
                    "order_id": stop.order_id,
                    "kind": stop.kind.value,
                    "start_time": trip.leg_started_at,
                    "end_time": drive.until,
                    "distance_m": leg,
                    "polyline": encode_arrays(
                        *self._traffic.graph.geometry_arrays(route, trip.leg_origin)
                    ),
                }
            )
        if stop.kind is StopKind.PICKUP:
            trip.pickups_left -= 1
            self.schedule(
                ArrivedAtPickup(
                    time=drive.until,
                    dasher_id=dasher_id,
                    order_id=stop.order_id,
                    final=trip.pickups_left == 0,
                    leg_distance=leg,
                )
            )
        else:
            trip.dropoffs_left -= 1
            self.schedule(
                DeliveryCompleted(
                    time=drive.until,
                    dasher_id=dasher_id,
                    order_id=stop.order_id,
                    final=trip.dropoffs_left == 0,
                    leg_distance=leg,
                    trip_distance_so_far=trip.driven + leg,
                )
            )

    def _leg_done(self, dasher_id: str) -> None:
        """A stop was reached: score the leg's prediction, then set off for the next."""
        trip = self._trips[dasher_id]
        self.metrics.record_eta(trip.predicted, self.now - trip.leg_started_at)
        trip.driven += trip.leg_metres
        trip.next_stop += 1
        if trip.next_stop < len(trip.stops):
            self._begin_leg(dasher_id, trip)
        else:
            del self._trips[dasher_id]

    # -- matching -----------------------------------------------------------------------

    def _match(self) -> None:
        """Run the strategy over every pending order and apply what it returns.

        Called at the two moments supply or demand changes: an order arrives, or a dasher
        goes idle. Passing the whole pending list (oldest first) rather than just the new
        order keeps waiting orders from being starved, and gives batch strategies the batch
        they need without changing this call site.
        """
        assert self.strategy is not None
        if not self.pending or self.pool.idle_count == 0:
            return
        assignments = self.strategy.assign(list(self.pending), self.pool, self.geo, self.now)
        if not assignments:
            return

        matched: set[str] = set()
        for assignment in assignments:
            # order_ids covers batched trips; retiring only the lead order would leave its
            # companion pending and see it dispatched a second time.
            for order_id in assignment.order_ids:
                if order_id in matched:
                    raise ValueError(f"{self.strategy.name}: order {order_id!r} assigned twice")
                matched.add(order_id)
            self._apply_assignment(assignment)
        self.pending = [o for o in self.pending if o.id not in matched]

    def _apply_assignment(self, assignment: Assignment) -> None:
        """Commit one assignment: transition the dasher now, schedule its travel events.

        The dispatch happens synchronously (see module docstring) — the ``DasherDispatched``
        event is emitted rather than queued, so no other event at this timestamp can see the
        dasher as still idle.

        A batched assignment is the same thing with more stops: the route is walked once
        here, and each stop becomes an event at the time the dasher reaches it. One dispatch
        covers the whole trip however many orders it carries, which is what makes the trip
        count fall when batching works.
        """
        if assignment.assigned_at != self.now:
            raise ValueError(
                f"assignment for {assignment.order_id!r} is stamped "
                f"t={assignment.assigned_at}, but it is being applied at t={self.now}"
            )
        # Existence first: is_idle() is False for a dasher that was never registered, so
        # checking idleness alone would report an invented id as "not idle" and send anyone
        # debugging it looking for a phantom trip.
        self.pool.get(assignment.dasher_id)
        if not self.pool.is_idle(assignment.dasher_id):
            raise ValueError(
                f"{self.strategy.name if self.strategy else '?'}: dasher "
                f"{assignment.dasher_id!r} is not idle"
            )
        dasher_id = assignment.dasher_id
        origin = self.pool.get(dasher_id).current_location
        stops = assignment.route or solo_route(self.get_order(assignment.order_id))

        # Transitions the dasher to EN_ROUTE_PICKUP and stamps every order on the trip, now.
        self._emit(
            DasherDispatched(
                time=self.now,
                dasher_id=dasher_id,
                order_id=assignment.order_id,
                extra_order_ids=assignment.order_ids[1:],
            )
        )
        self.metrics.record_assignment(
            orders=[self.get_order(oid) for oid in assignment.order_ids],
            assignment=assignment,
            deadhead=self.travel.distance(origin, stops[0].location),
        )
        if self._traffic is not None:
            self._start_trip(dasher_id, origin, stops)
            return

        # Travel legs. Only these are genuinely in the future, so only these are queued.
        at = self.now
        here = origin
        driven = 0.0
        pickups_left = sum(1 for s in stops if s.kind is StopKind.PICKUP)
        dropoffs_left = len(stops) - pickups_left
        for stop in stops:
            leg = self.travel.distance(here, stop.location)
            started_at = at
            at += self.travel.duration_for_distance(leg)
            driven += leg
            if self.record_geometry:
                self._record_leg_geometry(dasher_id, stop, here, started_at, at, leg)
            here = stop.location
            if stop.kind is StopKind.PICKUP:
                pickups_left -= 1
                self.schedule(
                    ArrivedAtPickup(
                        time=at,
                        dasher_id=dasher_id,
                        order_id=stop.order_id,
                        final=pickups_left == 0,
                        leg_distance=leg,
                    )
                )
            else:
                dropoffs_left -= 1
                self.schedule(
                    DeliveryCompleted(
                        time=at,
                        dasher_id=dasher_id,
                        order_id=stop.order_id,
                        final=dropoffs_left == 0,
                        leg_distance=leg,
                        trip_distance_so_far=driven,
                    )
                )


def _traffic_schedule(
    config: ScenarioConfig, graph: RoadGraph, streams: RandomStreams
) -> tuple[TrafficSchedule, TrafficSchedule | None]:
    """The schedule a traffic scenario names, built for ``graph``, and the profile a
    forecasting planner uses (``None`` for the others)."""
    from dispatch_sim.traffic import TrafficSchedule, synthetic_profile, synthetic_schedule

    settings = config.traffic_settings
    wants_profile = settings.planning in ("profile", "blend")
    if settings.source == "free-flow":
        return TrafficSchedule.free_flow(len(graph.free_flow)), None
    if settings.source == "recorded":
        from dispatch_sim.traffic.recorded import load_days, load_recorded

        assert settings.recording is not None
        if settings.day is None:
            return load_recorded(settings.recording, graph), None
        days = load_days(settings.recording, graph)
        if settings.day not in days.dates:
            raise ValueError(f"{settings.recording} has no day {settings.day}")
        i = days.dates.index(settings.day)
        if wants_profile and i == 0:
            raise ValueError(f"no recorded day before {settings.day} to build a profile from")
        return days.day(i), days.profile(list(range(i))) if wants_profile else None
    # Its own stream: the schedule depends on the seed alone, and drawing it moves no other
    # stream, so orders and dashers are exactly those of the same seed's road run.
    seed = streams.fresh("traffic").getrandbits(63)
    epoch_s = settings.epoch_minutes * 60.0
    profile = None
    if wants_profile:
        assert settings.city_seed is not None
        profile = synthetic_profile(
            graph,
            city_seed=settings.city_seed,
            day_seeds=list(range(1, settings.profile_days + 1)),  # never the day's own seed
            duration_s=config.duration_seconds,
            start_hour=settings.start_hour,
            epoch_s=epoch_s,
        )
    schedule = synthetic_schedule(
        graph,
        seed=seed,
        city_seed=settings.city_seed,
        duration_s=config.duration_seconds,
        start_hour=settings.start_hour,
        epoch_s=epoch_s,
        incidents_per_hour=settings.incidents_per_hour,
        closures_per_hour=settings.closures_per_hour,
    )
    return schedule, profile
