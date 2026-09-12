"""SimulationEngine: the discrete-event orchestrator.

Milestone-1 scope: drive the clock from the ``EventQueue``, register generated orders, apply
dasher lifecycle events to the ``DasherPool``, and produce a deterministic, serializable
``RunResult``. No matching logic lives here yet — that arrives with ``MatchingStrategy``.

Determinism contract: given the same ``ScenarioConfig`` (or the same hand-built event list),
``run()`` must produce a byte-identical ``RunResult.to_json()``. Nothing in this module may
consult wall-clock time, hash-ordered containers, or unseeded randomness.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dispatch_sim.clock import (
    ArrivedAtPickup,
    DasherDispatched,
    DasherIdle,
    DeliveryCompleted,
    Event,
    EventKind,
    EventQueue,
    OrderArrived,
    SimulationClock,
    SimulationEnded,
)
from dispatch_sim.config import ScenarioConfig
from dispatch_sim.dashers import DasherPool, spawn_dashers
from dispatch_sim.generator import OrderGenerator
from dispatch_sim.models import Order, OrderStatus
from dispatch_sim.rng import RandomStreams

EventObserver = Callable[[Event, "SimulationEngine"], None]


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "config": self.config,
            "stats": self.stats,
            "events": self.events,
            "orders": self.orders,
            "dashers": self.dashers,
        }

    def to_json(self) -> str:
        return _dumps(self.to_dict())

    def summary_dict(self) -> dict[str, Any]:
        return {"scenario_id": self.scenario_id, "stats": self.stats}

    def write(self, out_dir: str | Path) -> Path:
        """Write ``config.json``, ``summary.json``, ``final_state.json`` and ``events.jsonl``."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(_dumps(self.config) + "\n")
        (out / "summary.json").write_text(_dumps(self.summary_dict()) + "\n")
        (out / "final_state.json").write_text(
            _dumps({"orders": self.orders, "dashers": self.dashers}) + "\n"
        )
        with (out / "events.jsonl").open("w") as fh:
            for record in self.events:
                fh.write(_dumps(record))
                fh.write("\n")
        return out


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
    ) -> None:
        self.pool = pool
        self.horizon = horizon
        self.generator = generator
        self.config = config
        self.scenario_id = scenario_id
        self.clock = clock or SimulationClock()
        self.queue = queue or EventQueue()
        self.record_events = record_events
        self.orders: dict[str, Order] = {}
        self._observers: list[EventObserver] = []
        self._state = _RunState()
        self._next_generated: Order | None = None
        self._primed = False
        self._handlers: dict[EventKind, Callable[[Any], None]] = {
            EventKind.ORDER_ARRIVED: self._on_order_arrived,
            EventKind.DASHER_DISPATCHED: self._on_dasher_dispatched,
            EventKind.ARRIVED_AT_PICKUP: self._on_arrived_at_pickup,
            EventKind.DELIVERY_COMPLETED: self._on_delivery_completed,
            EventKind.DASHER_IDLE: self._on_dasher_idle,
            EventKind.BATCH_WINDOW_CLOSED: self._on_batch_window_closed,
            EventKind.SIMULATION_ENDED: self._on_simulation_ended,
        }

    # -- construction helpers -----------------------------------------------------------

    @classmethod
    def from_config(cls, config: ScenarioConfig, **kwargs: Any) -> SimulationEngine:
        """Build a pool + generator from ``config`` using independent named RNG streams."""
        streams = RandomStreams(config.seed)
        pool = DasherPool(
            spawn_dashers(config.num_dashers, config.area_bounds, streams.stream("dashers"))
        )
        generator = OrderGenerator(
            rate_per_sec=config.arrival_rate_per_sec,
            bounds=config.area_bounds,
            rng=streams.stream("orders"),
            horizon=config.duration_seconds,
        )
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

    @property
    def events_processed(self) -> int:
        return self._state.events_processed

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
        self.clock.advance_to(event.time)
        self._handlers[event.kind](event)
        self._state.events_processed += 1
        if self.record_events:
            self._state.event_log.append({"seq": self._state.events_processed, **event.to_record()})
        for observer in self._observers:
            observer(event, self)

    def _prime(self) -> None:
        """Schedule the generator's first arrival exactly once, before the first step."""
        if self._primed:
            return
        self._primed = True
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
        }
        return RunResult(
            scenario_id=self.scenario_id,
            config=self.config.to_record() if self.config is not None else None,
            stats=stats,
            events=list(self._state.event_log),
            orders=[o.to_record() for o in self.orders.values()],
            dashers=self.pool.to_records(),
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

    def _on_dasher_dispatched(self, event: DasherDispatched) -> None:
        order = self.get_order(event.order_id)
        if order.status is not OrderStatus.PENDING:
            raise ValueError(f"order {order.id!r} is {order.status.value}, cannot dispatch")
        self.pool.dispatch(event.dasher_id, event.order_id)
        order.status = OrderStatus.ASSIGNED
        order.dasher_id = event.dasher_id
        order.assigned_at = event.time

    def _on_arrived_at_pickup(self, event: ArrivedAtPickup) -> None:
        order = self.get_order(event.order_id)
        if order.dasher_id != event.dasher_id:
            raise ValueError(f"order {order.id!r} is not held by dasher {event.dasher_id!r}")
        self.pool.arrive_at_pickup(event.dasher_id)
        order.status = OrderStatus.IN_TRANSIT

    def _on_delivery_completed(self, event: DeliveryCompleted) -> None:
        order = self.get_order(event.order_id)
        if order.dasher_id != event.dasher_id:
            raise ValueError(f"order {order.id!r} is not held by dasher {event.dasher_id!r}")
        self.pool.complete_delivery(event.dasher_id, new_location=order.dropoff_location)
        order.status = OrderStatus.DELIVERED
        order.delivered_at = event.time
        # Spec Flow A step 6: completing a delivery emits DasherIdle for strategies to react to.
        self.schedule(DasherIdle(time=event.time, dasher_id=event.dasher_id))

    def _on_dasher_idle(self, event: DasherIdle) -> None:
        # Nothing reacts to idle dashers until a MatchingStrategy exists (Milestone 2+).
        # Still validate the referenced dasher so hand-built lists fail loudly on typos.
        self.pool.get(event.dasher_id)

    def _on_batch_window_closed(self, event: Event) -> None:
        # Batch strategies arrive in Milestone 4; the event is accepted and logged only.
        pass

    def _on_simulation_ended(self, event: SimulationEnded) -> None:
        self._finalize()
