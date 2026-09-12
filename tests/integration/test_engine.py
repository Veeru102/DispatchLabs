"""SimulationEngine integration: hand-built event lists, generator+pool, determinism."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from dispatch_sim.clock import (
    ArrivedAtPickup,
    BatchWindowClosed,
    DasherDispatched,
    DasherIdle,
    DeliveryCompleted,
    Event,
    OrderArrived,
    SimulationEnded,
)
from dispatch_sim.config import AreaBounds, ScenarioConfig
from dispatch_sim.dashers import DasherPool, InvalidTransitionError
from dispatch_sim.engine import SimulationEngine, UnknownOrderError
from dispatch_sim.generator import OrderGenerator
from dispatch_sim.models import Dasher, DasherStatus, Location, Order, OrderStatus
from dispatch_sim.rng import RandomStreams


def _order(oid: str, t: float) -> Order:
    return Order(
        id=oid,
        created_at=t,
        pickup_location=Location(37.75, -122.45),
        dropoff_location=Location(37.76, -122.40),
    )


def _pool(n: int) -> DasherPool:
    return DasherPool(Dasher(id=f"d{i}", current_location=Location(37.7, -122.4)) for i in range(n))


def _hand_built_events() -> list[Event]:
    """Two orders, two dashers, one full lifecycle each, pushed deliberately out of order."""
    return [
        DeliveryCompleted(time=30.0, dasher_id="d0", order_id="o1"),
        OrderArrived(time=0.0, order=_order("o1", 0.0)),
        ArrivedAtPickup(time=20.0, dasher_id="d0", order_id="o1"),
        DasherDispatched(time=5.0, dasher_id="d0", order_id="o1"),
        OrderArrived(time=5.0, order=_order("o2", 5.0)),  # same time as dispatch above
        DasherDispatched(time=6.0, dasher_id="d1", order_id="o2"),
        ArrivedAtPickup(time=15.0, dasher_id="d1", order_id="o2"),
        DeliveryCompleted(time=30.0, dasher_id="d1", order_id="o2"),  # ties with d0's delivery
        BatchWindowClosed(time=10.0),
    ]


def test_hand_built_event_list_processes_in_time_order() -> None:
    engine = SimulationEngine(_pool(2))
    engine.schedule_many(_hand_built_events())
    result = engine.run()

    kinds = [(e["time"], e["kind"]) for e in result.events]
    assert kinds == [
        (0.0, "order_arrived"),
        (5.0, "dasher_dispatched"),
        (5.0, "order_arrived"),  # same time as dispatch, pushed later => after it
        (6.0, "dasher_dispatched"),
        (10.0, "batch_window_closed"),
        (15.0, "arrived_at_pickup"),
        (20.0, "arrived_at_pickup"),
        (30.0, "delivery_completed"),  # d0 (pushed first)
        (30.0, "delivery_completed"),  # d1
        (30.0, "dasher_idle"),  # emitted by d0's completion
        (30.0, "dasher_idle"),  # emitted by d1's completion
    ]
    assert [e["seq"] for e in result.events] == list(range(1, 12))
    assert result.stats["final_time"] == 30.0
    assert result.stats["events_processed"] == 11
    assert result.stats["events_unprocessed"] == 0
    assert result.stats["order_status_counts"]["delivered"] == 2
    assert result.stats["dispatch_count"] == 2 and result.stats["delivery_count"] == 2
    assert engine.pool.idle_count == 2
    o1 = engine.get_order("o1")
    assert (o1.status, o1.dasher_id, o1.assigned_at, o1.delivered_at) == (
        OrderStatus.DELIVERED,
        "d0",
        5.0,
        30.0,
    )
    # Dasher relocates to the dropoff on completion.
    assert engine.pool.get("d0").current_location == Location(37.76, -122.40)


def test_pending_orders_become_unfulfilled_at_end() -> None:
    engine = SimulationEngine(_pool(1), horizon=100.0)
    engine.schedule(OrderArrived(time=1.0, order=_order("o1", 1.0)))
    engine.schedule(OrderArrived(time=100.0, order=_order("late", 100.0)))  # at horizon: dropped
    result = engine.run()
    assert result.stats["order_status_counts"] == {
        "pending": 0,
        "assigned": 0,
        "in_transit": 0,
        "delivered": 0,
        "unfulfilled": 1,
    }
    assert result.stats["final_time"] == 100.0
    assert result.events[-1]["kind"] == "simulation_ended"
    assert result.stats["events_unprocessed"] == 1
    assert "late" not in engine.orders


def test_step_by_step_and_clock() -> None:
    engine = SimulationEngine(_pool(1))
    engine.schedule(OrderArrived(time=2.0, order=_order("o1", 2.0)))
    engine.schedule(SimulationEnded(time=3.0))
    assert engine.now == 0.0
    assert isinstance(engine.step(), OrderArrived)
    assert engine.now == 2.0
    with pytest.raises(ValueError, match="before now"):
        engine.schedule(DasherIdle(time=1.0, dasher_id="d0"))
    assert isinstance(engine.step(), SimulationEnded)
    assert engine.step() is None  # stopped


def test_invalid_hand_built_lists_fail_loudly() -> None:
    e = SimulationEngine(_pool(1))
    e.schedule(DasherDispatched(time=0.0, dasher_id="d0", order_id="ghost"))
    with pytest.raises(UnknownOrderError):
        e.run()

    e = SimulationEngine(_pool(1))
    e.schedule(OrderArrived(time=0.0, order=_order("o1", 0.0)))
    e.schedule(ArrivedAtPickup(time=1.0, dasher_id="d0", order_id="o1"))  # never dispatched
    with pytest.raises(ValueError, match="not held"):
        e.run()

    e = SimulationEngine(_pool(1))
    e.schedule(OrderArrived(time=0.0, order=_order("o1", 0.0)))
    e.schedule(OrderArrived(time=1.0, order=_order("o2", 1.0)))
    e.schedule(DasherDispatched(time=2.0, dasher_id="d0", order_id="o1"))
    e.schedule(DasherDispatched(time=3.0, dasher_id="d0", order_id="o2"))  # d0 already busy
    with pytest.raises(InvalidTransitionError):
        e.run()


def test_observers_see_every_event() -> None:
    engine = SimulationEngine(_pool(2))
    seen: list[str] = []
    engine.subscribe(lambda ev, eng: seen.append(ev.kind.value))
    engine.schedule_many(_hand_built_events())
    result = engine.run()
    assert seen == [e["kind"] for e in result.events]


# --- generator + pool through the engine -------------------------------------------------


def test_engine_with_generator_and_pool(small_config: ScenarioConfig) -> None:
    """Integration: Poisson-generated orders flow through the queue; hand-built dasher
    lifecycle events run alongside them against the pool, all in one deterministic run.

    ``strategy=None`` exercises the event substrate on its own, with no matching — the
    counts below are exactly the scripted lifecycle and nothing else. Matching against the
    same substrate is covered in ``test_naive_greedy.py``.
    """
    engine = SimulationEngine.from_config(small_config, strategy=None)
    # Attach a scripted dasher lifecycle to the first generated order once it arrives.
    scripted: list[str] = []

    def on_event(ev: Event, eng: SimulationEngine) -> None:
        if isinstance(ev, OrderArrived) and ev.order.id == "order-000001":
            t, oid, did = ev.time, ev.order.id, "dasher-0000"
            eng.schedule(DasherDispatched(time=t + 1.0, dasher_id=did, order_id=oid))
            eng.schedule(ArrivedAtPickup(time=t + 60.0, dasher_id=did, order_id=oid))
            eng.schedule(DeliveryCompleted(time=t + 120.0, dasher_id=did, order_id=oid))
        scripted.append(ev.kind.value)

    engine.subscribe(on_event)
    result = engine.run()

    stats = result.stats
    n = stats["orders_generated"]
    expected = small_config.arrival_rate_per_min * small_config.duration_minutes  # 60
    assert abs(n - expected) < 5 * expected**0.5
    assert stats["orders_total"] == n
    assert stats["horizon"] == 600.0 and stats["final_time"] == 600.0
    assert stats["dasher_count"] == 5
    # Exactly one order went through the full lifecycle; the rest were never assigned.
    assert stats["order_status_counts"]["delivered"] == 1
    assert stats["order_status_counts"]["unfulfilled"] == n - 1
    assert stats["order_status_counts"]["pending"] == 0
    assert stats["dispatch_count"] == 1 and stats["delivery_count"] == 1
    assert stats["dasher_status_counts"]["idle"] == 5
    # Event log is time-ordered and ends with the horizon.
    times = [e["time"] for e in result.events]
    assert times == sorted(times)
    assert result.events[-1] == {
        "seq": stats["events_processed"],
        "time": 600.0,
        "kind": "simulation_ended",
    }
    assert stats["events_processed"] == n + 1 + 4  # arrivals + end + 3 lifecycle + idle
    # Generated orders are in the log in id order at their created_at times.
    arrivals = [e for e in result.events if e["kind"] == "order_arrived"]
    assert [a["order_id"] for a in arrivals] == [f"order-{i:06d}" for i in range(1, n + 1)]
    assert all(a["time"] == engine.get_order(a["order_id"]).created_at for a in arrivals)
    # Config round-trips into the result.
    assert result.config == small_config.to_record()


def test_hand_built_orders_do_not_perturb_generator_stream(small_config: ScenarioConfig) -> None:
    """Injecting extra OrderArrived events must not change the generated sequence.

    Substrate-only (``strategy=None``): with matching on, the injected orders would consume
    dashers and legitimately change what happens to the generated ones.
    """
    baseline = SimulationEngine.from_config(small_config, strategy=None).run()
    engine = SimulationEngine.from_config(small_config, strategy=None)
    engine.schedule(OrderArrived(time=1.0, order=_order("manual-1", 1.0)))
    engine.schedule(OrderArrived(time=2.0, order=_order("manual-2", 2.0)))
    mixed = engine.run()
    gen = lambda r: [o for o in r.orders if o["id"].startswith("order-")]  # noqa: E731
    assert gen(mixed) == gen(baseline)
    assert mixed.stats["orders_total"] == baseline.stats["orders_total"] + 2


def test_order_stream_independent_of_dasher_count(small_config: ScenarioConfig) -> None:
    """Named RNG streams: changing num_dashers must not change the order sequence (Flow D).

    Asserted with matching *on*, because that is the condition Flow D actually relies on:
    two runs that differ only in supply must still face the identical demand sequence, or
    cross-configuration comparisons are not like-for-like. Only the generation-determined
    fields are compared — what then happens to each order is exactly what differs.
    """
    generated = ("id", "created_at", "pickup_location", "dropoff_location")
    a = SimulationEngine.from_config(small_config).run()
    b = SimulationEngine.from_config(small_config.model_copy(update={"num_dashers": 50})).run()
    assert [{k: o[k] for k in generated} for o in a.orders] == [
        {k: o[k] for k in generated} for o in b.orders
    ]
    assert len(b.dashers) == 50
    # Supply really did change the outcome, so the comparison above is not vacuous.
    assert a.summary is not None and b.summary is not None
    assert b.summary.total_assigned > a.summary.total_assigned


def test_zero_dashers_and_zero_orders(bounds: AreaBounds) -> None:
    no_dashers = ScenarioConfig(
        seed=1, duration_minutes=5, area_bounds=bounds, num_dashers=0, arrival_rate_per_min=10
    )
    r = SimulationEngine.from_config(no_dashers).run()
    assert r.stats["dasher_count"] == 0 and r.stats["orders_total"] > 0
    assert r.stats["order_status_counts"]["unfulfilled"] == r.stats["orders_total"]

    no_orders = ScenarioConfig(
        seed=1, duration_minutes=5, area_bounds=bounds, num_dashers=3, arrival_rate_per_min=0
    )
    r = SimulationEngine.from_config(no_orders).run()
    assert r.stats["orders_total"] == 0
    assert r.stats["events_processed"] == 1  # just simulation_ended
    assert r.stats["final_time"] == 300.0


# --- determinism -------------------------------------------------------------------------


def test_same_seed_twice_is_byte_identical(small_config: ScenarioConfig) -> None:
    """Spec §10.1 / §11 M1 acceptance: same config twice ⇒ byte-identical serialized output."""
    a = SimulationEngine.from_config(small_config).run().to_json().encode()
    b = SimulationEngine.from_config(small_config).run().to_json().encode()
    assert a == b
    assert len(a) > 1000  # sanity: it's a real run, not an empty result
    # And a different seed really does change the bytes.
    other = small_config.model_copy(update={"seed": small_config.seed + 1})
    c = SimulationEngine.from_config(other).run().to_json().encode()
    assert a != c


def test_hand_built_run_is_byte_identical() -> None:
    def run_once() -> bytes:
        e = SimulationEngine(_pool(2))
        e.schedule_many(_hand_built_events())
        return e.run().to_json().encode()

    assert run_once() == run_once()


_SUBPROCESS_SCRIPT = """
import hashlib, sys
from dispatch_sim.config import ScenarioConfig
from dispatch_sim.engine import SimulationEngine
cfg = ScenarioConfig.model_validate_json(sys.argv[1])
out = SimulationEngine.from_config(cfg).run().to_json().encode()
sys.stdout.write(hashlib.sha256(out).hexdigest())
"""


@pytest.mark.parametrize("strategy", ["naive", "h3_greedy"])
def test_determinism_across_processes_with_different_hash_seeds(
    small_config: ScenarioConfig, strategy: str
) -> None:
    """Guard against hidden set/dict-hash ordering dependence: run in two fresh interpreters
    with different PYTHONHASHSEED values and require identical output digests.

    ``h3_greedy`` matters most here — its index keys dicts by H3 cell id, and iterating a
    *set* of those strings anywhere in the lookup path would make results depend on the
    interpreter's hash seed while still looking perfectly deterministic within one process.
    """
    cfg_json = small_config.model_copy(update={"strategy": strategy}).model_dump_json()
    digests = []
    for hash_seed in ("1", "424242"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        proc = subprocess.run(
            [sys.executable, "-c", _SUBPROCESS_SCRIPT, cfg_json],
            capture_output=True,
            text=True,
            env=env,
            check=True,
            cwd=Path(__file__).parents[2],
        )
        digests.append(proc.stdout.strip())
    assert digests[0] == digests[1]
    assert len(digests[0]) == 64


def test_run_result_write_produces_canonical_files(
    small_config: ScenarioConfig, tmp_path: Path
) -> None:
    result = SimulationEngine.from_config(small_config).run()
    out = result.write(tmp_path / "run")
    assert {p.name for p in out.iterdir()} == {
        "config.json",
        "summary.json",
        "initial_state.json",
        "final_state.json",
        "events.jsonl",
    }
    assert json.loads((out / "config.json").read_text()) == small_config.to_record()
    # Spawn positions, not final ones: a replay needs where the dashers started.
    initial = json.loads((out / "initial_state.json").read_text())
    assert initial == {"dashers": result.initial_dashers}
    assert all(d["status"] == "idle" for d in initial["dashers"])
    summary = json.loads((out / "summary.json").read_text())
    assert summary["scenario_id"] == result.scenario_id
    assert summary["stats"] == result.stats
    lines = (out / "events.jsonl").read_text().splitlines()
    assert len(lines) == result.stats["events_processed"]
    assert [json.loads(line) for line in lines] == result.events
    # Writing twice yields identical bytes.
    out2 = result.write(tmp_path / "run2")
    for name in (
        "config.json",
        "summary.json",
        "initial_state.json",
        "final_state.json",
        "events.jsonl",
    ):
        assert (out / name).read_bytes() == (out2 / name).read_bytes()


def test_direct_generator_and_pool_from_streams(bounds: AreaBounds) -> None:
    """The pieces compose without ScenarioConfig too (hand-wired engine)."""
    streams = RandomStreams(9)
    gen = OrderGenerator(0.5, bounds, streams.stream("orders"), horizon=60.0)
    pool = _pool(2)
    engine = SimulationEngine(pool, horizon=60.0, generator=gen)
    result = engine.run()
    assert result.stats["orders_generated"] == gen.count
    assert result.config is None and result.scenario_id == "hand-built"
    assert all(d["status"] == DasherStatus.IDLE.value for d in result.dashers)


def test_step_before_run_still_primes_generator(small_config: ScenarioConfig) -> None:
    engine = SimulationEngine.from_config(small_config)
    first = engine.step()
    assert isinstance(first, OrderArrived) and first.order.id == "order-000001"
    result = engine.run()  # continues, does not re-prime
    baseline = SimulationEngine.from_config(small_config).run()
    assert result.to_json() == baseline.to_json()
