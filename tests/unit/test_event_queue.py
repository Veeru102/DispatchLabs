"""EventQueue ordering, tie-breaking, and SimulationClock invariants."""

from __future__ import annotations

import random

import pytest

from dispatch_sim.clock import (
    BatchWindowClosed,
    DasherIdle,
    EmptyQueueError,
    Event,
    EventQueue,
    SimulationClock,
    SimulationEnded,
)


def _drain(q: EventQueue) -> list[Event]:
    out: list[Event] = []
    while q:
        out.append(q.pop())
    return out


def test_out_of_order_pushes_pop_in_time_order() -> None:
    q = EventQueue()
    times = [5.0, 1.0, 3.0, 0.0, 4.0, 2.0]
    for t in times:
        q.push(DasherIdle(time=t, dasher_id=f"d{t:g}"))
    assert [e.time for e in _drain(q)] == sorted(times)


def test_same_timestamp_events_pop_in_insertion_order() -> None:
    """Explicit tie-break test: identical times must resolve by push order, never by payload."""
    q = EventQueue()
    # Deliberately push ids in *reverse* lexical order so a payload-based comparison
    # would produce a different sequence than insertion order.
    ids = ["z", "y", "x", "w", "v"]
    for did in ids:
        q.push(DasherIdle(time=10.0, dasher_id=did))
    popped = _drain(q)
    assert [e.time for e in popped] == [10.0] * 5
    assert [e.dasher_id for e in popped] == ids  # type: ignore[attr-defined]


def test_tie_break_holds_when_interleaved_with_other_times() -> None:
    q = EventQueue()
    q.push(DasherIdle(time=2.0, dasher_id="late"))
    q.push(DasherIdle(time=1.0, dasher_id="first-at-1"))
    q.push(SimulationEnded(time=1.0))
    q.push(BatchWindowClosed(time=1.0))
    q.push(DasherIdle(time=0.5, dasher_id="earliest"))
    popped = _drain(q)
    assert [(e.time, type(e).__name__) for e in popped] == [
        (0.5, "DasherIdle"),
        (1.0, "DasherIdle"),
        (1.0, "SimulationEnded"),
        (1.0, "BatchWindowClosed"),
        (2.0, "DasherIdle"),
    ]


def test_sequence_numbers_are_monotonic_and_unique() -> None:
    q = EventQueue()
    seqs = [q.push(DasherIdle(time=0.0, dasher_id="d")) for _ in range(100)]
    assert seqs == list(range(100))
    assert q.total_pushed == 100


def test_heterogeneous_event_types_never_compare_payloads() -> None:
    """Different event classes at the same time must not raise TypeError from heap compares."""
    q = EventQueue()
    q.push(SimulationEnded(time=1.0))
    q.push(BatchWindowClosed(time=1.0))
    q.push(DasherIdle(time=1.0, dasher_id="a"))
    q.push(SimulationEnded(time=1.0))
    assert len(_drain(q)) == 4


def test_randomized_ordering_matches_stable_sort() -> None:
    """Property check: pop order == stable sort by time (i.e. ties in insertion order)."""
    r = random.Random(99)
    q = EventQueue()
    pushed: list[tuple[float, int]] = []
    for i in range(2000):
        t = float(r.randint(0, 50))  # small integer range => many exact ties
        q.push(DasherIdle(time=t, dasher_id=str(i)))
        pushed.append((t, i))
    expected = sorted(pushed, key=lambda p: p[0])  # sorted() is stable
    got = [(e.time, int(e.dasher_id)) for e in _drain(q)]  # type: ignore[attr-defined]
    assert got == expected


def test_interleaved_push_and_pop_keeps_order() -> None:
    q = EventQueue()
    q.push(DasherIdle(time=3.0, dasher_id="a"))
    q.push(DasherIdle(time=1.0, dasher_id="b"))
    assert q.pop().time == 1.0
    q.push(DasherIdle(time=2.0, dasher_id="c"))
    q.push(DasherIdle(time=2.0, dasher_id="d"))
    assert [e.dasher_id for e in _drain(q)] == ["c", "d", "a"]  # type: ignore[attr-defined]


def test_peek_does_not_remove() -> None:
    q = EventQueue()
    q.push(DasherIdle(time=4.0, dasher_id="a"))
    assert q.peek().time == 4.0
    assert q.peek_time() == 4.0
    assert len(q) == 1


def test_empty_queue_raises() -> None:
    q = EventQueue()
    assert not q
    assert q.peek_time() is None
    with pytest.raises(EmptyQueueError):
        q.pop()
    with pytest.raises(EmptyQueueError):
        q.peek()


@pytest.mark.parametrize("bad", [-1.0, float("nan")])
def test_rejects_invalid_times(bad: float) -> None:
    q = EventQueue()
    with pytest.raises(ValueError):
        q.push(DasherIdle(time=bad, dasher_id="a"))


def test_event_record_shape() -> None:
    rec = DasherIdle(time=1.5, dasher_id="d1").to_record()
    assert rec == {"time": 1.5, "kind": "dasher_idle", "dasher_id": "d1"}


def test_clock_advances_forward_only() -> None:
    clock = SimulationClock()
    assert clock.now == 0.0
    clock.advance_to(5.0)
    clock.advance_to(5.0)  # same time is fine
    assert clock.now == 5.0
    with pytest.raises(ValueError):
        clock.advance_to(4.999)
    with pytest.raises(ValueError):
        SimulationClock(start=-1.0)
