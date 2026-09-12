"""BatchWindow: the open/closed bookkeeping behind the batch strategies."""

from __future__ import annotations

import pytest

from dispatch_sim.batching import BatchWindow


def test_opens_closes_and_reports_its_close_time() -> None:
    window = BatchWindow(5.0)
    assert not window.is_open
    assert window.open(10.0) == 15.0
    assert window.is_open and window.opened_at == 10.0
    window.close(batch_size=3)
    assert not window.is_open and window.opened_at is None
    assert window.windows_closed == 1
    assert window.orders_seen == 3


def test_a_zero_length_window_still_closes_in_the_future_not_the_past() -> None:
    window = BatchWindow(0.0)
    assert window.open(7.0) == 7.0


def test_double_open_and_stray_close_are_errors() -> None:
    """Both would silently lose orders, so neither is quietly tolerated."""
    window = BatchWindow(5.0)
    with pytest.raises(RuntimeError, match="no batch window is open"):
        window.close(batch_size=0)
    window.open(0.0)
    with pytest.raises(RuntimeError, match="already open"):
        window.open(1.0)


def test_rejects_a_negative_duration() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        BatchWindow(-1.0)


def test_batch_size_statistics() -> None:
    window = BatchWindow(5.0)
    for batch_size in (4, 0, 8):
        window.open(0.0)
        window.close(batch_size=batch_size)
    assert window.windows_closed == 3
    assert window.orders_seen == 12
    assert window.avg_batch_size == pytest.approx(4.0)
    assert window.max_batch_size == 8


def test_statistics_on_an_untouched_window() -> None:
    window = BatchWindow(5.0)
    assert window.avg_batch_size == 0.0
    assert window.max_batch_size == 0
    assert window.stats() == {
        "window_seconds": 5.0,
        "windows_closed": 0,
        "orders_batched": 0,
        "avg_batch_size": 0.0,
        "max_batch_size": 0,
    }


def test_reopening_after_close_starts_a_fresh_window() -> None:
    window = BatchWindow(2.0)
    window.open(0.0)
    window.close(batch_size=1)
    assert window.open(100.0) == 102.0
    assert window.opened_at == 100.0
