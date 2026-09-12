"""BatchWindow: when a batch strategy is allowed to run (spec §3, Flow C).

The window decides *when* matching happens, not *what* is matched — the engine's pending
list already holds the orders, and an order the solver could not place simply stays there
for the next window (Flow C step 4). Keeping the two apart means an unmatched order is
never lost or double-counted just because a window closed.

Windows are opened on demand — by the first arrival with nothing already open, or by a
dasher freeing up while orders wait — rather than ticking on a fixed cadence. An idle
simulation therefore schedules no window events at all, and the close time is a pure
function of the event that opened it, which keeps runs byte-identical.
"""

from __future__ import annotations


class BatchWindow:
    """Tracks the open/closed state of the current batching window."""

    def __init__(self, duration_seconds: float) -> None:
        if duration_seconds < 0:
            raise ValueError("duration_seconds must be non-negative")
        self.duration_seconds = duration_seconds
        self.opened_at: float | None = None
        #: Windows that actually closed, and the orders they presented to the solver.
        self.windows_closed = 0
        self.orders_seen = 0
        self.batch_sizes: list[int] = []

    @property
    def is_open(self) -> bool:
        return self.opened_at is not None

    def open(self, now: float) -> float:
        """Open a window at ``now`` and return the time it should close."""
        if self.is_open:
            raise RuntimeError(f"a batch window is already open (since t={self.opened_at})")
        self.opened_at = now
        return now + self.duration_seconds

    def close(self, batch_size: int) -> None:
        """Close the window, recording how many orders the solver was handed."""
        if not self.is_open:
            raise RuntimeError("no batch window is open")
        self.opened_at = None
        self.windows_closed += 1
        self.orders_seen += batch_size
        self.batch_sizes.append(batch_size)

    @property
    def avg_batch_size(self) -> float:
        return self.orders_seen / self.windows_closed if self.windows_closed else 0.0

    @property
    def max_batch_size(self) -> int:
        return max(self.batch_sizes, default=0)

    def stats(self) -> dict[str, float | int]:
        return {
            "window_seconds": self.duration_seconds,
            "windows_closed": self.windows_closed,
            "orders_batched": self.orders_seen,
            "avg_batch_size": self.avg_batch_size,
            "max_batch_size": self.max_batch_size,
        }
