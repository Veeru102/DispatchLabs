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

import math
from collections.abc import Callable

import numpy as np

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
