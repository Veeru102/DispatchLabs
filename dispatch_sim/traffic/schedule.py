"""Road conditions that change during a run: congestion, incidents and closures.

A :class:`TrafficSchedule` is piecewise constant in time. Epoch ``i`` covers simulated seconds
``[starts[i], starts[i + 1])`` (the last runs on forever). Within an epoch every arc has one
travel time, derived from its free-flow time in two steps:

1. a multiplier per *group* of arcs (``factor[i, group[arc]]``). The synthetic schedule groups
   by speed band and region; a recorded one by the real-world segment an arc was mapped to,
   with group 0 for arcs no segment covers (left at free flow);
2. sparse per-arc multipliers on top (``overrides[i]``), for incidents; an infinite multiplier
   closes the arc.

Arc times stay integer centiseconds (``ceil(free_flow * multiplier)``, at least 1), the same
unit the router works in, so a schedule produces bit-identical routing on every backend.

A closure stops cars *entering* an arc; one already on it drives on at the arc's speed
without the closure (:meth:`TrafficSchedule.traversal`). Within an arc a car changes speed
at each epoch boundary, which keeps travel FIFO (:mod:`dispatch_sim.traffic.td`).

Whether a schedule is **simulated** or **recorded** is part of the object (``simulated``,
``label``), and is reported with every result produced under it: synthetic congestion is a
model, and nothing measured on it says anything about a real city.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from dispatch_sim.geo.road import turns

if TYPE_CHECKING:
    from dispatch_sim.geo.road import RoadGraph

#: Ten minutes, the window the City of Chicago publishes its segment speeds in.
DEFAULT_EPOCH_SECONDS = 600.0

#: The largest arc time a schedule may produce: one below the router's "closed" marker.
MAX_ARC_CS = 2**32 - 2


@dataclass(frozen=True, eq=False)
class TrafficSchedule:
    """Travel times per arc over a run, epoch by epoch. See the module docstring."""

    label: str
    simulated: bool
    #: Epoch start times, simulated seconds. ``starts[0] == 0``, strictly increasing.
    starts: np.ndarray
    #: Group per arc (int32).
    group: np.ndarray
    #: Time multiplier per (epoch, group). Finite and positive; 1 is free flow.
    factor: np.ndarray
    #: Per epoch: (arcs, multipliers) applied on top of the group factor. ``inf`` closes.
    overrides: tuple[tuple[np.ndarray, np.ndarray], ...]
    #: Hour of the day at simulated time 0, for describing the schedule.
    start_hour: float = 0.0
    #: Whatever else describes how the schedule was made (seed, rates, source, licence).
    info: dict[str, Any] = field(default_factory=dict)
    _cache: dict[int, np.ndarray] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        starts = np.asarray(self.starts, dtype=np.float64)
        if not len(starts) or starts[0] != 0.0 or (np.diff(starts) <= 0).any():
            raise ValueError("epoch starts must begin at 0 and strictly increase")
        if self.factor.ndim != 2 or self.factor.shape[0] != len(starts):
            raise ValueError("factor must have one row per epoch")
        if not np.isfinite(self.factor).all() or (self.factor <= 0).any():
            raise ValueError("group factors must be finite and positive")
        if len(self.group) and (self.group.min() < 0 or self.group.max() >= self.factor.shape[1]):
            raise ValueError("an arc's group has no factor")
        if len(self.overrides) != len(starts):
            raise ValueError("overrides must have one entry per epoch")
        for arcs, multipliers in self.overrides:
            if len(arcs) != len(multipliers) or (np.asarray(multipliers) <= 0).any():
                raise ValueError("override multipliers must be positive, one per arc")
            if len(arcs) and (np.diff(arcs) <= 0).any():
                raise ValueError("override arcs must be sorted and unique")

    # -- time -----------------------------------------------------------------------------

    @property
    def epochs(self) -> int:
        return len(self.starts)

    def epoch_at(self, t: float) -> int:
        """The epoch in force at simulated time ``t``."""
        return max(0, int(np.searchsorted(self.starts, t, side="right")) - 1)

    def epoch_end(self, epoch: int) -> float:
        return float(self.starts[epoch + 1]) if epoch + 1 < len(self.starts) else math.inf

    @property
    def starts_cs(self) -> np.ndarray:
        """Epoch starts in whole centiseconds (int64), the clock of the FIFO arithmetic."""
        cached = self._cache.get(-1)
        if cached is None:
            cached = self._cache[-1] = np.round(self.starts * 100).astype(np.int64)
        return cached

    # -- weights --------------------------------------------------------------------------

    def weights(self, epoch: int, free_flow: np.ndarray) -> np.ndarray:
        """Arc times (uint32 centiseconds, :data:`~dispatch_sim.geo.road.graph.CLOSED` for a
        closed arc) during ``epoch``. Read-only; the last few epochs are cached."""
        return self._times(epoch, free_flow, closures=True)

    def traversal(self, epoch: int, free_flow: np.ndarray) -> np.ndarray:
        """Arc times during ``epoch`` for a car already on the arc: :meth:`weights` with
        closures left out (a closed arc keeps its congested time). Never ``CLOSED``."""
        return self._times(epoch, free_flow, closures=False)

    def _times(self, epoch: int, free_flow: np.ndarray, *, closures: bool) -> np.ndarray:
        key = epoch if closures else -2 - epoch
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        multiplier = self.factor[epoch][self.group]
        arcs, extra = self.overrides[epoch]
        if len(arcs):
            multiplier = multiplier.copy()
            multiplier[arcs] *= extra if closures else np.where(np.isfinite(extra), extra, 1.0)
        closed = ~np.isfinite(multiplier)
        with np.errstate(invalid="ignore", over="ignore"):
            times = np.ceil(free_flow.astype(np.float64) * np.where(closed, 1.0, multiplier))
        out = np.clip(times, 1, MAX_ARC_CS).astype(np.uint32)
        out[closed] = np.uint32(2**32 - 1)
        out.flags.writeable = False
        if len(self._cache) >= 8:
            self._cache.pop(next(k for k in self._cache if k != -1))
        self._cache[key] = out
        return out

    def closed(self, epoch: int) -> np.ndarray:
        arcs, extra = self.overrides[epoch]
        return arcs[~np.isfinite(extra)]

    def describe(self) -> dict[str, Any]:
        closures = {int(a) for i in range(self.epochs) for a in self.closed(i)}
        return {
            "label": self.label,
            "simulated": self.simulated,
            "epochs": self.epochs,
            "epoch_seconds": float(self.starts[1] - self.starts[0]) if self.epochs > 1 else None,
            "start_hour": self.start_hour,
            "arcs_ever_closed": len(closures),
            "mean_factor": float(self.factor.mean()),
            "max_factor": float(self.factor.max()),
            # How much conditions move over time: the mean multiplier, epoch by epoch.
            "epoch_mean_factor_range": [
                float(self.factor.mean(axis=1).min()),
                float(self.factor.mean(axis=1).max()),
            ],
            **self.info,
        }

    # -- construction ---------------------------------------------------------------------

    @classmethod
    def free_flow(cls, arcs: int) -> TrafficSchedule:
        """No traffic at all: every arc at its free-flow time, for ever."""
        empty = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64))
        return cls(
            label="free flow",
            simulated=True,
            starts=np.zeros(1),
            group=np.zeros(arcs, dtype=np.int32),
            factor=np.ones((1, 1)),
            overrides=(empty,),
        )


# -- connectivity -------------------------------------------------------------------------------


def strongly_connected_without(graph: RoadGraph, closed: np.ndarray) -> bool:
    """Whether every junction can still reach every other with ``closed`` arcs removed,
    turning only where the graph's turn restrictions allow."""
    routing = graph.routing
    open_arcs = ~np.isin(routing.origin, closed) if len(closed) else None
    return not len(turns.stranded(routing, open_arcs))


def reverse_arcs(graph: RoadGraph, arcs: np.ndarray) -> np.ndarray:
    """Every arc running the other way along any of ``arcs`` (parallel ones included)."""
    heads, tails = graph.arc_heads(), graph.arc_tails()
    indptr = graph.arc_offsets()
    out: list[int] = []
    for arc in arcs.tolist():
        u, v = int(tails[arc]), int(heads[arc])
        start, end = int(indptr[v]), int(indptr[v + 1])
        out.extend((start + np.flatnonzero(heads[start:end] == u)).tolist())
    return np.asarray(sorted(set(out)), dtype=np.int64)
