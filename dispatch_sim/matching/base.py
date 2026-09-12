"""The ``MatchingStrategy`` interface that every assignment algorithm plugs into.

Four concrete implementations are planned (spec §17): naive greedy, H3-indexed greedy,
Hungarian optimal batch, and heuristic batched. They differ only in *how* they pick a
dasher for an order — everything about applying the result (state transitions, travel
timing, metrics) belongs to ``SimulationEngine``, not to the strategy.

Contract every implementation must honour:

* **Pure decision, no mutation.** ``assign`` must not mutate ``pool`` or the orders. The
  engine applies the returned assignments. This keeps strategies trivially testable and
  lets the engine stay the single place where invariants are enforced.
* **At most one assignment per order, at most one per dasher**, and only dashers that are
  currently idle. Returning a busy dasher is a bug, and the engine will raise on it.
* **Deterministic.** Given the same inputs, return the same list in the same order. Iterate
  ``pool.idle_dashers()`` (insertion-ordered), never ``pool.get_idle_ids()`` (a set).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from dispatch_sim.dashers import DasherPool
from dispatch_sim.geo import GeoIndex
from dispatch_sim.models import Assignment, Order
from dispatch_sim.travel import HaversineTravelModel, TravelModel


class MatchingStrategy(ABC):
    """Decides which idle dasher, if any, should take each unmatched order."""

    #: Short name used in configs, run ids, and benchmark tables.
    name: str = "base"
    #: Whether the engine must build and maintain a ``GeoIndex`` for this strategy.
    requires_geo: bool = False
    #: Whether the engine should buffer orders in a ``BatchWindow`` and match once it closes,
    #: instead of matching the moment each order arrives (spec Flow C).
    batch_mode: bool = False

    def __init__(self, *, travel: TravelModel | None = None) -> None:
        #: How this strategy measures distance when choosing. The engine passes its own model
        #: in, so selection and the travel the engine then charges for come from the same
        #: world — a strategy picking by straight line while the engine drives roads would
        #: make every "nearest dasher" claim quietly false.
        self.travel = travel or HaversineTravelModel()
        # Routed through reset_stats so a subclass declaring extra counters defines them in
        # exactly one place and can never be constructed with them missing.
        self.reset_stats()

    def reset_stats(self) -> None:
        """Clear per-run counters. The engine calls this once, before the first event.

        Subclasses that add counters override this and call ``super().reset_stats()``.
        Anything recorded here that is not a pure function of the scenario — wall-clock
        timings especially — must stay out of the serialized run output.
        """
        #: Candidate dashers examined this run. The headline "why indexing matters" number
        #: (spec §16) — a count rather than a wall-clock timing, so the scaling claim is a
        #: deterministic assertion instead of a flaky benchmark.
        self.candidates_scanned = 0

    @abstractmethod
    def assign(
        self,
        orders: list[Order],
        pool: DasherPool,
        geo: GeoIndex | None,
        now: float,
    ) -> list[Assignment]:
        """Match ``orders`` against currently idle dashers.

        Args:
            orders: unmatched orders, oldest first. May be a single order (greedy
                strategies, called on arrival) or a whole batch (batch strategies).
            pool: the dasher pool; read-only here.
            geo: spatial index, or ``None`` when the strategy does not use one.
            now: current simulated time, in seconds — the assignment timestamp.

        Returns:
            One ``Assignment`` per matched order. Orders omitted from the result stay
            pending and will be retried when a dasher next goes idle.
        """
        ...

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"
