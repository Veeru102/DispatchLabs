"""Matching strategies and the registry that resolves a config name to one."""

from __future__ import annotations

from dispatch_sim.matching.base import MatchingStrategy
from dispatch_sim.matching.batched import BatchedStrategy
from dispatch_sim.matching.h3_greedy import H3GreedyStrategy
from dispatch_sim.matching.hungarian_batch import HungarianBatchStrategy
from dispatch_sim.matching.naive_greedy import NaiveGreedyStrategy

#: Strategy name -> factory. All four core strategies (spec §17) are now present.
_REGISTRY: dict[str, type[MatchingStrategy]] = {
    NaiveGreedyStrategy.name: NaiveGreedyStrategy,
    H3GreedyStrategy.name: H3GreedyStrategy,
    HungarianBatchStrategy.name: HungarianBatchStrategy,
    BatchedStrategy.name: BatchedStrategy,
}

#: Names the config schema accepts but that are not implemented yet, with their milestone.
_PLANNED: dict[str, str] = {}


def available_strategies() -> list[str]:
    """Names that :func:`build_strategy` can currently construct."""
    return sorted(_REGISTRY)


def build_strategy(name: str) -> MatchingStrategy:
    """Construct a fresh strategy instance by name.

    A new instance per run keeps strategies free to hold per-run counters later without
    leaking state between runs.
    """
    try:
        return _REGISTRY[name]()
    except KeyError:
        pass
    if name in _PLANNED:
        raise NotImplementedError(
            f"strategy {name!r} arrives in {_PLANNED[name]}; "
            f"available now: {', '.join(available_strategies())}"
        )
    raise ValueError(f"unknown strategy {name!r}; available: {', '.join(available_strategies())}")


__all__ = [
    "BatchedStrategy",
    "H3GreedyStrategy",
    "HungarianBatchStrategy",
    "MatchingStrategy",
    "NaiveGreedyStrategy",
    "available_strategies",
    "build_strategy",
]
