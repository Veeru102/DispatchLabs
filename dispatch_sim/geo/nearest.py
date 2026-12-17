"""The contract every nearest-idle-dasher index honours, whatever it is built on.

Two implementations: :class:`~dispatch_sim.geo.h3_index.H3GeoIndex` expands H3 rings and
ranks candidates with the travel model, stopping on a straight-line bound;
:class:`~dispatch_sim.geo.road.nearest.RoadNearestIndex` searches the road network itself.
Strategies are written against this class, so either can serve any of them, and the
simulation's decisions do not depend on which one did.

What "the same decisions" requires, and so what every implementation must do:

* **Exact.** ``k_nearest(q, k)`` returns the ``k`` dashers with the shortest trips *to* ``q``
  under the travel model, never an approximation.
* **One tie rule.** Equal distances go to the lower dasher id. Not to whichever the search
  happened to reach first: that would make the answer a property of the index.
* **Idle dashers only.** The engine adds a dasher when it becomes idle and removes it when it
  is dispatched; an index holds nothing else.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Iterable, Set
from typing import TYPE_CHECKING, Any

from dispatch_sim.models import Dasher, Location

if TYPE_CHECKING:
    from dispatch_sim.config import ScenarioConfig
    from dispatch_sim.travel import TravelModel

#: Which index serves nearest-dasher queries. ``auto``: the road index under road travel,
#: H3 otherwise. Overridable per process with ``$DISPATCH_GEO_INDEX``.
GEO_INDEXES = ("auto", "h3", "road")


class NearestDasherIndex(ABC):
    """Idle dashers, queryable for the nearest ones to a point by travel distance."""

    #: Per-query recordings for visualisation; only the H3 index produces any.
    search_traces: list[dict[str, Any]]

    @abstractmethod
    def index_dasher(self, dasher: Dasher) -> None:
        """Add ``dasher``, or move it if it is already indexed somewhere else."""

    @abstractmethod
    def remove_dasher(self, dasher_id: str) -> None:
        """Drop ``dasher_id``. Removing something absent is a no-op, not an error."""

    @abstractmethod
    def nearest_with_cost(
        self, location: Location, exclude: Set[str] = frozenset()
    ) -> tuple[str | None, float, int]:
        """The nearest dasher, its distance in metres, and how many candidates were examined."""

    @abstractmethod
    def k_nearest(
        self, location: Location, k: int, exclude: Set[str] = frozenset()
    ) -> list[tuple[str, float]]:
        """The ``k`` nearest dashers as ``(id, metres)``, nearest first, ties by id.

        With fewer than ``k`` dashers indexed (after ``exclude``), every one is returned.
        """

    @abstractmethod
    def location_of(self, dasher_id: str) -> Location:
        """Where ``dasher_id`` was when it was last indexed."""

    @abstractmethod
    def __len__(self) -> int: ...

    @abstractmethod
    def stats(self) -> dict[str, Any]:
        """Deterministic facts about the index for the run's output; no timings."""

    def nearest(self, location: Location, exclude: Set[str] = frozenset()) -> str | None:
        return self.nearest_with_cost(location, exclude)[0]

    def index_all(self, dashers: Iterable[Dasher]) -> None:
        for dasher in dashers:
            self.index_dasher(dasher)


def resolve_geo_index(travel_model: str, requested: str | None = None) -> str:
    choice = requested or os.environ.get("DISPATCH_GEO_INDEX", "auto")
    if choice not in GEO_INDEXES:
        raise ValueError(f"unknown geo index {choice!r}; expected one of {GEO_INDEXES}")
    on_roads = travel_model in ("road", "traffic")
    if choice == "auto":
        return "road" if on_roads else "h3"
    if choice == "road" and not on_roads:
        raise ValueError("the road index needs road travel: it measures distance on the graph")
    return choice


def build_geo_index(
    config: ScenarioConfig, travel: TravelModel, requested: str | None = None
) -> NearestDasherIndex:
    """The index a scenario's strategy will query, chosen by :func:`resolve_geo_index`."""
    from dispatch_sim.geo.h3_index import H3GeoIndex

    kind = resolve_geo_index(config.travel_model, requested)
    graph = getattr(travel, "graph", None)
    if kind == "road" and graph is not None:
        from dispatch_sim.geo.road.nearest import RoadNearestIndex

        return RoadNearestIndex(graph)
    return H3GeoIndex.for_scenario(config.area_bounds, config.num_dashers, travel=travel)
