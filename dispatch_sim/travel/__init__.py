"""How far apart two points are, and how long it takes to get between them.

Every distance the simulation acts on goes through a :class:`TravelModel`, so swapping
straight-line travel for a road network changes one object rather than every call site.

The interesting method is :meth:`TravelModel.lower_bound`. ``H3GeoIndex`` proves it can stop
expanding rings by comparing the best candidate found so far against a geometric bound on
everything outside the searched disk. That proof needs a quantity that is *never larger* than
the real cost — an admissible lower bound, in the A* sense. Straight-line distance is exactly
that for any travel model worth the name: no route between two points is shorter than the
great-circle line between them. So a road model can keep the index's exactness guarantee by
leaving ``lower_bound`` as haversine while ``distance`` becomes a shortest-path search.
Weaken that method and the ring search silently starts returning second-best dashers.
"""

from __future__ import annotations

from typing import Any, Final

from dispatch_sim.travel.base import DistanceTable, TravelModel
from dispatch_sim.travel.haversine import HaversineTravelModel
from dispatch_sim.travel.road import RoadNetworkTravelModel
from dispatch_sim.travel.traffic import TrafficTravelModel

#: The model used when a scenario does not name one. Straight-line, constant speed — the
#: benchmark baseline every other model is measured against.
DEFAULT_TRAVEL_MODEL: Final = "haversine"

__all__ = [
    "DEFAULT_TRAVEL_MODEL",
    "DistanceTable",
    "HaversineTravelModel",
    "RoadNetworkTravelModel",
    "TrafficTravelModel",
    "TravelModel",
    "build_travel_model",
]

_REGISTRY: dict[str, type[TravelModel]] = {
    HaversineTravelModel.name: HaversineTravelModel,
    RoadNetworkTravelModel.name: RoadNetworkTravelModel,
    TrafficTravelModel.name: TrafficTravelModel,
}


def available_travel_models() -> list[str]:
    return sorted(_REGISTRY)


def build_travel_model(name: str, *, speed_ms: float, **kwargs: Any) -> TravelModel:
    """Construct a travel model by name.

    Mirrors ``matching.build_strategy``: a fresh instance per run, so nothing a model caches
    during one scenario can leak into the next and perturb its results.
    """
    try:
        model_type = _REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"unknown travel model {name!r}; available: {', '.join(available_travel_models())}"
        ) from None
    return model_type(speed_ms=speed_ms, **kwargs)
