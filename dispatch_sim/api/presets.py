"""City and load presets for the web control layer.

A city preset is nothing more than an ``AreaBounds`` box plus a map camera. Demand and
supply stay entirely synthetic — the box says *where* the synthetic orders and dashers are
drawn, not anything about real restaurants, real couriers, or real demand. Nothing here
feeds back into matching or metrics.

Boxes are drawn around each city's built-up area so that uniformly sampled points *mostly*
land on land and at a plausible urban scale. "Mostly" is doing real work: Madison's box
contains two lakes, and under straight-line travel a fifth of uniform samples fall in them.
That is what the ``road`` world exists to fix — it places entities on the OpenStreetMap road
graph instead — and it is why the box alone is the honest limit of what straight-line travel
can use.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from dispatch_sim.config import AreaBounds


@dataclass(frozen=True, slots=True)
class CityPreset:
    """One selectable simulated area."""

    id: str
    name: str
    bounds: AreaBounds
    #: Initial map camera. Centre is derived from the box; zoom is chosen per city so the
    #: whole simulated area is comfortably in frame on first paint.
    zoom: float

    @property
    def center(self) -> tuple[float, float]:
        """(lon, lat) — MapLibre's ordering, not the simulation's."""
        return (
            (self.bounds.min_lon + self.bounds.max_lon) / 2.0,
            (self.bounds.min_lat + self.bounds.max_lat) / 2.0,
        )

    def to_record(self) -> dict[str, Any]:
        lon, lat = self.center
        return {
            "id": self.id,
            "name": self.name,
            "bounds": self.bounds.model_dump(),
            "center": {"lon": lon, "lat": lat},
            "zoom": self.zoom,
        }


CITY_PRESETS: tuple[CityPreset, ...] = (
    CityPreset(
        id="madison",
        name="Madison, WI",
        bounds=AreaBounds(min_lat=43.03, max_lat=43.13, min_lon=-89.51, max_lon=-89.30),
        zoom=11.5,
    ),
    CityPreset(
        id="chicago",
        name="Chicago, IL",
        bounds=AreaBounds(min_lat=41.78, max_lat=41.98, min_lon=-87.78, max_lon=-87.58),
        zoom=10.8,
    ),
    CityPreset(
        id="san_francisco",
        name="San Francisco, CA",
        bounds=AreaBounds(min_lat=37.70, max_lat=37.82, min_lon=-122.52, max_lon=-122.36),
        zoom=11.5,
    ),
)

#: Madison is the default, per the product brief.
DEFAULT_CITY = "madison"

_CITIES_BY_ID = {city.id: city for city in CITY_PRESETS}


def get_city(city_id: str) -> CityPreset:
    try:
        return _CITIES_BY_ID[city_id]
    except KeyError:
        known = ", ".join(sorted(_CITIES_BY_ID))
        raise KeyError(f"unknown city {city_id!r}; known cities: {known}") from None


@dataclass(frozen=True, slots=True)
class LoadPreset:
    """A demand/supply shape, as a starting point the user can then edit."""

    id: str
    name: str
    description: str
    num_dashers: int
    arrival_rate_per_min: float

    def to_record(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "num_dashers": self.num_dashers,
            "arrival_rate_per_min": self.arrival_rate_per_min,
        }


#: Chosen relative to the ~13-minute average trip these areas produce at 10 m/s: at 400
#: dashers, roughly 15/min keeps most dashers idle, 40/min saturates them. These are the
#: same shapes the benchmark suites sweep, so what a user sees here lines up with the
#: documented results rather than being a separate set of numbers.
LOAD_PRESETS: tuple[LoadPreset, ...] = (
    LoadPreset(
        id="light",
        name="Light load",
        description="Supply exceeds demand — most dashers idle, no queueing.",
        num_dashers=400,
        arrival_rate_per_min=15.0,
    ),
    LoadPreset(
        id="balanced",
        name="Balanced",
        description="Demand roughly matches supply.",
        num_dashers=400,
        arrival_rate_per_min=25.0,
    ),
    LoadPreset(
        id="heavy",
        name="Heavy load",
        description="Demand outruns supply — orders queue and strategy choice matters most.",
        num_dashers=400,
        arrival_rate_per_min=40.0,
    ),
)


def presets_payload() -> dict[str, Any]:
    from dispatch_sim.geo.road import RoadGraph

    # Which cities can run in road mode is a fact about files on disk, checked here so the
    # form can grey the option out instead of letting a request fail with a 422.
    built = set(RoadGraph.available())
    return {
        "cities": [{**c.to_record(), "has_road_graph": c.id in built} for c in CITY_PRESETS],
        "default_city": DEFAULT_CITY,
        "loads": [p.to_record() for p in LOAD_PRESETS],
    }
