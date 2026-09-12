"""City and load presets, shared by the benchmark suites, the web control layer and the CLI.

A city preset is nothing more than an ``AreaBounds`` box plus a map camera. Demand and
supply stay entirely synthetic — the box says *where* the synthetic orders and dashers are
drawn, not anything about real restaurants, real couriers, or real demand.

A load preset is a demand/supply regime. The three are **defined by measured behaviour**, not
by round numbers: ``scripts/calibrate_presets.py`` sweeps the arrival rate at the reference
fleet and writes the curve to ``docs/presets.md``, and ``tests/integration/test_presets.py``
re-measures each preset so a change to trip length, speed or box that moves a preset out of
its regime fails CI instead of quietly misdescribing the UI.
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


#: The fleet every load preset is defined against, and the one the benchmark sweeps use.
REFERENCE_DASHERS = 400
REFERENCE_MINUTES = 20.0


@dataclass(frozen=True, slots=True)
class LoadPreset:
    """A demand/supply regime at the reference fleet, as a starting point the user can edit.

    ``regime`` states the measured behaviour that defines the preset; the test suite holds
    the preset to it.
    """

    id: str
    name: str
    description: str
    regime: str
    num_dashers: int
    arrival_rate_per_min: float

    def to_record(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "regime": self.regime,
            "num_dashers": self.num_dashers,
            "arrival_rate_per_min": self.arrival_rate_per_min,
        }


#: Measured 2026-09-12 (docs/presets.md): at 400 dashers over the Madison box the fleet
#: clears everything with no queue up to ~30/min, queues on every seed from 35/min (the
#: knee), and from ~50/min the backlog at the horizon is a quarter of all orders and growing.
LOAD_PRESETS: tuple[LoadPreset, ...] = (
    LoadPreset(
        id="light",
        name="Light",
        description="Supply well ahead of demand: no queue, under half the fleet busy.",
        regime="p95 assignment delay 0 s; utilisation under 50%",
        num_dashers=REFERENCE_DASHERS,
        arrival_rate_per_min=20.0,
    ),
    LoadPreset(
        id="loaded",
        name="Loaded",
        description="At capacity: every seed queues, yet the fleet still clears most orders.",
        regime="p95 assignment delay between 0 and 180 s; under 15% of orders pending at horizon",
        num_dashers=REFERENCE_DASHERS,
        arrival_rate_per_min=35.0,
    ),
    LoadPreset(
        id="overloaded",
        name="Overloaded",
        description="Demand beyond capacity: the backlog grows for the whole run.",
        regime="p95 assignment delay over 300 s; over 25% of orders pending at the horizon",
        num_dashers=REFERENCE_DASHERS,
        arrival_rate_per_min=60.0,
    ),
)

_LOADS_BY_ID = {p.id: p for p in LOAD_PRESETS}


def get_load(load_id: str) -> LoadPreset:
    try:
        return _LOADS_BY_ID[load_id]
    except KeyError:
        raise KeyError(f"unknown load {load_id!r}; known: {', '.join(_LOADS_BY_ID)}") from None


def load_regime_holds(load_id: str, *, p95_s: float, pending_fraction: float, util: float) -> bool:
    """Whether one measured run sits in the regime the preset claims. The thresholds are the
    ones written in each preset's ``regime`` string."""
    if load_id == "light":
        return p95_s == 0.0 and util < 0.5
    if load_id == "loaded":
        return 0.0 < p95_s < 180.0 and pending_fraction < 0.15
    if load_id == "overloaded":
        return p95_s > 300.0 and pending_fraction > 0.25
    raise KeyError(load_id)
