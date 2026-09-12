"""Presets as the web control layer sees them. The definitions live in
:mod:`dispatch_sim.presets` so the benchmark harness does not import from the API."""

from __future__ import annotations

from typing import Any

from dispatch_sim.presets import (
    CITY_PRESETS,
    DEFAULT_CITY,
    LOAD_PRESETS,
    CityPreset,
    LoadPreset,
    get_city,
)

__all__ = [
    "CITY_PRESETS",
    "DEFAULT_CITY",
    "LOAD_PRESETS",
    "CityPreset",
    "LoadPreset",
    "get_city",
    "presets_payload",
]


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
