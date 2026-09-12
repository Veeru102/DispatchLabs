"""Scenario configuration: an immutable, validated description of one simulation run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from dispatch_sim.demand import DEFAULT_DEMAND, DemandName, DemandProfile
from dispatch_sim.models import Location
from dispatch_sim.travel import DEFAULT_TRAVEL_MODEL
from dispatch_sim.travel.haversine import DEFAULT_SPEED_MS
from dispatch_sim.world import DEFAULT_WORLD

# Spelled out rather than derived from the registries so the config schema is readable on its
# own and pydantic can reject a bad name at parse time. Kept honest by
# tests/unit/test_config.py, which asserts each Literal still matches what is registered.
StrategyName = Literal["naive", "h3_greedy", "hungarian_batch", "batched"]
TravelModelName = Literal["haversine", "road"]
WorldName = Literal["uniform_box", "road"]


class AreaBounds(BaseModel):
    model_config = ConfigDict(frozen=True)

    min_lat: float = Field(ge=-90, le=90)
    max_lat: float = Field(ge=-90, le=90)
    min_lon: float = Field(ge=-180, le=180)
    max_lon: float = Field(ge=-180, le=180)

    @model_validator(mode="after")
    def _check_ordering(self) -> AreaBounds:
        if self.min_lat >= self.max_lat:
            raise ValueError("min_lat must be < max_lat")
        if self.min_lon >= self.max_lon:
            raise ValueError("min_lon must be < max_lon")
        return self

    def contains(self, loc: Location) -> bool:
        return self.min_lat <= loc.lat <= self.max_lat and self.min_lon <= loc.lon <= self.max_lon


class ScenarioConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    # allow_inf_nan=False on every float: NaN already fails the bounds comparisons, but
    # infinity passes them and then hangs the run rather than failing. An infinite horizon
    # never reaches its end, and an infinite arrival rate draws a zero inter-arrival gap
    # forever — both loop until killed, which is a far worse failure than a rejected config.
    seed: int = Field(ge=0)
    duration_minutes: float = Field(gt=0, allow_inf_nan=False)
    area_bounds: AreaBounds
    num_dashers: int = Field(ge=0)
    arrival_rate_per_min: float = Field(ge=0, allow_inf_nan=False)
    strategy: StrategyName = "naive"
    batch_window_seconds: float = Field(default=5.0, ge=0, allow_inf_nan=False)
    travel_model: TravelModelName = DEFAULT_TRAVEL_MODEL
    world: WorldName = DEFAULT_WORLD
    #: Which road graph to load. Only meaningful in road mode, where it names the
    #: committed artifact in ``data/``; straight-line scenarios are defined entirely by
    #: their bounding box and leave this unset.
    city: str | None = None
    #: How orders are distributed over the world. ``uniform`` is the baseline every result
    #: before Phase 3 was measured on; ``clustered`` draws pickups and dropoffs around
    #: seeded hotspots (see :mod:`dispatch_sim.demand`). Dashers are never clustered.
    demand: DemandName = DEFAULT_DEMAND
    #: Shape of the clusters. Only read when ``demand`` is ``clustered``.
    demand_profile: DemandProfile | None = None
    #: Metres per second. Until now this was reachable only by constructing a
    #: ``SimulationEngine`` directly, so no YAML, CLI or API caller could change it.
    dasher_speed_ms: float = Field(default=DEFAULT_SPEED_MS, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _road_mode_needs_a_city(self) -> ScenarioConfig:
        """Road mode has to say which city, because the graph is a file on disk.

        Checked here rather than at load time so the failure arrives while the caller is
        still holding the config, not several layers down inside an engine constructor.
        """
        if "road" in (self.travel_model, self.world) and not self.city:
            raise ValueError(
                "road travel_model/world requires `city` naming a built graph "
                "(see scripts/build_road_graph.py)"
            )
        return self

    @property
    def duration_seconds(self) -> float:
        return self.duration_minutes * 60.0

    @property
    def arrival_rate_per_sec(self) -> float:
        return self.arrival_rate_per_min / 60.0

    def scenario_id(self) -> str:
        """Short, human-readable identifier for this configuration.

        The travel model and demand are appended only when not the default, so every id
        minted before they existed is unchanged — and a road run and its straight-line twin
        stop being indistinguishable in a directory listing.
        """
        base = (
            f"{self.strategy}-s{self.seed}-d{self.num_dashers}"
            f"-r{self.arrival_rate_per_min:g}-t{self.duration_minutes:g}"
        )
        if self.travel_model != DEFAULT_TRAVEL_MODEL:
            base = f"{base}-{self.travel_model}"
        if self.demand != DEFAULT_DEMAND:
            base = f"{base}-{self.demand}"
        return base

    def to_record(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides: Any) -> ScenarioConfig:
        with Path(path).open() as fh:
            raw = yaml.safe_load(fh) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"{path}: expected a mapping at top level")
        raw.update({k: v for k, v in overrides.items() if v is not None})
        return cls.model_validate(raw)

    def to_json(self) -> str:
        return json.dumps(self.to_record(), sort_keys=True, separators=(",", ":"))
