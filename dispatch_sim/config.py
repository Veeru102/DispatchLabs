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
# own and pydantic can reject a bad name at parse time. tests/unit/test_config.py asserts
# each Literal still matches what is registered.
StrategyName = Literal["naive", "h3_greedy", "hungarian_batch", "batched"]
TravelModelName = Literal["haversine", "road", "traffic"]

#: Travel models that move on the road graph, and so need a city.
ROAD_TRAVEL_MODELS = ("road", "traffic")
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


class TrafficConfig(BaseModel):
    """Changing road conditions, for ``travel_model: traffic``.

    ``source`` says where the conditions come from, and the results say it too:
    ``synthetic`` is a seeded *simulation* (:mod:`dispatch_sim.traffic.synthetic`),
    ``recorded`` replays real measurements prepared by ``scripts/fetch_chicago_traffic.py``,
    and ``free-flow`` holds every road at its free-flow time throughout.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: Literal["synthetic", "recorded", "free-flow"] = "synthetic"
    #: What legs are planned with: the traffic in force now (``live``), free-flow times plus
    #: closures (``free-flow``), or a time-dependent forecast: a typical day (``profile``),
    #: now's conditions fading into it over ``blend_minutes`` (``blend``), or the traffic
    #: that will actually happen (``oracle``: an upper bound, not a forecast). Legs are
    #: always *driven* in the actual traffic; dispatch costs use the live snapshot.
    planning: Literal["live", "free-flow", "profile", "blend", "oracle"] = "live"
    blend_minutes: float = Field(default=15.0, gt=0, allow_inf_nan=False)
    #: Synthetic: the city the day belongs to. Days of one city share their districts'
    #: congestion, so ``profile_days`` other days of it make a meaningful profile.
    city_seed: int | None = Field(default=None, ge=0)
    profile_days: int = Field(default=10, ge=1)
    #: Recorded, several days (scripts/prepare_chicago_days.py): the date to replay. Its
    #: profile is the recording's *earlier* days only.
    day: str | None = None
    #: Hour of the day at the start of the run (synthetic congestion follows the clock).
    start_hour: float = Field(default=17.0, ge=0, lt=24, allow_inf_nan=False)
    epoch_minutes: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    incidents_per_hour: float = Field(default=4.0, ge=0, allow_inf_nan=False)
    closures_per_hour: float = Field(default=2.0, ge=0, allow_inf_nan=False)
    #: For ``recorded``: the file under ``data/traffic/``, without its extension.
    recording: str | None = None

    @model_validator(mode="after")
    def _recorded_names_a_recording(self) -> TrafficConfig:
        if self.source == "recorded" and not self.recording:
            raise ValueError("recorded traffic needs `recording` naming a prepared file")
        if self.planning in ("profile", "blend"):
            if self.source == "synthetic" and self.city_seed is None:
                raise ValueError(
                    f"`{self.planning}` planning on synthetic traffic needs a city_seed"
                )
            if self.source == "recorded" and self.day is None:
                raise ValueError(
                    f"`{self.planning}` planning on recorded traffic needs a multi-day "
                    "recording and the `day` to replay"
                )
            if self.source == "free-flow":
                raise ValueError("free-flow traffic has nothing to forecast")
        return self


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
    #: How orders are distributed over the world. ``uniform`` is the baseline;
    #: ``clustered`` draws pickups and dropoffs around seeded hotspots (see
    #: :mod:`dispatch_sim.demand`). Dashers are never clustered.
    demand: DemandName = DEFAULT_DEMAND
    #: Shape of the clusters. Only read when ``demand`` is ``clustered``.
    demand_profile: DemandProfile | None = None
    #: Dasher speed, metres per second.
    dasher_speed_ms: float = Field(default=DEFAULT_SPEED_MS, gt=0, allow_inf_nan=False)
    #: Road conditions over the run. Only for ``travel_model: traffic`` (defaults apply when
    #: it is left out there).
    traffic: TrafficConfig | None = None

    @model_validator(mode="after")
    def _road_mode_needs_a_city(self) -> ScenarioConfig:
        """Road mode has to say which city, because the graph is a file on disk.

        Checked here rather than at load time so the failure arrives while the caller is
        still holding the config, not several layers down inside an engine constructor.
        """
        if (self.travel_model in ROAD_TRAVEL_MODELS or self.world == "road") and not self.city:
            raise ValueError(
                "road travel_model/world requires `city` naming a built graph "
                "(see scripts/build_road_graph.py)"
            )
        if self.traffic is not None and self.travel_model != "traffic":
            raise ValueError("`traffic` only applies to travel_model: traffic")
        return self

    @property
    def traffic_settings(self) -> TrafficConfig:
        """The traffic block, with defaults when a traffic scenario leaves it out."""
        return self.traffic or TrafficConfig()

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
        if self.travel_model == "traffic":
            settings = self.traffic_settings
            base = f"{base}-{settings.source}"
            if settings.planning != "live":
                base = f"{base}-plan-{settings.planning}"
        if self.demand != DEFAULT_DEMAND:
            base = f"{base}-{self.demand}"
        return base

    def to_record(self) -> dict[str, Any]:
        record = self.model_dump(mode="json")
        # Left out when unset, so every record minted before traffic existed is unchanged.
        if record.get("traffic") is None:
            record.pop("traffic", None)
        return record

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
