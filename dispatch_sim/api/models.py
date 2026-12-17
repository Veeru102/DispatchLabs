"""Request and response schemas for the control layer.

These are a *transport* concern. The authoritative description of a run remains
``ScenarioConfig``; :meth:`SimulationRequest.to_config` is the single place a web request
turns into one, so the web layer cannot drift from what the CLI and benchmark harness run.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from dispatch_sim.api.presets import CITY_PRESETS, DEFAULT_CITY, get_city
from dispatch_sim.config import (
    ScenarioConfig,
    StrategyName,
    TravelModelName,
    WorldName,
)
from dispatch_sim.demand import DEFAULT_DEMAND, DemandName
from dispatch_sim.travel import DEFAULT_TRAVEL_MODEL
from dispatch_sim.travel.haversine import DEFAULT_SPEED_MS
from dispatch_sim.world import DEFAULT_WORLD

#: Bounds on what the web layer will accept. The engine itself is happy with far more, but
#: a browser has to hold the resulting event log in memory and draw it, so the API refuses
#: scenarios it knows the viewer cannot serve rather than timing out mid-request.
MAX_DASHERS = 10_000
MAX_DURATION_MINUTES = 60.0
MAX_ARRIVAL_RATE = 300.0
#: Roughly 360 km/h. Not a realistic delivery speed — just a ceiling that keeps a caller
#: from setting a speed so low that every trip outlives the horizon, or so high that
#: travel time underflows to nothing.
MAX_SPEED_MS = 100.0


class SimulationRequest(BaseModel):
    """One scenario to run, as the browser describes it."""

    # allow_inf_nan=False for the same reason ScenarioConfig sets it: a bound like ``le=60``
    # does reject infinity, but saying so explicitly gives the caller "not a finite number"
    # instead of "less than or equal to 60", which is the actual problem.
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    city: str = DEFAULT_CITY
    strategy: StrategyName = "h3_greedy"
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    num_dashers: int = Field(default=400, ge=0, le=MAX_DASHERS)
    arrival_rate_per_min: float = Field(default=25.0, ge=0, le=MAX_ARRIVAL_RATE)
    duration_minutes: float = Field(default=20.0, gt=0, le=MAX_DURATION_MINUTES)
    batch_window_seconds: float = Field(default=5.0, ge=0, le=120.0)
    travel_model: TravelModelName = DEFAULT_TRAVEL_MODEL
    #: Where dashers and orders may be placed. Independent of ``travel_model`` on purpose:
    #: a straight-line run on road-network geography is the baseline that makes the
    #: road-vs-straight comparison paired rather than also a different-orders comparison.
    world: WorldName = DEFAULT_WORLD
    #: Uniform or clustered demand. The profile itself is not exposed: the point of the
    #: control is to switch workloads, not to tune one.
    demand: DemandName = DEFAULT_DEMAND
    dasher_speed_ms: float = Field(default=DEFAULT_SPEED_MS, gt=0, le=MAX_SPEED_MS)
    #: Record how the H3 ring search behaved, for the h3_greedy overlay. Off by default: it
    #: costs allocation per query and is only useful when something is going to draw it.
    trace_geo: bool = False

    @model_validator(mode="after")
    def _road_mode_needs_a_built_graph(self) -> SimulationRequest:
        """Turn a missing graph into a 422 instead of a 500 from deep inside the engine.

        ``ScenarioConfig`` already insists on a city name in road mode; this goes one step
        further and checks the artifact actually exists, since the request is about to
        block on loading it.
        """
        if self.travel_model in ("road", "traffic") or self.world == "road":
            from dispatch_sim.geo.road import RoadGraph

            built = RoadGraph.available()
            if self.city not in built:
                raise ValueError(
                    f"road mode needs a built graph for {self.city!r}; available: "
                    f"{', '.join(built) or 'none'} (python scripts/build_road_graph.py)"
                )
        return self

    @field_validator("city")
    @classmethod
    def _known_city(cls, value: str) -> str:
        """Reject an unknown city here, so it reads as a 422 like every other bad field.

        Left to ``get_city``, it would surface as an unhandled ``KeyError`` — a 500 with a
        stack trace, for what is simply a caller naming a city that does not exist.
        """
        known = [c.id for c in CITY_PRESETS]
        if value not in known:
            raise ValueError(f"unknown city {value!r}; available: {', '.join(known)}")
        return value

    def to_config(self) -> ScenarioConfig:
        """Build the very same ``ScenarioConfig`` the CLI would."""
        return ScenarioConfig(
            seed=self.seed,
            duration_minutes=self.duration_minutes,
            area_bounds=get_city(self.city).bounds,
            num_dashers=self.num_dashers,
            arrival_rate_per_min=self.arrival_rate_per_min,
            strategy=self.strategy,
            batch_window_seconds=self.batch_window_seconds,
            travel_model=self.travel_model,
            world=self.world,
            demand=self.demand,
            city=self.city,
            dasher_speed_ms=self.dasher_speed_ms,
        )


class ComparisonRequest(SimulationRequest):
    """Two strategies over one shared scenario.

    Inherits every scenario field, so both sides are guaranteed to be built from the same
    seed, city, dasher count, rate and duration — the property that makes the comparison
    fair. ``strategy`` is unused here; A and B name the two runs.
    """

    strategy_a: StrategyName = "naive"
    strategy_b: StrategyName = "h3_greedy"

    def config_for(self, strategy: StrategyName) -> ScenarioConfig:
        return self.to_config().model_copy(update={"strategy": strategy})


class StrategyInfo(BaseModel):
    name: str
    label: str
    description: str
    uses_geo_index: bool
    uses_batch_window: bool


class RunListEntry(BaseModel):
    run_id: str
    scenario_id: str
    strategy: str
    city: str | None
    created_at: str
    config: dict[str, Any]
    summary: dict[str, Any] | None


#: What each travel model does, stated on every bundle so a viewer describes the run it was
#: actually given rather than the one it assumes.
TRAVEL_MODEL_NOTES: dict[str, str] = {
    "haversine": (
        "Travel is straight-line (haversine) great-circle distance at a constant speed. "
        "No road network, routing, or traffic model is used."
    ),
    "road": (
        "Travel is shortest-path distance over the city's OpenStreetMap road network, "
        "at a constant speed. One-way streets are honoured; there is no traffic model and "
        "no per-road speed limit. Routes drawn on the map are the routes the engine charged "
        "for. Map data (c) OpenStreetMap contributors, ODbL."
    ),
    "traffic": (
        "Travel time over the city's OpenStreetMap road network, at posted (or default) "
        "speeds slowed by a traffic schedule that changes every few minutes. Unless the run "
        "says it replayed recorded measurements, the traffic is a seeded simulation, not "
        "observed conditions. Map data (c) OpenStreetMap contributors, ODbL."
    ),
}


class TravelModelInfo(BaseModel):
    """How a run measured distance and time."""

    kind: TravelModelName
    speed_m_per_s: float
    note: str

    @classmethod
    def describe(cls, kind: str, speed_m_per_s: float) -> TravelModelInfo:
        return cls(
            kind=kind,  # type: ignore[arg-type]
            speed_m_per_s=speed_m_per_s,
            note=TRAVEL_MODEL_NOTES.get(kind, f"Travel model {kind!r}."),
        )
