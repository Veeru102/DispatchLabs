from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from dispatch_sim.config import AreaBounds, ScenarioConfig
from dispatch_sim.models import Location

BOUNDS = AreaBounds(min_lat=37.70, max_lat=37.82, min_lon=-122.52, max_lon=-122.36)


def test_loads_default_yaml() -> None:
    cfg = ScenarioConfig.from_yaml(Path("configs/default.yaml"))
    assert cfg.seed == 42
    assert cfg.duration_seconds == 3600.0
    assert cfg.arrival_rate_per_sec == pytest.approx(20.0 / 60.0)
    assert cfg.num_dashers == 500
    assert cfg.scenario_id() == "naive-s42-d500-r20-t60"


def test_overrides_skip_none() -> None:
    cfg = ScenarioConfig.from_yaml("configs/default.yaml", seed=None, num_dashers=7)
    assert cfg.seed == 42
    assert cfg.num_dashers == 7


def test_validation_errors(bounds: AreaBounds) -> None:
    with pytest.raises(ValidationError):
        AreaBounds(min_lat=1, max_lat=0, min_lon=0, max_lon=1)
    with pytest.raises(ValidationError):
        ScenarioConfig(
            seed=1, duration_minutes=0, area_bounds=bounds, num_dashers=1, arrival_rate_per_min=1
        )
    with pytest.raises(ValidationError):
        ScenarioConfig(
            seed=1,
            duration_minutes=1,
            area_bounds=bounds,
            num_dashers=1,
            arrival_rate_per_min=1,
            strategy="teleport",  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError):
        ScenarioConfig(
            seed=1,
            duration_minutes=1,
            area_bounds=bounds,
            num_dashers=1,
            arrival_rate_per_min=1,
            bogus=1,  # type: ignore[call-arg]
        )


def test_config_is_frozen_and_canonical_json(small_config: ScenarioConfig) -> None:
    with pytest.raises(ValidationError):
        small_config.seed = 2  # type: ignore[misc]
    assert small_config.to_json() == small_config.to_json()
    assert small_config.to_json().startswith('{"area_bounds":{')
    assert small_config.area_bounds.contains(Location(37.75, -122.45))
    assert not small_config.area_bounds.contains(Location(0.0, 0.0))


def test_literals_stay_in_step_with_the_registries() -> None:
    """The config spells out its names; the registries own them. They must not drift.

    ``StrategyName`` and ``TravelModelName`` are written out by hand so the schema reads on
    its own and pydantic can reject a bad name at parse time. The cost is two places to
    update, which is what this test covers.
    """
    from typing import get_args

    from dispatch_sim.config import StrategyName, TravelModelName, WorldName
    from dispatch_sim.matching import available_strategies
    from dispatch_sim.travel import available_travel_models
    from dispatch_sim.world import available_worlds

    assert sorted(get_args(StrategyName)) == available_strategies()
    assert sorted(get_args(TravelModelName)) == available_travel_models()
    assert sorted(get_args(WorldName)) == available_worlds()


def test_travel_model_and_speed_round_trip() -> None:
    config = ScenarioConfig(
        seed=1,
        duration_minutes=5.0,
        area_bounds=BOUNDS,
        num_dashers=10,
        arrival_rate_per_min=5.0,
        travel_model="haversine",
        dasher_speed_ms=7.5,
    )
    assert config.to_record()["travel_model"] == "haversine"
    assert config.to_record()["dasher_speed_ms"] == 7.5
    assert ScenarioConfig.model_validate(config.to_record()) == config


def test_defaults_keep_existing_scenarios_working() -> None:
    """A config written before these fields existed still parses, unchanged in behaviour."""
    config = ScenarioConfig(
        seed=1,
        duration_minutes=5.0,
        area_bounds=BOUNDS,
        num_dashers=10,
        arrival_rate_per_min=5.0,
    )
    assert config.travel_model == "haversine"
    assert config.dasher_speed_ms == 10.0


def test_speed_must_be_positive_and_finite() -> None:
    base = {
        "seed": 1,
        "duration_minutes": 5.0,
        "area_bounds": BOUNDS,
        "num_dashers": 10,
        "arrival_rate_per_min": 5.0,
    }
    for bad in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValidationError):
            ScenarioConfig(**base, dasher_speed_ms=bad)


def test_unknown_travel_model_is_rejected_at_parse_time() -> None:
    with pytest.raises(ValidationError):
        ScenarioConfig(
            seed=1,
            duration_minutes=5.0,
            area_bounds=BOUNDS,
            num_dashers=10,
            arrival_rate_per_min=5.0,
            travel_model="osrm",
        )
