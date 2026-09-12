from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from dispatch_sim.config import AreaBounds, ScenarioConfig
from dispatch_sim.models import Location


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
