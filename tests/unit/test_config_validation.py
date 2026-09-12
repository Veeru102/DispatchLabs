"""Configuration validation (Milestone 6).

A scenario that is rejected is a minor inconvenience. A scenario that is *accepted* and then
misbehaves is a debugging session, so the boundary between the two is worth pinning down.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from dispatch_sim.config import AreaBounds, ScenarioConfig

BOUNDS = AreaBounds(min_lat=37.70, max_lat=37.82, min_lon=-122.52, max_lon=-122.36)


def _config(**overrides: object) -> ScenarioConfig:
    base: dict[str, object] = {
        "seed": 1,
        "duration_minutes": 10.0,
        "area_bounds": BOUNDS,
        "num_dashers": 5,
        "arrival_rate_per_min": 10.0,
    }
    return ScenarioConfig(**{**base, **overrides})  # type: ignore[arg-type]


# -- non-finite values -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "field", ["duration_minutes", "arrival_rate_per_min", "batch_window_seconds"]
)
@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_non_finite_numbers_are_rejected(field: str, value: float) -> None:
    """Infinity used to pass the bounds checks and then hang the simulation.

    ``gt``/``ge`` comparisons are False for NaN, so NaN was already refused — but infinity
    satisfies them. An infinite horizon never ends and an infinite arrival rate draws a zero
    inter-arrival gap forever, so both looped until killed. Failing at construction turns a
    hang into an error message.
    """
    with pytest.raises(ValidationError):
        _config(**{field: value})


@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_non_finite_bounds_are_rejected(value: float) -> None:
    for field in ("min_lat", "max_lat", "min_lon", "max_lon"):
        with pytest.raises(ValidationError):
            AreaBounds(**{**BOUNDS.model_dump(), field: value})


# -- ordinary validation -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "why"),
    [
        ({"seed": -1}, "seeds index a stream, not a direction"),
        ({"duration_minutes": 0}, "a run with no duration produces nothing"),
        ({"duration_minutes": -5}, "time runs forwards"),
        ({"num_dashers": -1}, "a negative fleet is meaningless"),
        ({"arrival_rate_per_min": -1.0}, "a negative rate is meaningless"),
        ({"batch_window_seconds": -1.0}, "a window cannot close before it opens"),
        ({"strategy": "teleport"}, "unknown strategies must not fall back to a default"),
        ({"nonsense": 1}, "a typo in a config key must not be silently ignored"),
    ],
)
def test_invalid_scenarios_are_rejected(overrides: dict[str, object], why: str) -> None:
    with pytest.raises(ValidationError):
        _config(**overrides)


def test_zero_is_allowed_where_it_is_meaningful() -> None:
    """An empty fleet, no demand, and an instant window are all legitimate scenarios."""
    assert _config(num_dashers=0).num_dashers == 0
    assert _config(arrival_rate_per_min=0.0).arrival_rate_per_min == 0.0
    assert _config(batch_window_seconds=0.0).batch_window_seconds == 0.0
    assert _config(seed=0).seed == 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"min_lat": 37.9},  # min above max
        {"max_lat": 37.6},  # max below min
        {"min_lon": -122.2},
        {"max_lon": -122.6},
        {"min_lat": 37.75, "max_lat": 37.75},  # zero-height box
        {"min_lon": -122.4, "max_lon": -122.4},  # zero-width box
        {"min_lat": -91.0},
        {"max_lon": 181.0},
    ],
)
def test_degenerate_or_inverted_bounds_are_rejected(overrides: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        AreaBounds(**{**BOUNDS.model_dump(), **overrides})


def test_a_config_is_frozen() -> None:
    """Scenarios are immutable so a run cannot be reconfigured half way through."""
    config = _config()
    with pytest.raises(ValidationError):
        config.seed = 99  # type: ignore[misc]
    with pytest.raises(ValidationError):
        config.area_bounds.min_lat = 0.0  # type: ignore[misc]


# -- loading from disk -------------------------------------------------------------------------


def test_yaml_that_is_not_a_mapping_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "scenario.yaml"
    path.write_text("- just\n- a\n- list\n")
    with pytest.raises(ValueError, match="expected a mapping"):
        ScenarioConfig.from_yaml(path)


def test_an_empty_yaml_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "empty.yaml"
    path.write_text("")
    with pytest.raises(ValueError):
        ScenarioConfig.from_yaml(path)


def test_overrides_apply_and_none_means_leave_alone(tmp_path: Path) -> None:
    path = tmp_path / "scenario.yaml"
    path.write_text(
        json.dumps(
            {
                "seed": 5,
                "duration_minutes": 30,
                "num_dashers": 100,
                "arrival_rate_per_min": 20,
                "area_bounds": BOUNDS.model_dump(),
            }
        )
    )
    loaded = ScenarioConfig.from_yaml(path, seed=None, num_dashers=7)
    assert loaded.seed == 5, "None must not clobber the file's value"
    assert loaded.num_dashers == 7


def test_an_override_is_validated_just_like_a_file_value(tmp_path: Path) -> None:
    path = tmp_path / "scenario.yaml"
    path.write_text(
        json.dumps(
            {
                "seed": 5,
                "duration_minutes": 30,
                "num_dashers": 100,
                "arrival_rate_per_min": 20,
                "area_bounds": BOUNDS.model_dump(),
            }
        )
    )
    with pytest.raises(ValidationError):
        ScenarioConfig.from_yaml(path, num_dashers=-1)


def test_scenario_id_is_stable_and_filesystem_safe() -> None:
    scenario_id = _config(strategy="h3_greedy", arrival_rate_per_min=20.0).scenario_id()
    assert scenario_id == "h3_greedy-s1-d5-r20-t10"
    assert scenario_id == _config(strategy="h3_greedy", arrival_rate_per_min=20.0).scenario_id()
    assert not set(scenario_id) & set('/\\ :*?"<>|')
