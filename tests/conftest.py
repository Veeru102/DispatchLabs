from __future__ import annotations

import random

import pytest

from dispatch_sim.config import AreaBounds, ScenarioConfig


@pytest.fixture
def bounds() -> AreaBounds:
    # Roughly San Francisco.
    return AreaBounds(min_lat=37.70, max_lat=37.82, min_lon=-122.52, max_lon=-122.36)


@pytest.fixture
def rng() -> random.Random:
    return random.Random(12345)


@pytest.fixture
def small_config(bounds: AreaBounds) -> ScenarioConfig:
    return ScenarioConfig(
        seed=7,
        duration_minutes=10,
        area_bounds=bounds,
        num_dashers=5,
        arrival_rate_per_min=6.0,
        strategy="naive",
    )
