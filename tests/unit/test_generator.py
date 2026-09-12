"""OrderGenerator: Poisson-process sanity and determinism."""

from __future__ import annotations

import math
import random
from itertools import pairwise

import pytest
from scipy import stats

from dispatch_sim.config import AreaBounds
from dispatch_sim.generator import OrderGenerator
from dispatch_sim.models import OrderStatus


def _gen(bounds: AreaBounds, seed: int, rate_per_min: float, minutes: float) -> OrderGenerator:
    return OrderGenerator(
        rate_per_sec=rate_per_min / 60.0,
        bounds=bounds,
        rng=random.Random(seed),
        horizon=minutes * 60.0,
    )


def test_order_count_within_statistical_tolerance(bounds: AreaBounds) -> None:
    """Poisson(λT) count: mean λT, sd sqrt(λT). Check 5 sd across several fixed seeds."""
    rate, minutes = 30.0, 120.0
    expected = rate * minutes  # 3600
    sd = math.sqrt(expected)
    for seed in range(10):
        n = len(_gen(bounds, seed, rate, minutes).generate_all())
        assert abs(n - expected) < 5 * sd, f"seed {seed}: got {n}, expected ~{expected}±{sd:.0f}"


def test_inter_arrival_gaps_are_exponential(bounds: AreaBounds) -> None:
    """Gaps ~ Exp(λ): check the mean and a KS test against the exponential CDF."""
    rate = 20.0  # per minute
    orders = _gen(bounds, 3, rate, 600.0).generate_all()
    times = [o.created_at for o in orders]
    gaps = [b - a for a, b in pairwise(times)]
    assert len(gaps) > 5000
    mean_gap = sum(gaps) / len(gaps)
    expected_gap = 60.0 / rate
    # Standard error of the mean for Exp is mean/sqrt(n); allow 5 SE.
    assert abs(mean_gap - expected_gap) < 5 * expected_gap / math.sqrt(len(gaps))
    ks = stats.kstest(gaps, "expon", args=(0, expected_gap))
    assert ks.pvalue > 0.01, f"KS test rejects exponential gaps: {ks}"


def test_arrival_times_strictly_increasing_and_within_horizon(bounds: AreaBounds) -> None:
    orders = _gen(bounds, 5, 10.0, 30.0).generate_all()
    times = [o.created_at for o in orders]
    assert times == sorted(times)
    assert all(b > a for a, b in pairwise(times))
    assert times[0] > 0.0
    assert times[-1] < 30.0 * 60.0  # half-open [0, horizon)


def test_orders_have_ids_locations_and_pending_status(bounds: AreaBounds) -> None:
    orders = _gen(bounds, 1, 10.0, 5.0).generate_all()
    assert [o.id for o in orders] == [f"order-{i:06d}" for i in range(1, len(orders) + 1)]
    for o in orders:
        assert o.status is OrderStatus.PENDING
        assert bounds.contains(o.pickup_location)
        assert bounds.contains(o.dropoff_location)
        assert o.pickup_location != o.dropoff_location


def test_lazy_and_eager_generation_agree(bounds: AreaBounds) -> None:
    eager = _gen(bounds, 11, 15.0, 20.0).generate_all()
    lazy_gen = _gen(bounds, 11, 15.0, 20.0)
    lazy = []
    while (o := lazy_gen.next_order()) is not None:
        lazy.append(o)
    assert lazy == eager
    assert lazy_gen.exhausted and lazy_gen.count == len(eager)
    assert lazy_gen.next_order() is None  # stays exhausted


def test_same_seed_same_orders_different_seed_different(bounds: AreaBounds) -> None:
    a = _gen(bounds, 42, 10.0, 10.0).generate_all()
    b = _gen(bounds, 42, 10.0, 10.0).generate_all()
    c = _gen(bounds, 43, 10.0, 10.0).generate_all()
    assert a == b
    assert a != c


def test_zero_rate_yields_no_orders(bounds: AreaBounds) -> None:
    g = _gen(bounds, 1, 0.0, 60.0)
    assert g.exhausted
    assert g.generate_all() == []


def test_invalid_args(bounds: AreaBounds) -> None:
    with pytest.raises(ValueError):
        OrderGenerator(-1.0, bounds, random.Random(0), horizon=10.0)
    with pytest.raises(ValueError):
        OrderGenerator(1.0, bounds, random.Random(0), horizon=1.0, start=2.0)
