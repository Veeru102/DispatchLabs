"""SimulationEngine driving H3GreedyStrategy through whole scenarios."""

from __future__ import annotations

import pytest

from dispatch_sim.clock import Event
from dispatch_sim.config import AreaBounds, ScenarioConfig
from dispatch_sim.engine import SimulationEngine
from dispatch_sim.geo.h3_index import H3GeoIndex
from dispatch_sim.matching.h3_greedy import H3GreedyStrategy
from dispatch_sim.models import DasherStatus, OrderStatus


@pytest.fixture
def h3_config(bounds: AreaBounds) -> ScenarioConfig:
    return ScenarioConfig(
        seed=11,
        duration_minutes=30,
        area_bounds=bounds,
        num_dashers=120,
        arrival_rate_per_min=6.0,
        strategy="h3_greedy",
    )


def _naive_twin(config: ScenarioConfig) -> ScenarioConfig:
    return config.model_copy(update={"strategy": "naive"})


# -- the headline equivalence ----------------------------------------------------------------


def test_h3_reproduces_the_naive_run_exactly(h3_config: ScenarioConfig) -> None:
    """Spec §11 M4: "same fulfillment quality, measurably faster at scale".

    Indexing is an optimisation, not a policy change, so the whole simulation must unfold
    identically — every order, every dasher, every event, to the byte. Anything less and the
    strategy comparisons the benchmark milestone rests on would not be like-for-like.
    """
    indexed = SimulationEngine.from_config(h3_config).run()
    scanned = SimulationEngine.from_config(_naive_twin(h3_config)).run()

    assert indexed.orders == scanned.orders
    assert indexed.dashers == scanned.dashers
    assert indexed.events == scanned.events
    assert indexed.summary is not None and scanned.summary is not None
    for field in (
        "total_orders",
        "total_assigned",
        "unassigned_count",
        "avg_assignment_latency",
        "p95_assignment_latency",
        "avg_delivery_distance",
        "avg_dasher_utilization",
        "throughput_per_min",
    ):
        assert getattr(indexed.summary, field) == getattr(scanned.summary, field), field

    # Only the strategy name, and the work it took, differ. The size of that gap depends on
    # how many dashers are idle to scan, so this scenario only claims a modest win; the
    # scaling behaviour is pinned separately, below and in the unit tests.
    assert indexed.summary.strategy_name == "h3_greedy"
    assert scanned.summary.strategy_name == "naive"
    assert indexed.stats["candidates_scanned"] < scanned.stats["candidates_scanned"] / 2


def test_the_indexing_win_widens_as_the_pool_grows(bounds: AreaBounds) -> None:
    """Whole-run confirmation of the point of the milestone.

    A full scan costs one comparison per idle dasher, so its work grows with the pool while
    the index's stays near-constant — which means the ratio between them must grow too. At
    small scale the win is genuinely modest, and saying so is the honest version of this
    claim.
    """
    ratios = []
    for num_dashers, rate in ((120, 6.0), (500, 20.0), (2_000, 60.0)):
        config = ScenarioConfig(
            seed=11,
            duration_minutes=30,
            area_bounds=bounds,
            num_dashers=num_dashers,
            arrival_rate_per_min=rate,
            strategy="h3_greedy",
        )
        indexed = SimulationEngine.from_config(config).run()
        scanned = SimulationEngine.from_config(_naive_twin(config)).run()
        assert indexed.orders == scanned.orders  # still the same decisions at every scale
        ratios.append(scanned.stats["candidates_scanned"] / indexed.stats["candidates_scanned"])

    assert ratios == sorted(ratios), f"indexing win should widen with scale, got {ratios}"
    assert ratios[0] > 2.0
    assert ratios[-1] > 25.0


def test_geo_stats_are_reported(h3_config: ScenarioConfig) -> None:
    result = SimulationEngine.from_config(h3_config).run()
    geo = result.stats["geo"]
    assert geo["kind"] == "h3"
    assert 0 <= geo["resolution"] <= 15
    assert geo["truncated_queries"] == 0, "the ring cap should never bind on a normal scenario"
    assert geo["indexed_at_end"] == result.stats["dasher_status_counts"]["idle"]
    assert 0 < geo["occupied_cells"] <= geo["indexed_at_end"] or geo["indexed_at_end"] == 0
    # The naive run carries no index at all.
    plain = SimulationEngine.from_config(_naive_twin(h3_config)).run()
    assert "geo" not in plain.stats


# -- the index must never drift from the pool -------------------------------------------------


def test_index_matches_the_idle_set_after_every_single_event(h3_config: ScenarioConfig) -> None:
    """The invariant the whole strategy depends on, checked continuously rather than at the end.

    A stale index would offer a busy dasher (the engine raises) or hide an idle one (orders
    queue for no reason). Either way the damage starts at one event and the end state may
    well look fine, so the check has to run after every event, not just the last.
    """
    engine = SimulationEngine.from_config(h3_config)
    index = engine.geo
    assert isinstance(index, H3GeoIndex)
    checked = 0

    def check(event: Event, eng: SimulationEngine) -> None:
        nonlocal checked
        assert index.indexed_ids() == eng.pool.get_idle_ids(), (
            f"index drifted from the pool after {event.kind.value} at t={event.time}"
        )
        checked += 1

    engine.subscribe(check)
    result = engine.run()

    assert checked == result.stats["events_processed"] > 500
    # Every indexed dasher is where the pool says it is, not where it used to be.
    for dasher in engine.pool.idle_dashers():
        assert index.location_of(dasher.id) == dasher.current_location


def test_index_starts_as_a_copy_of_the_idle_set(h3_config: ScenarioConfig) -> None:
    engine = SimulationEngine.from_config(h3_config)
    assert isinstance(engine.geo, H3GeoIndex)
    assert engine.geo.indexed_ids() == engine.pool.get_idle_ids()
    assert len(engine.geo) == h3_config.num_dashers


def test_dashers_that_moved_are_reindexed_at_their_new_position(
    h3_config: ScenarioConfig,
) -> None:
    """A dasher finishing a trip is idle somewhere new, so this is a move, not a re-add.

    Indexing it back at its spawn point would leave the index pointing at a place the dasher
    has not been for hours, quietly corrupting every later distance.
    """
    engine = SimulationEngine.from_config(h3_config)
    index = engine.geo
    assert isinstance(index, H3GeoIndex)
    spawned = {d.id: d.current_location for d in engine.pool}
    engine.run()

    delivered_by = {
        o.dasher_id for o in engine.orders.values() if o.status is OrderStatus.DELIVERED
    }
    idle = [d for d in engine.pool if d.status is DasherStatus.IDLE]
    assert len(idle) > 20

    moved = 0
    for dasher in idle:
        assert dasher.id in index
        # Indexed where it is now, in the cell that position implies.
        assert index.location_of(dasher.id) == dasher.current_location
        assert dasher.id in index.ring_dashers(index.cell_of(dasher.current_location), 0)
        if dasher.current_location != spawned[dasher.id]:
            moved += 1

    # Exactly the idle dashers that completed a delivery are the ones that relocated —
    # no threshold to tune, and it pins both directions of the property.
    expected_movers = sum(1 for d in idle if d.id in delivered_by)
    assert moved == expected_movers > 0
    untouched = [d for d in idle if d.id not in delivered_by]
    assert all(d.current_location == spawned[d.id] for d in untouched)
    # Everything that is busy is absent from the index entirely.
    for dasher in engine.pool:
        if dasher.status is not DasherStatus.IDLE:
            assert dasher.id not in index


# -- scenario behaviour -----------------------------------------------------------------------


def test_well_supplied_scenario_assigns_every_order(h3_config: ScenarioConfig) -> None:
    result = SimulationEngine.from_config(h3_config).run()
    counts = result.stats["order_status_counts"]
    assert counts["unfulfilled"] == 0
    assert counts["pending"] == 0
    assert counts["delivered"] > 0
    assert result.summary is not None
    assert result.summary.total_assigned == result.stats["orders_total"]
    assert result.summary.avg_assignment_latency == 0.0


def test_undersupplied_scenario_degrades_the_same_way_naive_does(
    bounds: AreaBounds,
) -> None:
    """Scarcity must look identical through either lookup path."""
    tight = ScenarioConfig(
        seed=5,
        duration_minutes=20,
        area_bounds=bounds,
        num_dashers=15,
        arrival_rate_per_min=20.0,
        strategy="h3_greedy",
    )
    indexed = SimulationEngine.from_config(tight).run()
    scanned = SimulationEngine.from_config(_naive_twin(tight)).run()
    assert indexed.orders == scanned.orders
    assert indexed.summary is not None and scanned.summary is not None
    assert indexed.summary.unassigned_count == scanned.summary.unassigned_count > 0
    assert indexed.stats["geo"]["truncated_queries"] == 0


def test_zero_dashers_is_handled(bounds: AreaBounds) -> None:
    empty = ScenarioConfig(
        seed=1,
        duration_minutes=5,
        area_bounds=bounds,
        num_dashers=0,
        arrival_rate_per_min=10.0,
        strategy="h3_greedy",
    )
    result = SimulationEngine.from_config(empty).run()
    assert result.stats["order_status_counts"]["unfulfilled"] == result.stats["orders_total"] > 0
    assert result.summary is not None
    assert result.summary.total_assigned == 0
    assert result.stats["candidates_scanned"] == 0


# -- determinism -------------------------------------------------------------------------------


def test_same_seed_twice_is_byte_identical(h3_config: ScenarioConfig) -> None:
    first = SimulationEngine.from_config(h3_config).run().to_json()
    second = SimulationEngine.from_config(h3_config).run().to_json()
    assert first == second
    other = h3_config.model_copy(update={"seed": h3_config.seed + 1})
    assert SimulationEngine.from_config(other).run().to_json() != first


def test_reusing_a_strategy_instance_does_not_change_results(h3_config: ScenarioConfig) -> None:
    """The candidate counter is per-run state; the engine must clear it at the start."""
    shared = H3GreedyStrategy()
    first = SimulationEngine.from_config(h3_config, strategy=shared).run()
    second = SimulationEngine.from_config(h3_config, strategy=shared).run()
    assert first.to_json() == second.to_json()
    assert first.stats["candidates_scanned"] == second.stats["candidates_scanned"]


def test_an_engine_built_with_a_geo_index_reuses_it(h3_config: ScenarioConfig) -> None:
    """An explicitly supplied index is honoured rather than silently replaced."""
    custom = H3GeoIndex(resolution=9, max_ring=200)
    engine = SimulationEngine.from_config(h3_config, geo=custom)
    assert engine.geo is custom
    result = engine.run()
    assert result.stats["geo"]["resolution"] == 9
    # Still the same decisions, just reached with different-sized cells.
    assert result.orders == SimulationEngine.from_config(_naive_twin(h3_config)).run().orders
