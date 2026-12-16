"""H3GreedyStrategy: identical decisions to a full scan, at a fraction of the work.

The two tests that matter most are
:func:`test_matches_brute_force_across_randomised_configurations` and
:func:`test_candidate_count_stays_flat_while_naive_grows_linearly`.
"""

from __future__ import annotations

import random

import pytest

from dispatch_sim.config import AreaBounds
from dispatch_sim.dashers import DasherPool, spawn_dashers
from dispatch_sim.geo.distance import haversine
from dispatch_sim.geo.h3_index import H3GeoIndex
from dispatch_sim.matching import build_strategy
from dispatch_sim.matching.h3_greedy import H3GreedyStrategy, MissingGeoIndexError
from dispatch_sim.matching.naive_greedy import NaiveGreedyStrategy
from dispatch_sim.models import Dasher, DasherStatus, Location, Order

BOUNDS = AreaBounds(min_lat=37.70, max_lat=37.82, min_lon=-122.52, max_lon=-122.36)
PICKUP = Location(37.75, -122.45)
DROPOFF = Location(37.78, -122.42)


def _dasher(did: str, lat: float, lon: float = -122.45) -> Dasher:
    return Dasher(id=did, current_location=Location(lat, lon))


def _order(oid: str, pickup: Location = PICKUP, dropoff: Location = DROPOFF) -> Order:
    return Order(id=oid, created_at=0.0, pickup_location=pickup, dropoff_location=dropoff)


def _indexed(dashers: list[Dasher], num_hint: int | None = None) -> H3GeoIndex:
    index = H3GeoIndex.for_scenario(BOUNDS, num_hint if num_hint is not None else len(dashers))
    for dasher in dashers:
        index.index_dasher(dasher)
    return index


# -- the acceptance test -------------------------------------------------------------------


def test_matches_brute_force_across_randomised_configurations() -> None:
    """100+ randomised layouts, never a worse dasher than a full scan.

    Ring order is not distance order, so a search that stopped at the first candidate would
    sometimes return a farther dasher. Comparing chosen *distance* rather than chosen id
    keeps the test correct in the presence of genuine ties.
    """
    rng = random.Random(31337)
    naive = NaiveGreedyStrategy()
    h3_greedy = H3GreedyStrategy()
    exact_id_matches = 0

    for trial in range(300):
        count = rng.randint(1, 400)
        dashers = spawn_dashers(count, BOUNDS, rng)
        pool = DasherPool(dashers)
        index = _indexed(dashers)
        pickup = Location(rng.uniform(37.70, 37.82), rng.uniform(-122.52, -122.36))
        order = _order("o1", pickup=pickup)

        (from_scan,) = naive.assign([order], pool, None, now=0.0)
        (from_index,) = h3_greedy.assign([order], pool, index, now=0.0)

        scan_distance = haversine(pool.get(from_scan.dasher_id).current_location, pickup)
        index_distance = haversine(pool.get(from_index.dasher_id).current_location, pickup)
        assert index_distance == pytest.approx(scan_distance), (
            f"trial {trial}: H3 chose a dasher {index_distance - scan_distance:.3f} m farther "
            f"than the brute-force scan ({count} dashers)"
        )
        exact_id_matches += from_scan.dasher_id == from_index.dasher_id

    # Distances always tie; in practice the same dasher is picked every time, since exact
    # distance ties between random points essentially never happen.
    assert exact_id_matches == 300
    assert index.truncated_queries == 0
    # And the index did far less work getting there.
    assert h3_greedy.candidates_scanned < naive.candidates_scanned / 5


def test_candidate_count_stays_flat_while_naive_grows_linearly() -> None:
    """The scaling result, as a deterministic count not a stopwatch.

    Candidates examined is what wall-clock time is proportional to, and unlike a timing it
    cannot flake on a busy machine. The naive scan must track the pool size exactly; the
    index must stay within a small constant band across a 100x increase in dashers.
    """
    scanned: dict[int, tuple[float, float]] = {}
    for count in (100, 1_000, 10_000):
        rng = random.Random(99)
        dashers = spawn_dashers(count, BOUNDS, rng)
        pool = DasherPool(dashers)
        index = _indexed(dashers)
        orders = [
            _order(
                f"o{i}",
                pickup=Location(rng.uniform(37.70, 37.82), rng.uniform(-122.52, -122.36)),
            )
            for i in range(100)
        ]
        naive, h3_greedy = NaiveGreedyStrategy(), H3GreedyStrategy()
        for order in orders:
            naive.assign([order], pool, None, now=0.0)
            h3_greedy.assign([order], pool, index, now=0.0)
        scanned[count] = (naive.candidates_scanned / 100, h3_greedy.candidates_scanned / 100)

    # The baseline really is a full scan: exactly one comparison per idle dasher.
    for count, (naive_per_query, _) in scanned.items():
        assert naive_per_query == pytest.approx(count)

    h3_per_query = [scanned[c][1] for c in (100, 1_000, 10_000)]
    # Flat: a 100x larger pool must not cost even 3x more candidate comparisons.
    assert max(h3_per_query) < 3 * min(h3_per_query)
    # And bounded in absolute terms, rather than merely growing slowly.
    assert max(h3_per_query) < 60
    # The headline number: at 10k dashers the index looks at a tiny share of the pool.
    assert scanned[10_000][1] < scanned[10_000][0] / 100


# -- behaviour shared with the naive baseline ------------------------------------------------


def test_picks_the_nearest_of_three_dashers() -> None:
    """The same hand-built case the naive strategy is held to."""
    dashers = [_dasher("far", 37.85), _dasher("near", 37.76), _dasher("mid", 37.79)]
    pool = DasherPool(dashers)
    (assignment,) = H3GreedyStrategy().assign([_order("o1")], pool, _indexed(dashers), now=12.0)
    assert assignment.dasher_id == "near"
    assert assignment.assigned_at == 12.0
    assert assignment.projected_distance == pytest.approx(
        haversine(Location(37.76, -122.45), PICKUP) + haversine(PICKUP, DROPOFF)
    )


@pytest.mark.parametrize(
    "dashers",
    [
        # Same spot, so same cell: registered highest id first.
        [_dasher("d3", 37.76), _dasher("d2", 37.76), _dasher("d1", 37.76)],
        # Mirror images either side of the pickup: equal distance, different cells.
        [_dasher("south", 37.74), _dasher("north", 37.76)],
    ],
)
def test_ties_go_to_the_lower_id_like_the_brute_force_scan(dashers: list[Dasher]) -> None:
    """Which tied dasher the rings reach first is an accident of the index; the id is not."""
    pool = DasherPool(dashers)
    (h3,) = H3GreedyStrategy().assign([_order("o1")], pool, _indexed(dashers), now=0.0)
    (naive,) = NaiveGreedyStrategy().assign([_order("o1")], pool, None, now=0.0)
    assert h3.dasher_id == naive.dasher_id == min(d.id for d in dashers)


def test_each_dasher_claimed_at_most_once_within_a_call() -> None:
    """Two orders in one batch must not both take the same nearest dasher.

    The engine has not yet removed the first pick from the index when the second order is
    considered, so the strategy has to exclude it itself.
    """
    dashers = [_dasher("a", 37.76), _dasher("b", 37.90)]
    pool = DasherPool(dashers)
    assignments = H3GreedyStrategy().assign(
        [_order("o1"), _order("o2")], pool, _indexed(dashers), now=0.0
    )
    assert [a.order_id for a in assignments] == ["o1", "o2"]
    assert {a.dasher_id for a in assignments} == {"a", "b"}
    assert assignments[0].dasher_id == "a"


def test_more_orders_than_dashers_leaves_the_newest_pending() -> None:
    dashers = [_dasher("only", 37.76)]
    pool = DasherPool(dashers)
    assignments = H3GreedyStrategy().assign(
        [_order("o1"), _order("o2"), _order("o3")], pool, _indexed(dashers), now=0.0
    )
    assert [a.order_id for a in assignments] == ["o1"]


def test_empty_index_yields_no_assignments() -> None:
    pool = DasherPool()
    assert H3GreedyStrategy().assign([_order("o1")], pool, _indexed([]), now=0.0) == []


def test_strategy_mutates_neither_pool_nor_index() -> None:
    dashers = spawn_dashers(50, BOUNDS, random.Random(2))
    pool = DasherPool(dashers)
    index = _indexed(dashers)
    before_pool, before_index = pool.to_records(), index.indexed_ids()

    H3GreedyStrategy().assign([_order("o1"), _order("o2")], pool, index, now=0.0)

    assert pool.to_records() == before_pool
    assert index.indexed_ids() == before_index
    assert pool.idle_count == 50
    assert all(d.status is DasherStatus.IDLE for d in pool)


def test_repeated_calls_are_identical() -> None:
    dashers = spawn_dashers(80, BOUNDS, random.Random(4))
    pool, index = DasherPool(dashers), _indexed(dashers)
    orders = [_order(f"o{i}") for i in range(5)]
    assert H3GreedyStrategy().assign(orders, pool, index, now=3.0) == H3GreedyStrategy().assign(
        orders, pool, index, now=3.0
    )


# -- wiring ----------------------------------------------------------------------------------


def test_requires_a_geo_index_and_says_so() -> None:
    strategy = H3GreedyStrategy()
    assert strategy.requires_geo is True
    assert strategy.name == "h3_greedy"
    pool = DasherPool([_dasher("d0", 37.76)])
    with pytest.raises(MissingGeoIndexError, match="needs a GeoIndex"):
        strategy.assign([_order("o1")], pool, None, now=0.0)
    with pytest.raises(MissingGeoIndexError, match="needs a nearest-dasher index"):
        strategy.assign([_order("o1")], pool, object(), now=0.0)  # type: ignore[arg-type]


def test_registry_builds_it() -> None:
    strategy = build_strategy("h3_greedy")
    assert isinstance(strategy, H3GreedyStrategy)
    assert build_strategy("h3_greedy") is not strategy


def test_reset_stats_clears_the_counter() -> None:
    dashers = spawn_dashers(20, BOUNDS, random.Random(6))
    strategy = H3GreedyStrategy()
    strategy.assign([_order("o1")], DasherPool(dashers), _indexed(dashers), now=0.0)
    assert strategy.candidates_scanned > 0
    strategy.reset_stats()
    assert strategy.candidates_scanned == 0


def test_the_second_order_skips_a_dasher_the_first_already_claimed() -> None:
    """The index still holds the first pick — the engine only removes it afterwards — so the
    strategy must exclude its own claims when searching for the next order."""
    dashers = [_dasher("contested", 37.7500), _dasher("runner-up", 37.7600)]
    pool = DasherPool(dashers)
    assignments = H3GreedyStrategy().assign(
        [_order("first"), _order("second")], pool, _indexed(dashers), now=0.0
    )
    assert [a.dasher_id for a in assignments] == ["contested", "runner-up"]
    assert len({a.dasher_id for a in assignments}) == 2
