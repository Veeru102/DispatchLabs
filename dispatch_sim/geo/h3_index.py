"""H3-backed spatial index over idle dashers.

Wraps `h3-py <https://github.com/uber/h3-py>`_ as a ``cell -> idle dasher ids`` map
supporting expanding-ring nearby queries. The index holds **only idle dashers**: a busy
dasher is not a candidate, so keeping it indexed would just make every query scan more to
reject more.

Exactness
---------
Ring order is not distance order, so "expand until a candidate appears, then stop" can
return a dasher that is not the nearest: the first candidate might sit at the far corner of
a ring-3 cell while a nearer one sits at the close edge of a ring-4 cell.

:meth:`H3GeoIndex.min_distance_outside_disk` closes it. For a regular hexagon of edge ``e``,
the disk of cells within grid distance ``k`` has apothem ``e * (sqrt3/2 + sqrt3*k)``, and a query
point sits at most ``e`` from its own cell's centre, so anything outside the disk is at
least ``e * (sqrt3*k - (1 - sqrt3/2))`` away. A caller that has found a candidate closer than that
can stop expanding and *know* it has the nearest one.

Real H3 cells are not regular hexagons — cell size varies with position on the underlying
icosahedron, and ``average_hexagon_edge_length`` is, as the name says, an average. Sampling
3,000 random (resolution, location) pairs between 70°S and 70°N put the worst observed ratio
of true distance to idealised bound at **0.63**, so the bound is scaled by
:data:`EDGE_SAFETY_FACTOR` = 0.5, a further ~20% margin. The cost of the margin is
occasionally expanding one extra ring; the benefit is a search that provably agrees with a
brute-force scan, which is what ``tests/unit/test_h3_greedy.py`` asserts.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Set
from typing import Any

import h3

from dispatch_sim.config import AreaBounds
from dispatch_sim.geo.distance import haversine
from dispatch_sim.geo.nearest import NearestDasherIndex
from dispatch_sim.models import Dasher, Location
from dispatch_sim.travel import HaversineTravelModel, TravelModel

#: Resolution used when nothing better is known: ~0.74 km² cells, a good city-scale default.
DEFAULT_RESOLUTION = 8
#: Valid H3 resolutions.
MIN_RESOLUTION, MAX_RESOLUTION = 0, 15
#: Scales the idealised regular-hexagon bound down to cover real H3 cell-size variation.
#: See the module docstring for how this was calibrated.
EDGE_SAFETY_FACTOR = 0.5
#: Dashers per cell that :meth:`H3GeoIndex.for_scenario` aims for. Small enough that a
#: ring-1 query stays cheap, large enough that sparse pools do not expand through many
#: empty rings.
TARGET_DASHERS_PER_CELL = 2.0
#: Cap on recorded search traces, so switching tracing on for a long run cannot grow
#: without bound. Traces are a visualisation aid; dropping the tail is preferable to
#: letting a 10,000-dasher run accumulate a million dictionaries.
MAX_SEARCH_TRACES = 20_000
#: How far, in resolution levels (each about 7x in cell area), the cells may drift from the
#: ideal for the current idle count before an adaptive index rebuilds. A full level means
#: the idle population must change about sevenfold between rebuilds, so a run hovering near
#: a boundary cannot make the index thrash.
ADAPT_AFTER_LEVELS = 1.0

_SQRT3 = math.sqrt(3.0)


class H3GeoIndex(NearestDasherIndex):
    """Maps H3 cells to the idle dashers standing in them."""

    def __init__(
        self,
        resolution: int = DEFAULT_RESOLUTION,
        max_ring: int = 64,
        travel: TravelModel | None = None,
    ) -> None:
        if not MIN_RESOLUTION <= resolution <= MAX_RESOLUTION:
            raise ValueError(
                f"resolution must be in [{MIN_RESOLUTION}, {MAX_RESOLUTION}], got {resolution}"
            )
        if max_ring < 0:
            raise ValueError("max_ring must be non-negative")
        self.resolution = resolution
        self.max_ring = max_ring
        #: Ranks candidates by ``travel.cost(dasher, query)`` but stops expanding on
        #: ``travel.cost_floor`` of the straight-line bound, which is what keeps the search
        #: exact when the two differ. See the Exactness note above.
        #:
        #: The direction matters. Deadhead is driven *from* the dasher *to* the pickup, and
        #: a road network with one-way streets is asymmetric, so ranking by the reverse
        #: direction picks a different dasher than a full scan on about a third of orders
        #: in Madison. ``tests/unit/test_h3_direction.py`` pins it down.
        self.travel = travel or HaversineTravelModel()
        self.edge_m: float = h3.average_hexagon_edge_length(resolution, unit="m")
        # cell -> insertion-ordered ids. A plain dict, never a set: set iteration order
        # depends on PYTHONHASHSEED and would break byte-level determinism.
        self._cells: dict[str, dict[str, None]] = {}
        self._cell_of: dict[str, str] = {}
        # Position at index time. Held here so a nearest-neighbour search is self-contained
        # and never has to consult the pool; kept in step by index_dasher/remove_dasher.
        self._locations: dict[str, Location] = {}
        #: Times a query hit ``max_ring`` without being able to prove it had the nearest
        #: dasher. Non-zero means the cap is too tight for the scenario, not that the
        #: result is wrong-but-silent.
        self.truncated_queries = 0
        #: Opt-in per-query recording, for visualising how the ring search actually behaved.
        #: Off everywhere by default — the CLI and every benchmark leave it off — because it
        #: allocates per query. It only *observes*: no traced query returns a different
        #: dasher than an untraced one would, so determinism and exactness are unaffected.
        self.trace_searches = False
        #: Set by :meth:`for_scenario`. An adaptive index re-sizes its cells to the number of
        #: dashers *idle now*; a fixed one keeps the resolution it was built with.
        self.adaptive = False
        self._area_km2 = 0.0
        self._diagonal_m = 0.0
        self._target_per_cell = TARGET_DASHERS_PER_CELL
        #: Times an adaptive index changed resolution during the run.
        self.rebuilds = 0
        self.search_traces: list[dict[str, Any]] = []

    # -- construction -------------------------------------------------------------------

    @classmethod
    def for_scenario(
        cls,
        bounds: AreaBounds,
        num_dashers: int,
        target_per_cell: float = TARGET_DASHERS_PER_CELL,
        travel: TravelModel | None = None,
        adaptive: bool = True,
    ) -> H3GeoIndex:
        """Pick a resolution and ring cap that suit this scenario's size and density.

        Cell size has to track density or the index stops paying off at either end: too
        coarse and every query scans a large fraction of the pool, too fine and sparse
        pools expand through rings of empty cells. Choosing the resolution whose cell area
        is closest to ``area / (num_dashers / target_per_cell)`` keeps the candidate count
        roughly constant as the pool grows — which is precisely the "query time flat versus
        dasher count" property the scaling benchmark checks.
        """
        area_km2 = _bounds_area_km2(bounds)
        if num_dashers <= 0 or area_km2 <= 0:
            resolution = DEFAULT_RESOLUTION
        else:
            resolution = _best_resolution(area_km2, num_dashers, target_per_cell)
        index = cls(resolution=resolution, max_ring=1, travel=travel)
        # Allow expansion across the whole area, so the ring cap never silently changes
        # which dasher is chosen relative to a full scan.
        index._diagonal_m = _bounds_diagonal_m(bounds)
        index.max_ring = max(1, index.rings_for_radius(index._diagonal_m))
        if adaptive and area_km2 > 0:
            index.adaptive = True
            index._area_km2 = area_km2
            index._target_per_cell = target_per_cell
        return index

    def _adapt(self) -> None:
        """Re-size the cells to the dashers idle now, if they have drifted a level off.

        The resolution :meth:`for_scenario` picks assumes the whole fleet is idle. Under load
        most of it is not: with a handful of idle dashers left in a metropolitan area, cells
        sized for thousands make every query expand ring after ring of empty cells across
        the whole region (measured: 2.4 ms a query, 99% of a 109 s run). The answer cannot
        change with the resolution, since the search is exact at any of them and ties go by
        id; only the work does.
        """
        if not self.adaptive or not self._cell_of:
            return
        wanted_km2 = self._area_km2 / max(1.0, len(self) / self._target_per_cell)
        current_km2 = h3.average_hexagon_area(self.resolution, unit="km^2")
        drift = abs(math.log(current_km2 / wanted_km2)) / math.log(7.0)
        if drift < ADAPT_AFTER_LEVELS:
            return
        resolution = _best_resolution(self._area_km2, len(self), self._target_per_cell)
        if resolution == self.resolution:
            return
        self.resolution = resolution
        self.edge_m = h3.average_hexagon_edge_length(resolution, unit="m")
        self.max_ring = max(1, self.rings_for_radius(self._diagonal_m))
        located = list(self._locations.items())  # insertion order: the rebuild is deterministic
        self._cells.clear()
        self._cell_of.clear()
        for dasher_id, location in located:
            cell = self.cell_of(location)
            self._cells.setdefault(cell, {})[dasher_id] = None
            self._cell_of[dasher_id] = cell
        self.rebuilds += 1

    # -- membership ---------------------------------------------------------------------

    def index_dasher(self, dasher: Dasher) -> None:
        """Add ``dasher``, or move it if it is already indexed somewhere else."""
        cell = self.cell_of(dasher.current_location)
        previous = self._cell_of.get(dasher.id)
        # The cached position must be refreshed even when the cell is unchanged: a dasher
        # can move within one cell, and a stale position would skew every later distance.
        self._locations[dasher.id] = dasher.current_location
        if previous == cell:
            return
        if previous is not None:
            self._drop(dasher.id, previous)
        self._cells.setdefault(cell, {})[dasher.id] = None
        self._cell_of[dasher.id] = cell

    def remove_dasher(self, dasher_id: str) -> None:
        """Drop ``dasher_id``. Removing something absent is a no-op, not an error."""
        self._locations.pop(dasher_id, None)
        previous = self._cell_of.pop(dasher_id, None)
        if previous is not None:
            self._drop(dasher_id, previous, pop_mapping=False)

    def index_all(self, dashers: Iterable[Dasher]) -> None:
        for dasher in dashers:
            self.index_dasher(dasher)

    def _drop(self, dasher_id: str, cell: str, pop_mapping: bool = True) -> None:
        bucket = self._cells.get(cell)
        if bucket is not None:
            bucket.pop(dasher_id, None)
            if not bucket:
                del self._cells[cell]
        if pop_mapping:
            self._cell_of.pop(dasher_id, None)

    # -- inspection ---------------------------------------------------------------------

    def cell_of(self, location: Location) -> str:
        cell: str = h3.latlng_to_cell(location.lat, location.lon, self.resolution)
        return cell

    def indexed_ids(self) -> frozenset[str]:
        """Every dasher currently in the index."""
        return frozenset(self._cell_of)

    def __len__(self) -> int:
        return len(self._cell_of)

    def __contains__(self, dasher_id: object) -> bool:
        return dasher_id in self._cell_of

    def __iter__(self) -> Iterator[str]:
        return iter(self._cell_of)

    @property
    def occupied_cells(self) -> int:
        return len(self._cells)

    def stats(self) -> dict[str, Any]:
        stats: dict[str, Any] = {
            "kind": "h3",
            "resolution": self.resolution,
            "max_ring": self.max_ring,
            "indexed_at_end": len(self),
            "occupied_cells": self.occupied_cells,
            "truncated_queries": self.truncated_queries,
        }
        if self.rebuilds:
            # Only when it happened, so a run whose idle fleet never thinned serializes
            # exactly as it did before adaptive resolution existed.
            stats["resolution_changes"] = self.rebuilds
        return stats

    # -- geometry -----------------------------------------------------------------------

    def min_distance_outside_disk(self, k: int) -> float:
        """Lower bound, in metres, on the distance to anything outside grid-disk ``k``.

        Returns 0.0 for ``k <= 0``: having searched only the query's own cell guarantees
        nothing, since the query point may sit right against that cell's boundary.
        """
        if k <= 0:
            return 0.0
        ideal = self.edge_m * (_SQRT3 * k - (1.0 - _SQRT3 / 2.0))
        return max(0.0, ideal * EDGE_SAFETY_FACTOR)

    def rings_for_radius(self, metres: float) -> int:
        """Smallest ``k`` whose guaranteed radius covers ``metres``."""
        if metres <= 0:
            return 0
        k = 1
        while self.min_distance_outside_disk(k) < metres and k < 10_000:
            k += 1
        return k

    # -- queries ------------------------------------------------------------------------

    def ring_dashers(self, cell: str, k: int) -> list[str]:
        """Idle dasher ids in the cells at exactly grid distance ``k`` from ``cell``."""
        found: list[str] = []
        for ring_cell in h3.grid_ring(cell, k):
            bucket = self._cells.get(ring_cell)
            if bucket:
                found.extend(bucket)
        return found

    def disk_dashers(self, location: Location, k: int) -> list[str]:
        """Idle dasher ids within grid distance ``k`` of ``location``."""
        cell = self.cell_of(location)
        found: list[str] = []
        for ring in range(k + 1):
            found.extend(self.ring_dashers(cell, ring))
        return found

    def query_nearby(
        self, location: Location, start_ring: int = 1, max_ring: int | None = None
    ) -> list[str]:
        """Candidate ids near ``location``, expanding outward until some are found.

        Satisfies the ``GeoIndex`` protocol. Note that this returns *candidates*, not the
        nearest dasher: ring order is not distance order, so the caller must still compare
        exact distances. :meth:`nearest` does the whole job and is what strategies want.
        """
        cap = self.max_ring if max_ring is None else max_ring
        cell = self.cell_of(location)
        found: list[str] = []
        for k in range(0, cap + 1):
            found.extend(self.ring_dashers(cell, k))
            if found and k >= start_ring:
                return found
        return found

    def nearest(self, location: Location, exclude: Set[str] = frozenset()) -> str | None:
        """The idle dasher with the shortest trip *to* ``location``, or ``None`` if none.

        Ties go to the lowest dasher id.

        Expands ring by ring, and keeps expanding past the first hit until the best distance
        found is provably shorter than anything still unexplored (see the module docstring).
        The result therefore matches a brute-force scan, at a fraction of the comparisons.
        """
        best_id, _distance, _examined = self.nearest_with_cost(location, exclude)
        return best_id

    def nearest_with_cost(
        self,
        location: Location,
        exclude: Set[str] = frozenset(),
    ) -> tuple[str | None, float, int]:
        """As :meth:`nearest`, also returning the distance and candidates examined."""
        self._adapt()
        cell = self.cell_of(location)
        best_id: str | None = None
        best_distance = math.inf
        examined = 0
        k = 0
        while k <= self.max_ring:
            ring = [d for d in self.ring_dashers(cell, k) if d not in exclude]
            examined += len(ring)
            # One call per ring: on a road network, a many-to-one table.
            for dasher_id, distance in zip(ring, self._distances_to(location, ring), strict=True):
                # Ties go to the lower id, as in k_nearest. Never to whichever the rings
                # happened to reach first: that is an accident of the index, and no other
                # index (or the brute-force scan) could reproduce it.
                if distance < best_distance or (
                    distance == best_distance and best_id is not None and dasher_id < best_id
                ):
                    best_distance, best_id = distance, dasher_id
            # Stop only once everything still unexplored is provably farther than the best
            # candidate so far — never merely because a candidate was found.
            # Strictly closer, so a dasher outside the disk at exactly the same distance, which
            # might have the lower id, is never ruled out.
            if best_id is not None and best_distance < self._cost_floor(k):
                self._trace(location, cell, k, examined, best_id, best_distance, truncated=False)
                return best_id, best_distance, examined
            k += 1
        if best_id is not None:
            # Ran out of rings while a nearer dasher might still exist further out.
            self.truncated_queries += 1
        self._trace(location, cell, self.max_ring, examined, best_id, best_distance, truncated=True)
        return best_id, best_distance, examined

    def _trace(
        self,
        location: Location,
        cell: str,
        rings: int,
        examined: int,
        chosen: str | None,
        distance: float,
        *,
        truncated: bool,
    ) -> None:
        """Record how one search behaved, when tracing is on. Never influences the result."""
        if not self.trace_searches or len(self.search_traces) >= MAX_SEARCH_TRACES:
            return
        self.search_traces.append(
            {
                "location": [location.lat, location.lon],
                "cell": cell,
                "resolution": self.resolution,
                "rings_searched": rings,
                "candidates_examined": examined,
                "chosen": chosen,
                "distance_m": None if chosen is None else distance,
                "truncated": truncated,
            }
        )

    def k_nearest(
        self,
        location: Location,
        k: int,
        exclude: Set[str] = frozenset(),
    ) -> list[tuple[str, float]]:
        """The ``k`` idle dashers with the shortest trips *to* ``location``, nearest first.

        Batch solvers need a candidate *set* per order rather than a single winner, so the
        stopping rule generalises: expand until the ``k``-th best distance found is provably
        shorter than anything still unexplored. With fewer than ``k`` dashers indexed, it
        returns every one it can reach.

        Ties break on dasher id, so the candidate set — and the cost matrix built from it —
        is identical run to run.
        """
        if k <= 0:
            return []
        # Never chase more dashers than exist. Without this, a query for 12 against an index
        # holding 1 can never satisfy its stopping rule and expands to max_ring every single
        # call — which is how a heavily loaded run, where almost every dasher is busy, ends
        # up spending most of its time in ring queries that cannot find anything.
        reachable = len(self) - len(exclude)
        target = min(k, reachable)
        if target <= 0:
            return []
        self._adapt()
        cell = self.cell_of(location)
        found: list[tuple[float, str]] = []
        ring = 0
        while ring <= self.max_ring:
            ids = [d for d in self.ring_dashers(cell, ring) if d not in exclude]
            found.extend(zip(self._distances_to(location, ids), ids, strict=True))
            if len(found) >= reachable:
                break  # everything the index holds; no further ring can add to it
            if len(found) >= target:
                found.sort()
                # Strict, as in nearest_with_cost: an equal distance outside could win on id.
                if found[target - 1][0] < self._cost_floor(ring):
                    return [(did, dist) for dist, did in found[:target]]
            ring += 1
        else:
            if len(found) >= target:
                # Reached the cap still unable to prove these are the nearest.
                self.truncated_queries += 1
        found.sort()
        return [(did, dist) for dist, did in found[:target]]

    def _distances_to(self, location: Location, dasher_ids: list[str]) -> list[float]:
        if not dasher_ids:
            return []
        return self.travel.costs_to(location, [self._locations[d] for d in dasher_ids])

    def _cost_floor(self, k: int) -> float:
        """A lower bound on the *cost* of reaching anything outside grid-disk ``k``.

        ``min_distance_outside_disk`` bounds the straight-line distance; the travel model
        turns that into a bound on its own cost (the identity for metres; for travel time,
        division by the fastest speed any open road allows, re-read after every change of
        traffic). Comparing costs against a distance would be comparing seconds to metres.
        """
        return self.travel.cost_floor(self.min_distance_outside_disk(k))

    def location_of(self, dasher_id: str) -> Location:
        """The position recorded when ``dasher_id`` was last indexed."""
        return self._locations[dasher_id]


# The helpers below measure the *geography* of the scenario box, not travel through it:
# they size H3 cells and cap the ring search, and both of those are straight-line
# quantities by construction (min_distance_outside_disk is a spherical-geometry bound).
# They stay on haversine under every travel model.
def _bounds_area_km2(bounds: AreaBounds) -> float:
    """Approximate area of a lat/lon box in km², good enough for choosing a resolution."""
    mid_lat = (bounds.min_lat + bounds.max_lat) / 2.0
    height = haversine(
        Location(bounds.min_lat, bounds.min_lon), Location(bounds.max_lat, bounds.min_lon)
    )
    width = haversine(Location(mid_lat, bounds.min_lon), Location(mid_lat, bounds.max_lon))
    return (height * width) / 1_000_000.0


def _best_resolution(area_km2: float, dashers: int, target_per_cell: float) -> int:
    """The resolution whose cell area is closest, in log terms, to ``target_per_cell``
    dashers' worth of the area."""
    wanted_km2 = area_km2 / max(1.0, dashers / target_per_cell)
    return min(
        range(MIN_RESOLUTION, MAX_RESOLUTION + 1),
        key=lambda r: abs(math.log(h3.average_hexagon_area(r, unit="km^2")) - math.log(wanted_km2)),
    )


def _bounds_diagonal_m(bounds: AreaBounds) -> float:
    return haversine(
        Location(bounds.min_lat, bounds.min_lon), Location(bounds.max_lat, bounds.max_lon)
    )
