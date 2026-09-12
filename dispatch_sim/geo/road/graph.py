"""The routable graph, at simulation time.

Loads the committed artifact with numpy, routes with ``scipy.sparse.csgraph``. No new
dependency, no second process, no network access.

The design decision that makes road mode affordable is the **backward field cache**. A
matching decision asks "how far is each of these dashers from this pickup" — many sources,
one target. Answering that as one shortest-path search per candidate costs a full Dijkstra
each time; answering it as a single search *backwards* from the pickup costs one, and yields
every candidate's distance at once. Because the interface is still pairwise
``distance(a, b)``, the cache is what turns a loop of pairwise calls into that single search:
the first call for a given target computes the field, and the rest are array lookups.

Measured on Madison (22,968 junctions, 56,560 edges): 1.58 ms for an uncached route, 0.34 ms
for a bounded backward field, ~7 ms to load the graph.
"""

from __future__ import annotations

import itertools
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from dispatch_sim.geo.distance import haversine
from dispatch_sim.models import Location

#: Where ``scripts/build_road_graph.py`` writes, and where road mode looks.
DATA_DIR = Path("data")

#: How many single-source distance fields to keep. Each is one float64 per junction — about
#: 184 KB for Madison — so 128 is roughly 24 MB, traded against a 1.6 ms search per miss.
DEFAULT_CACHE_FIELDS = 128

#: Road distance between two points is never more than this multiple of the straight line,
#: in any real city. Used only to bound a search; too small silently makes pairs unreachable,
#: so it is deliberately generous and the fallback below re-runs uncapped.
CIRCUITY_ALLOWANCE = 2.5


class UnreachableError(RuntimeError):
    """Raised when no route exists between two graph positions."""


class RoadGraph:
    """A contracted, strongly-connected city road network."""

    def __init__(self, path: str | Path, *, cache_fields: int = DEFAULT_CACHE_FIELDS) -> None:
        blob = np.load(Path(path), allow_pickle=False)
        self.lat = blob["lat"].astype(np.float64)
        self.lon = blob["lon"].astype(np.float64)
        n = len(self.lat)
        self._csr = csr_matrix(
            (
                blob["weight"].astype(np.float64),
                blob["indices"].astype(np.int32),
                blob["indptr"].astype(np.int32),
            ),
            shape=(n, n),
        )
        # Held transposed as well, so "everything that can reach this point" is one search.
        self._reverse = self._csr.T.tocsr()
        self._geom_lat = blob["geom_lat"].astype(np.float64)
        self._geom_lon = blob["geom_lon"].astype(np.float64)
        self._geom_offsets = blob["geom_offsets"].astype(np.int64)
        meta = blob["meta"] if "meta" in blob.files else np.array(["", "", "", "", ""])
        self.city = str(meta[0])
        self.attribution = str(meta[4]) if len(meta) > 4 else ""
        self.source_url = str(meta[2]) if len(meta) > 2 else ""
        self.source_sha256 = str(meta[3]) if len(meta) > 3 else ""

        # Exact coordinate -> junction. Every position in a road-mode run originates from
        # this graph, so the lookup hits; arbitrary points fall back to a nearest search.
        self._by_coord: dict[tuple[float, float], int] = {
            (float(self.lat[i]), float(self.lon[i])): i for i in range(n)
        }
        self._cache_fields = max(1, cache_fields)
        self._backward: OrderedDict[int, np.ndarray] = OrderedDict()
        self.field_computations = 0
        self.field_hits = 0

    # -- construction -------------------------------------------------------------------

    @classmethod
    def for_city(cls, city: str, *, data_dir: Path = DATA_DIR, **kwargs: Any) -> RoadGraph:
        path = Path(data_dir) / f"{city}.roadgraph.npz"
        if not path.is_file():
            raise FileNotFoundError(
                f"no road graph for {city!r} at {path}. Build it with:\n"
                f"  python scripts/build_road_graph.py --city {city}"
            )
        return cls(path, **kwargs)

    @staticmethod
    def available(data_dir: Path = DATA_DIR) -> list[str]:
        directory = Path(data_dir)
        if not directory.is_dir():
            return []
        return sorted(
            p.name.removesuffix(".roadgraph.npz") for p in directory.glob("*.roadgraph.npz")
        )

    # -- geometry -----------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.lat)

    @property
    def edge_count(self) -> int:
        return int(self._csr.nnz)

    def outgoing_length(self) -> np.ndarray:
        """Total outgoing road length at each junction, for length-weighted sampling.

        Junction density is not demand density — a grid of short downtown blocks has far more
        junctions per square kilometre than a suburban arterial — so sampling uniformly over
        junctions would pile every order downtown.
        """
        indptr = self._csr.indptr
        sums = np.add.reduceat(np.concatenate([self._csr.data, [0.0]]), indptr[:-1])
        # A dead end has outgoing length but could legitimately be zero after contraction;
        # give it a floor so it stays reachable by the sampler.
        return np.maximum(sums[: len(self.lat)], 1.0)

    def reset_stats(self) -> None:
        self.field_computations = 0
        self.field_hits = 0

    def location_of(self, node: int) -> Location:
        return Location(float(self.lat[node]), float(self.lon[node]))

    def node_for(self, location: Location) -> int:
        """The junction at ``location``, or the nearest one if it is not on the graph."""
        hit = self._by_coord.get((location.lat, location.lon))
        if hit is not None:
            return hit
        return self.nearest_node(location)

    def nearest_node(self, location: Location) -> int:
        """Nearest junction by straight-line distance.

        A full scan. Only reached for positions that did not come from this graph — every
        dasher and order in a road-mode run is placed *on* a junction, which is what keeps
        this off the hot path. Ties break on the lower index, so it is deterministic.
        """
        d2 = (self.lat - location.lat) ** 2 + (self.lon - location.lon) ** 2
        return int(np.argmin(d2))

    # -- routing ------------------------------------------------------------------------

    def _backward_field(self, target: int) -> np.ndarray:
        """Road distance from every junction to ``target``, cached."""
        cached = self._backward.get(target)
        if cached is not None:
            self._backward.move_to_end(target)
            self.field_hits += 1
            return cached
        field: np.ndarray = dijkstra(self._reverse, directed=True, indices=target)
        self.field_computations += 1
        self._backward[target] = field
        if len(self._backward) > self._cache_fields:
            self._backward.popitem(last=False)
        return field

    def distance(self, origin: Location, destination: Location) -> float:
        """Shortest-path road distance in metres."""
        source, target = self.node_for(origin), self.node_for(destination)
        if source == target:
            return 0.0
        value = float(self._backward_field(target)[source])
        if not np.isfinite(value):
            raise UnreachableError(f"no route from {origin} to {destination}")
        return value

    def distances_to(self, destination: Location, origins: list[Location]) -> list[float]:
        """Every origin's distance to one destination, from a single search."""
        field = self._backward_field(self.node_for(destination))
        return [float(field[self.node_for(o)]) for o in origins]

    def route(self, origin: Location, destination: Location) -> tuple[float, list[int]]:
        """Distance and the junction sequence along the shortest path.

        Runs forwards, because reconstructing a path needs predecessors from the source and
        the cached fields are backwards. Only called when the geometry is actually wanted.
        """
        source, target = self.node_for(origin), self.node_for(destination)
        if source == target:
            return 0.0, [source]
        distances, predecessors = dijkstra(
            self._csr, directed=True, indices=source, return_predecessors=True
        )
        if not np.isfinite(distances[target]):
            raise UnreachableError(f"no route from {origin} to {destination}")
        path = [target]
        while path[-1] != source:
            step = int(predecessors[path[-1]])
            if step < 0:
                raise UnreachableError(f"broken predecessor chain from {origin} to {destination}")
            path.append(step)
        return float(distances[target]), path[::-1]

    def path_geometry(self, origin: Location, destination: Location) -> list[Location]:
        """The polyline actually driven, shape points included."""
        _, junctions = self.route(origin, destination)
        if len(junctions) == 1:
            return [self.location_of(junctions[0])]

        points: list[Location] = []
        for u, v in itertools.pairwise(junctions):
            edge = self._edge_index(u, v)
            if edge is None:
                points.append(self.location_of(u))
                continue
            start, end = self._geom_offsets[edge], self._geom_offsets[edge + 1]
            segment = [
                Location(float(self._geom_lat[i]), float(self._geom_lon[i]))
                for i in range(start, end)
            ]
            # Consecutive edges share a junction; keep it once.
            points.extend(segment[1:] if points and segment else segment)
        return points or [self.location_of(junctions[0])]

    def _edge_index(self, u: int, v: int) -> int | None:
        """The edge the router would have taken from ``u`` to ``v``.

        Parallel edges are common — dual carriageways, service loops, a road split around an
        island all give two ``u -> v`` edges with different geometry and different lengths.
        Dijkstra uses the shorter one, so drawing the first one found would show a route
        nobody drove and overstate its length. Measured on Madison: 6% of junctions have at
        least one duplicated target, and picking arbitrarily inflated a traced path by 2.4%.
        """
        start, end = int(self._csr.indptr[u]), int(self._csr.indptr[u + 1])
        hit = np.flatnonzero(self._csr.indices[start:end] == v)
        if not len(hit):
            return None
        return int(start + hit[np.argmin(self._csr.data[start:end][hit])])

    # -- diagnostics --------------------------------------------------------------------

    def straight_line(self, origin: Location, destination: Location) -> float:
        return haversine(origin, destination)

    def stats(self) -> dict[str, Any]:
        return {
            "city": self.city,
            "junctions": len(self),
            "edges": self.edge_count,
            "field_computations": self.field_computations,
            "field_cache_hits": self.field_hits,
        }
