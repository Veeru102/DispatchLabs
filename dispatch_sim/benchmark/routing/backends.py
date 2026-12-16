"""Routing backends under test, behind one small interface.

Every backend answers the same question — shortest-path distance between two junctions, in
integer centimetres — so any two can be compared query for query, and every answer can be
checked against a reference for *exact* equality. Integer weights make that possible: two
correct algorithms that add the same integers in a different order still agree to the bit.

The interface is node-id based on purpose. Converting ``Location`` objects to node ids is
the simulation's cost, not the router's, and a benchmark that included it would be measuring
a dictionary lookup.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Protocol, runtime_checkable

import numpy as np
from scipy.sparse.csgraph import dijkstra

from dispatch_sim.geo.road import RoadGraph, native
from dispatch_sim.geo.road.graph import FIELD_CACHE_BYTES, RentOrBuy

#: Returned for a pair with no route. Every graph this project builds is strongly connected,
#: so seeing it means the graph or the backend is wrong.
UNREACHABLE = -1


@runtime_checkable
class RoutingBackend(Protocol):
    """A shortest-path engine over one :class:`RoadGraph`."""

    #: Short identifier used in result tables.
    name: str

    def prepare(self) -> None:
        """All preprocessing. Timed separately from queries; may be a no-op."""
        ...

    def reset(self) -> None:
        """Drop any query-time state (caches), so a workload starts cold."""
        ...

    def distance(self, source: int, target: int) -> int:
        """Shortest-path distance in centimetres, or :data:`UNREACHABLE`."""
        ...

    def memory_bytes(self) -> int:
        """Bytes held by the backend's own structures right now, graph included."""
        ...


def _csr_bytes(graph: RoadGraph) -> int:
    csr = graph._csr
    return int(csr.data.nbytes + csr.indices.nbytes + csr.indptr.nbytes)


def _as_cm(value: float) -> int:
    return int(value) if np.isfinite(value) else UNREACHABLE


class NullBackend:
    """Answers nothing, instantly. Its latency is the harness's own per-call overhead."""

    name = "null"

    def __init__(self, graph: RoadGraph) -> None:
        self.graph = graph

    def prepare(self) -> None:
        pass

    def reset(self) -> None:
        pass

    def distance(self, source: int, target: int) -> int:
        return 0

    def memory_bytes(self) -> int:
        return 0


class ScipyDijkstra:
    """One full single-source Dijkstra per query, nothing cached: the reference.

    scipy has no point-to-point mode — no target to stop at — so every query settles the
    whole graph. That is the honest cost of "just call Dijkstra" with this library.
    """

    name = "scipy-dijkstra"

    def __init__(self, graph: RoadGraph) -> None:
        self.graph = graph

    def prepare(self) -> None:
        pass

    def reset(self) -> None:
        pass

    def distance(self, source: int, target: int) -> int:
        if source == target:
            return 0
        field = dijkstra(self.graph._csr, directed=True, indices=source)
        return _as_cm(field[target])

    def memory_bytes(self) -> int:
        return _csr_bytes(self.graph)


class ScipyFieldCache:
    """What road mode does today: a backward search per *target*, kept in an LRU.

    A miss costs one full Dijkstra over the reversed graph and yields every node's distance
    to that target; later queries to the same target are an array lookup. Its performance
    therefore depends entirely on how often targets repeat, which is why it is measured on
    recorded simulation traces and not only on random pairs.
    """

    name = "scipy-fieldcache"

    def __init__(self, graph: RoadGraph, cache_fields: int = 128) -> None:
        self.graph = graph
        self.cache_fields = cache_fields
        self._fields: OrderedDict[int, np.ndarray] = OrderedDict()
        self.misses = 0
        self.hits = 0

    def prepare(self) -> None:
        pass

    def reset(self) -> None:
        self._fields.clear()
        self.misses = self.hits = 0

    def distance(self, source: int, target: int) -> int:
        if source == target:
            return 0
        field = self._fields.get(target)
        if field is None:
            field = dijkstra(self.graph._reverse, directed=True, indices=target)
            self.misses += 1
            self._fields[target] = field
            if len(self._fields) > self.cache_fields:
                self._fields.popitem(last=False)
        else:
            self._fields.move_to_end(target)
            self.hits += 1
        return _as_cm(field[source])

    def memory_bytes(self) -> int:
        fields = sum(f.nbytes for f in self._fields.values())
        return 2 * _csr_bytes(self.graph) + fields


# -- native backends --------------------------------------------------------------------
#
# These need the optional ``dispatch_native`` package. Each also offers ``time_batch``: the
# same queries timed one by one inside C++, so an algorithm comparison (ours against
# RoutingKit) is not a comparison of Python call overhead. Trace replays deliberately do not
# use it: they go through the same Python call per query the simulation makes.


def _native_graph(graph: RoadGraph) -> Any:
    return native.native_graph(graph._csr.indptr, graph._csr.indices, graph._weight_cm)


def _ids(values: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(values, dtype=np.uint32)


class NativeDijkstra:
    """Point-to-point Dijkstra in C++ that stops at the target: no preprocessing at all."""

    name = "native-dijkstra"

    def __init__(self, graph: RoadGraph) -> None:
        self.graph = graph
        self._engine: Any = None
        self._native: Any = None

    def prepare(self) -> None:
        self._native = _native_graph(self.graph)
        self._engine = native.module().Dijkstra(self._native)

    def reset(self) -> None:
        pass

    def distance(self, source: int, target: int) -> int:
        return int(self._engine.distance(source, target))

    def time_batch(self, sources: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dist, ns = self._engine.time_distances(_ids(sources), _ids(targets))
        return np.asarray(dist), np.asarray(ns)

    def memory_bytes(self) -> int:
        return int(self._native.memory_bytes + self._engine.memory_bytes)


class CHPointToPoint:
    """Our contraction hierarchy: one bidirectional point-to-point query per call."""

    name = "ch"

    def __init__(self, graph: RoadGraph, witness_limit: int = native.DEFAULT_WITNESS_LIMIT) -> None:
        self.graph = graph
        self.witness_limit = witness_limit
        self.hierarchy: Any = None
        self.info: native.HierarchyInfo | None = None
        self._query: Any = None
        self._native: Any = None

    def prepare(self) -> None:
        """Loads the hierarchy the preprocessing step saved (building it if absent): its
        build cost is measured out of process, see :mod:`.preprocess`."""
        self._native = _native_graph(self.graph)
        self.hierarchy, self.info = native.load_or_build(
            self._native, native.hierarchy_path(self.graph.path), witness_limit=self.witness_limit
        )
        self._query = native.module().CHQuery(self.hierarchy)

    def reset(self) -> None:
        pass

    def distance(self, source: int, target: int) -> int:
        return int(self._query.distance(source, target))

    def time_batch(self, sources: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dist, ns = self._query.time_distances(_ids(sources), _ids(targets))
        return np.asarray(dist), np.asarray(ns)

    def table(self, sources: np.ndarray, targets: np.ndarray) -> np.ndarray:
        return np.asarray(self._query.distance_table(_ids(sources), _ids(targets)))

    def field_to(self, target: int) -> np.ndarray:
        return np.asarray(self._query.distances_to_all(target))

    def field_from(self, source: int) -> np.ndarray:
        return np.asarray(self._query.distances_from_all(source))

    def memory_bytes(self) -> int:
        return int(self.hierarchy.memory_bytes + self._query.memory_bytes)


class CHFieldCache(CHPointToPoint):
    """The production cache kept, with each miss computed by PHAST on the hierarchy.

    Answers whether the cache still pays once a miss is cheap: same LRU of 128 targets, same
    Python lookup on a hit, uint32 fields instead of float64.
    """

    name = "ch-fieldcache"

    def __init__(self, graph: RoadGraph, cache_fields: int = 128) -> None:
        super().__init__(graph)
        self.cache_fields = cache_fields
        self._fields: OrderedDict[int, np.ndarray] = OrderedDict()
        self.misses = 0
        self.hits = 0

    def reset(self) -> None:
        self._fields.clear()
        self.misses = self.hits = 0

    def distance(self, source: int, target: int) -> int:
        if source == target:
            return 0
        field = self._fields.get(target)
        if field is None:
            field = self._query.distances_to_all(target)
            self.misses += 1
            self._fields[target] = field
            if len(self._fields) > self.cache_fields:
                self._fields.popitem(last=False)
        else:
            self._fields.move_to_end(target)
            self.hits += 1
        value = int(field[source])
        return UNREACHABLE if value == native.UNREACHABLE_U32 else value

    time_batch = None  # type: ignore[assignment]  # a cache is only meaningful from Python

    def memory_bytes(self) -> int:
        fields = sum(f.nbytes for f in self._fields.values())
        return super().memory_bytes() + fields


class CHAdaptive(CHFieldCache):
    """Rent or buy, as ``RoadGraph(router="ch-adaptive")`` does it: point-to-point queries
    until a target's rent reaches the price of a field, then the field."""

    name = "ch-adaptive"

    def __init__(self, graph: RoadGraph) -> None:
        super().__init__(
            graph, cache_fields=max(1, min(128, FIELD_CACHE_BYTES // (4 * len(graph))))
        )
        self.rent = RentOrBuy(len(graph))
        self.point_queries = 0

    def reset(self) -> None:
        super().reset()
        self.rent.clear()
        self.point_queries = 0

    def distance(self, source: int, target: int) -> int:
        if target in self._fields or source == target:
            return super().distance(source, target)
        self.point_queries += 1
        cm = int(self._query.distance(source, target))
        if self.rent.pay(target, self._query.settled):
            super().distance(source, target)  # buys the field: counted as a miss
        return cm


class RoutingKitCH:
    """RoutingKit's contraction hierarchy on the same graph and weights: the external bar."""

    name = "routingkit-ch"

    def __init__(self, graph: RoadGraph) -> None:
        self.graph = graph
        self._engine: Any = None

    def prepare(self) -> None:
        from dispatch_native._routingkit import RoutingKitCH as Engine

        self._engine = Engine(_native_graph(self.graph))

    def reset(self) -> None:
        pass

    def distance(self, source: int, target: int) -> int:
        return int(self._engine.distance(source, target))

    def time_batch(self, sources: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dist, ns = self._engine.time_distances(_ids(sources), _ids(targets))
        return np.asarray(dist), np.asarray(ns)

    def table(self, sources: np.ndarray, targets: np.ndarray) -> np.ndarray:
        return np.asarray(self._engine.distance_table(_ids(sources), _ids(targets)))

    def memory_bytes(self) -> int:
        return int(self._engine.memory_bytes)


BACKENDS: dict[str, type] = {
    NullBackend.name: NullBackend,
    ScipyDijkstra.name: ScipyDijkstra,
    ScipyFieldCache.name: ScipyFieldCache,
    NativeDijkstra.name: NativeDijkstra,
    CHPointToPoint.name: CHPointToPoint,
    CHFieldCache.name: CHFieldCache,
    CHAdaptive.name: CHAdaptive,
    RoutingKitCH.name: RoutingKitCH,
}

#: Backends that need the native package (and, for RoutingKit, a build that includes it).
NATIVE_BACKENDS = frozenset(
    {"native-dijkstra", "ch", "ch-fieldcache", "ch-adaptive", "routingkit-ch"}
)


def backend_available(name: str) -> bool:
    if name not in NATIVE_BACKENDS:
        return True
    if not native.available():
        return False
    if name == "routingkit-ch":
        return bool(native.module().routingkit_available())
    return True


def build_backend(name: str, graph: RoadGraph) -> RoutingBackend:
    try:
        cls = BACKENDS[name]
    except KeyError:
        raise ValueError(
            f"unknown backend {name!r}; known: {', '.join(sorted(BACKENDS))}"
        ) from None
    backend: RoutingBackend = cls(graph)
    return backend
