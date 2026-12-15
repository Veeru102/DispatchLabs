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
from typing import Protocol, runtime_checkable

import numpy as np
from scipy.sparse.csgraph import dijkstra

from dispatch_sim.geo.road import RoadGraph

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


BACKENDS: dict[str, type] = {
    NullBackend.name: NullBackend,
    ScipyDijkstra.name: ScipyDijkstra,
    ScipyFieldCache.name: ScipyFieldCache,
}


def build_backend(name: str, graph: RoadGraph) -> RoutingBackend:
    try:
        cls = BACKENDS[name]
    except KeyError:
        raise ValueError(
            f"unknown backend {name!r}; known: {', '.join(sorted(BACKENDS))}"
        ) from None
    backend: RoutingBackend = cls(graph)
    return backend
