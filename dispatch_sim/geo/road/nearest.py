"""Exact nearest idle dashers by road distance, found on the road network itself.

The H3 index finds the nearest dasher by *straight-line* geometry: it expands rings of
cells, ranks every dasher it meets by road distance, and stops once a straight-line bound
proves nothing unexplored can be nearer. On roads that bound is weak (a trip is 1.2-1.4x
the straight line, far more for short ones), so to return 12 candidates it ranks around ten
times that many. This index searches the network instead, and asks for no distance it does
not need.

Backends, all exact and all returning the same answers:

* ``adaptive`` (default with the native core): expansion or buckets, whichever the current
  load makes cheaper, switching by rent-or-buy. See :class:`AdaptiveKNN`.
* ``buckets``: each idle dasher's upward search space on the
  contraction hierarchy is kept in per-node buckets sorted by distance; a query is one
  upward search from the pickup that stops once nothing left can beat the k-th best. Query
  cost barely depends on how many dashers are idle or where. Each dasher going idle costs
  one upward search, each dispatch a few sorted deletions.
* ``expansion``: Dijkstra outward from the pickup over reversed roads until k dashers are
  settled (incremental network expansion). Free updates, but a query settles the whole
  ball that holds k idle dashers, so it slows sharply as the idle fleet thins out.
* ``scipy``: the router's own backward field to the pickup (one full Dijkstra, cached), read
  at every idle dasher's junction. The fallback when the native core is not installed.

Every backend reports the junctions holding dashers at or within the k-th distance, ties
included, and this class applies the simulation's one tie rule (lower id) on top. That is
why the choice of backend never shows in a run's output, ``candidates_scanned`` included:
it counts the dashers an answer was chosen from, which is a property of the answer.
"""

from __future__ import annotations

import os
from collections.abc import Set
from typing import Any

import numpy as np

from dispatch_sim.geo.nearest import NearestDasherIndex
from dispatch_sim.geo.road import native
from dispatch_sim.geo.road.build import WEIGHT_SCALE
from dispatch_sim.geo.road.graph import RoadGraph
from dispatch_sim.models import Dasher, Location

BACKENDS = ("auto", "adaptive", "buckets", "expansion", "scipy")
_NO_EXCLUSIONS = np.zeros(0, dtype=np.uint32)

# Operation costs in one unit, a node settled by network expansion (~45 ns on the machines
# measured). Fitted by least squares on Madison, the Chicago metro graph and the three-state
# graph; each graph's own fit is within about 2x of these, and rent-or-buy degrades gently
# with error in its prices. Counts, not clocks, so the policy is deterministic.
EXPANSION_FIXED = 20.0
BUCKET_QUERY_FIXED = 80.0
BUCKET_PER_SETTLED = 2.0
BUCKET_PER_SCANNED = 0.5
BUCKET_PER_INSERT_SETTLED = 4.0
BUCKET_PER_REMOVED_ENTRY = 3.0
#: Deterministic probe nodes used to price building the buckets before they exist.
_PROBES = 16


class AdaptiveKNN:
    """Network expansion while idle dashers are plentiful, buckets while they are scarce.

    Expansion needs no maintenance and settles about ``k * junctions / idle`` nodes per
    query (measured: within 10% on every graph and density tried), so it is the cheapest
    index when the fleet is mostly idle and the slowest by far when it is not. Buckets cost
    about the same per query at any density but charge every dasher going idle or busy.

    Which is cheaper depends on how many dashers are idle, which a run changes as load
    rises and falls. So the choice is made the way the router's field cache is: rent or buy.
    While on expansion, each query's excess over a bucket query accrues; once it would have
    paid for building buckets over the dashers idle now, they are built. While on buckets,
    their query and update costs beyond what expansion would have cost (from the current
    density) accrue; once that would pay for a later rebuild, they are dropped. Each switch
    is paid for by regret at least its own cost, so the total stays within a small factor of
    the better fixed choice in hindsight, and the index cannot thrash.

    The answers do not depend on any of this: both indexes are exact.
    """

    def __init__(self, graph: RoadGraph) -> None:
        dn = native.module()
        self._hierarchy = graph.hierarchy_object()
        self._junctions = len(graph)
        self._expansion = dn.NetworkExpansionKNN(graph.native_graph())
        self._buckets: Any = None
        self._at: dict[int, int] = {}  # node -> objects there, to rebuild buckets from
        self._size = 0
        # Price of one insertion, from a throwaway index over evenly spaced junctions.
        probe = dn.BucketKNN(self._hierarchy)
        costs = []
        for v in np.linspace(0, self._junctions - 1, _PROBES).astype(int).tolist():
            probe.add(v)
            costs.append(probe.settled)
        self._insert_cost = BUCKET_PER_INSERT_SETTLED * float(np.mean(costs))
        self._bucket_query_cost = BUCKET_QUERY_FIXED + float(np.mean(costs))
        self._regret = 0.0
        self._pending = 0.0  # bucket update costs since the last query
        self.switches = 0
        #: Times the buckets were rebuilt because the metric changed under them.
        self.rebuilds = 0

    @property
    def using_buckets(self) -> bool:
        return self._buckets is not None

    @property
    def settled(self) -> int:
        index = self._buckets if self._buckets is not None else self._expansion
        return int(index.settled)

    def add(self, node: int) -> None:
        self._expansion.add(node)
        self._at[node] = self._at.get(node, 0) + 1
        self._size += 1
        if self._buckets is not None:
            self._buckets.add(node)
            self._pending += BUCKET_PER_INSERT_SETTLED * self._buckets.settled

    def remove(self, node: int) -> None:
        self._expansion.remove(node)
        left = self._at[node] - 1
        if left:
            self._at[node] = left
        else:
            del self._at[node]
        self._size -= 1
        if self._buckets is not None:
            self._buckets.remove(node)
            self._pending += BUCKET_PER_REMOVED_ENTRY * self._buckets.settled

    def nearest(self, q: int, k: int, excluded: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        price = len(self._at) * self._insert_cost  # to build buckets over today's idle fleet
        if self._buckets is None:
            found = self._expansion.nearest(q, k, excluded)
            spent = EXPANSION_FIXED + self._expansion.settled
            self._regret = max(0.0, self._regret + spent - self._bucket_query_cost)
            if self._regret >= price:
                self._build()
            return found  # type: ignore[no-any-return]
        found = self._buckets.nearest(q, k, excluded)
        spent = (
            BUCKET_QUERY_FIXED
            + BUCKET_PER_SETTLED * self._buckets.settled
            + BUCKET_PER_SCANNED * self._buckets.scanned
        )
        # A running estimate, so the next decision to switch back is priced on what bucket
        # queries actually cost on this graph and this fleet.
        self._bucket_query_cost += (spent - self._bucket_query_cost) / 16.0
        idle = max(1, self._size - len(excluded))
        expansion_estimate = EXPANSION_FIXED + k * self._junctions / idle
        self._regret = max(0.0, self._regret + spent + self._pending - expansion_estimate)
        self._pending = 0.0
        if self._regret >= price:
            self._buckets = None
            self._regret = 0.0
            self.switches += 1
        return found  # type: ignore[no-any-return]

    def metric_changed(self, weights: np.ndarray) -> None:
        """The graph's weights changed: expansion reads them in place; buckets hold
        distances under the old metric and are rebuilt over the same dashers. Whether
        buckets pay depends on how many dashers are idle, which a new metric does not
        change, so the choice between the two stands."""
        self._expansion.set_weights(weights)
        if self._buckets is not None:
            switches = self.switches
            self._build()
            self.switches = switches
            self.rebuilds += 1

    def _build(self) -> None:
        self._buckets = native.module().BucketKNN(self._hierarchy)
        nodes = np.fromiter(
            (v for v, c in self._at.items() for _ in range(c)), np.uint32, self._size
        )
        self._buckets.add_many(nodes)
        self._regret = 0.0
        self._pending = 0.0
        self.switches += 1


def resolve_backend(graph: RoadGraph, requested: str | None = None) -> str:
    """``requested``, else ``$DISPATCH_ROAD_INDEX``, else adaptive when the native core is
    in use (it follows the router: ``DISPATCH_ROUTER=scipy`` means no native code)."""
    choice = requested or os.environ.get("DISPATCH_ROAD_INDEX", "auto")
    if choice not in BACKENDS:
        raise ValueError(f"unknown road index backend {choice!r}; expected one of {BACKENDS}")
    if choice == "auto":
        return "adaptive" if graph.router != "scipy" and native.available() else "scipy"
    if choice != "scipy" and not native.available():
        raise RuntimeError(
            f"the {choice!r} road index needs the native core (pip install ./native)"
        )
    return choice


class RoadNearestIndex(NearestDasherIndex):
    """Idle dashers on the road graph, queried by exact road distance to a pickup."""

    def __init__(self, graph: RoadGraph, backend: str | None = None) -> None:
        self.graph = graph
        self.backend = resolve_backend(graph, backend)
        self._native: Any = None
        if self.backend == "adaptive":
            self._native = AdaptiveKNN(graph)
        elif self.backend == "buckets":
            self._native = native.module().BucketKNN(graph.hierarchy_object())
        elif self.backend == "expansion":
            self._native = native.module().NetworkExpansionKNN(graph.native_graph())
        if graph.customizable and self._native is not None:
            # The native graph holds the weights of when it was first built; bring every
            # index to the metric in force now, and follow it from here on.
            self._metric_changed(np.empty(0, dtype=np.uint32))
            graph.add_listener(self._metric_changed)
        # node -> ids standing there (insertion-ordered dict: deterministic iteration)
        self._at: dict[int, dict[str, None]] = {}
        self._node_of: dict[str, int] = {}
        self._locations: dict[str, Location] = {}
        self.search_traces: list[dict[str, Any]] = []
        self.queries = 0

    def _metric_changed(self, changed: np.ndarray) -> None:
        weights = self.graph.routing_weights
        if isinstance(self._native, AdaptiveKNN):
            self._native.metric_changed(weights)
        elif self.backend == "expansion":
            self._native.set_weights(weights)
        elif self.backend == "buckets" and len(changed):
            self._native = native.module().BucketKNN(self.graph.hierarchy_object())
            nodes = [v for v, ids in self._at.items() for _ in ids]
            if nodes:
                self._native.add_many(np.asarray(nodes, dtype=np.uint32))

    # -- membership ---------------------------------------------------------------------

    def index_dasher(self, dasher: Dasher) -> None:
        node = self.graph.node_for(dasher.current_location)
        self._locations[dasher.id] = dasher.current_location
        previous = self._node_of.get(dasher.id)
        if previous == node:
            return
        if previous is not None:
            self._drop(dasher.id, previous)
        self._at.setdefault(node, {})[dasher.id] = None
        self._node_of[dasher.id] = node
        if self._native is not None:
            self._native.add(node)

    def remove_dasher(self, dasher_id: str) -> None:
        self._locations.pop(dasher_id, None)
        node = self._node_of.get(dasher_id)
        if node is not None:
            self._drop(dasher_id, node)

    def _drop(self, dasher_id: str, node: int) -> None:
        here = self._at[node]
        del here[dasher_id]
        if not here:
            del self._at[node]
        del self._node_of[dasher_id]
        if self._native is not None:
            self._native.remove(node)

    def __len__(self) -> int:
        return len(self._node_of)

    def __contains__(self, dasher_id: object) -> bool:
        return dasher_id in self._node_of

    def location_of(self, dasher_id: str) -> Location:
        return self._locations[dasher_id]

    def stats(self) -> dict[str, Any]:
        # The backend is deliberately absent: it never changes an answer, so naming it here
        # would be the one thing making runs on different backends differ.
        return {"kind": "road", "indexed_at_end": len(self), "queries": self.queries}

    # -- queries ------------------------------------------------------------------------

    def nearest_with_cost(
        self, location: Location, exclude: Set[str] = frozenset()
    ) -> tuple[str | None, float, int]:
        ranked, examined = self._search(location, 1, exclude)
        if not ranked:
            return None, float("inf"), examined
        dasher_id, metres = ranked[0]
        return dasher_id, metres, examined

    def k_nearest(
        self, location: Location, k: int, exclude: Set[str] = frozenset()
    ) -> list[tuple[str, float]]:
        return self._search(location, k, exclude)[0]

    def _search(
        self, location: Location, k: int, exclude: Set[str]
    ) -> tuple[list[tuple[str, float]], int]:
        """The ``k`` nearest as ``(id, metres)`` under the tie rule, and how many dashers
        the answer was chosen from (everyone at or within the k-th distance)."""
        excluded = [d for d in exclude if d in self._node_of]
        target = min(k, len(self) - len(excluded))
        if target <= 0:
            return [], 0
        self.queries += 1
        # Dashers stand on junctions (where routes start); the pickup is where routes end.
        q = self.graph.target_node(self.graph.node_for(location))
        if self._native is not None:
            blocked = (
                np.fromiter((self._node_of[d] for d in excluded), np.uint32, len(excluded))
                if excluded
                else _NO_EXCLUSIONS
            )
            nodes, cms = self._native.nearest(q, target, blocked)
            near: list[tuple[int, int]] = list(zip(nodes.tolist(), cms.tolist(), strict=True))
        else:
            near = self._scan_field(q, target, exclude)
        ranked = sorted(
            (cm, dasher_id)
            for node, cm in near
            for dasher_id in self._at[node]
            if dasher_id not in exclude
        )
        return [(d, cm / WEIGHT_SCALE) for cm, d in ranked[:target]], len(ranked)

    def _scan_field(self, q: int, target: int, exclude: Set[str]) -> list[tuple[int, int]]:
        """Junctions at or within the target-th distance, from one backward field."""
        field = self.graph._backward_field(q)
        found: list[tuple[int, int]] = []
        for node, ids in self._at.items():
            count = sum(1 for d in ids if d not in exclude)
            value = field[node]
            if count and np.isfinite(value) and value != native.UNREACHABLE_U32:
                found.append((int(value), node))
        found.sort()
        seen = 0
        kth = None
        for cm, node in found:
            seen += sum(1 for d in self._at[node] if d not in exclude)
            if seen >= target:
                kth = cm
                break
        return [(node, cm) for cm, node in found if kth is None or cm <= kth]
