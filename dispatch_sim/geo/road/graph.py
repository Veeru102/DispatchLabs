"""The routable graph, at simulation time.

Loads the committed artifact with numpy and routes with one of three engines (``router=``):

- ``"scipy"``: ``scipy.sparse.csgraph`` behind the backward field cache described below.
  Always available; the reference every other engine is checked against.
- ``"ch"``: a contraction hierarchy from the optional native package (``native/``), one
  point-to-point query per call, nothing cached.
- ``"ch-fields"``: the same field cache as ``"scipy"``, but each field is computed with the
  hierarchy (PHAST) instead of a full Dijkstra.
- ``"ch-adaptive"``: point-to-point queries until a target has been asked about often
  enough that a field would have been cheaper, then the field (see :class:`RentOrBuy`).

``"auto"`` (the default) picks ``"ch-adaptive"`` when the native package is installed and
``"scipy"`` otherwise; the ``DISPATCH_ROUTER`` environment variable overrides it. All of them
return the same integer-centimetre distances, so the choice changes speed, never results.

The design decision that makes road mode affordable is the **backward field cache**. A
matching decision asks "how far is each of these dashers from this pickup" — many sources,
one target. Answering that as one shortest-path search per candidate costs a full Dijkstra
each time; answering it as a single search *backwards* from the pickup costs one, and yields
every candidate's distance at once. Because the interface is still pairwise
``distance(a, b)``, the cache is what turns a loop of pairwise calls into that single search:
the first call for a given target computes the field, and the rest are array lookups.

Every search is a full single-source search over the whole graph: there is no radius bound,
so a cache miss costs the same however short the trip. ``docs/routing_baseline.md`` has the
measured cost.

**Metric.** A graph routes by one integer weight per arc: road centimetres (``"distance"``,
the default) or free-flow centiseconds of travel time (``"time"``). Every method returns the
metric divided by :data:`WEIGHT_SCALE`, so metres or seconds. With ``customizable=True`` (the
default for ``"time"``) the weights can change during a run: :meth:`set_weights` closes roads
and slows them down, and the native router is a customizable hierarchy (``native/src/cch.h``)
that absorbs a change in milliseconds instead of a rebuild in seconds
(``docs/routing_traffic.md``). Cached fields are dropped, and listeners (the road kNN index)
are told, so nothing answers from a stale metric.

**Turn restrictions.** When ``data/<city>.turns.npz`` exists (``scripts/
build_turn_restrictions.py``), routes obey OpenStreetMap's turn restrictions. The router then
searches an expanded graph (:mod:`dispatch_sim.geo.road.turns`) in which a junction with a
restriction has extra nodes; everything this class returns stays in the original junction and
arc numbering. Without the file, the routing graph *is* the original one.
"""

from __future__ import annotations

import math
import os
import time
import weakref
from collections import OrderedDict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from dispatch_sim.geo.distance import haversine
from dispatch_sim.geo.road import native, turns
from dispatch_sim.geo.road.build import FORMAT_VERSION, WEIGHT_SCALE
from dispatch_sim.models import Location

#: Where ``scripts/build_road_graph.py`` writes, and where road mode looks.
DATA_DIR = Path("data")

#: How many single-source distance fields to keep. Each is one float64 per junction — 52 KB
#: for Madison, so 128 is under 7 MB, traded against a ~0.5 ms search per miss. The same cache
#: costs 214 MB on the 209k-junction metro graph, which is part of why it does not scale.
DEFAULT_CACHE_FIELDS = 128

ROUTERS = ("scipy", "ch", "ch-fields", "ch-adaptive")

METRICS = ("distance", "time")

#: An arc weight meaning "closed": no route may use it.
CLOSED = native.UNREACHABLE_U32

#: A field cache never holds more than this many bytes of fields, whatever ``cache_fields``
#: says: 128 fields of a 1.3M-junction graph would otherwise be 670 MB.
FIELD_CACHE_BYTES = 256 * 2**20

#: What a one-to-all field costs, in point-to-point settled nodes, per junction of the graph.
#: Measured (docs/routing_native.md): PHAST sweeps at about 5 ns per junction and a
#: point-to-point query costs about 100 ns per settled node, on graphs from 6k to 1.3M
#: junctions; a field is therefore worth about n / 20 settled nodes.
FIELD_COST_PER_JUNCTION = 1 / 20


def resolve_router(router: str) -> str:
    """The engine ``router`` names; ``"auto"`` consults ``DISPATCH_ROUTER``, then the install."""
    if router == "auto":
        router = os.environ.get("DISPATCH_ROUTER", "auto") or "auto"
    if router == "auto":
        return "ch-adaptive" if native.available() else "scipy"
    if router not in ROUTERS:
        raise ValueError(f"unknown router {router!r}; choose from auto, {', '.join(ROUTERS)}")
    if router != "scipy" and not native.available():
        raise RuntimeError(f"router {router!r} needs the native routing core: pip install ./native")
    return router


class UnreachableError(RuntimeError):
    """Raised when no route exists between two graph positions."""


class RoadGraph:
    """A contracted, strongly-connected city road network."""

    def __init__(
        self,
        path: str | Path,
        *,
        cache_fields: int = DEFAULT_CACHE_FIELDS,
        router: str = "auto",
        witness_limit: int = native.DEFAULT_WITNESS_LIMIT,
        metric: str = "distance",
        customizable: bool | None = None,
        turn_restrictions: bool = True,
    ) -> None:
        if metric not in METRICS:
            raise ValueError(f"unknown metric {metric!r}; choose from {', '.join(METRICS)}")
        self.path = Path(path)
        self.router = resolve_router(router)
        self._witness_limit = witness_limit
        self.metric = metric
        #: Whether the weights may change. A static hierarchy cannot follow them, so a
        #: customizable graph routes natively on a CCH instead.
        self.customizable = metric == "time" if customizable is None else customizable
        blob = np.load(self.path, allow_pickle=False)
        meta = blob["meta"] if "meta" in blob.files else np.array([])
        version = int(meta[5]) if len(meta) > 5 else 1
        if version != FORMAT_VERSION:
            raise ValueError(
                f"{path} is road graph format {version}; this code reads format "
                f"{FORMAT_VERSION}. Rebuild it with python scripts/build_road_graph.py"
            )
        self.lat = blob["lat"].astype(np.float64)
        self.lon = blob["lon"].astype(np.float64)
        n = len(self.lat)
        # Weights stay integers inside the router (held as float64, which represents every
        # such sum exactly) and become metres or seconds only on the way out. Any two correct
        # shortest-path algorithms therefore return bit-identical answers.
        self._weight_cm = blob["weight_cm"].astype(np.uint32)  # road length, always
        if metric == "time":
            if "duration_cs" not in blob.files:
                raise ValueError(f"{path} has no travel times; rebuild it")
            self._base_weight = np.maximum(blob["duration_cs"].astype(np.uint32), 1)
        else:
            self._base_weight = self._weight_cm.copy()
        #: The metric in force: free flow until :meth:`set_weights` changes it.
        self._weight = self._base_weight.copy()
        self.metric_version = 0
        self._listeners: list[weakref.WeakMethod[Callable[[np.ndarray], None]]] = []
        self._speed_bound: float | None = None
        self._cch: Any = None
        self._order: tuple[np.ndarray, Any] | None = None
        self.customizations: list[dict[str, Any]] = []
        # The road network as built, in the numbering every caller sees.
        self._arc_indptr = blob["indptr"].astype(np.int64)
        self._arc_heads = blob["indices"].astype(np.int64)
        restrictions_file = turns.turns_path(self.path)
        #: The turn restrictions routes obey (none when the graph has no restrictions file).
        self.turn_restrictions: turns.TurnRestrictions | None = (
            turns.load(restrictions_file, self._arc_indptr, self._arc_heads)
            if turn_restrictions and restrictions_file.is_file()
            else None
        )
        #: The graph the router searches: the one above, expanded at restricted junctions.
        self.routing = (
            turns.expand(self._arc_indptr, self._arc_heads, self.turn_restrictions)
            if self.turn_restrictions is not None
            else turns.identity(self._arc_indptr, self._arc_heads)
        )
        self._target = self.routing.target
        #: The metric in force on the routing graph's arcs.
        self._routing_weight = self.routing.weights(self._weight).copy()
        m = self.routing.nodes
        self._csr = csr_matrix(
            (
                self._routing_weight.astype(np.float64),
                self.routing.heads.astype(np.int32),
                self.routing.indptr,
            ),
            shape=(m, m),
        )
        # Held transposed as well, so "everything that can reach this point" is one search.
        self._reverse = self._csr.T.tocsr()
        self._geom_lat = blob["geom_lat"].astype(np.float64)
        self._geom_lon = blob["geom_lon"].astype(np.float64)
        self._geom_offsets = blob["geom_offsets"].astype(np.int64)
        self.city = str(meta[0])
        self.attribution = str(meta[4]) if len(meta) > 4 else ""
        self.source_url = str(meta[2]) if len(meta) > 2 else ""
        self.source_sha256 = str(meta[3]) if len(meta) > 3 else ""

        # Exact coordinate -> junction. Every position in a road-mode run originates from
        # this graph, so the lookup hits; arbitrary points fall back to a nearest search.
        self._by_coord: dict[tuple[float, float], int] = {
            (float(self.lat[i]), float(self.lon[i])): i for i in range(n)
        }
        self._kdtree: Any = None
        self._cos_lat0 = float(np.cos(np.radians(np.mean(self.lat)))) if n else 1.0
        self._cache_fields = max(1, cache_fields)
        if self.router != "scipy":
            self._cache_fields = max(1, min(self._cache_fields, FIELD_CACHE_BYTES // (4 * n or 1)))
        self._rent = RentOrBuy(n)
        self._backward: OrderedDict[int, np.ndarray] = OrderedDict()
        self.field_computations = 0
        self.field_hits = 0
        self.point_queries = 0
        self.table_cells = 0
        # Built on first use: a run that never routes never pays for the hierarchy.
        self._query: Any = None
        self._native_graph: Any = None
        self._hierarchy: Any = None
        self.hierarchy: native.HierarchyInfo | None = None
        #: Called with ``(source, target, kind)`` for every query, when set. This is how the
        #: routing benchmark records the queries a real simulation issues; it observes only,
        #: and ``None`` costs one attribute check per query.
        self.on_query: Callable[[int, int, str], None] | None = None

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
        return len(self._weight)

    def outgoing_length(self) -> np.ndarray:
        """Total outgoing road length at each junction, for length-weighted sampling.

        Junction density is not demand density — a grid of short downtown blocks has far more
        junctions per square kilometre than a suburban arterial — so sampling uniformly over
        junctions would pile every order downtown.
        """
        indptr = self._arc_indptr
        lengths = self._weight_cm.astype(np.float64)
        sums = np.add.reduceat(np.concatenate([lengths, [0.0]]), indptr[:-1]) / WEIGHT_SCALE
        # A dead end has outgoing length but could legitimately be zero after contraction;
        # give it a floor so it stays reachable by the sampler.
        return np.maximum(sums[: len(self.lat)], 1.0)

    def reset_stats(self) -> None:
        self.field_computations = 0
        self.field_hits = 0
        self.point_queries = 0
        self.table_cells = 0

    def clear_cache(self) -> None:
        """Forget every cached field and every target's rent: the next run starts cold."""
        self._backward.clear()
        self._rent.clear()

    def location_of(self, node: int) -> Location:
        return Location(float(self.lat[node]), float(self.lon[node]))

    def node_for(self, location: Location) -> int:
        """The junction at ``location``, or the nearest one if it is not on the graph."""
        hit = self._by_coord.get((location.lat, location.lon))
        if hit is not None:
            return hit
        return self.nearest_node(location)

    def nearest_node(self, location: Location) -> int:
        """Nearest junction by straight-line distance, via a k-d tree built on first use.

        Measured in metres on a local equirectangular projection, not in raw degrees: at
        Madison's latitude a degree of longitude is 0.73 of a degree of latitude, so nearest
        in degrees is not nearest on the ground. Over a few hundred kilometres the
        projection's distortion is a fraction of a percent, far below junction spacing.
        """
        if self._kdtree is None:
            from scipy.spatial import cKDTree

            self._kdtree = cKDTree(self._project(self.lat, self.lon))
        _, index = self._kdtree.query(
            self._project(np.array([location.lat]), np.array([location.lon]))[0]
        )
        return int(index)

    def _project(self, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        metres_per_degree = 111_320.0
        return np.column_stack([lon * metres_per_degree * self._cos_lat0, lat * metres_per_degree])

    # -- routing ------------------------------------------------------------------------

    def _native_query(self) -> Any:
        if self._query is None:
            if self.customizable:
                self._build_customizable()
            else:
                self._hierarchy, self.hierarchy = native.load_or_build(
                    self.native_graph(),
                    self.hierarchy_cache_path(),
                    witness_limit=self._witness_limit,
                )
            self._query = native.module().CHQuery(self._hierarchy)
        return self._query

    def _build_customizable(self) -> None:
        """Order (cached on disk), chordal structure, then customization to the metric now
        in force. The hierarchy object is the one every later customization rewrites."""
        started = time.perf_counter()
        topology = self.native_graph()
        order, info = self._nested_dissection()
        self._cch = native.module().CustomizableCH(topology, order)
        self._cch.customize(self._routing_weight)
        self._hierarchy = self._cch.hierarchy
        self.hierarchy = native.HierarchyInfo(
            info.path,
            info.loaded_from_disk,
            time.perf_counter() - started,
            {
                "kind": "cch",
                "order_seconds": info.seconds,
                "order_stats": info.stats,
                "structure_seconds": self._cch.build_seconds,
                "arcs": self._cch.arc_count,
                "triangles": self._cch.triangle_count,
                "customize_seconds": self._cch.last["seconds"],
            },
            self._cch.memory_bytes,
        )

    def _nested_dissection(self) -> tuple[np.ndarray, Any]:
        """The metric-independent order a customizable hierarchy is built on (cached)."""
        if self._order is None:
            lat, lon = self.routing_coordinates()
            self._order = native.load_or_build_order(
                self.native_graph(),
                lat,
                lon,
                self._cache_path(native.order_path(self.path)),
                native.topology_fingerprint(self._csr.indptr, self._csr.indices),
            )
        return self._order

    def dissection_order(self) -> np.ndarray:
        """The routing graph's metric-independent nested-dissection order (cached on disk):
        what any customizable hierarchy over it, the routing services' included, is built on."""
        return self._nested_dissection()[0]

    def customizable_hierarchy(self, routing_weights: np.ndarray) -> Any:
        """A second customizable hierarchy over the routing graph, with the same order as
        the graph's own, customized to ``routing_weights`` and then left alone: for a metric
        other than the one in force (the time-dependent router's lower bounds)."""
        cch = native.module().CustomizableCH(self.native_graph(), self._nested_dissection()[0])
        cch.customize(np.ascontiguousarray(routing_weights, dtype=np.uint32))
        return cch

    def native_graph(self) -> Any:
        """The graph as the native core holds it, built once, with free-flow weights. Under
        a changing metric only its shape is relied on: the hierarchy is customized and the
        kNN indexes are given the weights in force, separately."""
        if self._native_graph is None:
            self._native_graph = native.native_graph(
                self._csr.indptr, self._csr.indices, self.routing.weights(self._base_weight)
            )
        return self._native_graph

    def hierarchy_cache_path(self) -> Path:
        """Where this routing graph's contraction hierarchy is cached. Anything that builds
        or loads one for it (the benchmarks included) must use this path, or it caches a
        hierarchy the router never reads."""
        return self._cache_path(native.hierarchy_path(self.path))

    def _cache_path(self, path: Path) -> Path:
        """Where a hierarchy or order for the routing graph is cached: its own file when the
        graph is expanded, so switching restrictions on and off does not rebuild each time."""
        if not self.routing.expanded:
            return path
        stem, dot, suffix = path.name.partition(".")
        return path.with_name(f"{stem}.turns{dot}{suffix}")

    # -- the routing graph ------------------------------------------------------------------

    def target_node(self, junction: int) -> int:
        """The routing node a route *to* ``junction`` ends at (routes start at the junction)."""
        return int(self._target[junction])

    def target_nodes(self, junctions: Any) -> np.ndarray:
        return self._target[np.asarray(junctions, dtype=np.int64)]

    @property
    def routing_weights(self) -> np.ndarray:
        """The metric in force on the routing graph's arcs (what the native core holds)."""
        return _read_only(self._routing_weight)

    @property
    def routing_matrix(self) -> csr_matrix:
        """The routing graph as a scipy matrix under the metric in force (closed arcs are
        ``inf``): what an independent reference search should run on."""
        return self._csr

    def routing_coordinates(self) -> tuple[np.ndarray, np.ndarray]:
        """Latitude and longitude of every routing node (a copy sits on its junction)."""
        return self.lat[self.routing.junction_of], self.lon[self.routing.junction_of]

    def hierarchy_object(self) -> Any:
        """The loaded contraction hierarchy (built and saved on first use)."""
        self._native_query()
        return self._hierarchy

    def _backward_field(self, target: int) -> np.ndarray:
        """Road distance from every routing node to the routing node ``target`` (see
        :meth:`target_node`) in centimetres, cached.

        float64 with ``inf`` from scipy, uint32 with :data:`native.UNREACHABLE_U32` from the
        hierarchy; the callers below handle both.
        """
        cached = self._backward.get(target)
        if cached is not None:
            self._backward.move_to_end(target)
            self.field_hits += 1
            return cached
        field: np.ndarray
        if self.router in ("ch-fields", "ch-adaptive"):
            field = self._native_query().distances_to_all(target)
        else:
            field = dijkstra(self._reverse, directed=True, indices=target)
        self.field_computations += 1
        self._backward[target] = field
        if len(self._backward) > self._cache_fields:
            self._backward.popitem(last=False)
        return field

    def distance(self, origin: Location, destination: Location) -> float:
        """Shortest-path road distance in metres."""
        source, junction = self.node_for(origin), self.node_for(destination)
        if self.on_query is not None:
            self.on_query(source, junction, "distance")
        if source == junction:
            return 0.0
        target = self.target_node(junction)
        if self.router == "ch" or (self.router == "ch-adaptive" and target not in self._backward):
            query = self._native_query()
            self.point_queries += 1
            cm = query.distance(source, target)
            if cm < 0:
                raise UnreachableError(f"no route from {origin} to {destination}")
            if self.router == "ch-adaptive" and self._rent.pay(target, query.settled):
                self._backward_field(target)  # bought: later queries are lookups
            return float(cm) / WEIGHT_SCALE
        value = self._backward_field(target)[source]
        if not _reachable(value):
            raise UnreachableError(f"no route from {origin} to {destination}")
        return float(value) / WEIGHT_SCALE

    def distances_to(self, destination: Location, origins: list[Location]) -> list[float]:
        """Every origin's distance to one destination, from a single search (or table)."""
        target = self.target_node(self.node_for(destination))
        sources = [self.node_for(o) for o in origins]
        if self.router == "ch":
            table = self._native_query().distance_table(
                np.asarray(sources, dtype=np.uint32), np.asarray([target], dtype=np.uint32)
            )
            return [float(cm) / WEIGHT_SCALE if cm >= 0 else float("inf") for cm in table[:, 0]]
        field = self._backward_field(target)
        return [
            float(field[s]) / WEIGHT_SCALE if _reachable(field[s]) else float("inf")
            for s in sources
        ]

    def distance_matrix(
        self, origins: Sequence[Location], destinations: Sequence[Location]
    ) -> np.ndarray:
        """Road metres from every origin (rows) to every destination (columns).

        Each cell equals what :meth:`distance` returns for that pair, bit for bit: both come
        from the same integer centimetres, divided the same way. What changes is the work.
        On the hierarchy, destinations without a cached field go through one bucket
        many-to-many call, which runs one backward search per destination and one forward
        search per origin instead of a full bidirectional query per cell. On scipy, each
        destination costs one cached backward field, as per-pair calls already did.
        """
        sources = [self.node_for(o) for o in origins]
        targets = [self.node_for(d) for d in destinations]
        if self.on_query is not None:
            for s in sources:
                for t in targets:
                    self.on_query(s, t, "distance")
        out = np.empty((len(sources), len(targets)), dtype=np.float64)
        if not sources or not targets:
            return out
        src = np.asarray(sources, dtype=np.int64)
        targets = [self.target_node(t) for t in targets]
        tabled: list[int] = []  # columns answered by the bucket table
        for j, t in enumerate(targets):
            if self.router == "scipy" or self.router == "ch-fields" or t in self._backward:
                column = self._backward_field(t)[src]
                if not all(_reachable(v) for v in column):
                    raise UnreachableError(f"no route to {destinations[j]} from some origin")
                out[:, j] = column.astype(np.float64) / WEIGHT_SCALE
            else:
                tabled.append(j)
        if tabled:
            cm = self._native_query().distance_table(
                src.astype(np.uint32), np.asarray([targets[j] for j in tabled], dtype=np.uint32)
            )
            if (cm < 0).any():
                raise UnreachableError("no route between some origin and destination")
            self.table_cells += cm.size
            out[:, tabled] = cm.astype(np.float64) / WEIGHT_SCALE
        return out

    def route(self, origin: Location, destination: Location) -> tuple[float, list[int]]:
        """Distance and the junction sequence along the shortest path.

        Runs forwards, because reconstructing a path needs predecessors from the source and
        the cached fields are backwards. Only called when the geometry is actually wanted.
        """
        source, junction = self.node_for(origin), self.node_for(destination)
        if self.on_query is not None:
            self.on_query(source, junction, "path")
        if source == junction:
            return 0.0, [source]
        cost, nodes = self._routing_path(source, junction)
        if nodes is None:
            raise UnreachableError(f"no route from {origin} to {destination}")
        along = self.routing.junction_of[nodes]
        # A copy or arrival node stands on its junction: name each junction once.
        keep = np.concatenate(([True], along[1:] != along[:-1]))
        return cost, [int(v) for v in along[keep]]

    def _routing_path(self, source: int, junction: int) -> tuple[float, np.ndarray | None]:
        """Cost and routing nodes of the shortest route from routing node ``source`` to
        junction ``junction`` (``None`` if there is none)."""
        target = self.target_node(junction)
        if self.router != "scipy":
            cm, nodes = self._native_query().path(source, target)
            if cm < 0:
                return math.inf, None
            return float(cm) / WEIGHT_SCALE, np.asarray(nodes, dtype=np.int64)
        distances, predecessors = dijkstra(
            self._csr, directed=True, indices=source, return_predecessors=True
        )
        if not np.isfinite(distances[target]):
            return math.inf, None
        path = [target]
        while path[-1] != source:
            step = int(predecessors[path[-1]])
            if step < 0:
                return math.inf, None
            path.append(step)
        return float(distances[target]) / WEIGHT_SCALE, np.asarray(path[::-1], dtype=np.int64)

    def path_geometry(self, origin: Location, destination: Location) -> list[Location]:
        """The polyline actually driven, shape points included.

        Parallel arcs are common (dual carriageways, a road split around an island), so the
        arc drawn between two junctions is the one the router took, the cheapest: drawing
        the first found showed a route nobody drove, 2.4% longer on one Madison trace.
        """
        source, junction = self.node_for(origin), self.node_for(destination)
        _, arcs = self.route_edges(source, junction)
        return self.geometry_of(arcs, source)

    # -- a changing metric ----------------------------------------------------------------

    @property
    def weights(self) -> np.ndarray:
        """The metric in force, one uint32 per arc (:data:`CLOSED` for a closed arc). A
        read-only view: change it with :meth:`set_weights`."""
        return _read_only(self._weight)

    @property
    def free_flow(self) -> np.ndarray:
        return _read_only(self._base_weight)

    @property
    def lengths_cm(self) -> np.ndarray:
        return _read_only(self._weight_cm)

    def add_listener(self, listener: Callable[[np.ndarray], None]) -> None:
        """Call ``listener(changed_arcs)`` after every change of metric.

        ``listener`` must be a bound method, and is held weakly: a graph outlives the many
        indexes a benchmark builds over it, and must not keep them alive or busy.
        """
        self._listeners.append(weakref.WeakMethod(listener))

    def set_weights(self, weights: np.ndarray) -> dict[str, Any]:
        """Put a new metric in force: one uint32 per arc, :data:`CLOSED` to close one.

        Only the arcs that differ are passed on. The native hierarchy re-customizes just what
        depends on them (or everything, when that is cheaper); scipy's matrices are
        rewritten; every cached field and every target's rent is forgotten, since they
        describe the old metric. Returns what the update did and cost.
        """
        if not self.customizable:
            raise RuntimeError(
                "this graph's hierarchy is static; construct it with customizable=True"
            )
        weights = np.asarray(weights, dtype=np.uint32)
        if weights.shape != self._weight.shape:
            raise ValueError(f"expected {len(self._weight)} weights, got {weights.shape}")
        changed = np.flatnonzero(weights != self._weight).astype(np.uint32)
        report: dict[str, Any] = {"changed_arcs": len(changed), "seconds": 0.0}
        if not len(changed):
            return report
        started = time.perf_counter()
        self._weight[changed] = weights[changed]
        routed = self.routing.routing_arcs_of(changed)
        self._routing_weight[routed] = self._weight[self.routing.origin[routed]]
        data = self._routing_weight.astype(np.float64)
        data[self._routing_weight == CLOSED] = np.inf
        self._csr.data[:] = data
        self._reverse = self._csr.T.tocsr()
        if self._cch is not None:
            report["native"] = self._cch.update(
                routed.astype(np.uint32), self._routing_weight[routed]
            )
        self._backward.clear()
        self._rent.clear()
        self._speed_bound = None
        self.metric_version += 1
        report["seconds"] = time.perf_counter() - started
        self.customizations.append(report)
        live = [ref for ref in self._listeners if ref() is not None]
        self._listeners = live
        for ref in live:
            listener = ref()
            if listener is not None:
                listener(changed)
        return report

    def speed_bound(self) -> float:
        """A ratio no open arc exceeds: length over weight, in metres per metric unit.

        Every route is at least as long as the straight line between its ends, and no longer
        than its weight times this ratio, so ``straight_line / speed_bound()`` never exceeds
        a route's cost. Under the distance metric the ratio is 1 (weights are lengths).
        """
        if self._speed_bound is None:
            open_arcs = self._weight != CLOSED
            lengths = self._weight_cm[open_arcs].astype(np.float64)
            weights = self._weight[open_arcs].astype(np.float64)
            if self.metric == "distance" and np.array_equal(lengths, weights):
                self._speed_bound = 1.0
            elif (weights == 0).any() and (lengths[weights == 0] > 0).any():
                self._speed_bound = math.inf  # a free arc of real length: no useful bound
            else:
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio = np.where(weights > 0, lengths / weights, 0.0)
                # A hair above the largest ratio, so float rounding can only weaken the bound.
                self._speed_bound = float(ratio.max(initial=0.0)) * (1 + 1e-12) or 1.0
        return self._speed_bound

    def cost_floor(self, metres: float) -> float:
        """A lower bound on the cost of any route between points ``metres`` apart."""
        bound = self.speed_bound()
        if bound == 1.0:
            return metres
        return 0.0 if math.isinf(bound) else metres / bound

    def route_edges(
        self, source: int, target: int, arrived_by: int | None = None
    ) -> tuple[float, np.ndarray]:
        """Cost (metres or seconds) and the arcs of the shortest route between two junctions,
        under the metric in force; parallel arcs resolve to the cheapest, as the router does.

        ``arrived_by`` is the arc a dasher reached ``source`` along without stopping: the
        route then obeys that arc's turn restrictions at ``source``.
        """
        start = self.routing.start_node(source, arrived_by)
        if source == target and start == source:
            return 0.0, np.empty(0, dtype=np.int64)
        if self.on_query is not None:
            self.on_query(source, target, "path")
        cost, nodes = self._routing_path(start, target)
        if nodes is None:
            raise UnreachableError(f"no route from junction {source} to {target}")
        routing_arcs = _cheapest_arcs(
            self.routing.indptr, self.routing.heads, self._routing_weight, nodes
        )
        origin = self.routing.origin[routing_arcs]
        return cost, origin[origin >= 0]

    def edges_along(self, nodes: np.ndarray) -> np.ndarray:
        """The arc taken between each pair of consecutive junctions: the cheapest of any
        parallel arcs under the metric in force, the lowest id among equals."""
        return _cheapest_arcs(self._arc_indptr, self._arc_heads, self._weight, nodes)

    def arc_offsets(self) -> np.ndarray:
        """CSR offsets: junction ``v``'s outgoing arcs are ``arc_offsets()[v]:[v + 1]``."""
        return _read_only(self._arc_indptr)

    def arc_heads(self) -> np.ndarray:
        return _read_only(self._arc_heads)

    def arc_tails(self) -> np.ndarray:
        """The junction each arc leaves from (the inverse of :meth:`arc_offsets`)."""
        tails: np.ndarray | None = getattr(self, "_tails", None)
        if tails is None:
            tails = np.repeat(np.arange(len(self), dtype=np.int64), np.diff(self._arc_indptr))
            self._tails = _read_only(tails)
        return self._tails

    def arc_steps(self) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        """Per arc, its second shape point and its second-last one: the first step taken
        along it, and the last before its head (how turn restrictions find their arcs)."""
        lo, hi = self._geom_offsets[:-1], self._geom_offsets[1:]
        lat, lon = self._geom_lat, self._geom_lon
        first = list(zip(lat[lo + 1].tolist(), lon[lo + 1].tolist(), strict=True))
        last = list(zip(lat[hi - 2].tolist(), lon[hi - 2].tolist(), strict=True))
        return first, last

    def geometry_of(self, edges: Sequence[int] | np.ndarray, start: int) -> list[Location]:
        """The polyline along ``edges`` (from junction ``start``), shape points included; the
        point two consecutive arcs share appears once."""
        lat, lon = self.geometry_arrays(edges, start)
        return [Location(a, b) for a, b in zip(lat.tolist(), lon.tolist(), strict=True)]

    @property
    def geometry_offsets(self) -> np.ndarray:
        """Arc ``a``'s shape points are ``geometry_lat/lon[offsets[a]:offsets[a + 1]]``, tail
        first."""
        return np.asarray(self._geom_offsets)

    @property
    def geometry_lat(self) -> np.ndarray:
        return np.asarray(self._geom_lat)

    @property
    def geometry_lon(self) -> np.ndarray:
        return np.asarray(self._geom_lon)

    def geometry_arrays(
        self, edges: Sequence[int] | np.ndarray, start: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """:meth:`geometry_of` as latitude and longitude arrays."""
        edges = np.asarray(edges, dtype=np.int64)
        if not len(edges):
            return self.lat[[start]].astype(np.float64), self.lon[[start]].astype(np.float64)
        lo, hi = self._geom_offsets[edges], self._geom_offsets[edges + 1]
        counts = hi - lo
        # Every arc after the first nonempty one drops its first point: it repeats the last.
        skip = ((np.cumsum(counts) - counts > 0) & (counts > 0)).astype(np.int64)
        lo, counts = lo + skip, counts - skip
        index = np.repeat(lo - (np.cumsum(counts) - counts), counts) + np.arange(int(counts.sum()))
        return self._geom_lat[index], self._geom_lon[index]

    # -- diagnostics --------------------------------------------------------------------

    def straight_line(self, origin: Location, destination: Location) -> float:
        return haversine(origin, destination)

    def stats(self) -> dict[str, Any]:
        return (
            {
                "city": self.city,
                "junctions": len(self),
                "edges": self.edge_count,
                "router": self.router,
                "field_computations": self.field_computations,
                "field_cache_hits": self.field_hits,
                "point_queries": self.point_queries,
                "table_cells": self.table_cells,
            }
            | (
                {"turn_restrictions": len(self.turn_restrictions)}
                if self.turn_restrictions is not None
                else {}
            )
            | (
                # Only for a time metric, so a distance run's output is what it always was.
                {"metric": self.metric, "metric_changes": self.metric_version}
                if self.metric != "distance"
                else {}
            )
        )


def _cheapest_arcs(
    indptr: np.ndarray, heads_of: np.ndarray, weight: np.ndarray, nodes: np.ndarray
) -> np.ndarray:
    """The arc between each pair of consecutive ``nodes``: the cheapest of any parallel arcs
    under ``weight``, the lowest id among equals."""
    nodes = np.asarray(nodes, dtype=np.int64)
    if len(nodes) < 2:
        return np.empty(0, dtype=np.int64)
    tails, heads = nodes[:-1], nodes[1:]
    starts = indptr[tails].astype(np.int64)
    counts = indptr[tails + 1].astype(np.int64) - starts
    # Every arc out of every tail, labelled with the step it belongs to.
    step = np.repeat(np.arange(len(tails)), counts)
    within = np.arange(int(counts.sum())) - np.repeat(np.cumsum(counts) - counts, counts)
    candidates = np.repeat(starts, counts) + within
    hit = heads_of[candidates] == heads[step]
    candidates, step = candidates[hit], step[hit]
    if len(np.unique(step)) != len(tails):
        missing = int(np.setdiff1d(np.arange(len(tails)), step)[0])
        raise ValueError(f"no arc {int(tails[missing])} -> {int(heads[missing])}")
    order = np.lexsort((candidates, weight[candidates], step))
    step, candidates = step[order], candidates[order]
    first = np.concatenate(([True], step[1:] != step[:-1]))
    chosen: np.ndarray = candidates[first]
    return chosen


def _read_only(array: np.ndarray) -> np.ndarray:
    view: np.ndarray = array.view()
    view.flags.writeable = False
    return view


def _reachable(value: Any) -> bool:
    """A field entry that is a real distance: finite (scipy) and not the uint32 sentinel."""
    return bool(np.isfinite(value)) and int(value) != native.UNREACHABLE_U32


class RentOrBuy:
    """When to stop answering point-to-point and compute a target's whole field instead.

    The ski-rental problem: each point-to-point query to a target pays "rent" (the nodes it
    settled), and a field is a one-off "purchase" worth :data:`FIELD_COST_PER_JUNCTION` x n
    settled nodes. Rent until what has been paid for a target equals the price, then buy.
    Whatever the future queries turn out to be, that never costs more than twice what the
    best choice in hindsight would have, and it needs no tuning per workload: a target asked
    about twice never buys, a pickup every dasher in the city is ranked against buys early.

    Rent is counted in settled nodes, not seconds, so the decisions (and with them which
    fields get cached) are deterministic.
    """

    #: Targets whose rent is remembered at once; the least recently asked is forgotten first.
    TRACKED = 16_384

    def __init__(self, junctions: int) -> None:
        self.price = max(1.0, junctions * FIELD_COST_PER_JUNCTION)
        self._paid: OrderedDict[int, float] = OrderedDict()

    def pay(self, target: int, settled: int) -> bool:
        """Record one query's rent. True when the target should be bought now."""
        paid = self._paid.pop(target, 0.0) + settled
        if paid >= self.price:
            return True
        self._paid[target] = paid
        if len(self._paid) > self.TRACKED:
            self._paid.popitem(last=False)
        return False

    def clear(self) -> None:
        self._paid.clear()
