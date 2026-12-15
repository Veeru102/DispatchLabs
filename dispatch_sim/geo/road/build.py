"""Build a routable road graph from an OpenStreetMap extract. Offline, run once.

Nothing here runs during a simulation. It reads an extract, keeps the public drivable street
network, contracts the geometry, and writes a ``.npz`` that :mod:`dispatch_sim.geo.road.graph`
loads with numpy alone. The Madison artifact is committed, so road mode needs no network
access and no build dependency; building a graph needs ``pyosmium`` (``pip install
'.[build]'``), which reads both the gzipped XML city extracts and Geofabrik's ``.osm.pbf``
region extracts.

**What counts as a road.** An allowlist of ``highway`` classes: the same classes osmnx's
``network_type="drive"`` admits for real-world tags. ``service`` roads are excluded as a
class, which is where driveways, parking aisles and drive-throughs live: in Madison they
were 23% of all drivable node references under the old denylist filter, and they let a
route cut through a car park. ``busway`` and other bus-only or mis-tagged ways are excluded
by not being on the list.

**Why contract.** Most nodes in a raw OSM road network are shape points — vertices that
describe a curve, not places where a driver chooses anything. Collapsing each chain between
two junctions into one edge shrinks the graph several-fold and makes every search cheaper,
while the shape points ride along on the edge, which is where replay wants them anyway.

**Integer weights.** Edge lengths are stored as whole centimetres and travel times as whole
centiseconds. Integer sums are exact in any order, so every routing algorithm — scipy's
Dijkstra, a contraction hierarchy, an external engine — agrees on every distance *exactly*,
which is what keeps simulation runs byte-identical across routing backends. Each weight is
rounded *up* from the length of the float32 coordinates actually stored, so a road path is
never shorter than the straight line between its stored endpoints: the admissibility
property the H3 index's exactness proof depends on holds by construction, not approximately.
"""

from __future__ import annotations

import hashlib
import math
import re
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from dispatch_sim.geo.distance import EARTH_RADIUS_M

#: Bumped whenever the artifact layout or the meaning of a field changes; the loader refuses
#: anything else rather than misreading it.
FORMAT_VERSION = 2

#: Centimetres per metre and centiseconds per second: the integer weight resolution. Rounding
#: each edge up costs at most 1 cm per edge; a uint32 still holds an edge of 42,949 km.
WEIGHT_SCALE = 100


@dataclass(frozen=True, slots=True)
class GraphSource:
    """Where a graph's data comes from and what part of it to keep."""

    #: (min_lat, min_lon, max_lat, max_lon)
    bounds: tuple[float, float, float, float]
    #: (download URL, file name in the cache) per extract. Several extracts are read as one:
    #: OSM ids are global, so a road crossing from one extract into the next joins up, and
    #: a way present in both becomes duplicate edges that the build collapses.
    extracts: tuple[tuple[str, str], ...]


_BBBIKE = "https://download.bbbike.org/osm/bbbike"
_GEOFABRIK = "https://download.geofabrik.de/north-america/us"


def _state(name: str) -> tuple[str, str]:
    return f"{_GEOFABRIK}/{name}-latest.osm.pbf", f"{name}.osm.pbf"


#: City graphs match the UI's city presets box for box. The rest are benchmark graphs at
#: metropolitan, state and multi-state scale, not cities the UI offers.
GRAPH_SOURCES: dict[str, GraphSource] = {
    "madison": GraphSource(
        (43.03, -89.51, 43.13, -89.30),
        ((f"{_BBBIKE}/Madison/Madison.osm.gz", "madison.osm.gz"),),
    ),
    "chicago": GraphSource(
        (41.78, -87.78, 41.98, -87.58),
        ((f"{_BBBIKE}/Chicago/Chicago.osm.gz", "chicago.osm.gz"),),
    ),
    "san_francisco": GraphSource(
        (37.70, -122.52, 37.82, -122.36),
        ((f"{_BBBIKE}/SanFrancisco/SanFrancisco.osm.gz", "san_francisco.osm.gz"),),
    ),
    # Chicago and its suburbs, from the lake west past the Fox River and from the Wisconsin
    # line south to Joliet: the built-up metropolitan area, on the Illinois side.
    "chicago_metro": GraphSource((41.45, -88.45, 42.50, -87.52), (_state("illinois"),)),
    "illinois": GraphSource((36.97, -91.52, 42.51, -87.49), (_state("illinois"),)),
    # Illinois, Indiana and Wisconsin together: past a million junctions after contraction.
    "il_in_wi": GraphSource(
        (36.97, -92.90, 47.31, -84.78),
        (_state("illinois"), _state("indiana"), _state("wisconsin")),
    ),
}

#: Public roads a car may drive: the classes osmnx's ``drive`` network admits.
DRIVABLE_HIGHWAY = frozenset(
    {
        "motorway",
        "motorway_link",
        "trunk",
        "trunk_link",
        "primary",
        "primary_link",
        "secondary",
        "secondary_link",
        "tertiary",
        "tertiary_link",
        "unclassified",
        "residential",
        "living_street",
        "road",
    }
)
BLOCKED_ACCESS = frozenset({"private", "no"})
ONEWAY_TRUE = frozenset({"yes", "true", "1", "-1"})

#: Free-flow speed in km/h when a way carries no usable ``maxspeed``: the defaults of OSRM's
#: car profile. Only the travel-time weights use these; distance is unaffected.
DEFAULT_SPEED_KPH: dict[str, float] = {
    "motorway": 90,
    "motorway_link": 45,
    "trunk": 85,
    "trunk_link": 40,
    "primary": 65,
    "primary_link": 30,
    "secondary": 55,
    "secondary_link": 25,
    "tertiary": 40,
    "tertiary_link": 20,
    "unclassified": 25,
    "residential": 25,
    "living_street": 10,
    "road": 20,
}

_MAXSPEED = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(mph|km/h|kmh|kph)?\s*$")


@dataclass(slots=True)
class BuildStats:
    """What the build did, printed by the script and asserted by its tests."""

    ways: int
    raw_nodes: int
    raw_edges: int
    components: int
    scc_nodes: int
    junctions: int
    edges: int
    dropped_loop_metres: float
    total_metres: float
    parse_seconds: float
    build_seconds: float


def download(city: str, cache_dir: Path) -> list[Path]:
    """Fetch each of a graph's extracts unless it is already on disk."""
    paths: list[Path] = []
    for url, name in GRAPH_SOURCES[city].extracts:
        dest = cache_dir / name
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            partial = dest.with_suffix(dest.suffix + ".part")
            urllib.request.urlretrieve(url, partial)
            partial.rename(dest)
        paths.append(dest)
    return paths


def is_drivable(tags: Any) -> bool:
    """Whether a way with these tags belongs in the graph. ``tags`` needs only ``.get``."""
    return bool(
        tags.get("highway") in DRIVABLE_HIGHWAY
        and tags.get("area") != "yes"
        and tags.get("access") not in BLOCKED_ACCESS
        and tags.get("motor_vehicle") != "no"
        and tags.get("motorcar") != "no"
    )


def parse_maxspeed(value: str | None) -> float | None:
    """``"25 mph"`` -> 40.2, ``"50"`` -> 50.0; anything else (``"signals"``, ``"none"``) -> None."""
    if not value:
        return None
    match = _MAXSPEED.match(value)
    if not match:
        return None
    speed = float(match.group(1))
    if match.group(2) == "mph":
        speed *= 1.609344
    return speed if speed > 0 else None


@dataclass(slots=True)
class RawWays:
    """Every drivable way's node sequence, flattened into arrays."""

    refs: np.ndarray  # int64 OSM node ids, all ways concatenated
    lat: np.ndarray  # float64, one per ref (NaN where the extract had no location)
    lon: np.ndarray
    offsets: np.ndarray  # int64, len(ways) + 1
    oneway: np.ndarray  # bool per way
    reverse: np.ndarray  # bool per way: oneway=-1, drawn against its node order
    speed_kph: np.ndarray  # float64 per way


def parse_extracts(paths: list[Path]) -> tuple[RawWays, float]:
    """Read every drivable way, with node locations, in one pass through each extract."""
    import osmium

    refs: list[int] = []
    lat: list[float] = []
    lon: list[float] = []
    offsets = [0]
    oneway: list[bool] = []
    reverse: list[bool] = []
    speed: list[float] = []

    class Collector(osmium.SimpleHandler):
        def way(self, w: Any) -> None:
            tags = w.tags
            if not is_drivable(tags) or len(w.nodes) < 2:
                return
            for node in w.nodes:
                refs.append(node.ref)
                location = node.location
                if location.valid():
                    lat.append(location.lat)
                    lon.append(location.lon)
                else:
                    lat.append(math.nan)
                    lon.append(math.nan)
            offsets.append(len(refs))
            oneway_tag = tags.get("oneway")
            oneway.append(
                oneway_tag in ONEWAY_TRUE
                or tags.get("junction") in {"roundabout", "circular"}
                # Motorways are one-way carriageways unless tagged otherwise.
                or (tags.get("highway") == "motorway" and oneway_tag is None)
            )
            reverse.append(oneway_tag == "-1")
            highway = tags.get("highway")
            speed.append(
                parse_maxspeed(tags.get("maxspeed")) or DEFAULT_SPEED_KPH.get(highway, 25.0)
            )

    started = time.perf_counter()
    for path in paths:
        Collector().apply_file(str(path), locations=True)
    return (
        RawWays(
            refs=np.array(refs, dtype=np.int64),
            lat=np.array(lat, dtype=np.float64),
            lon=np.array(lon, dtype=np.float64),
            offsets=np.array(offsets, dtype=np.int64),
            oneway=np.array(oneway, dtype=bool),
            reverse=np.array(reverse, dtype=bool),
            speed_kph=np.array(speed, dtype=np.float64),
        ),
        time.perf_counter() - started,
    )


def haversine_m(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    """Vectorised great-circle distance, the same formula as :func:`geo.distance.haversine`."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dlat = p2 - p1
    dlon = np.radians(lon2 - lon1)
    h = np.sin(dlat / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlon / 2) ** 2
    metres: np.ndarray = 2.0 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.minimum(1.0, h)))
    return metres


@dataclass(slots=True)
class RawGraph:
    """The uncontracted directed graph, before connectivity filtering."""

    lat: np.ndarray  # float64 holding float32-representable values
    lon: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    metres: np.ndarray
    seconds: np.ndarray


def directed_edges(ways: RawWays, bounds: tuple[float, float, float, float]) -> RawGraph:
    """Way node-lists -> a directed edge list over the nodes inside ``bounds``.

    Only *consecutive* node pairs of a way become edges, and only when both ends are inside
    the box. Filtering nodes first and pairing what survived would join the two sides of
    every stretch of road that leaves the box and comes back, with a straight chord that
    exists on no map.
    """
    min_lat, min_lon, max_lat, max_lon = bounds
    inside = (
        np.isfinite(ways.lat)
        & (ways.lat >= min_lat)
        & (ways.lat <= max_lat)
        & (ways.lon >= min_lon)
        & (ways.lon <= max_lon)
    )

    way_of = np.repeat(np.arange(len(ways.oneway)), np.diff(ways.offsets))
    first = np.arange(len(ways.refs) - 1)
    pair_ok = (way_of[first] == way_of[first + 1]) & inside[first] & inside[first + 1]
    a, b = first[pair_ok], first[pair_ok] + 1
    pair_way = way_of[a]
    keep = ways.refs[a] != ways.refs[b]
    a, b, pair_way = a[keep], b[keep], pair_way[keep]

    # Renumber the OSM ids that appear in a surviving pair, 0..n-1.
    ids, inverse = np.unique(np.concatenate([ways.refs[a], ways.refs[b]]), return_inverse=True)
    ia, ib = inverse[: len(a)], inverse[len(a) :]
    lat = np.empty(len(ids))
    lon = np.empty(len(ids))
    # Round to the float32 the artifact will store *before* measuring anything, so every
    # length is the length between the coordinates the graph actually carries.
    lat[ia] = ways.lat[a].astype(np.float32)
    lon[ia] = ways.lon[a].astype(np.float32)
    lat[ib] = ways.lat[b].astype(np.float32)
    lon[ib] = ways.lon[b].astype(np.float32)

    metres = haversine_m(lat[ia], lon[ia], lat[ib], lon[ib])
    seconds = metres / (ways.speed_kph[pair_way] / 3.6)

    reverse = ways.reverse[pair_way]
    fwd_src = np.where(reverse, ib, ia)
    fwd_dst = np.where(reverse, ia, ib)
    two_way = ~ways.oneway[pair_way]
    src = np.concatenate([fwd_src, fwd_dst[two_way]])
    dst = np.concatenate([fwd_dst, fwd_src[two_way]])
    return RawGraph(
        lat=lat,
        lon=lon,
        src=src.astype(np.int64),
        dst=dst.astype(np.int64),
        metres=np.concatenate([metres, metres[two_way]]),
        seconds=np.concatenate([seconds, seconds[two_way]]),
    )


def _dedupe_sorted(graph: RawGraph) -> RawGraph:
    """Sort edges by (src, dst) and collapse duplicates.

    Two ways sharing consecutive nodes give two edges between the same pair of OSM nodes.
    Their length is identical (it is the straight segment between the same two points), so
    keeping one loses nothing; the faster of the two speeds is kept.
    """
    order = np.lexsort((graph.dst, graph.src))
    src, dst = graph.src[order], graph.dst[order]
    metres, seconds = graph.metres[order], graph.seconds[order]
    new = np.ones(len(src), dtype=bool)
    new[1:] = (src[1:] != src[:-1]) | (dst[1:] != dst[:-1])
    starts = np.flatnonzero(new)
    return RawGraph(
        lat=graph.lat,
        lon=graph.lon,
        src=src[starts],
        dst=dst[starts],
        metres=metres[starts],
        seconds=np.minimum.reduceat(seconds, starts) if len(starts) else seconds,
    )


def largest_strongly_connected(graph: RawGraph) -> tuple[RawGraph, int]:
    """Keep the largest *strongly* connected component, renumbered.

    Strongly, not weakly: a node you can drive into but not out of is a trap, and a dasher
    placed on one would sit there for the whole run while the failure looked like a matching
    bug rather than a graph one.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(graph.lat)
    adjacency = coo_matrix((np.ones(len(graph.src)), (graph.src, graph.dst)), shape=(n, n)).tocsr()
    count, labels = connected_components(adjacency, directed=True, connection="strong")
    keep = labels == int(np.argmax(np.bincount(labels)))
    renumber = -np.ones(n, dtype=np.int64)
    renumber[keep] = np.arange(int(keep.sum()))
    edge_ok = keep[graph.src] & keep[graph.dst]
    return (
        RawGraph(
            lat=graph.lat[keep],
            lon=graph.lon[keep],
            src=renumber[graph.src[edge_ok]],
            dst=renumber[graph.dst[edge_ok]],
            metres=graph.metres[edge_ok],
            seconds=graph.seconds[edge_ok],
        ),
        count,
    )


def shape_points(n: int, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Which nodes are mid-chain shape points rather than junctions.

    Expects deduplicated edges sorted by (src, dst). A shape point is a node a driver passes
    through without a choice: on a one-way chain, one way in from one neighbour and one way
    out to a different one; on a two-way chain, exactly two neighbours, each both in and out.
    Everything else — a fork, a dead end, the point where a one-way meets a two-way — is a
    junction and survives.
    """
    out_deg = np.bincount(src, minlength=n)
    in_deg = np.bincount(dst, minlength=n)

    def extremes(keys: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        order = np.argsort(keys, kind="stable")
        k, v = keys[order], values[order]
        lo = np.full(n, -1, dtype=np.int64)
        hi = np.full(n, -1, dtype=np.int64)
        if len(k):
            starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
            lo[k[starts]] = np.minimum.reduceat(v, starts)
            hi[k[starts]] = np.maximum.reduceat(v, starts)
        return lo, hi

    out_lo, out_hi = extremes(src, dst)
    in_lo, in_hi = extremes(dst, src)
    one_way_chain = (out_deg == 1) & (in_deg == 1) & (out_lo != in_lo)
    two_way_chain = (out_deg == 2) & (in_deg == 2) & (out_lo == in_lo) & (out_hi == in_hi)
    result: np.ndarray = one_way_chain | two_way_chain
    return result


@dataclass(slots=True)
class Contracted:
    junctions: np.ndarray  # raw node index of each junction, in junction order
    src: np.ndarray  # junction indices
    dst: np.ndarray
    metres: np.ndarray  # float64, exact sum of segment lengths
    seconds: np.ndarray
    chains: list[list[int]]  # raw node indices along each edge, endpoints included
    dropped_metres: float


def contract(graph: RawGraph) -> Contracted:
    """Collapse chains of shape points into single edges carrying their geometry."""
    n = len(graph.lat)
    src, dst = graph.src, graph.dst
    shape = shape_points(n, src, dst)
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.add.at(indptr, src + 1, 1)
    indptr = np.cumsum(indptr)

    # Python lists: this loop is a scalar walk, and list indexing is an order of magnitude
    # cheaper than numpy scalar indexing.
    ptr = indptr.tolist()
    nbr = dst.tolist()
    length = graph.metres.tolist()
    secs = graph.seconds.tolist()
    is_shape = shape.tolist()

    junctions = np.flatnonzero(~shape)
    renumber = -np.ones(n, dtype=np.int64)
    renumber[junctions] = np.arange(len(junctions))
    ren = renumber.tolist()

    out_src: list[int] = []
    out_dst: list[int] = []
    out_m: list[float] = []
    out_s: list[float] = []
    chains: list[list[int]] = []
    dropped = 0.0

    for j in junctions.tolist():
        for e in range(ptr[j], ptr[j + 1]):
            prev, node = j, nbr[e]
            total_m, total_s = length[e], secs[e]
            chain = [j, node]
            while is_shape[node]:
                # A shape point has exactly one way onward that is not back where we came
                # from (edges are deduplicated, so "exactly one" is literal).
                nxt = -1
                for f in range(ptr[node], ptr[node + 1]):
                    if nbr[f] != prev:
                        nxt = f
                        break
                if nxt < 0:
                    break
                total_m += length[nxt]
                total_s += secs[nxt]
                prev, node = node, nbr[nxt]
                chain.append(node)
                if node == j:
                    break
            if is_shape[node] or node == j:
                # A chain that returns to its own junction is a loop road — a cul-de-sac
                # circle, a turning loop. It can never lie on a shortest path, so routing is
                # unaffected; the length is reported so the drop is visible, not silent.
                dropped += total_m
                continue
            out_src.append(ren[j])
            out_dst.append(ren[node])
            out_m.append(total_m)
            out_s.append(total_s)
            chains.append(chain)

    return Contracted(
        junctions=junctions,
        src=np.array(out_src, dtype=np.int64),
        dst=np.array(out_dst, dtype=np.int64),
        metres=np.array(out_m, dtype=np.float64),
        seconds=np.array(out_s, dtype=np.float64),
        chains=chains,
        dropped_metres=dropped,
    )


#: Relative headroom added before rounding up. The straight-line bound is computed by
#: ``math`` and the edge lengths by ``numpy``; the two can disagree in the last bit, and
#: without headroom a weight could land a femtometre under the bound it must never undercut.
_ROUNDING_HEADROOM = 1e-9


def to_integer_weight(values: np.ndarray) -> np.ndarray:
    """Whole hundredths, rounded strictly up: never below the true value, never zero."""
    scaled = np.floor(values * (1.0 + _ROUNDING_HEADROOM) * WEIGHT_SCALE) + 1
    if scaled.max(initial=0) >= np.iinfo(np.uint32).max:
        raise ValueError("an edge is too long for a uint32 weight")
    return scaled.astype(np.uint32)


def build_graph(city: str, extracts: list[Path], out_path: Path) -> BuildStats:
    """Parse, filter, contract and write the graph artifact."""
    source = GRAPH_SOURCES[city]
    ways, parse_seconds = parse_extracts(extracts)
    started = time.perf_counter()

    raw = _dedupe_sorted(directed_edges(ways, source.bounds))
    raw_nodes, raw_edges = len(raw.lat), len(raw.src)
    raw, components = largest_strongly_connected(raw)
    raw = _dedupe_sorted(raw)
    contracted = contract(raw)

    order = np.lexsort((contracted.dst, contracted.src))
    csrc, cdst = contracted.src[order], contracted.dst[order]
    metres, seconds = contracted.metres[order], contracted.seconds[order]
    chains = [contracted.chains[i] for i in order]
    junctions = contracted.junctions
    indptr = np.zeros(len(junctions) + 1, dtype=np.int64)
    np.add.at(indptr, csrc + 1, 1)
    indptr = np.cumsum(indptr)

    geom_offsets = np.zeros(len(chains) + 1, dtype=np.int64)
    geom_offsets[1:] = np.cumsum([len(c) for c in chains])
    geom_nodes = (
        np.fromiter((v for c in chains for v in c), dtype=np.int64, count=int(geom_offsets[-1]))
        if chains
        else np.zeros(0, dtype=np.int64)
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    bounds = source.bounds
    np.savez_compressed(
        out_path,
        lat=raw.lat[junctions].astype(np.float32),
        lon=raw.lon[junctions].astype(np.float32),
        indptr=indptr.astype(np.int64),
        indices=cdst.astype(np.int32),
        weight_cm=to_integer_weight(metres),
        duration_cs=to_integer_weight(seconds),
        geom_lat=raw.lat[geom_nodes].astype(np.float32),
        geom_lon=raw.lon[geom_nodes].astype(np.float32),
        geom_offsets=geom_offsets,
        meta=np.array(
            [
                city,
                f"{bounds[0]},{bounds[1]},{bounds[2]},{bounds[3]}",
                " ".join(url for url, _ in source.extracts),
                " ".join(_sha256(path) for path in extracts),
                "ODbL; (c) OpenStreetMap contributors",
                str(FORMAT_VERSION),
            ]
        ),
    )

    return BuildStats(
        ways=len(ways.oneway),
        raw_nodes=raw_nodes,
        raw_edges=raw_edges,
        components=components,
        scc_nodes=len(raw.lat),
        junctions=len(junctions),
        edges=len(csrc),
        dropped_loop_metres=contracted.dropped_metres,
        total_metres=float(metres.sum()),
        parse_seconds=parse_seconds,
        build_seconds=time.perf_counter() - started,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def summarize(stats: BuildStats) -> dict[str, Any]:
    return {
        "ways": stats.ways,
        "raw_nodes": stats.raw_nodes,
        "junctions": stats.junctions,
        "edges": stats.edges,
        "contraction_ratio": stats.scc_nodes / max(stats.junctions, 1),
        "dropped_loop_km": stats.dropped_loop_metres / 1000.0,
        "total_km": stats.total_metres / 1000.0,
        "parse_seconds": stats.parse_seconds,
        "build_seconds": stats.build_seconds,
    }
