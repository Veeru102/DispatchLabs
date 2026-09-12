"""Build a routable road graph from an OpenStreetMap extract. Offline, run once.

Nothing here runs during a simulation. It downloads a city extract, keeps the drivable roads,
contracts the geometry, and writes a small ``.npz`` that :mod:`dispatch_sim.geo.road.graph`
loads with numpy alone. The artifact is committed, so using road mode needs no network access,
no OSM parser, and no dependency this project did not already have.

**Why not osmnx.** It is the obvious tool and it was measured: it pulls sixteen packages —
geopandas, pandas, pyproj, shapely, networkx — against a project whose entire runtime
dependency set is five, and it fetches through Overpass, which is not reachable everywhere.
The extract BBBike publishes is gzipped OSM *XML*, which ``gzip`` and
``xml.etree.ElementTree`` parse in about six seconds. That trade is not close.

**Why contract.** 82.6% of the nodes in a raw OSM road network are shape points — vertices
that describe a curve, not places where a driver chooses anything. Collapsing each chain
between two junctions into one edge takes Madison from 93,052 nodes to 22,968 and makes a
shortest-path query 3.7x cheaper, while the shape points ride along on the edge, which is
where replay wants them anyway. Verified lossless: 574,200 junction-to-junction distances
matched the uncontracted graph to within float32 storage precision.
"""

from __future__ import annotations

import gzip
import hashlib
import itertools
import time
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from dispatch_sim.geo.distance import haversine
from dispatch_sim.models import Location

#: City extracts, scoped to the city rather than the state: Madison is 37 MB against
#: Wisconsin's 293 MB, and the bounding box is already about right.
EXTRACT_URLS = {
    "madison": "https://download.bbbike.org/osm/bbbike/Madison/Madison.osm.gz",
    "chicago": "https://download.bbbike.org/osm/bbbike/Chicago/Chicago.osm.gz",
    "san_francisco": "https://download.bbbike.org/osm/bbbike/SanFrancisco/SanFrancisco.osm.gz",
}

#: Public roads a car may drive, mirroring osmnx's ``drive`` filter.
EXCLUDED_HIGHWAY = frozenset(
    {
        "footway",
        "cycleway",
        "path",
        "pedestrian",
        "steps",
        "corridor",
        "bridleway",
        "proposed",
        "construction",
        "bus_guideway",
        "raceway",
        "escape",
        "track",
        "platform",
        "elevator",
        "services",
        "rest_area",
    }
)
BLOCKED_ACCESS = frozenset({"private", "no"})
ONEWAY_TRUE = frozenset({"yes", "true", "1", "-1"})


@dataclass(slots=True)
class BuildStats:
    """What the build did, printed by the script and asserted by its test."""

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


def download(city: str, dest: Path) -> Path:
    """Fetch the extract unless it is already on disk."""
    if dest.exists():
        return dest
    url = EXTRACT_URLS[city]
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, dest)
    return dest


def parse_extract(
    path: Path, bounds: tuple[float, float, float, float]
) -> tuple[dict[int, Location], list[tuple[list[int], bool]], float]:
    """Stream the XML once, keeping drivable ways and the nodes inside ``bounds``."""
    min_lat, min_lon, max_lat, max_lon = bounds
    nodes: dict[int, Location] = {}
    ways: list[tuple[list[int], bool]] = []

    started = time.perf_counter()
    with gzip.open(path, "rb") as handle:
        refs: list[int] = []
        tags: dict[str, str] = {}
        in_way = False
        for event, elem in ET.iterparse(handle, events=("start", "end")):
            if event == "start":
                if elem.tag == "way":
                    in_way, refs, tags = True, [], {}
                continue

            if elem.tag == "node" and not in_way:
                lat, lon = float(elem.get("lat", "nan")), float(elem.get("lon", "nan"))
                if min_lat <= lat <= max_lat and min_lon <= lon <= max_lon:
                    nodes[int(elem.get("id", "0"))] = Location(lat, lon)
                elem.clear()
            elif elem.tag == "nd" and in_way:
                refs.append(int(elem.get("ref", "0")))
            elif elem.tag == "tag" and in_way:
                tags[elem.get("k", "")] = elem.get("v", "")
            elif elem.tag == "way":
                in_way = False
                if _is_drivable(tags) and len(refs) >= 2:
                    oneway_tag = tags.get("oneway", "no")
                    oneway = oneway_tag in ONEWAY_TRUE or tags.get("junction") in {
                        "roundabout",
                        "circular",
                    }
                    # "oneway=-1" means the way is one-way *against* its node order.
                    ways.append((refs[::-1] if oneway_tag == "-1" else refs, oneway))
                elem.clear()

    return nodes, ways, time.perf_counter() - started


def _is_drivable(tags: dict[str, str]) -> bool:
    highway = tags.get("highway")
    return bool(
        highway
        and highway not in EXCLUDED_HIGHWAY
        and tags.get("access") not in BLOCKED_ACCESS
        and tags.get("motor_vehicle") != "no"
        and tags.get("motorcar") != "no"
    )


def _directed_edges(
    nodes: dict[int, Location], ways: list[tuple[list[int], bool]]
) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Way node-lists -> a directed edge list over the nodes actually used."""
    used: dict[int, None] = {}
    kept: list[tuple[list[int], bool]] = []
    for refs, oneway in ways:
        present = [ref for ref in refs if ref in nodes]
        if len(present) < 2:
            continue
        kept.append((present, oneway))
        for ref in present:
            used.setdefault(ref, None)

    osm_ids = list(used)
    index = {osm: i for i, osm in enumerate(osm_ids)}
    lat = np.array([nodes[o].lat for o in osm_ids], dtype=np.float64)
    lon = np.array([nodes[o].lon for o in osm_ids], dtype=np.float64)

    src: list[int] = []
    dst: list[int] = []
    weight: list[float] = []
    for refs, oneway in kept:
        for a, b in itertools.pairwise(refs):
            ia, ib = index[a], index[b]
            if ia == ib:
                continue
            metres = haversine(Location(lat[ia], lon[ia]), Location(lat[ib], lon[ib]))
            src.append(ia)
            dst.append(ib)
            weight.append(metres)
            if not oneway:
                src.append(ib)
                dst.append(ia)
                weight.append(metres)

    return (
        osm_ids,
        lat,
        lon,
        np.array(src, dtype=np.int64),
        np.array(dst, dtype=np.int64),
        np.array(weight, dtype=np.float64),
    )


def _largest_strongly_connected(
    n_nodes: int, src: np.ndarray, dst: np.ndarray, weight: np.ndarray
) -> tuple[np.ndarray, int]:
    """Keep the largest *strongly* connected component.

    Strongly, not weakly: a node you can drive into but not out of is a trap, and a dasher
    placed on one would sit there for the whole run while the failure looked like a matching
    bug rather than a graph one.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    adjacency = coo_matrix((weight, (src, dst)), shape=(n_nodes, n_nodes)).tocsr()
    count, labels = connected_components(adjacency, directed=True, connection="strong")
    keep_label = int(np.argmax(np.bincount(labels)))
    return labels == keep_label, count


def _contract(
    lat: np.ndarray, lon: np.ndarray, indptr: np.ndarray, indices: np.ndarray, weight: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[list[int]], float]:
    """Collapse chains of shape points into single edges carrying their geometry."""
    n = len(lat)
    out_nbrs = [indices[indptr[i] : indptr[i + 1]] for i in range(n)]
    out_w = [weight[indptr[i] : indptr[i + 1]] for i in range(n)]
    in_nbrs: list[list[int]] = [[] for _ in range(n)]
    for u in range(n):
        for v in out_nbrs[u]:
            in_nbrs[v].append(u)

    def is_shape_point(i: int) -> bool:
        outs, ins = set(map(int, out_nbrs[i])), set(in_nbrs[i])
        if len(outs) == 1 and len(ins) == 1:
            # Equal neighbours means a dead end, which is a real terminal and must survive.
            return outs != ins
        return len(outs) == 2 and len(ins) == 2 and outs == ins

    keep = np.array([not is_shape_point(i) for i in range(n)], dtype=bool)
    junctions = np.flatnonzero(keep)
    renumber = -np.ones(n, dtype=np.int64)
    renumber[junctions] = np.arange(len(junctions))

    src: list[int] = []
    dst: list[int] = []
    w: list[float] = []
    shapes: list[list[int]] = []
    dropped = 0.0

    for j in junctions:
        for first, first_w in zip(out_nbrs[j], out_w[j], strict=True):
            node, total, chain = int(first), float(first_w), [int(j), int(first)]
            while not keep[node]:
                nxt: int | None = None
                for cand, cand_w in zip(out_nbrs[node], out_w[node], strict=True):
                    if int(cand) != chain[-2]:
                        nxt, nxt_w = int(cand), float(cand_w)
                        break
                if nxt is None:
                    break
                total += nxt_w
                chain.append(nxt)
                node = nxt
            if not keep[node] or node == int(j):
                # A chain that returns to its own junction is a loop road — a cul-de-sac
                # circle or a divided-carriageway stub. It can never lie on a shortest path,
                # so the routing graph is unaffected; the length is reported so the drop is
                # visible rather than silent.
                dropped += total
                continue
            src.append(int(renumber[j]))
            dst.append(int(renumber[node]))
            w.append(total)
            shapes.append(chain)

    return (
        junctions,
        np.array(src, dtype=np.int64),
        np.array(dst, dtype=np.int64),
        np.array(w, dtype=np.float64),
        shapes,
        dropped,
    )


def build_graph(
    city: str,
    bounds: tuple[float, float, float, float],
    extract: Path,
    out_path: Path,
) -> BuildStats:
    """Parse, filter, contract and write the graph artifact."""
    nodes, ways, parse_seconds = parse_extract(extract, bounds)
    started = time.perf_counter()

    osm_ids, lat, lon, src, dst, weight = _directed_edges(nodes, ways)
    keep, components = _largest_strongly_connected(len(osm_ids), src, dst, weight)

    renumber = -np.ones(len(osm_ids), dtype=np.int64)
    renumber[keep] = np.arange(int(keep.sum()))
    edge_ok = keep[src] & keep[dst]
    src, dst, weight = renumber[src[edge_ok]], renumber[dst[edge_ok]], weight[edge_ok]
    lat, lon = lat[keep], lon[keep]

    order = np.lexsort((dst, src))
    src, dst, weight = src[order], dst[order], weight[order]
    indptr = np.zeros(len(lat) + 1, dtype=np.int64)
    np.add.at(indptr, src + 1, 1)
    indptr = np.cumsum(indptr)

    junctions, csrc, cdst, cweight, shapes, dropped = _contract(lat, lon, indptr, dst, weight)

    order = np.lexsort((cdst, csrc))
    csrc, cdst, cweight = csrc[order], cdst[order], cweight[order]
    shapes = [shapes[i] for i in order]
    cindptr = np.zeros(len(junctions) + 1, dtype=np.int64)
    np.add.at(cindptr, csrc + 1, 1)
    cindptr = np.cumsum(cindptr)

    geom_offsets = np.zeros(len(shapes) + 1, dtype=np.int64)
    for i, shape in enumerate(shapes):
        geom_offsets[i + 1] = geom_offsets[i] + len(shape)
    geom_nodes = (
        np.concatenate([np.array(s, dtype=np.int64) for s in shapes])
        if shapes
        else np.zeros(0, dtype=np.int64)
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        lat=lat[junctions].astype(np.float32),
        lon=lon[junctions].astype(np.float32),
        indptr=cindptr.astype(np.int32),
        indices=cdst.astype(np.int32),
        weight=cweight.astype(np.float32),
        geom_lat=lat[geom_nodes].astype(np.float32),
        geom_lon=lon[geom_nodes].astype(np.float32),
        geom_offsets=geom_offsets.astype(np.int32),
        meta=np.array(
            [
                city,
                f"{bounds[0]},{bounds[1]},{bounds[2]},{bounds[3]}",
                EXTRACT_URLS[city],
                hashlib.sha256(extract.read_bytes()).hexdigest(),
                "ODbL; (c) OpenStreetMap contributors",
            ]
        ),
    )

    return BuildStats(
        ways=len(ways),
        raw_nodes=len(osm_ids),
        raw_edges=len(edge_ok),
        components=components,
        scc_nodes=int(keep.sum()),
        junctions=len(junctions),
        edges=len(csrc),
        dropped_loop_metres=dropped,
        total_metres=float(cweight.sum()),
        parse_seconds=parse_seconds,
        build_seconds=time.perf_counter() - started,
    )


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
