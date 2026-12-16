"""Recorded traffic: real segment speeds replayed as a :class:`TrafficSchedule`.

The source is the City of Chicago's *Chicago Traffic Tracker - Historical Congestion
Estimates by Segment* (Socrata dataset ``sxs8-h27x``): an estimated speed for each of about
1,050 directional arterial segments, every ten minutes. What it is, and is not:

* **Real, but narrow.** Speeds are estimated from CTA bus GPS traces, on City arterials
  only. Expressways, local streets and the suburbs have no data and stay at free flow; bus
  speeds also read slower than general traffic. A recorded run is a replay of measured
  arterial conditions on one day, not a full picture of the city.
* **Gaps are filled, and counted.** A segment with no buses in a window reports ``-1``. Its
  last observed speed carries forward (or, before the first, the first carries back); a
  segment never observed that day stays at free flow. The share of imputed cells is reported.

Each segment is matched to the road graph by snapping its two endpoints to junctions and
taking the shortest route by length between them. A match is kept only if both snaps land
within ``MAX_SNAP_M`` and the route is no longer than ``MAX_DETOUR`` times the straight line
plus ``DETOUR_SLACK_M``; the rest are dropped and counted. The arcs of a kept match share
one multiplier per epoch, ``observed time / free-flow time`` over the whole matched route,
so the segment as a whole takes exactly its observed time, clamped to ``FACTOR_RANGE``.

The prepared file (``data/traffic/<name>.npz``) holds arc ids, so it records the topology of
the graph it was made for and refuses any other.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from dispatch_sim.geo.distance import haversine
from dispatch_sim.models import Location
from dispatch_sim.traffic.schedule import DEFAULT_EPOCH_SECONDS, TrafficSchedule

if TYPE_CHECKING:
    from dispatch_sim.geo.road import RoadGraph

SOURCE = {
    "publisher": "City of Chicago",
    "dataset": "Chicago Traffic Tracker - Historical Congestion Estimates by Segment",
    "id": "sxs8-h27x",
    "url": "https://data.cityofchicago.org/d/sxs8-h27x",
    "terms": "City of Chicago Data Portal terms of use",
    "method": "speeds estimated from CTA bus GPS; City arterials only",
}

MAX_SNAP_M = 100.0
MAX_DETOUR = 1.3
DETOUR_SLACK_M = 100.0
FACTOR_RANGE = (0.5, 10.0)
MPH = 0.44704  # metres per second
#: Speeds outside this range (mph) are treated as missing rather than believed.
VALID_MPH = (0.5, 90.0)


@dataclass(frozen=True, slots=True)
class SegmentMatch:
    segment_id: str
    arcs: np.ndarray
    straight_m: float
    route_m: float
    snap_m: float
    accepted: bool
    reason: str


def match_segment(
    graph: RoadGraph, segment_id: str, start: Location, end: Location
) -> SegmentMatch:
    """Map one directional segment onto the graph's arcs (see the module docstring)."""
    source, target = graph.node_for(start), graph.node_for(end)
    snap = max(
        haversine(start, graph.location_of(source)), haversine(end, graph.location_of(target))
    )
    straight = haversine(start, end)
    empty = np.empty(0, dtype=np.int64)
    if snap > MAX_SNAP_M:
        return SegmentMatch(segment_id, empty, straight, 0.0, snap, False, "endpoint too far")
    if source == target:
        return SegmentMatch(segment_id, empty, straight, 0.0, snap, False, "endpoints coincide")
    budget = MAX_DETOUR * straight + DETOUR_SLACK_M
    lengths = _length_matrix(graph)
    dist, pred = dijkstra(
        lengths, directed=True, indices=source, return_predecessors=True, limit=budget * 100
    )
    if not np.isfinite(dist[target]):
        return SegmentMatch(segment_id, empty, straight, 0.0, snap, False, "no route in budget")
    nodes = [target]
    while nodes[-1] != source:
        nodes.append(int(pred[nodes[-1]]))
    arcs = graph.edges_along(np.asarray(nodes[::-1], dtype=np.int64))
    route = float(dist[target]) / 100.0
    return SegmentMatch(segment_id, arcs, straight, route, snap, True, "matched")


def _length_matrix(graph: RoadGraph) -> csr_matrix:
    cached = getattr(graph, "_length_csr", None)
    if cached is None:
        cached = csr_matrix(
            (graph.lengths_cm.astype(np.float64), graph.arc_heads(), graph.arc_offsets()),
            shape=(len(graph), len(graph)),
        )
        graph._length_csr = cached  # type: ignore[attr-defined]
    return cached


def build_recording(
    graph: RoadGraph,
    rows: list[dict[str, Any]],
    *,
    start: datetime,
    hours: float,
    epoch_s: float = DEFAULT_EPOCH_SECONDS,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Arrays for a recorded schedule from raw dataset rows, and a report of how they were
    made. ``start`` is local (Chicago) time, which is what the dataset's ``time`` field is."""
    epochs = round(hours * 3600 / epoch_s)
    segments: dict[str, dict[str, Any]] = {}
    speeds: dict[str, dict[int, float]] = defaultdict(dict)
    for row in rows:
        sid = str(row["segment_id"])
        when = datetime.fromisoformat(str(row["time"]).split(".")[0])
        epoch = int((when - start).total_seconds() // epoch_s)
        if not 0 <= epoch < epochs:
            continue
        if sid not in segments:
            segments[sid] = {
                "start": Location(float(row["start_latitude"]), float(row["start_longitude"])),
                "end": Location(float(row["end_latitude"]), float(row["end_longitude"])),
                "name": f"{row.get('street', '?')} {row.get('direction', '')}".strip(),
            }
        mph = float(row["speed"])
        if VALID_MPH[0] <= mph <= VALID_MPH[1]:
            # Several reports can fall in one window; keep the latest-listed deterministically.
            speeds[sid][epoch] = mph

    order = sorted(segments, key=lambda s: (int(s) if s.isdigit() else 0, s))
    group = np.zeros(len(graph.lengths_cm), dtype=np.int32)
    free_flow = graph.free_flow.astype(np.int64)
    factor = np.ones((epochs, len(order) + 1))
    reasons: dict[str, int] = defaultdict(int)
    matched = observed_cells = imputed_cells = never_observed = overlapping = 0
    for g, sid in enumerate(order, start=1):
        info = segments[sid]
        match = match_segment(graph, sid, info["start"], info["end"])
        reasons[match.reason] += 1
        if not match.accepted:
            continue
        # An arc two segments both cover keeps the first (lowest id): deterministic, and
        # overlaps are rare and counted.
        arcs = match.arcs[group[match.arcs] == 0]
        overlapping += len(match.arcs) - len(arcs)
        if not len(arcs):
            reasons["already covered"] += 1
            continue
        matched += 1
        group[arcs] = g
        route_m = float(graph.lengths_cm[arcs].astype(np.int64).sum()) / 100.0
        free_s = float(free_flow[arcs].sum()) / 100.0
        series = speeds.get(sid, {})
        if not series:
            never_observed += 1
            continue
        known = sorted(series)
        for e in range(epochs):
            if e in series:
                mph = series[e]
                observed_cells += 1
            else:
                earlier = [k for k in known if k < e]
                mph = series[earlier[-1]] if earlier else series[known[0]]
                imputed_cells += 1
            observed_s = route_m / (mph * MPH)
            factor[e, g] = float(np.clip(observed_s / free_s, *FACTOR_RANGE))
    covered = int((group > 0).sum())
    report = {
        **SOURCE,
        "date": start.date().isoformat(),
        "local_start": start.isoformat(timespec="minutes"),
        "hours": hours,
        "segments_seen": len(order),
        "segments_matched": matched,
        "segments_never_observed": never_observed,
        "match_outcomes": dict(sorted(reasons.items())),
        "arcs_covered": covered,
        "arcs_covered_share": covered / len(group),
        "arcs_shared_by_overlapping_segments": overlapping,
        "cells_observed": observed_cells,
        "cells_imputed": imputed_cells,
        "imputed_share": imputed_cells / max(1, observed_cells + imputed_cells),
    }
    arrays: dict[str, np.ndarray] = {
        "starts": np.arange(epochs, dtype=np.float64) * epoch_s,
        "group": group,
        "factor": factor,
        "start_hour": np.array(start.hour + start.minute / 60.0),
    }
    return arrays, report


# -- files -----------------------------------------------------------------------------------


def recordings_dir() -> Path:
    from dispatch_sim.geo.road import DATA_DIR

    return Path(DATA_DIR) / "traffic"


def save_recording(
    path: Path, graph: RoadGraph, arrays: dict[str, np.ndarray], report: dict[str, Any]
) -> None:
    from dispatch_sim.geo.road import native

    path.parent.mkdir(parents=True, exist_ok=True)
    fingerprint = native.topology_fingerprint(graph.arc_offsets(), graph.arc_heads())
    contents: dict[str, Any] = {
        **arrays,
        "report": np.array(json.dumps(report, sort_keys=True)),
        "fingerprint": np.array(fingerprint),
    }
    np.savez_compressed(path, **contents)


def load_recorded(name: str, graph: RoadGraph, directory: Path | None = None) -> TrafficSchedule:
    """The prepared recording ``name`` as a schedule over ``graph``."""
    from dispatch_sim.geo.road import native

    path = (directory or recordings_dir()) / f"{name}.npz"
    if not path.is_file():
        raise FileNotFoundError(
            f"no recorded traffic {name!r} at {path}; prepare it with "
            "scripts/fetch_chicago_traffic.py"
        )
    with np.load(path, allow_pickle=False) as blob:
        fingerprint = native.topology_fingerprint(graph.arc_offsets(), graph.arc_heads())
        if str(blob["fingerprint"]) != fingerprint:
            raise ValueError(f"{path} was prepared for a different road graph")
        report = json.loads(str(blob["report"]))
        starts, group, factor = blob["starts"], blob["group"], blob["factor"]
        start_hour = float(blob["start_hour"])
    empty = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64))
    return TrafficSchedule(
        label=(
            f"recorded: {SOURCE['publisher']} traffic tracker, {report['local_start']} "
            f"(bus GPS, arterials only)"
        ),
        simulated=False,
        starts=starts,
        group=group,
        factor=factor,
        overrides=tuple(empty for _ in range(len(starts))),
        start_hour=start_hour,
        info={"source": "recorded", "recording": name, **report},
    )
