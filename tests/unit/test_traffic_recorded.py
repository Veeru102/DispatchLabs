"""Recorded traffic: segment matching, speeds to multipliers, gap filling, file round trip."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from dispatch_sim.geo.road import RoadGraph
from dispatch_sim.traffic.recorded import (
    MPH,
    build_recording,
    load_recorded,
    match_segment,
    save_recording,
)

pytestmark = pytest.mark.skipif("madison" not in RoadGraph.available(), reason="no graph")

START = datetime(2023, 5, 16, 15, 0)


@pytest.fixture(scope="module")
def graph() -> RoadGraph:
    return RoadGraph.for_city("madison", metric="time")


def _segment(graph: RoadGraph) -> tuple[int, int]:
    """Two junctions a few arcs apart along a fairly straight route."""
    rng = np.random.default_rng(1)
    for _ in range(500):
        source = int(rng.integers(len(graph)))
        heads, offsets = graph.arc_heads(), graph.arc_offsets()
        node = source
        for _hop in range(4):
            out = heads[offsets[node] : offsets[node + 1]]
            if not len(out):
                break
            node = int(out[0])
        if node != source:
            match = match_segment(graph, "x", graph.location_of(source), graph.location_of(node))
            if match.accepted:
                return source, node
    raise AssertionError("no segment found")


def _row(graph: RoadGraph, sid: str, a: int, b: int, minute: int, mph: float) -> dict[str, Any]:
    start, end = graph.location_of(a), graph.location_of(b)
    return {
        "segment_id": sid,
        "time": f"2023-05-16T15:{minute:02d}:08.000",
        "speed": str(mph),
        "start_latitude": start.lat,
        "start_longitude": start.lon,
        "end_latitude": end.lat,
        "end_longitude": end.lon,
    }


def test_speeds_become_multipliers_with_gaps_filled(graph: RoadGraph, tmp_path: Path) -> None:
    a, b = _segment(graph)
    rows = [
        # Segment 1: no data in the first window, observed in the second, missing in the third.
        _row(graph, "1", a, b, 1, -1),
        _row(graph, "1", a, b, 11, 20.0),
        _row(graph, "1", a, b, 21, -1),
        # Segment 2: never observed.
        _row(graph, "2", b, a, 1, -1),
        # Segment 3: an endpoint far off the network.
        {**_row(graph, "3", a, b, 1, 10.0), "start_latitude": 0.0, "start_longitude": 0.0},
    ]
    arrays, report = build_recording(graph, rows, start=START, hours=0.5)
    match = match_segment(graph, "1", graph.location_of(a), graph.location_of(b))
    route_m = float(graph.lengths_cm[match.arcs].astype(np.int64).sum()) / 100
    free_s = float(graph.free_flow[match.arcs].astype(np.int64).sum()) / 100
    expected = route_m / (20.0 * MPH) / free_s
    group = arrays["group"]
    assert set(np.unique(group[match.arcs]).tolist()) == {1}
    # Carried back into the first window, observed in the second, carried forward after.
    assert arrays["factor"][:, 1] == pytest.approx([expected] * 3)
    assert report["segments_never_observed"] == 1
    assert report["match_outcomes"]["endpoint too far"] == 1
    assert report["cells_observed"] == 1 and report["cells_imputed"] == 2

    save_recording(tmp_path / "day.npz", graph, arrays, report)
    schedule = load_recorded("day", graph, directory=tmp_path)
    assert not schedule.simulated and "recorded" in schedule.label
    weights = schedule.weights(1, np.asarray(graph.free_flow))
    expected_cs = np.ceil(graph.free_flow[match.arcs].astype(np.float64) * expected)
    assert np.array_equal(weights[match.arcs], expected_cs.astype(np.uint32))
    untouched = group == 0
    assert np.array_equal(weights[untouched], graph.free_flow[untouched])


def test_a_recording_refuses_another_graph(graph: RoadGraph, tmp_path: Path) -> None:
    arrays, report = build_recording(graph, [], start=START, hours=0.5)
    save_recording(tmp_path / "day.npz", graph, arrays, report)
    with np.load(tmp_path / "day.npz") as blob:
        contents = {k: blob[k] for k in blob.files}
    contents["fingerprint"] = np.array("not this graph")
    np.savez(tmp_path / "other.npz", **contents)
    with pytest.raises(ValueError, match="different road graph"):
        load_recorded("other", graph, directory=tmp_path)


def test_a_profile_averages_only_the_days_a_segment_reported() -> None:
    from dispatch_sim.traffic.recorded import RecordedDays

    factor = np.array(
        [
            [[1.0, 2.0, 1.0]],  # day 0: segment 2 never reported (free flow)
            [[1.0, 4.0, 3.0]],
            [[1.0, 9.0, 9.0]],  # the day being replayed: must not leak into its profile
        ]
    )
    seen = np.array([[False, True, False], [False, True, True], [False, True, True]])
    days = RecordedDays(
        name="t",
        dates=["2023-04-04", "2023-04-11", "2023-04-18"],
        starts=np.zeros(1),
        group=np.array([0, 1, 2], dtype=np.int32),
        factor=factor,
        seen=seen,
        start_hour=15.0,
        report={"local_start": "15:00"},
    )
    profile = days.profile([0, 1])
    assert profile.factor.tolist() == [[1.0, 3.0, 3.0]]
    assert not profile.simulated and "2023-04-18" not in profile.label
    assert days.day(2).factor.tolist() == [[1.0, 9.0, 9.0]]
    assert days.profile([0]).factor.tolist() == [[1.0, 2.0, 1.0]]  # never seen: free flow
