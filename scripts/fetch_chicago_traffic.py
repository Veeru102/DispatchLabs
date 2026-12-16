"""Prepare a recorded traffic schedule from the City of Chicago's historical segment speeds.

    python scripts/fetch_chicago_traffic.py --date 2023-05-16 --start 15:00 --hours 5

Downloads one stretch of the *Chicago Traffic Tracker - Historical Congestion Estimates by
Segment* dataset (``sxs8-h27x``) from the City's open data portal, caches the raw rows in
``.traffic-cache/``, matches the segments onto a road graph (``chicago_metro`` by default) and
writes ``data/traffic/chicago_<date>_<start>.npz``. Scenarios then name that file with
``traffic: {source: recorded, recording: chicago_2023-05-16_1500}``.

What the data is (bus-GPS speeds on City arterials only) and how gaps are filled is
described in :mod:`dispatch_sim.traffic.recorded`; the match report printed here says how
much of it reached the graph.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from dispatch_sim.geo.road import RoadGraph
from dispatch_sim.traffic.recorded import (
    SOURCE,
    build_recording,
    recordings_dir,
    save_recording,
)

ENDPOINT = f"https://data.cityofchicago.org/resource/{SOURCE['id']}.json"
CACHE = Path(".traffic-cache")
PAGE = 50_000
#: A generic client name: the portal asks clients to identify themselves, not their users.
USER_AGENT = "dispatch-sim-research"


def fetch(start: datetime, end: datetime) -> list[dict[str, Any]]:
    """Every row with ``start <= time < end`` (local time), cached after the first call."""
    CACHE.mkdir(exist_ok=True)
    cached = CACHE / f"{SOURCE['id']}_{start:%Y%m%dT%H%M}_{end:%Y%m%dT%H%M}.json"
    if cached.is_file():
        rows: list[dict[str, Any]] = json.loads(cached.read_text())
        return rows
    rows = []
    while True:
        query = {
            "$where": f"time >= '{start:%Y-%m-%dT%H:%M:%S}' AND time < '{end:%Y-%m-%dT%H:%M:%S}'",
            "$order": "time, segment_id",
            "$limit": str(PAGE),
            "$offset": str(len(rows)),
        }
        url = f"{ENDPOINT}?{urllib.parse.urlencode(query)}"
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=120) as response:
            page = json.loads(response.read())
        rows.extend(page)
        print(f"  fetched {len(rows):,} rows", file=sys.stderr)
        if len(page) < PAGE:
            break
    cached.write_text(json.dumps(rows))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", default="2023-05-16", help="local date, YYYY-MM-DD")
    parser.add_argument("--start", default="15:00", help="local start time, HH:MM")
    parser.add_argument("--hours", type=float, default=5.0)
    parser.add_argument("--city", default="chicago_metro", help="road graph to match onto")
    args = parser.parse_args(argv)

    start = datetime.fromisoformat(f"{args.date}T{args.start}")
    end = start + timedelta(hours=args.hours)
    print(f"fetching {SOURCE['dataset']} for {start} to {end} (local)", file=sys.stderr)
    rows = fetch(start, end)
    graph = RoadGraph.for_city(args.city, metric="time")
    arrays, report = build_recording(graph, rows, start=start, hours=args.hours)
    name = f"chicago_{start:%Y-%m-%d_%H%M}"
    path = recordings_dir() / f"{name}.npz"
    save_recording(path, graph, arrays, {**report, "graph": args.city, "rows": len(rows)})
    print(json.dumps(report, indent=1))
    print(f"wrote {path}  (recording: {name})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
