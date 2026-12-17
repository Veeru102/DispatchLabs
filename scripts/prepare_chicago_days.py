"""Prepare several days of the same window of City of Chicago segment speeds, matched once.

    python scripts/prepare_chicago_days.py --first 2023-04-04 --weeks 12 --start 15:00 --hours 4

Fetches the window on ``--weeks`` consecutive same weekdays (cached in ``.traffic-cache/``,
see scripts/fetch_chicago_traffic.py), matches the union of their segments onto the graph
once, and writes ``data/traffic/chicago_<weekday>s_<start>.npz``: what time-dependent
forecasts are built from (a profile of some days) and tested on (the others).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fetch_chicago_traffic import fetch

from dispatch_sim.geo.road import RoadGraph
from dispatch_sim.traffic.recorded import build_days, recordings_dir, save_recording


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--first", default="2023-04-04", help="first local date, YYYY-MM-DD")
    parser.add_argument("--weeks", type=int, default=12)
    parser.add_argument("--start", default="15:00", help="local start time, HH:MM")
    parser.add_argument("--hours", type=float, default=4.0)
    parser.add_argument("--city", default="chicago_metro")
    args = parser.parse_args(argv)

    first = datetime.fromisoformat(f"{args.first}T{args.start}")
    days = []
    for week in range(args.weeks):
        start = first + timedelta(days=7 * week)
        rows = fetch(start, start + timedelta(hours=args.hours))
        print(f"{start.date()}: {len(rows):,} rows", file=sys.stderr)
        days.append((start, rows))
    graph = RoadGraph.for_city(args.city, metric="time")
    arrays, report = build_days(graph, days, hours=args.hours)
    name = f"chicago_{first:%A}s_{first:%H%M}".lower()
    path = recordings_dir() / f"{name}.npz"
    save_recording(path, graph, arrays, {**report, "graph": args.city})
    print(json.dumps({k: v for k, v in report.items() if k != "days"}, indent=1))
    print(f"wrote {path}  (recorded days: {name})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
