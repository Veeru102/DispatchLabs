#!/usr/bin/env python3
"""Benchmark routing and dispatch under changing traffic; regenerate docs/routing_traffic.md.

Usage: python scripts/bench_traffic.py [--profile full|quick] [--out-dir DIR] [--render-only]

The full profile needs the chicago_metro and il_in_wi graphs, the RoutingKit bindings, and
(for the recorded-traffic runs) scripts/fetch_chicago_traffic.py --start 17:00 --hours 2.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

from dispatch_sim.benchmark.routing import report_traffic, traffic
from dispatch_sim.benchmark.routing.measure import environment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--profile", choices=sorted(traffic.PROFILES), default="full")
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    parser.add_argument("--render-only", action="store_true", help="re-render saved results")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    def log(line: str) -> None:
        if not args.quiet:
            print(line, flush=True)

    out = args.out_dir
    raw = out / "runs" / "traffic" / args.profile  # raw results, not committed
    if args.render_only:
        results = json.loads((raw / "results.json").read_text())
    else:
        started = time.perf_counter()
        results = traffic.run(args.profile, log)
        results["seconds"] = time.perf_counter() - started
        results["generated"] = date.today().isoformat()
        results["environment"] = environment()
        raw.mkdir(parents=True, exist_ok=True)
        (raw / "results.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    (out / "docs").mkdir(parents=True, exist_ok=True)
    (out / "docs" / "routing_traffic.md").write_text(report_traffic.render(results))
    log(f"wrote {out / 'docs' / 'routing_traffic.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
