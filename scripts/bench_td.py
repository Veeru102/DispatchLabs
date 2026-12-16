#!/usr/bin/env python3
"""Benchmark time-dependent routing; regenerate docs/routing_td.md.

Usage: python scripts/bench_td.py [--profile full|quick] [--out-dir DIR] [--render-only]

The full profile needs the chicago_metro and il_in_wi graphs (with their turn restrictions
built) and, for the real-data parts, scripts/prepare_chicago_days.py.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

from dispatch_sim.benchmark.routing import report_td, td
from dispatch_sim.benchmark.routing.measure import environment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--profile", choices=sorted(td.PROFILES), default="full")
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    parser.add_argument("--render-only", action="store_true", help="re-render saved results")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    def log(line: str) -> None:
        if not args.quiet:
            print(line, flush=True)

    out = args.out_dir
    raw = out / "runs" / "td" / args.profile  # raw results, not committed
    if args.render_only:
        results = json.loads((raw / "results.json").read_text())
    else:
        started = time.perf_counter()
        results = td.run(args.profile, log)
        results["seconds"] = time.perf_counter() - started
        results["generated"] = date.today().isoformat()
        results["environment"] = environment()
        raw.mkdir(parents=True, exist_ok=True)
        (raw / "results.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    (out / "docs").mkdir(parents=True, exist_ok=True)
    (out / "docs" / "routing_td.md").write_text(report_td.render(results))
    log(f"wrote {out / 'docs' / 'routing_td.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
