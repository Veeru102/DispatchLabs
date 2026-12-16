#!/usr/bin/env python3
"""Benchmark whole dispatch runs and regenerate docs/routing_dispatch.md.

Usage: python scripts/bench_dispatch.py [--profile full|quick] [--out-dir DIR]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

from dispatch_sim.benchmark.routing import dispatch, report_dispatch
from dispatch_sim.benchmark.routing.measure import environment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--profile", choices=sorted(dispatch.PROFILES), default="full")
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    def log(line: str) -> None:
        if not args.quiet:
            print(line, flush=True)

    started = time.perf_counter()
    results = dispatch.run(args.profile, log)
    results["seconds"] = time.perf_counter() - started
    results["generated"] = date.today().isoformat()
    results["environment"] = environment()
    out = args.out_dir
    raw = out / "runs" / "dispatch" / args.profile  # raw results, not committed
    raw.mkdir(parents=True, exist_ok=True)
    (out / "docs").mkdir(parents=True, exist_ok=True)
    (raw / "results.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    (out / "docs" / "routing_dispatch.md").write_text(report_dispatch.render(results))
    log(f"wrote {out / 'docs' / 'routing_dispatch.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
