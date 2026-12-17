#!/usr/bin/env python3
"""Benchmark concurrent routing; regenerate docs/routing_concurrency.md.

Usage: python scripts/bench_concurrency.py [--profile full|quick] [--out-dir DIR]
       [--render-only] [--skip-serving]

The full profile needs the chicago_metro and il_in_wi graphs (with their turn restrictions
built) and the web extra (FastAPI, uvicorn) for the end-to-end part.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

from dispatch_sim.benchmark.routing import concurrency, report_concurrency, serving
from dispatch_sim.benchmark.routing.measure import environment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--profile", choices=sorted(concurrency.PROFILES), default="full")
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    parser.add_argument("--render-only", action="store_true", help="re-render saved results")
    parser.add_argument("--skip-serving", action="store_true", help="native benchmark only")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    def log(line: str) -> None:
        if not args.quiet:
            print(line, flush=True)

    out = args.out_dir
    raw = out / "runs" / "concurrency" / args.profile  # raw results, not committed
    if args.render_only:
        results = json.loads((raw / "results.json").read_text())
    else:
        started = time.perf_counter()
        results = {"profile": args.profile, "native": concurrency.run(args.profile, log)}
        if not args.skip_serving:
            results["serving"] = serving.run(args.profile, log)
        results["seconds"] = time.perf_counter() - started
        results["generated"] = date.today().isoformat()
        results["environment"] = environment()
        raw.mkdir(parents=True, exist_ok=True)
        (raw / "results.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    (out / "docs").mkdir(parents=True, exist_ok=True)
    (out / "docs" / "routing_concurrency.md").write_text(report_concurrency.render(results))
    log(f"wrote {out / 'docs' / 'routing_concurrency.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
