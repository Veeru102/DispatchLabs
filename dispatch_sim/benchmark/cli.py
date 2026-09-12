"""`python scripts/run_benchmark.py` — reproduces the whole comparison from scratch."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from dispatch_sim.benchmark.report import write_report
from dispatch_sim.benchmark.suites import PROFILES, run_all


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dispatch-bench", description=__doc__)
    p.add_argument(
        "--profile",
        choices=sorted(PROFILES),
        default="full",
        help="'full' is the report; 'quick' is the same shape at small size (default: full)",
    )
    p.add_argument("--out", type=Path, default=Path("runs/benchmark"), help="raw results dir")
    p.add_argument(
        "--docs",
        type=Path,
        default=Path("docs/benchmark_results.md"),
        help="markdown write-up to generate",
    )
    p.add_argument("--workers", type=int, help="parallel worker processes (default: all cores)")
    p.add_argument("--serial", action="store_true", help="run everything on one core")
    p.add_argument("--no-plots", action="store_true", help="skip chart generation")
    p.add_argument("--quiet", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    profile = PROFILES[args.profile]

    if not args.quiet:
        print(f"running the {profile.name} benchmark profile...", flush=True)
    started = time.perf_counter()
    results = run_all(profile, workers=args.workers, parallel=not args.serial)
    facts = write_report(results, docs_path=args.docs, runs_dir=args.out, plots=not args.no_plots)

    if not args.quiet:
        elapsed = time.perf_counter() - started
        print(f"{results.total_runs} runs in {elapsed:.1f}s")
        lookup = facts["lookup"]
        if lookup["largest_pool"]:
            print(
                f"  lookup    : {lookup['largest_speedup']:.0f}x faster at "
                f"{lookup['largest_pool']:,} dashers"
            )
        for group, comparisons in facts["strategies"].items():
            deadhead = comparisons["optimal_vs_greedy_deadhead"]
            trips = comparisons["batching_vs_optimal_trips"]
            print(
                f"  {group:<9} : optimal assignment {deadhead.improvement_percent:+.1f}% "
                f"deadhead, batching {trips.improvement_percent:+.1f}% trips/order"
            )
        print(f"wrote     : {args.docs}")
        print(f"            {args.out}/results.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
