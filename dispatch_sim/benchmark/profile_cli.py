"""``python scripts/profile_engine.py`` — measure, then write the report."""

from __future__ import annotations

import argparse
from pathlib import Path

from dispatch_sim.benchmark.profile_report import DATA_PATH, DOC_PATH, write_report
from dispatch_sim.benchmark.profiling import DEFAULT_SPECS, profile_all, profile_run

#: A cheap subset for tests and quick iteration. Same shape, small enough to run in seconds.
QUICK_SPECS = DEFAULT_SPECS[:1] + DEFAULT_SPECS[4:5]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="profile-engine", description=__doc__)
    p.add_argument("--quick", action="store_true", help="two small scenarios instead of six")
    p.add_argument("--docs", type=Path, default=DOC_PATH, help="where to write the report")
    p.add_argument("--out", type=Path, default=DATA_PATH, help="where to write the raw data")
    p.add_argument("--quiet", action="store_true", help="suppress the summary printout")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    specs = QUICK_SPECS if args.quick else DEFAULT_SPECS

    results = []
    for spec in specs:
        if not args.quiet:
            print(f"profiling {spec.label} ...", flush=True)
        results.append(profile_run(spec))

    write_report(results, doc_path=args.docs, data_path=args.out)

    if not args.quiet:
        print()
        for result in results:
            top = sorted(result.shares().items(), key=lambda kv: -kv[1])[:3]
            summary = ", ".join(f"{name} {share * 100:.0f}%" for name, share in top)
            print(f"{result.spec.label:28s} {result.wall_seconds:6.3f}s   {summary}")
        print(f"\nwrote {args.docs}")
    return 0


__all__ = ["build_parser", "main", "profile_all"]
