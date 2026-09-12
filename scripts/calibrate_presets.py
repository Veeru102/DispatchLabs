"""Measure the load curve and regenerate docs/presets.md."""

from __future__ import annotations

import argparse
from pathlib import Path

from dispatch_sim.benchmark.presets_report import (
    SWEEP_SEEDS,
    measure_curve,
    write_report,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("docs/presets.md"))
    parser.add_argument("--serial", action="store_true")
    args = parser.parse_args()
    points = measure_curve(parallel=not args.serial)
    for p in points:
        print(
            f"{p.rate:5g}/min  util {p.utilization.mean:.2f}  p95 {p.p95_s.mean:6.1f}s  "
            f"pending {p.pending_fraction.mean * 100:5.1f}%  {', '.join(p.regimes) or '-'}"
        )
    write_report(points, len(SWEEP_SEEDS), args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
