"""Command-line entry point: run one scenario, print a summary, write results to ``runs/``."""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

from dispatch_sim.clock import Event
from dispatch_sim.config import ScenarioConfig
from dispatch_sim.engine import EventObserver, RunResult, SimulationEngine


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dispatch-sim", description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p.add_argument("--seed", type=int, help="override config seed")
    p.add_argument("--duration-minutes", type=float, help="override simulated duration")
    p.add_argument("--num-dashers", type=int, help="override dasher count")
    p.add_argument(
        "--arrival-rate",
        type=float,
        dest="arrival_rate_per_min",
        help="override arrivals per simulated minute",
    )
    p.add_argument("--strategy", help="override strategy name")
    p.add_argument("--out", type=Path, default=Path("runs"), help="output root directory")
    p.add_argument("--no-write", action="store_true", help="do not write run artifacts")
    p.add_argument("--trace", metavar="ORDER_ID", help="print every event touching one order")
    p.add_argument("--quiet", action="store_true", help="suppress the summary printout")
    return p


def _make_tracer(order_id: str) -> EventObserver:
    def tracer(event: Event, engine: SimulationEngine) -> None:
        payload = event.payload()
        if payload.get("order_id") == order_id:
            order = engine.get_order(order_id)
            print(
                f"[trace] t={event.time:10.3f} {event.kind.value:<20} status={order.status.value}"
            )

    return tracer


def _print_summary(result: RunResult, elapsed: float) -> None:
    s = result.stats
    print(f"scenario      : {result.scenario_id}")
    print(f"sim time      : {s['final_time']:.1f}s (horizon {s['horizon']})")
    print(f"wall time     : {elapsed * 1000:.1f} ms")
    print(f"events        : {s['events_processed']} processed / {s['events_pushed']} pushed")
    print(f"orders        : {s['orders_total']} total  {s['order_status_counts']}")
    print(f"dashers       : {s['dasher_count']} total  {s['dasher_status_counts']}")
    print(f"dispatches    : {s['dispatch_count']}   deliveries: {s['delivery_count']}")
    digest = hashlib.sha256(result.to_json().encode()).hexdigest()
    print(f"output sha256 : {digest}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = ScenarioConfig.from_yaml(
        args.config,
        seed=args.seed,
        duration_minutes=args.duration_minutes,
        num_dashers=args.num_dashers,
        arrival_rate_per_min=args.arrival_rate_per_min,
        strategy=args.strategy,
    )
    engine = SimulationEngine.from_config(config)
    if args.trace:
        engine.subscribe(_make_tracer(args.trace))

    started = time.perf_counter()
    result = engine.run()
    elapsed = time.perf_counter() - started

    if not args.quiet:
        _print_summary(result, elapsed)
    if not args.no_write:
        run_dir = args.out / f"{result.scenario_id}-{time.strftime('%Y%m%dT%H%M%S')}"
        result.write(run_dir)
        if not args.quiet:
            print(f"wrote         : {run_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
