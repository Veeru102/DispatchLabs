"""Command-line entry point: run one scenario, print a summary, write results to ``runs/``."""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path
from typing import get_args

from dispatch_sim.clock import Event
from dispatch_sim.config import ScenarioConfig
from dispatch_sim.demand import DemandName
from dispatch_sim.engine import EventObserver, RunResult, SimulationEngine
from dispatch_sim.matching import available_strategies
from dispatch_sim.travel import available_travel_models
from dispatch_sim.world import available_worlds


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
    p.add_argument(
        "--strategy",
        choices=available_strategies(),
        help="override the matching strategy",
    )
    p.add_argument(
        "--travel-model",
        choices=available_travel_models(),
        help="override how distance and travel time are measured",
    )
    p.add_argument(
        "--dasher-speed",
        type=float,
        dest="dasher_speed_ms",
        help="override dasher speed, metres per second",
    )
    p.add_argument(
        "--world",
        choices=available_worlds(),
        help="override where dashers and orders are placed",
    )
    p.add_argument(
        "--demand",
        choices=list(get_args(DemandName)),
        help="override how orders are distributed over the world",
    )
    p.add_argument(
        "--city",
        help="city whose road graph to use (required for --travel-model road / --world road)",
    )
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
    counts = s["order_status_counts"]
    print(f"scenario       : {result.scenario_id}")
    if result.config:
        travel = result.config.get("travel_model", "haversine")
        world = result.config.get("world", "uniform_box")
        city = result.config.get("city")
        where = f" ({city})" if city else ""
        print(f"travel         : {travel}, world {world}{where}")
    print(f"strategy       : {s['strategy']}")
    print(f"sim time       : {s['final_time']:.1f}s (horizon {s['horizon']})")
    print(f"wall time      : {elapsed * 1000:.1f} ms")
    print(f"events         : {s['events_processed']} processed / {s['events_pushed']} pushed")
    print(f"dashers        : {s['dasher_count']} total  {s['dasher_status_counts']}")
    print(f"orders         : {s['orders_total']} total  {counts}")

    summary = result.summary
    if summary is not None:
        m = s["metrics"]
        in_flight = counts["assigned"] + counts["in_transit"]
        print("--- RunSummary ---")
        print(
            f"  assigned     : {summary.total_assigned} / {summary.total_orders}"
            f"   ({summary.unassigned_count} never matched)"
        )
        print(f"  delivered    : {m['total_delivered']}   ({in_flight} still in flight at cutoff)")
        print(
            f"  assign lat   : avg {summary.avg_assignment_latency:8.2f}s"
            f"   p95 {summary.p95_assignment_latency:8.2f}s"
        )
        print(
            f"  deliver time : avg {m['avg_fulfillment_time']:8.2f}s"
            f"   p95 {m['p95_fulfillment_time']:8.2f}s"
        )
        print(
            f"  trip distance: avg {summary.avg_delivery_distance / 1000:8.2f} km"
            f"   total {m['total_delivered_distance'] / 1000:.1f} km delivered"
        )
        print(f"  utilization  : {summary.avg_dasher_utilization * 100:.1f}%")
        print(f"  throughput   : {summary.throughput_per_min:.2f} deliveries/min")
        scanned = s["candidates_scanned"]
        per_decision = scanned / summary.total_assigned if summary.total_assigned else 0.0
        print(
            f"  lookup cost  : {scanned:,} candidates scanned ({per_decision:.1f} per assignment)"
        )
        metrics = s["metrics"]
        if metrics["avg_orders_per_trip"] > 0:
            print(
                f"  trips        : {metrics['total_trips']:,}  "
                f"({metrics['avg_orders_per_trip']:.3f} orders/trip, "
                f"{metrics['distance_per_completed_order'] / 1000:.2f} km per delivered order)"
            )
        batching = s.get("batching")
        if batching is not None:
            print(
                f"  batching     : {batching['windows_closed']:,} windows of "
                f"{batching['window_seconds']:g}s  "
                f"(avg {batching['avg_batch_size']:.1f}, max {batching['max_batch_size']} orders)"
            )
            if "pairs_proposed" in batching:
                shared = metrics["shared_trips"]
                print(
                    f"  pairing      : {shared:,} trips carried two orders "
                    f"({batching['pairs_proposed']:,} pairings proposed across windows)"
                )
            solver = getattr(result, "_solve_seconds", None)
            if solver is not None:
                print(
                    f"  solver       : {batching['solver_calls']:,} calls, {solver * 1000:.1f} ms"
                )
        geo = s.get("geo")
        if geo is not None and geo.get("kind") == "road":
            print(
                f"  index        : road network  {geo['indexed_at_end']} idle dashers  "
                f"({geo['queries']:,} queries)"
            )
        elif geo is not None:
            print(
                f"  index        : h3 res {geo['resolution']}  "
                f"{geo['indexed_at_end']} idle dashers in {geo['occupied_cells']} cells  "
                f"(max ring {geo['max_ring']}, {geo['truncated_queries']} truncated)"
            )
        traffic = metrics.get("traffic")
        if traffic is not None:
            print(
                f"  traffic      : {traffic['schedule']['label']}, planning {traffic['planning']}"
            )
            print(
                f"  ETA error    : mean abs {traffic['eta_mae_s']:.1f}s  "
                f"p95 {traffic['eta_p95_abs_error_s']:.1f}s over {traffic['legs']:,} legs  "
                f"({traffic['reroutes']} reroutes, {traffic['epochs_applied']} epochs applied)"
            )

    digest = hashlib.sha256(result.to_json().encode()).hexdigest()
    print(f"output sha256  : {digest}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = ScenarioConfig.from_yaml(
        args.config,
        seed=args.seed,
        duration_minutes=args.duration_minutes,
        num_dashers=args.num_dashers,
        arrival_rate_per_min=args.arrival_rate_per_min,
        strategy=args.strategy,
        travel_model=args.travel_model,
        world=args.world,
        demand=args.demand,
        city=args.city,
        dasher_speed_ms=args.dasher_speed_ms,
    )
    engine = SimulationEngine.from_config(config)
    if args.trace:
        engine.subscribe(_make_tracer(args.trace))

    started = time.perf_counter()
    result = engine.run()
    elapsed = time.perf_counter() - started
    # Attached to the result object only for display: solver wall time is machine-dependent
    # and must never reach RunResult.to_json(), which has to stay byte-reproducible.
    if engine.strategy is not None and hasattr(engine.strategy, "solve_seconds"):
        result._solve_seconds = engine.strategy.solve_seconds

    if not args.quiet:
        _print_summary(result, elapsed)
    if not args.no_write:
        run_dir = args.out / f"{result.scenario_id}-{time.strftime('%Y%m%dT%H%M%S')}"
        result.write(run_dir)
        if not args.quiet:
            print(f"wrote          : {run_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
