"""``python scripts/build_road_graph.py`` — download, parse, contract, write."""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from dataclasses import asdict
from pathlib import Path

from dispatch_sim.geo.road.build import GRAPH_SOURCES, build_graph, download, summarize
from dispatch_sim.geo.road.graph import DATA_DIR


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="build-road-graph", description=__doc__)
    p.add_argument(
        "--city",
        default="madison",
        choices=sorted(GRAPH_SOURCES),
        help="which graph to build (a city preset, or chicago_metro for the metro benchmark)",
    )
    p.add_argument("--data-dir", type=Path, default=DATA_DIR, help="where to write the graph")
    p.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".osm-cache"),
        help="where to keep the downloaded extract (gitignored; reused across builds)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    extracts = download(args.city, args.cache_dir)
    for extract in extracts:
        print(f"extract  {extract} ({extract.stat().st_size / 1e6:.1f} MB)", flush=True)

    out_path = Path(args.data_dir) / f"{args.city}.roadgraph.npz"
    started = time.perf_counter()
    stats = build_graph(args.city, extracts, out_path)
    summary = summarize(stats)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # What the build cost, next to what it built; the routing benchmark reports it.
    (Path(args.data_dir) / f"{args.city}.buildstats.json").write_text(
        json.dumps(
            {
                **asdict(stats),
                "total_seconds": time.perf_counter() - started,
                "peak_rss_mb": (peak if sys.platform == "darwin" else peak * 1024) / 1e6,
            },
            indent=2,
        )
    )

    print(f"parsed   {stats.parse_seconds:.1f}s: {stats.ways:,} drivable ways")
    print(
        f"graph    {stats.raw_nodes:,} nodes -> {stats.scc_nodes:,} strongly connected -> "
        f"{stats.junctions:,} junctions ({summary['contraction_ratio']:.1f}x contraction), "
        f"{stats.edges:,} edges"
    )
    print(
        f"         {summary['total_km']:,.0f} km of road; "
        f"{summary['dropped_loop_km']:.1f} km of loop roads dropped (never on a shortest path)"
    )
    print(
        f"wrote    {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) "
        f"in {stats.build_seconds:.1f}s"
    )
    return 0
