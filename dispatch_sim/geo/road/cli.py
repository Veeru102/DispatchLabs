"""``python scripts/build_road_graph.py`` — download, parse, contract, write."""

from __future__ import annotations

import argparse
from pathlib import Path

from dispatch_sim.api.presets import CITY_PRESETS, get_city
from dispatch_sim.geo.road.build import EXTRACT_URLS, build_graph, download, summarize
from dispatch_sim.geo.road.graph import DATA_DIR


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="build-road-graph", description=__doc__)
    p.add_argument(
        "--city",
        default="madison",
        choices=sorted(set(EXTRACT_URLS) & {c.id for c in CITY_PRESETS}),
        help="which city preset to build a graph for",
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
    city = get_city(args.city)
    bounds = (
        city.bounds.min_lat,
        city.bounds.min_lon,
        city.bounds.max_lat,
        city.bounds.max_lon,
    )

    extract = args.cache_dir / f"{args.city}.osm.gz"
    print(f"extract  {extract} ...", flush=True)
    download(args.city, extract)
    print(f"         {extract.stat().st_size / 1e6:.1f} MB")

    out_path = Path(args.data_dir) / f"{args.city}.roadgraph.npz"
    stats = build_graph(args.city, bounds, extract, out_path)
    summary = summarize(stats)

    print(f"parsed   {stats.parse_seconds:.1f}s: {stats.ways:,} drivable ways")
    print(
        f"graph    {stats.raw_nodes:,} nodes -> {stats.junctions:,} junctions "
        f"({summary['contraction_ratio']:.1f}x contraction), {stats.edges:,} edges"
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
