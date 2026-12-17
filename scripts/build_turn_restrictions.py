"""Match OpenStreetMap turn restrictions onto a built road graph. Offline; run once per graph.

Writes ``data/<city>.turns.npz`` beside the graph, which road mode then obeys. Needs the
``build`` extra (pyosmium) and the extracts the graph was built from (``.osm-cache/``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from dispatch_sim.geo.road import turns
from dispatch_sim.geo.road.build import GRAPH_SOURCES, download
from dispatch_sim.geo.road.graph import DATA_DIR, RoadGraph


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--city", default="madison", choices=sorted(GRAPH_SOURCES))
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--cache-dir", type=Path, default=Path(".osm-cache"))
    args = p.parse_args(argv)

    graph = RoadGraph.for_city(args.city, data_dir=args.data_dir, turn_restrictions=False)
    extracts = download(args.city, args.cache_dir)
    if len(extracts) == 1 and graph.source_sha256 and _sha256(extracts[0]) != graph.source_sha256:
        # Restrictions are placed by coordinate: an extract newer than the graph's would
        # put some on roads that moved, or miss them. Rebuild the graph from it first.
        print(
            f"{extracts[0]} is not the extract {args.city}'s graph was built from", file=sys.stderr
        )
        return 1
    started = time.perf_counter()
    restrictions = turns.match_osm(graph, extracts)
    restrictions.info["extracts"] = [e.name for e in extracts]
    out = turns.turns_path(graph.path)
    turns.save(out, restrictions, graph.arc_offsets(), graph.arc_heads())
    expanded = turns.expand(graph.arc_offsets(), graph.arc_heads(), restrictions)
    print(json.dumps(restrictions.info, indent=1, sort_keys=True))
    print(
        f"wrote {out}: {len(restrictions.from_arc):,} forbidden turns and "
        f"{len(restrictions.sequences):,} forbidden sequences; routing graph "
        f"{expanded.nodes:,} nodes for {len(graph):,} junctions "
        f"({time.perf_counter() - started:.1f}s)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
