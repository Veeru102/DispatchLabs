"""Render the dispatch benchmark as ``docs/routing_dispatch.md``.

Every number comes from the results; every conclusion the text draws (which variant was
fastest, what each change bought, whether runs matched) is computed here from them.
"""

from __future__ import annotations

from typing import Any

from dispatch_sim.benchmark.routing.report import _mb, _us

ROAD_ORDER = ("phase1", "+tables", "+road-index", "buckets-only", "expansion-only")
STRAIGHT_ORDER = ("fixed-cells", "adaptive-cells")


def _secs(value: float) -> str:
    return f"{value * 1000:,.0f} ms" if value < 1 else f"{value:,.2f} s"


def _x(a: float, b: float) -> str:
    r = a / b
    return f"{r:,.0f}\u00d7" if r >= 10 else f"{r:,.1f}\u00d7"


def _groups(runs: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, dict[str, Any]]]:
    out: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for r in runs:
        out.setdefault((r["scenario"], r["strategy"]), {})[r["variant"]] = r
    return out


def _scenarios(runs: list[dict[str, Any]], road: bool) -> list[str]:
    rows = [
        "| scenario | load | graph | dashers | orders/min | minutes | timing |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    seen: set[str] = set()
    for r in runs:
        if r["scenario"] in seen or (r["graph"] is not None) != road:
            continue
        seen.add(r["scenario"])
        timing = f"best of {r['repeats']}" if r["repeats"] > 1 else "one run"
        rows.append(
            f"| `{r['scenario']}` | {r['regime']} | {r['graph'] or 'straight line, Chicago box'} | "
            f"{r['dashers']:,} | {r['orders_per_min']:,.0f} | {r['minutes']:,.0f} | {timing} |"
        )
    return rows


def _road_table(runs: list[dict[str, Any]]) -> list[str]:
    groups = {k: v for k, v in _groups(runs).items() if next(iter(v.values()))["graph"]}
    variants = [v for v in ROAD_ORDER if any(v in g for g in groups.values())]
    rows = [
        "| scenario | strategy | "
        + " | ".join(f"`{v}`" for v in variants)
        + " | Phase 2 vs Phase 1 | identical |",
        "|---|---|" + "---:|" * len(variants) + "---:|:---:|",
    ]
    for (scenario, strategy), got in groups.items():
        best = min(r["wall_seconds"] for r in got.values())
        cells = []
        for v in variants:
            if v not in got:
                cells.append("—")
                continue
            text = _secs(got[v]["wall_seconds"])
            cells.append(f"**{text}**" if got[v]["wall_seconds"] == best else text)
        gain = (
            _x(got["phase1"]["wall_seconds"], got["+road-index"]["wall_seconds"])
            if "phase1" in got and "+road-index" in got
            else "—"
        )
        same = "yes" if len({r["decisions"] for r in got.values()}) == 1 else "**NO**"
        rows.append(
            f"| `{scenario}` | `{strategy}` | " + " | ".join(cells) + f" | **{gain}** | {same} |"
        )
    return rows


def _attribution(runs: list[dict[str, Any]]) -> list[str]:
    """What each change bought, per run: the step from one variant to the next."""
    rows = [
        "| scenario | strategy | route matrices | road index | together |",
        "|---|---|---:|---:|---:|",
    ]
    for (scenario, strategy), got in _groups(runs).items():
        if not {"phase1", "+tables", "+road-index"} <= set(got):
            continue
        p1, tb, ri = (got[v]["wall_seconds"] for v in ("phase1", "+tables", "+road-index"))
        rows.append(f"| `{scenario}` | `{strategy}` | {_x(p1, tb)} | {_x(tb, ri)} | {_x(p1, ri)} |")
    return rows


def _adaptive_summary(runs: list[dict[str, Any]]) -> list[str]:
    """For each fixed road backend and the adaptive one: worst ratio to the best of the three."""
    worst: dict[str, float] = {}
    count = 0
    for got in _groups(runs).values():
        trio = {
            v: got[v]["wall_seconds"]
            for v in ("+road-index", "buckets-only", "expansion-only")
            if v in got
        }
        if len(trio) < 3:
            continue
        count += 1
        best = min(trio.values())
        for v, wall in trio.items():
            worst[v] = max(worst.get(v, 0.0), wall / best)
    if not worst:
        return []
    names = {
        "+road-index": "adaptive",
        "buckets-only": "buckets only",
        "expansion-only": "expansion only",
    }
    ranked = sorted(worst.items(), key=lambda kv: kv[1])
    return [
        f"Over {count} road runs, each road-index backend's worst run against the fastest of "
        "the three on that run: " + ", ".join(f"{names[v]} {w:.2f}\u00d7" for v, w in ranked) + "."
    ]


def _switches(runs: list[dict[str, Any]]) -> list[str]:
    rows = ["| scenario | strategy | backend switches |", "|---|---|---:|"]
    for r in runs:
        if r["variant"] == "+road-index":
            rows.append(f"| `{r['scenario']}` | `{r['strategy']}` | {r['switches']} |")
    return rows


def _straight_table(runs: list[dict[str, Any]]) -> list[str]:
    groups = {k: v for k, v in _groups(runs).items() if next(iter(v.values()))["graph"] is None}
    if not groups:
        return []
    rows = [
        "| scenario | strategy | `fixed-cells` | `adaptive-cells` | speed-up | resolution changes "
        "| identical |",
        "|---|---|---:|---:|---:|---:|:---:|",
    ]
    for (scenario, strategy), got in groups.items():
        fixed, adaptive = got.get("fixed-cells"), got.get("adaptive-cells")
        if fixed is None or adaptive is None:
            continue
        same = "yes" if fixed["decisions"] == adaptive["decisions"] else "**NO**"
        rows.append(
            f"| `{scenario}` | `{strategy}` | {_secs(fixed['wall_seconds'])} | "
            f"{_secs(adaptive['wall_seconds'])} | "
            f"**{_x(fixed['wall_seconds'], adaptive['wall_seconds'])}** | "
            f"{adaptive['index'].get('resolution_changes', 0)} | {same} |"
        )
    return rows


def _streams(streams: list[dict[str, Any]]) -> list[str]:
    if not streams:
        return []
    rows = [
        "| run | queries | updates | H3 ring search, total | backend | query p50 | query p99 "
        "| queries, total | updates, total | settled p50 | memory |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in streams:
        first = True
        for name, b in s["backends"].items():
            lead = (
                f"| `{s['scenario']}` `{s['strategy']}` (k={s['mean_k']:.0f}) | {s['queries']:,} | "
                f"{s['adds'] + s['removes']:,} | {_secs(s['h3_query_seconds'])} "
                if first
                else "| | | | "
            )
            rows.append(
                lead + f"| {name} | {_us(b['query_p50_us'])} | {_us(b['query_p99_us'])} | "
                f"{_secs(b['query_seconds'])} | {_secs(b['update_seconds'])} | "
                f"{b['settled_p50']:,.0f} | {_mb(b['memory_bytes'] / 1e6)} |"
            )
            first = False
    return rows


def render(results: dict[str, Any]) -> str:
    env = results["environment"]
    runs = results["runs"]
    road = [r for r in runs if r["graph"] is not None]
    lines = [
        "# Dispatch at metropolitan scale: route matrices, road kNN, adaptive indexing",
        "",
        f"*Generated by `python scripts/bench_dispatch.py --profile {results['profile']}` on "
        f"{results['generated']} in {results['seconds']:,.0f} s. Regenerate rather than edit.*",
        "",
        f"Machine: {env['cpu']}, {env['platform']}; Python {env['python']}; commit "
        f"`{env['commit']}`.",
        "",
        "Phase 1 made each road query fast ([`routing_native.md`](routing_native.md)). This",
        "page measures Phase 2, which changed how many queries the simulation asks and how it",
        "finds nearby dashers. The one correction made along the way, breaking ties between",
        "equally near dashers by id, is in [`corrections.md`](corrections.md) (C8) and is",
        "applied to every variant here, so no speed-up below comes from it.",
        "",
        "## Method",
        "",
        "- **Variants** are the same run built different ways, in the order the changes were",
        "  made; each column adds one change to the last. The router is the default (the",
        "  adaptive contraction hierarchy) throughout: Phase 2 did not change it.",
        *[f"  - `{name}`: {summary}." for name, summary in results["variants"].items()],
        "- **Identical decisions.** Every variant of a run must produce the same output: every",
        "  assignment, every route, every metric. Only the index's own work counters may",
        "  differ. Each run's output is hashed and the benchmark fails on any difference.",
        "- **Timing** is the whole simulation's wall clock, garbage collector paused, best of",
        "  the repeats shown per scenario. Graph loading and hierarchy preprocessing are",
        "  excluded (they are measured in `routing_native.md`).",
        "- **Streams**: every index operation of one recorded run, replayed through each road",
        "  backend inside C++, so the two are compared without the interpreter. The H3 column",
        "  is the ring search's time during the recorded run itself, through Python. Every",
        "  replayed answer is checked against the H3 index's.",
        "",
        "## Road scenarios",
        "",
        *_scenarios(runs, road=True),
        "",
        "## End to end on road graphs (fastest in bold)",
        "",
        *_road_table(road),
        "",
        "### What each change bought",
        "",
        "Speed-up of each step over the one before it, on the same run.",
        "",
        *_attribution(road),
        "",
        "### Choosing the road index backend",
        "",
        *_adaptive_summary(road),
        "",
        "Network expansion settles about `k \u00d7 junctions / idle dashers` nodes per query,",
        "so it is the cheapest index while most of the fleet is idle and the slowest by far",
        "once it is not; CH buckets cost about the same per query at any density but charge every",
        "dasher going idle or busy. The adaptive backend runs expansion, builds buckets once",
        "expansion's excess cost would have paid for them, and drops them once their upkeep",
        "would pay for a later rebuild (rent or buy, priced in nodes settled, not wall time).",
        "",
        *_switches(road),
        "",
    ]
    streams = _streams(results["streams"])
    if streams:
        lines += [
            "## Index operation streams",
            "",
            "Every index operation of one run, replayed per backend in C++ (best of 3 per",
            "operation). k is 1 for greedy runs and 12 for batch runs.",
            "",
            *streams,
            "",
        ]
    straight = _straight_table(runs)
    if straight:
        lines += [
            "## Straight-line mode: H3 cells that follow the idle fleet",
            "",
            *_scenarios(runs, road=False),
            "",
            "The H3 index sized its cells once, for the whole fleet. When the fleet saturates",
            "only a few dashers are idle, scattered across the region, and every query expands",
            "ring after ring of empty cells. The index now re-sizes its cells when the idle",
            "count drifts a full resolution level (7\u00d7 in area) from what they were sized for.",
            "",
            *straight,
            "",
        ]
    lines += [
        "## Reproducing",
        "",
        "```bash",
        "pip install ./native",
        "python scripts/build_road_graph.py --city chicago_metro",
        "python scripts/bench_dispatch.py                  # regenerates this page",
        "python scripts/bench_dispatch.py --profile quick  # Madison only, seconds",
        "```",
        "",
    ]
    return "\n".join(lines)
