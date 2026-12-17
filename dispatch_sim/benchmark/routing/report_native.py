"""Render the native-routing benchmark as ``docs/routing_native.md``.

As with the baseline report, every number comes from ``results.json``. Where the text draws a
conclusion (which engine is fastest, whether runs matched) it is computed here from the same
data, never typed in, so a regeneration that changes the answer changes the sentence.
"""

from __future__ import annotations

from typing import Any

from dispatch_sim.benchmark.routing.report import (
    _graphs_table,
    _mb,
    _rank_rows,
    _us,
    _workload_rows,
)


def _m(g: dict[str, Any], workload: str, backend: str) -> dict[str, Any] | None:
    for m in g["measurements"]:
        if m["workload"] == workload and m["backend"] == backend:
            found: dict[str, Any] = m
            return found
    return None


def _secs(value: float) -> str:
    return f"{value * 1000:,.0f} ms" if value < 1 else f"{value:,.2f} s"


def _ratio(a: float, b: float) -> str:
    return f"{a / b:,.0f}×" if a / b >= 10 else f"{a / b:,.1f}×"


def _headline(graphs: list[dict[str, Any]]) -> list[str]:
    rows = [
        "| graph | junctions | `scipy-fieldcache` p50 | `native-dijkstra` p50 | `ch` p50 / p99 "
        "| `routingkit-ch` p50 / p99 | `ch` vs scipy |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for g in graphs:
        scipy, dj = _m(g, "random", "scipy-fieldcache"), _m(g, "random", "native-dijkstra")
        ch, rk = _m(g, "random", "ch"), _m(g, "random", "routingkit-ch")
        if scipy is None or ch is None:
            continue
        rk_cell = f"{_us(rk['latency']['p50_us'])} / {_us(rk['latency']['p99_us'])}" if rk else "—"
        rows.append(
            f"| `{g['graph']}` | {g['junctions']:,} | {_us(scipy['latency']['p50_us'])} | "
            f"{_us(dj['latency']['p50_us']) if dj else '—'} | "
            f"{_us(ch['latency']['p50_us'])} / {_us(ch['latency']['p99_us'])} | {rk_cell} | "
            f"**{_ratio(scipy['latency']['p50_us'], ch['latency']['p50_us'])}** |"
        )
    return rows


def _preprocessing(graphs: list[dict[str, Any]]) -> list[str]:
    rows = [
        "| graph | engine | build | memory above the graph (peak RSS) | hierarchy | upward arcs "
        "| load from disk |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for g in graphs:
        ch = _m(g, "random", "ch")
        for p in g.get("preprocessing", []):
            load = f"{ch['prepare_seconds'] * 1000:,.0f} ms" if p["engine"] == "ch" and ch else "—"
            rows.append(
                f"| `{g['graph']}` | `{p['engine']}` | {p['seconds']:,.1f} s | "
                f"{_mb(p['build_rss_bytes'] / 1e6)} | {_mb(p['memory_bytes'] / 1e6)} | "
                f"{p['upward_arcs']:,} | {load} |"
            )
    return rows


def _sweep(g: dict[str, Any]) -> list[str]:
    rows = [
        "| witness limit | build | shortcuts | levels | hierarchy | query p50 | query p99 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in g["witness_sweep"]:
        rows.append(
            f"| {s['witness_settle_limit']:,} | {s['seconds']:,.1f} s | {s['shortcuts']:,} | "
            f"{s['max_level']} | {_mb(s['memory_bytes'] / 1e6)} | {_us(s['p50_us'])} | "
            f"{_us(s['p99_us'])} |"
        )
    return rows


def _latency(g: dict[str, Any]) -> list[str]:
    rows = [
        "| workload | backend | timed in | p50 | p95 | p99 | p99.9 | max | throughput "
        "| fields computed | memory | exact |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in g["measurements"]:
        lat = m["latency"]
        misses = m["counters"].get("misses")
        exact = (
            "—"
            if m["backend"] == "null"
            else ("yes" if m["mismatches"] == 0 else f"**{m['mismatches']} wrong**")
        )
        rows.append(
            f"| {m['workload']} | `{m['backend']}` | {m.get('timing', 'python')} | "
            f"{_us(lat['p50_us'])} | {_us(lat['p95_us'])} | {_us(lat['p99_us'])} | "
            f"{_us(lat['p999_us'])} | {_us(lat['max_us'])} | {m['throughput_qps']:,.0f}/s | "
            f"{misses if misses is not None else '—'} | {_mb(m['memory_bytes'] / 1e6)} | {exact} |"
        )
    return rows


def _replay(g: dict[str, Any]) -> list[str]:
    """Total time to replay each trace, per backend; fastest in bold."""
    traces = [w["name"] for w in g["workloads"] if w["name"].startswith("trace:")]
    if not traces:
        return []
    backends = [
        b
        for b in dict.fromkeys(m["backend"] for m in g["measurements"])
        if any(_m(g, t, b) for t in traces)
    ]
    rows = [
        "| trace | " + " | ".join(f"`{b}`" for b in backends) + " |",
        "|---|" + "---:|" * len(backends),
    ]
    for t in traces:
        totals = {b: m["total_seconds"] for b in backends if (m := _m(g, t, b))}
        best = min(totals.values())
        cells = []
        for b in backends:
            if b not in totals:
                cells.append("—")
                continue
            text = f"{totals[b] * 1000:,.0f} ms" if totals[b] < 10 else f"{totals[b]:,.1f} s"
            cells.append(f"**{text}**" if totals[b] == best else text)
        rows.append(f"| {t} | " + " | ".join(cells) + " |")
    return rows


def _tables(g: dict[str, Any]) -> list[str]:
    if not g.get("tables"):
        return []
    methods = list(dict.fromkeys(t["method"] for t in g["tables"]))
    specs = list(dict.fromkeys(t["table"] for t in g["tables"]))
    rows = [
        "| table (sources × targets) | " + " | ".join(f"`{m}`" for m in methods) + " |",
        "|---|" + "---:|" * len(methods),
    ]
    for spec in specs:
        got = {t["method"]: t for t in g["tables"] if t["table"] == spec}
        best = min(t["seconds"] for t in got.values())
        cells = []
        for m in methods:
            if m not in got:
                cells.append("—")
                continue
            secs = got[m]["seconds"]
            text = f"{secs * 1000:,.2f} ms" if secs < 1 else f"{secs:,.1f} s"
            cells.append(f"**{text}**" if secs == best else text)
        rows.append(f"| {spec.replace('x', ' × ')} | " + " | ".join(cells) + " |")
    return rows


_TABLE_METHODS = [
    "`ch-buckets`: bucket many-to-many (one backward search per target, one forward per",
    "source). `ch-phast`: one PHAST sweep per row or column, whichever side is smaller.",
    "`routingkit`: RoutingKit's API has no many-to-many; this is its pinned-targets search,",
    "run once per source, so it is the best RoutingKit offers rather than the same",
    "algorithm. `ch-p2p`: one point-to-point query per cell, small tables only. `scipy`:",
    "one full Dijkstra per row or column, and the reference every other column must equal.",
]


def _e2e(g: dict[str, Any]) -> list[str]:
    runs = g["end_to_end"]
    if not runs:
        return []
    routers = list(dict.fromkeys(e["router"] for e in runs))
    configs = list(dict.fromkeys((e["strategy"], e["dashers"]) for e in runs))
    rows = [
        "| strategy | dashers | "
        + " | ".join(f"`{r}`" for r in routers)
        + " | best vs `scipy` | identical output |",
        "|---|---:|" + "---:|" * len(routers) + "---:|:---:|",
    ]
    for strategy, dashers in configs:
        got = {e["router"]: e for e in runs if (e["strategy"], e["dashers"]) == (strategy, dashers)}
        best = min(e["wall_seconds"] for e in got.values())
        cells = []
        for r in routers:
            wall = got[r]["wall_seconds"] if r in got else None
            if wall is None:
                cells.append("—")
            else:
                cells.append(f"**{_secs(wall)}**" if wall == best else _secs(wall))
        same = "yes" if len({e["digest"] for e in got.values()}) == 1 else "**NO**"
        speedup = _ratio(got["scipy"]["wall_seconds"], best) if "scipy" in got else "—"
        rows.append(
            f"| `{strategy}` | {dashers:,} | " + " | ".join(cells) + f" | {speedup} | {same} |"
        )
    return rows


def _wins(graphs: list[dict[str, Any]]) -> list[str]:
    """Which router won how many end-to-end configurations, and by how much it lost elsewhere."""
    lines = []
    for g in graphs:
        runs = g["end_to_end"]
        if not runs:
            continue
        configs = {(e["strategy"], e["dashers"]) for e in runs}
        worst: dict[str, float] = {}
        for c in configs:
            got = {
                e["router"]: e["wall_seconds"] for e in runs if (e["strategy"], e["dashers"]) == c
            }
            best = min(got.values())
            for r, wall in got.items():
                worst[r] = max(worst.get(r, 0.0), wall / best)
        ranked = sorted(worst.items(), key=lambda kv: kv[1])
        lines.append(
            f"- `{g['graph']}`: worst case against the fastest router per configuration, over "
            f"{len(configs)} configuration{'s' if len(configs) != 1 else ''}: "
            + ", ".join(f"`{r}` {w:.2f}×" for r, w in ranked)
            + "."
        )
    return lines


def render(results: dict[str, Any]) -> str:
    env = results["environment"]
    graphs = results["graphs"]
    lines = [
        "# Native routing: contraction hierarchies",
        "",
        f"*Generated by `python scripts/bench_routing.py --profile {results['profile']}` on "
        f"{results['generated']} in {results['seconds']:,.0f} s. Regenerate rather than edit.*",
        "",
        f"Machine: {env['cpu']}, {env['platform']}; Python {env['python']}, numpy "
        f"{env['numpy']}, scipy {env['scipy']}; commit `{env['commit']}`.",
        "",
        "The baseline these numbers improve on is [`routing_baseline.md`](routing_baseline.md),",
        "measured after the correctness fixes in [`corrections.md`](corrections.md) and before",
        "any of this existed. Nothing here is credited with a correctness fix's speed-up.",
        "",
        "## Method",
        "",
        "- **Engines.** `ch`: our contraction hierarchy (`native/`), one bidirectional query per",
        "  call. `routingkit-ch`: RoutingKit's, compiled from source with the same flags, on the",
        "  same graph and weights. `native-dijkstra`: C++ Dijkstra that stops at the target, no",
        "  preprocessing. `scipy-fieldcache`: the production path before this work.",
        "- **Caches.** `ch-fieldcache` keeps the old 128-target field cache but computes each",
        "  field with PHAST on the hierarchy. `ch-adaptive` answers point-to-point until a target",
        "  has cost as much as a field would (rent or buy), then caches the field.",
        "- **Exactness.** Every answer on every workload is compared with scipy's for exact",
        "  equality in integer centimetres; tables likewise; and every end-to-end run's output is",
        "  hashed and must be identical under every router. Any difference fails the run.",
        "- **Timing.** Synthetic workloads time native engines per query inside C++ (`timed in`),",
        "  so ours and RoutingKit's are compared without the interpreter in the way. Traces go",
        "  through one Python call per query, exactly as the simulation makes them. Each query",
        "  keeps its fastest of several passes (scipy: one pass).",
        "- **Preprocessing** runs in a fresh process per engine; memory is that process's peak",
        "  resident set minus its resident set with the graph loaded.",
        "",
        "## Headline: random point-to-point queries",
        "",
        *_headline(graphs),
        "",
        "## Preprocessing",
        "",
        *_preprocessing(graphs),
        "",
    ]
    for g in graphs:
        if g.get("witness_sweep"):
            lines += [
                f"### Witness-search limit on `{g['graph']}`",
                "",
                "A witness search that gives up early keeps a shortcut it might not have needed.",
                "Every row answers 2,000 random queries identically; only cost changes.",
                "",
                *_sweep(g),
                "",
            ]
    wins = _wins(graphs)
    if wins:
        lines += [
            "## Does the field cache still pay?",
            "",
            "End to end, per router; how far each router is from the fastest one, at worst:",
            "",
            *wins,
            "",
        ]
    lines += ["## Graphs", "", *_graphs_table(graphs), ""]
    for g in graphs:
        lines += [f"## `{g['graph']}`", ""]
        lines += [f"- {note}" for note in g["notes"]]
        if g["notes"]:
            lines += [""]
        lines += ["### Workloads", "", *_workload_rows(g), "", "### Query latency", ""]
        lines += [*_latency(g), ""]
        replay = _replay(g)
        if replay:
            lines += ["### Trace replay, total time (fastest in bold)", "", *replay, ""]
        rank = _rank_rows(g)
        if rank:
            lines += ["### Latency by Dijkstra rank", "", *rank, ""]
        tables = _tables(g)
        if tables:
            lines += ["### Distance tables (fastest in bold)", "", *_TABLE_METHODS, "", *tables, ""]
        e2e = _e2e(g)
        if e2e:
            lines += ["### End to end, per router (fastest in bold)", "", *e2e, ""]
    lines += [
        "## Reproducing",
        "",
        "```bash",
        "pip install ./native                     # the native core",
        "scripts/fetch_routingkit.sh              # optional: the RoutingKit baseline, pinned",
        "DISPATCH_ROUTINGKIT_DIR=$PWD/.deps/RoutingKit pip install --no-build-isolation ./native",
        "python scripts/build_road_graph.py --city chicago_metro   # and --city il_in_wi",
        "python scripts/bench_routing.py --profile native          # regenerates this page",
        "```",
        "",
    ]
    return "\n".join(lines)
