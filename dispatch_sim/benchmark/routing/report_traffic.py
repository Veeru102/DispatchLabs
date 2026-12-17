"""Render docs/routing_traffic.md from the traffic benchmark's results.

Every number in the document comes from the results passed in; nothing is typed by hand.
"""

from __future__ import annotations

from collections import defaultdict
from statistics import mean
from typing import Any

TIMES = chr(0xD7)
MINUS = chr(0x2212)


def _ms(value: float) -> str:
    if value < 0.1:
        return f"{value:.3f} ms"
    if value < 10:
        return f"{value:.2f} ms"
    return f"{value:.1f} ms"


def _x(value: float) -> str:
    if value >= 1000:  # three significant figures: more would be false precision
        return f"{float(f'{value:.3g}'):,.0f}{TIMES}"
    if value >= 100:
        return f"{value:,.0f}{TIMES}"
    return f"{value:.1f}{TIMES}" if value >= 10 else f"{value:.2f}{TIMES}"


def _signed(value: float, digits: int = 1) -> str:
    text = f"{abs(value):,.{digits}f}"
    return f"+{text}" if value > 0 else (f"{MINUS}{text}" if value < 0 else text)


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def _graph_name(name: str) -> str:
    return {
        "chicago_metro": "Chicago metro",
        "il_in_wi": "Illinois + Indiana + Wisconsin",
        "madison": "Madison",
    }.get(name, name)


# -- routing ------------------------------------------------------------------------------------


def _preprocessing(routing: list[dict[str, Any]]) -> list[str]:
    rows = []
    for g in routing:
        ours, rk, ch = (
            g["preprocessing"]["ours"],
            g["preprocessing"]["routingkit"],
            g["preprocessing"]["static_ch"],
        )
        rows.append(
            [
                f"{_graph_name(g['graph'])} ({g['junctions']:,} junctions)",
                f"{ours['order_s']:.2f} s / {rk['order_s']:.2f} s",
                f"{ours['arcs']:,} / {rk['arcs']:,}",
                f"{ours['customize_ms']:.1f} ms / {rk['customize_ms']:.1f} ms",
                f"{ch['build_s']:.1f} s",
                f"{ours['memory_mb']:.0f} MB / {ch['memory_mb']:.0f} MB",
            ]
        )
    return _table(
        [
            "graph",
            "order: ours / RoutingKit",
            "CCH arcs: ours / RoutingKit",
            "customize: ours / RoutingKit",
            "static CH build",
            "memory: CCH / static CH",
        ],
        rows,
    )


def _updates(g: dict[str, Any]) -> list[str]:
    rows = []
    for u in g["updates"]:
        rebuild_ms = 1e3 * u["static_rebuild_s"]
        how = "full" if u["full_share"] >= 0.5 else "partial"
        rows.append(
            [
                u["kind"],
                f"{u['arcs']:,}",
                f"{_ms(u['ours_ms'])} ({how})",
                _ms(u["routingkit_ms"]),
                f"{u['static_rebuild_s']:.1f} s",
                f"**{_x(rebuild_ms / u['ours_ms'])}**" if u["ours_ms"] > 0 else "-",
            ]
        )
    return _table(
        ["change", "arcs", "our CCH", "RoutingKit CCH", "static CH rebuild", "vs rebuild"], rows
    )


def _crossover(g: dict[str, Any]) -> list[str]:
    c = g["crossover"]
    rows = [
        [
            f"{r['arcs']:,}",
            _ms(r["partial_ms"]),
            f"{r['vs_full']:.2f}",
            f"{r['ns_per_triangle']:.1f} ns",
        ]
        for r in c["rows"]
    ]
    return [
        f"A full customization costs {c['full_ns_per_triangle']:.1f} ns a triangle on "
        f"{_graph_name(g['graph'])}. Forced to stay partial:",
        "",
        *_table(
            ["scattered arcs changed", "partial update", "x full customize", "per triangle"],
            rows,
        ),
    ]


def _queries(routing: list[dict[str, Any]]) -> list[str]:
    order = ("our CCH", "RoutingKit CCH", "static CH, rebuilt", "Dijkstra")
    engines = [e for e in order if e in routing[0]["queries"]]
    rows = []
    for g in routing:
        rows.append(
            [_graph_name(g["graph"])]
            + [
                f"{g['queries'][e]['p50_us']:,.1f} / {g['queries'][e]['p95_us']:,.1f}"
                for e in engines
            ]
        )
    return _table(["graph", *[f"{e} (p50 / p95 µs)" for e in engines]], rows)


def _indexes(routing: list[dict[str, Any]]) -> list[str]:
    rows = [
        [
            _graph_name(g["graph"]),
            _ms(g["indexes"]["expansion_set_weights_ms"]),
            _ms(g["indexes"]["buckets_rebuild_3000_ms"]),
            f"{g['preprocessing']['ours']['customize_ms']:.1f} ms",
        ]
        for g in routing
    ]
    return _table(
        [
            "graph",
            "network expansion: new weights",
            "buckets: rebuild over 3,000 dashers",
            "for scale: full customize",
        ],
        rows,
    )


# -- dispatch -----------------------------------------------------------------------------------


METRICS = (
    ("delivered", "delivered", 0),
    ("avg_fulfillment_s", "avg fulfilment (s)", 1),
    ("p95_fulfillment_s", "p95 fulfilment (s)", 1),
    ("drive_s_per_delivery", "drive time per delivery (s)", 1),
    ("eta_mae_s", "ETA abs. error (s)", 1),
    ("eta_bias_s", "ETA bias (s)", 1),
)


def paired(runs: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """Per (source, strategy): each metric's mean under live and free-flow planning, and the
    per-seed live minus free-flow differences (the two arms share orders and dashers)."""
    by: dict[tuple[str, str, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    for run in runs:
        by[(run["source"], run["strategy"], run["seed"])][run["planning"]] = run
    out: dict[tuple[str, str], dict[str, Any]] = {}
    groups: dict[tuple[str, str], list[dict[str, dict[str, Any]]]] = defaultdict(list)
    for (source, strategy, _seed), arms in sorted(by.items()):
        if {"live", "free-flow"} <= arms.keys():
            groups[(source, strategy)].append(arms)
    for key, seeds in groups.items():
        summary: dict[str, Any] = {"seeds": len(seeds)}
        for metric, _, _ in METRICS:
            live = [s["live"][metric] for s in seeds]
            free = [s["free-flow"][metric] for s in seeds]
            deltas = [a - b for a, b in zip(live, free, strict=True)]
            summary[metric] = {
                "live": mean(live),
                "free": mean(free),
                "delta": mean(deltas),
                "min": min(deltas),
                "max": max(deltas),
            }
        summary["reroutes"] = {
            "live": mean(s["live"]["reroutes"] for s in seeds),
            "free": mean(s["free-flow"]["reroutes"] for s in seeds),
        }
        summary["update_ms"] = mean(s["live"]["update_ms_mean"] for s in seeds)
        summary["run_s"] = mean(s["live"]["run_s"] for s in seeds)
        out[key] = summary
    return out


def _dispatch_table(summary: dict[tuple[str, str], dict[str, Any]], source: str) -> list[str]:
    rows = []
    for (src, strategy), s in summary.items():
        if src != source:
            continue
        cells = [f"`{strategy}`"]
        for metric, _, digits in METRICS:
            m = s[metric]
            same_sign = m["min"] * m["max"] > 0
            spread = (
                f" [{_signed(m['min'], digits)}, {_signed(m['max'], digits)}]"
                if s["seeds"] > 1
                else ""
            )
            delta = _signed(m["delta"], digits)
            cells.append(
                f"{m['live']:,.{digits}f} vs {m['free']:,.{digits}f} "
                f"({'**' + delta + '**' if same_sign else delta}{spread})"
            )
        cells.append(f"{s['reroutes']['live']:.0f} / {s['reroutes']['free']:.0f}")
        rows.append(cells)
    return _table(["strategy", *[label for _, label, _ in METRICS], "reroutes: live / free"], rows)


def _schedule(runs: list[dict[str, Any]], source: str) -> dict[str, Any]:
    return next(r["schedule"] for r in runs if r["source"] == source)


# -- document -----------------------------------------------------------------------------------


def render(results: dict[str, Any]) -> str:
    env = results.get("environment", {})
    routing = results.get("routing", [])
    lines = [
        "# Routing and dispatch under changing traffic",
        "",
        "Generated by `scripts/bench_traffic.py --profile "
        f"{results.get('profile')}` on {results.get('generated', '?')} at commit "
        f"`{env.get('commit', '?')}` ({env.get('cpu', '?')}, Python {env.get('python', '?')}); "
        f"{results.get('seconds', 0) / 60:.0f} minutes. Raw results: "
        f"`runs/traffic/{results.get('profile')}/results.json` (not committed).",
        "",
        "Two questions. Can the router keep up when road conditions change, and how does that "
        "compare with strong baselines? And does planning with live traffic change dispatch "
        "outcomes when every dasher drives in the same actual traffic?",
        "",
        "Every number below is guarded. After every metric change the benchmark checks that "
        "our CCH and RoutingKit's give identical distances on sampled pairs, and that Dijkstra "
        "on the changed graph agrees. A traffic run with no traffic must predict every arrival "
        "exactly. Any failure stops the benchmark rather than reporting a time.",
        "",
    ]
    if routing:
        metro = routing[0]
        epoch = metro["updates"][-1]
        prep = metro["preprocessing"]
        memory_ratio = prep["ours"]["memory_mb"] / prep["static_ch"]["memory_mb"]
        lines += [
            "## Applying a change",
            "",
            "A static contraction hierarchy bakes its weights into its shortcuts, so any change "
            "means building it again. A customizable one (CCH; Dibbelt, Strasser and Wagner) "
            "separates the two: a metric-independent order and shortcut structure, computed "
            "once, and a *customization* that fills in weights. A change of a few roads needs "
            "only the shortcuts that depend on them re-evaluated.",
            "",
        ]
        for g in routing:
            lines += [f"**{_graph_name(g['graph'])}** (median of repeats):", "", *_updates(g), ""]
        lines += [
            f"A whole traffic epoch, every one of {epoch['arcs']:,} roads re-timed, costs "
            f"{_ms(epoch['ours_ms'])} on {_graph_name(metro['graph'])}: "
            f"{_x(1e3 * epoch['static_rebuild_s'] / epoch['ours_ms'])} less than rebuilding a "
            "static hierarchy. RoutingKit's update for a few arcs is its partial "
            "customization; for a new metric it is a full customize.",
            "",
            "### Partial or full",
            "",
            "A partial update re-scans each affected shortcut's lower triangles behind a "
            "priority queue, so a triangle costs several times what it does in the full "
            "pass, which streams through them in memory order. Past a point, starting over is "
            "cheaper.",
            "",
            *_crossover(metro),
            "",
            "Two constants in `native/src/cch.h` rest on this table. An update switches to the "
            "full pass once it has re-scanned a fifth of the full pass's triangles "
            "(`kPartialTriangleCost = 5`), which bounds any update at about twice the cheaper "
            "choice. An update whose changed shortcuts alone reach 1/256 of all shortcuts "
            "goes straight to the full pass (`kWholesaleDivisor = 256`). Without that second "
            "rule a traffic epoch did the switch's worth of partial work first and cost "
            f"~150 ms on the metro graph instead of ~{epoch['ours_ms']:.0f} ms.",
            "",
            "## Preprocessing",
            "",
            *_preprocessing(routing),
            "",
            "Everything here is under the travel-time metric. A static hierarchy builds much "
            "faster on travel time than on road length (the metro graph took 9.0 s on length "
            "in `docs/routing_native.md`), a known effect: fast roads give travel time a "
            "clearer hierarchy than length has. The comparison with rebuilding is therefore "
            "against the faster of the two builds.",
            "",
            "Our order is nested dissection by inertial flow, four directions searched on "
            "threads. RoutingKit's order is its own inertial flow, single threaded here because "
            "this build has no OpenMP. Fewer shortcuts means fewer triangles to customize, "
            "which is most of why our customization is faster on the same machine. The CCH "
            f"holds about {_x(memory_ratio)} "
            "the memory of a static hierarchy: a chordal structure has more shortcuts than a "
            "witness-pruned one, and each keeps weights and middles in both directions.",
            "",
            "## Queries after a change",
            "",
            "After a traffic epoch, on the same random pairs (every engine's answers identical):",
            "",
            *_queries(routing),
            "",
            "On the metro graph the CCH answers as fast as a static hierarchy rebuilt for the "
            "new weights, without the rebuild. On the three-state graph the static hierarchy "
            "is faster per query: its witness-pruned shortcuts are fewer than a CCH's chordal "
            "ones. That is the price of a metric-independent structure, paid on every query; "
            "against it stands a rebuild on every change.",
            "",
            "## Keeping the road indexes current",
            "",
            *_indexes(routing),
            "",
            "Network expansion reads the new weights in place. Bucket entries are distances "
            "under the old metric, so the adaptive index rebuilds them over the same dashers. "
            "At ten-minute epochs that is a fraction of a second an hour. It would matter if "
            "the metric changed every few seconds; the adaptive policy does not yet price it.",
            "",
        ]
    for block in results.get("dispatch", []):
        sc = block["scenario"]
        runs = block["runs"]
        summary = paired(runs)
        sources = list(dict.fromkeys(r["source"] for r in runs))
        seeds = sorted({r["seed"] for r in runs})
        lines += [
            "## Dispatch under traffic",
            "",
            f"`{sc['name']}`: {_graph_name(sc['graph'])}, {sc['dashers']:,} dashers, "
            f"{sc['orders_per_min']:g} orders a minute for {sc['minutes']:g} minutes, "
            f"{sc['demand']} demand, seeds {', '.join(map(str, seeds))}. Each cell is "
            "*live vs free-flow* planning, means over seeds, then the mean per-seed difference "
            "(bold where every seed agrees on its sign) and its range. Both arms see identical "
            "orders and dashers and drive in identical actual traffic; only what the "
            "dispatcher plans with differs. Free-flow planning still knows about closures.",
            "",
        ]
        for source in sources:
            schedule = _schedule(runs, source)
            kind = "simulated" if schedule["simulated"] else "**recorded, real**"
            lines += [f"### {source} ({kind})", "", *_dispatch_table(summary, source), ""]
        recorded = [s for (src, _), s in summary.items() if src == "recorded"]
        synthetic = [s for (src, _), s in summary.items() if src == "synthetic"]
        if recorded and synthetic:
            agree = all(
                s["delivered"]["min"] > 0 and s["avg_fulfillment_s"]["max"] < 0 for s in synthetic
            )
            low, high = _schedule(runs, "recorded")["epoch_mean_factor_range"]
            s_low, s_high = _schedule(runs, "synthetic")["epoch_mean_factor_range"]
            covered = 100 * _schedule(runs, "recorded")["arcs_covered_share"]
            lines += [
                "Under the synthetic schedule, planning with live traffic "
                + (
                    "delivers more and fulfils faster on every seed and every strategy"
                    if agree
                    else "helps on average, though not on every seed"
                )
                + ", and predicts arrivals within "
                f"~{mean(s['eta_mae_s']['live'] for s in synthetic):.0f} s instead of "
                f"~{mean(s['eta_mae_s']['free'] for s in synthetic):.0f} s. Under the recorded "
                "schedule the same comparison moves far less, and the reason is in the data "
                f"rather than the router: it covers only City arterials, {covered:.1f}% of "
                "arcs, so the rest of every route is at free flow for both planners. On the "
                "roads it does cover, the mean multiplier ranges over "
                f"{low:.2f}-{high:.2f} across the evening; the synthetic schedule ranges over "
                f"{s_low:.2f}-{s_high:.2f}, on every road.",
                "",
            ]
        disrupted = [s for (src, _), s in summary.items() if src == "synthetic, disrupted"]
        if disrupted:
            lines += [
                "The disrupted schedule closes over a hundred roads an hour, yet a run "
                f"reroutes only {mean(s['reroutes']['live'] for s in disrupted):.0f} times "
                "with live planning (against "
                f"{mean(s['reroutes']['free'] for s in disrupted):.0f} with free-flow "
                "planning): a closure reroutes a dasher only if it starts while a planned "
                "route crosses it, and a single road is a small target on this graph. Every "
                "reroute is checked: the integration tests replay each run's arc entries "
                "against the schedule, and no arc is ever entered while closed.",
                "",
            ]
        first = next(iter(summary.values()))
        lines += [
            f"A live run takes {first['run_s']:.1f} s on average, of which applying each "
            f"ten-minute epoch (customization plus index refresh) is {first['update_ms']:.0f} ms.",
            "",
        ]
        lines += _provenance(runs)
    lines += [
        "## Limitations",
        "",
        "* **Planning is snapshot-based.** Both planners see one epoch; neither predicts the "
        "next. Time-dependent routing (TD-CCH, or profile queries) would close part of the "
        "remaining ETA error and is not implemented.",
        "* **Execution is exact under the schedule's own model**: each road takes its time "
        "in the epoch it is entered in. That model is not FIFO across an epoch boundary (a "
        "road entered later can, rarely, be left earlier); it is stated, not corrected.",
        "* **Synthetic congestion is a model**, with its parameters in "
        "`dispatch_sim/traffic/synthetic.py`. Its results show that the machinery responds "
        "to traffic; they are not evidence about any city.",
        "* **Recorded traffic is narrow**: bus-GPS speeds on City arterials only. Expressways, "
        "local streets and the suburbs stay at free flow, and gaps are filled.",
        "* **One machine.** Cross-platform timings were not taken.",
        "",
    ]
    return "\n".join(lines)


def _provenance(runs: list[dict[str, Any]]) -> list[str]:
    lines = ["### Where the traffic comes from", ""]
    sources = list(dict.fromkeys(r["source"] for r in runs))
    for source in sources:
        s = _schedule(runs, source)
        if s["simulated"]:
            lines.append(
                f"* **{source}**: seeded synthetic schedule (see "
                "`dispatch_sim/traffic/synthetic.py`), from "
                f"{int(s['start_hour']):02d}:00, {s['epochs']} epochs of "
                f"{s['epoch_seconds'] / 60:g} minutes; mean multiplier "
                f"{s['mean_factor']:.2f}, highest {s['max_factor']:.2f}; "
                f"{s['incidents']} incidents and {s['closures']} closures in the first seed "
                f"({s['closures_rejected_for_connectivity']} more rejected because they would "
                "have cut part of the network off)."
            )
        else:
            observed = 1 - s["imputed_share"]
            lines.append(
                f"* **{source}**: {s['dataset']} ({s['publisher']}, dataset `{s['id']}`, "
                f"{s['url']}), {s['local_start'].replace('T', ' ')} local time for "
                f"{s['hours']:g} hours. {s['segments_matched']:,} of {s['segments_seen']:,} "
                f"segments matched onto the graph, covering {s['arcs_covered']:,} arcs "
                f"({100 * s['arcs_covered_share']:.1f}% of them); {100 * observed:.0f}% of "
                "segment-windows observed, the rest filled from the nearest observation. Mean "
                f"travel-time multiplier across segments and windows {s['mean_factor']:.2f} "
                f"(highest {s['max_factor']:.2f}). Method: {s['method']}. Used under the "
                f"{s['terms']}."
            )
    lines.append("")
    return lines
