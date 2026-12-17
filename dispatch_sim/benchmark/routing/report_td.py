"""Render docs/routing_td.md from the time-dependent routing benchmark's results.

Every number in the document comes from the results passed in; nothing is typed by hand.
"""

from __future__ import annotations

from statistics import mean
from typing import Any

from dispatch_sim.benchmark.routing.report_traffic import _graph_name, _signed, _table

PLANNER_NAMES = {
    "free-flow": "free flow",
    "snapshot": "snapshot (live)",
    "live": "snapshot (live)",
    "profile": "profile",
    "blend": "blend",
    "oracle": "oracle (perfect foresight)",
}


ORDER = ["synthetic", "recorded"]


def _in_order(by_source: dict[str, Any]) -> list[tuple[str, Any]]:
    """Simulated first, then real: the order the document explains them in."""
    return sorted(by_source.items(), key=lambda item: ORDER.index(item[0]))


def _pct(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}%"


def _us(value: float) -> str:
    return f"{value / 1000:.2f} ms" if value >= 1000 else f"{value:.0f} µs"


def _forecasts(results: dict[str, Any]) -> list[str]:
    lines = [
        "## 1. How good is each forecast?",
        "",
        "Mean absolute error of a forecast of a road group's travel time, some minutes ahead, "
        "on days the forecast was not built from (|forecast / actual - 1|, pooled over every "
        "epoch and group of the test days). Synthetic groups are a speed band in a district; "
        "recorded ones are one City segment each.",
        "",
    ]
    for name, f in _in_order(results["forecasts"]):
        source = results["sources"][name]
        horizons = list(next(iter(f["mae_pct"].values())))
        rows = [
            [PLANNER_NAMES[p], *(_pct(f["mae_pct"][p][h], 1) for h in horizons)]
            for p in ("snapshot", "profile", "blend")
        ]
        lines += [
            f"**{source['label']}.** Blend fade time {f['blend_minutes']:g} minutes, chosen on "
            "the training days alone (each left out in turn, the rest profiled).",
            "",
            *_table(["forecast", *(f"{h} min ahead" for h in horizons)], rows),
            "",
        ]
    return lines


def _quality(results: dict[str, Any]) -> list[str]:
    lines = [
        "## 2. Do better forecasts plan better routes?",
        "",
        f"Trips on the {_graph_name(results['quality_graph'])} graph, planned at a departure "
        "time with each forecast (time-dependent A* on the forecast; the free-flow and snapshot "
        "metrics are constant, so it reduces to an ordinary shortest path), then driven in the "
        "day's actual traffic. *Extra time* is the realized drive time over the oracle's, which "
        "no route can beat; *optimal* is the share of trips where it is zero; ETA error is "
        "predicted minus actual arrival. The benchmark fails if the oracle's prediction is not "
        "exactly its realized arrival, or if any planner beats it. Closures are left out here "
        "(nobody forecasts them); incidents are in.",
        "",
    ]
    for name, by_kind in _in_order(results["quality"]):
        source = results["sources"][name]
        lines += [f"**{source['label']}.**", ""]
        for kind, q in by_kind.items():
            extra = (
                f", median {100 * q['recorded_share_median']:.0f}% of the route's free-flow time "
                "on recorded roads"
                if not source["simulated"]
                else ""
            )
            lines += [
                f"*{kind.capitalize()} trips* ({q['trips']} trips, median "
                f"{q['minutes_median']:.1f} minutes{extra}):",
                "",
            ]
            rows = []
            for p in ("free-flow", "snapshot", "profile", "blend", "oracle"):
                r = q[p]
                rows.append(
                    [
                        PLANNER_NAMES[p],
                        f"{100 * r['optimal_share']:.0f}%",
                        _pct(r["extra_mean_pct"]),
                        _pct(r["extra_p95_pct"]),
                        _pct(r["extra_max_pct"], 1),
                        f"{r['eta_mae_s']:.1f} s",
                        f"{r['eta_p95_s']:.1f} s",
                        f"{_signed(r['eta_bias_s'])} s",
                    ]
                )
            lines += [
                *_table(
                    [
                        "planner",
                        "optimal",
                        "extra time: mean",
                        "p95",
                        "max",
                        "ETA error: mean abs",
                        "p95 abs",
                        "bias",
                    ],
                    rows,
                ),
                "",
            ]
    return lines


def _speed(results: dict[str, Any]) -> list[str]:
    lines = [
        "## 3. What does it cost?",
        "",
        "Earliest-arrival queries on an oracle forecast (every epoch different), departing "
        "within the run; against the same pairs on the static customizable hierarchy with the "
        "snapshot, which is what a snapshot planner pays. Latency is timed per query in C++. "
        "The benchmark fails unless every A* arrival equals Dijkstra's. *Install* puts a new "
        "forecast in place: arc times into the router, and per-arc lower bounds customized into "
        "a second hierarchy (the A* potentials). A* pays a fixed cost per query, a walk up the "
        "target's elimination-tree path and a potential for every node it reaches; a speed-up "
        "below 1 means a plain Dijkstra would have been quicker for those trips.",
        "",
    ]
    rows = []
    for g in results["speed"]:
        for kind in ("local", "long"):
            q = g[kind]
            rows.append(
                [
                    f"{_graph_name(g['graph'])}, {kind}",
                    f"{_us(q['td_astar']['p50_us'])} / {_us(q['td_astar']['p95_us'])}",
                    f"{q['td_astar']['settled_p50']:,.0f}",
                    f"{_us(q['td_dijkstra']['p50_us'])} / {_us(q['td_dijkstra']['p95_us'])}",
                    f"{q['td_dijkstra']['settled_p50']:,.0f}",
                    f"{q['td_dijkstra']['p50_us'] / q['td_astar']['p50_us']:.2f}{chr(0xD7)}",
                    f"{_us(q['static_cch']['p50_us'])} / {_us(q['static_cch']['p95_us'])}",
                ]
            )
    lines += [
        *_table(
            [
                "graph, trips",
                "TD A*: p50 / p95",
                "settled",
                "TD Dijkstra: p50 / p95",
                "settled",
                "A* speed-up (p50)",
                "static CCH (snapshot): p50 / p95",
            ],
            rows,
        ),
        "",
    ]
    rows = [
        [
            _graph_name(g["graph"]),
            f"{g['routing_arcs']:,}",
            str(g["epochs"]),
            f"{1e3 * g['install_s']:.0f} ms",
            f"{g['install_first_s']:.2f} s",
            f"{g['memory_mb']['arc_times']:.0f} MB",
            f"{g['memory_mb']['router_total']:.0f} MB",
        ]
        for g in results["speed"]
    ]
    lines += [
        *_table(
            [
                "graph",
                "routing arcs",
                "epochs",
                "install a forecast",
                "first install (builds the bounds hierarchy; order cached)",
                "arc times",
                "router + bounds hierarchy",
            ],
            rows,
        ),
        "",
    ]
    return lines


def _dispatch(results: dict[str, Any]) -> list[str]:
    runs = results.get("dispatch", [])
    if not runs:
        return []
    sc = results["dispatch_scenario"]
    lines = [
        "## 4. In dispatch",
        "",
        f"Whole runs on the {_graph_name(sc['graph'])} graph ({sc['dashers']:,} dashers, "
        f"{sc['orders_per_min']:g} orders a minute, {sc['minutes']:g} minutes, "
        f"`{sc['strategy']}`), planning every leg with each forecast and driving it in the same "
        "traffic. Assignment costs use the live snapshot under every planner, so assignments "
        "barely move; the forecast changes each leg's route and its predicted arrival. Means "
        "over the runs listed (synthetic: one per seed; recorded: one per test day). Recorded "
        "traffic changes only the City arterials it covers; a run's legs, spread over the "
        "whole metro area, rarely use them, so under it every planner's legs are nearly "
        "free-flow and nearly exactly predicted.",
        "",
    ]
    rows = []
    for source in sorted({r["source"] for r in runs}, key=ORDER.index):
        for planning in ("live", "profile", "blend", "oracle"):
            sel = [r for r in runs if r["source"] == source and r["planning"] == planning]
            if not sel:
                continue
            rows.append(
                [
                    f"{source} ({len(sel)} run{'s' if len(sel) != 1 else ''})",
                    PLANNER_NAMES[planning],
                    f"{mean(r['eta_mae_s'] for r in sel):.2f} s",
                    f"{_signed(mean(r['eta_bias_s'] for r in sel), 2)} s",
                    f"{mean(r['eta_p95_s'] for r in sel):.1f} s",
                    f"{mean(r['drive_s_per_delivery'] for r in sel):.1f} s",
                    f"{mean(r['avg_fulfillment_s'] for r in sel):.1f} s",
                    f"{sum(r['reroutes'] for r in sel)}",
                ]
            )
    lines += [
        *_table(
            [
                "traffic",
                "planning",
                "leg ETA error: mean abs",
                "bias",
                "p95 abs",
                "drive time per delivery",
                "fulfilment time",
                "reroutes",
            ],
            rows,
        ),
        "",
    ]
    return lines


METHOD = [
    "## Method and limits",
    "",
    "- **FIFO travel.** A car moves at each epoch's speed and changes speed mid-road at an "
    "epoch boundary (Ichoua, Gendreau and Potvin 2003), in integer centiseconds rounded up "
    "(`dispatch_sim/traffic/td.py`; corrections C10). Arriving later never means leaving "
    "earlier, so earliest-arrival search is exact, and the simulation drives with the same "
    "arithmetic the router plans with.",
    "- **The router.** Time-dependent Dijkstra, and A* whose potential is the exact distance "
    "to the target under each arc's fastest time over the forecast, from a second customizable "
    "hierarchy (CH-Potentials, Strasser and Zeitz 2021; `native/src/td.cpp`). Checked against "
    "brute force on tiny graphs, a pure-Python Dijkstra, and a queue-free label-correcting "
    "reference under AddressSanitizer.",
    "- **No time-dependent hierarchy.** TCH and CATCHUp store piecewise-linear travel-time "
    "functions on every shortcut; a forecast replaced every epoch would rebuild them every "
    "epoch. A* needs only the lower bounds customized into an existing hierarchy (section 3).",
    "- **Closures are not forecast.** Every planner treats the closures in force when it plans "
    "as lasting the whole trip, and knows nothing of later ones; a closure reached on the way "
    "is rerouted around, as in Phase 3.",
    "- **The recorded data is narrow.** City of Chicago speeds are estimated from bus GPS, on "
    "about 1,000 City arterial segments (1.3% of the metro graph's arcs); every other road is "
    "at free flow on every day, so real-data effects are diluted and bus speeds read slower "
    "than cars'. Four test Tuesdays are a small sample.",
    "- **Synthetic is a model.** Its days differ only by group-level noise and incidents around "
    "one fixed congestion curve: it says what the machinery does, not what a city does.",
]


def render(results: dict[str, Any]) -> str:
    env = results.get("environment", {})
    lines = [
        "# Time-dependent routing",
        "",
        "Generated by `scripts/bench_td.py --profile "
        f"{results.get('profile')}` on {results.get('generated', '?')} at commit "
        f"`{env.get('commit', '?')}` ({env.get('cpu', '?')}, Python {env.get('python', '?')}); "
        f"{results.get('seconds', 0) / 60:.0f} minutes. Raw results: "
        f"`runs/td/{results.get('profile')}/results.json` (not committed).",
        "",
        "Phase 3 planned every leg on a snapshot: the traffic in force when the leg starts, "
        "held for ever. This asks what planning on a *forecast* of the traffic over the trip "
        "is worth, with forecasts a real system could have: a profile of other days, and the "
        "present fading into that profile. Results are given separately for simulated traffic "
        "and for real (recorded) traffic, and the oracle, which knows the day's actual traffic, "
        "bounds what any forecast could achieve.",
        "",
        *_forecasts(results),
        *_quality(results),
        *_speed(results),
        *_dispatch(results),
        *METHOD,
        "",
    ]
    return "\n".join(lines)
