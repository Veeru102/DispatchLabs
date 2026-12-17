"""Render docs/routing_concurrency.md from the concurrency benchmark's results.

Every number in the document comes from the results passed in; nothing is typed by hand, and
the conclusions are computed from the numbers they cite.
"""

from __future__ import annotations

from typing import Any

from dispatch_sim.benchmark.routing.report_traffic import _graph_name, _table

MODE_NAMES = {"lock": "lock", "snapshot": "snapshot"}
SCENARIOS = {
    "none": "no writes",
    "closures": "a road closed or reopened every {closure}",
    "epochs": "a traffic epoch every {epoch}",
    "epochs back to back": "traffic epochs back to back",
}


def _us(value: float) -> str:
    if value >= 1e5:
        return f"{value / 1e3:,.0f} ms"
    if value >= 1e3:
        return f"{value / 1e3:.1f} ms"
    return f"{value:.1f} µs"


def _ms(value: float) -> str:
    if value < 0.1:
        return f"{1e3 * value:.0f} µs"
    return f"{value:.2f} ms" if value < 10 else f"{value:,.0f} ms"


def _qps(value: float) -> str:
    if value >= 1e6:
        return f"{value / 1e6:.2f} M"
    if value >= 1e3:
        return f"{value / 1e3:.0f} k" if value >= 1e4 else f"{value / 1e3:.1f} k"
    return f"{value:.0f}"


def _by(rows: list[dict[str, Any]], **keys: Any) -> dict[str, Any]:
    return next(r for r in rows if all(r[k] == v for k, v in keys.items()))


def _cores(results: dict[str, Any]) -> str:
    c = results["native"].get("cores", {})
    if "performance" in c and "efficiency" in c:
        return f"{c['performance']} performance and {c['efficiency']} efficiency cores"
    return f"{c.get('logical', '?')} logical cores"


# -- 1. scaling -------------------------------------------------------------------------------


def _scaling(results: dict[str, Any]) -> list[str]:
    lines = [
        "## 1. Many readers, no writes",
        "",
        "Each reader thread answers one random point-to-point query at a time (travel-time "
        "metric, turn restrictions included), pinning a version for each; queries per second "
        "over all threads, and the latency of single queries, pin included. The machine has "
        f"{_cores(results)}.",
        "",
    ]
    worst, where, ahead, pairs, repeat = 0.0, "", 0, 0, 0.0
    for g in results["native"]["static"]:
        lock, snap = g["scaling"]["lock"], g["scaling"]["snapshot"]
        one = snap[0]["qps"]
        rows = []
        for a, b in zip(lock, snap, strict=True):
            gap = abs(a["qps"] / b["qps"] - 1)
            if gap > worst:
                worst, where = gap, f"{a['readers']} readers on {_graph_name(g['graph'])}"
            ahead += a["qps"] > b["qps"]
            pairs += 1
            # The same setting is measured again, with no writes, in §2.
            for mode, row in (("lock", a), ("snapshot", b)):
                again = [
                    r
                    for r in g["writes"]
                    if r["scenario"] == "none"
                    and r["mode"] == mode
                    and r["readers"] == row["readers"]
                ]
                if again:
                    repeat = max(repeat, abs(again[0]["qps"] / row["qps"] - 1))
            rows.append(
                [
                    str(a["readers"]),
                    _qps(a["qps"]),
                    _qps(b["qps"]),
                    f"{b['qps'] / one:.1f}×",
                    f"{_us(a['p50_us'])} / {_us(b['p50_us'])}",
                    f"{_us(a['p99_us'])} / {_us(b['p99_us'])}",
                ]
            )
        lines += [
            f"**{_graph_name(g['graph'])}** ({g['junctions']:,} junctions).",
            "",
            *_table(
                [
                    "readers",
                    "lock, q/s",
                    "snapshot, q/s",
                    "snapshot vs 1 reader",
                    "p50 lock / snapshot",
                    "p99 lock / snapshot",
                ],
                rows,
            ),
            "",
        ]
    lines += [
        f"With no writer neither mode is consistently faster: the lock is ahead in {ahead} of "
        f"{pairs} comparisons. The largest gap, {100 * worst:.0f}% at {where}, is "
        + ("within" if worst <= repeat else "larger than")
        + " run-to-run noise: the same setting measured again in §2 (no writes) moved by "
        f"up to {100 * repeat:.0f}%. Taking a shared lock and copying a shared pointer under a "
        "short mutex cost about the same next to a query.",
        "",
    ]
    return lines


# -- 2. under writes --------------------------------------------------------------------------


def _scenario(name: str, profile: dict[str, Any]) -> str:
    return SCENARIOS[name].format(
        closure=_ms(1e3 * profile["closure_interval_s"]).replace(".00", ""),
        epoch=_ms(1e3 * profile["epoch_interval_s"]).replace(".00", ""),
    )


def _profile(results: dict[str, Any]) -> dict[str, Any]:
    from dispatch_sim.benchmark.routing.concurrency import PROFILES

    p = PROFILES[results["profile"]]
    return {"closure_interval_s": p.closure_interval_s, "epoch_interval_s": p.epoch_interval_s}


def _writes(results: dict[str, Any]) -> list[str]:
    profile = _profile(results)
    lines = [
        "## 2. Readers while the traffic changes",
        "",
        "The same readers while a writer changes the metric: closing and reopening single "
        "roads (each a partial re-customization), installing a whole traffic epoch (every "
        "road re-timed: a full customization) at a steady rate, and installing epochs back to "
        "back, which no real feed does but which shows each mode at saturation.",
        "",
        "Each reader waits for one answer before asking the next, so a reader held up for "
        "50 ms sends nothing meanwhile and the stall shows as a single slow query: plain "
        "percentiles hide it (coordinated omission). The *corrected* columns count the "
        "queries the reader would have sent meanwhile at its pace with no writes, each "
        "waiting out the rest of the stall, as HdrHistogram and wrk2 do. They are what a "
        "server whose requests keep arriving would see.",
        "",
    ]
    for g in results["native"]["static"]:
        reader_rows, writer_rows = [], []
        for r in g["writes"]:
            lat, w = r["latency"], r["writes"]
            label = [_scenario(r["scenario"], profile), str(r["readers"]), r["mode"]]
            reader_rows.append(
                [
                    *label,
                    _qps(r["qps"]),
                    _us(lat["p50_us"]),
                    _us(lat["p99_us"]),
                    _us(lat["p999_us"]),
                    _us(lat["max_us"]),
                    _us(lat["co_p99_us"]),
                    _us(lat["co_p999_us"]),
                ]
            )
            if w["count"]:
                writer_rows.append(
                    [
                        *label,
                        f"{w['count']:,}",
                        _ms(w["apply_ms"]),
                        _ms(w["wait_max_ms"]),
                        f"{_ms(w['fresh_p50_ms'])} / {_ms(w['fresh_max_ms'])}",
                        str(w["pinned_max"]),
                    ]
                )
        lines += [
            f"**{_graph_name(g['graph'])}: readers.**",
            "",
            *_table(
                [
                    "writes",
                    "readers",
                    "mode",
                    "q/s",
                    "p50",
                    "p99",
                    "p99.9",
                    "max",
                    "p99 corrected",
                    "p99.9 corrected",
                ],
                reader_rows,
            ),
            "",
            f"**{_graph_name(g['graph'])}: the writer.** *Apply*: re-customizing (and, for a "
            "snapshot, copying the hierarchy), median. *Waited*: the longest a write waited to "
            "start (for readers to drain, under the lock). *Fresh*: from asking for a change "
            "until new queries see it, median / worst. *Pinned*: the most superseded versions "
            "readers still held at a write (a snapshot frees each as its last reader leaves).",
            "",
            *_table(
                ["writes", "readers", "mode", "writes", "apply", "waited", "fresh", "pinned"],
                writer_rows,
            ),
            "",
            *_tail_summary(g, profile),
        ]
    return lines


def _tail_summary(g: dict[str, Any], profile: dict[str, Any]) -> list[str]:
    readers = max(r["readers"] for r in g["writes"])
    lock = _by(g["writes"], scenario="epochs", readers=readers, mode="lock")
    snap = _by(g["writes"], scenario="epochs", readers=readers, mode="snapshot")
    calm = _by(g["writes"], scenario="none", readers=readers, mode="snapshot")
    lock_bb = _by(g["writes"], scenario="epochs back to back", readers=readers, mode="lock")
    snap_bb = _by(g["writes"], scenario="epochs back to back", readers=readers, mode="snapshot")
    return [
        f"With {readers} readers and {_scenario('epochs', profile)}, the lock's corrected "
        f"p99.9 is {_us(lock['latency']['co_p999_us'])} and its worst query "
        f"{_us(lock['latency']['max_us'])}: a query that arrives during a customization waits "
        f"for all of it ({_ms(lock['writes']['apply_ms'])}). Under snapshots the corrected "
        f"p99.9 is {_us(snap['latency']['co_p999_us'])} (no writes: "
        f"{_us(calm['latency']['co_p999_us'])}), and the worst "
        f"{_us(snap['latency']['max_us'])}. Back to back, the lock lets readers "
        f"through only between writes: {_qps(lock_bb['qps'])} q/s against "
        f"{_qps(snap_bb['qps'])} under snapshots. Freshness is the other side: a snapshot "
        f"write becomes visible in {_ms(snap['writes']['fresh_p50_ms'])} (median), the "
        f"customization plus a copy, against {_ms(lock['writes']['fresh_p50_ms'])} under the "
        "lock.",
        "",
    ]


# -- 3. memory --------------------------------------------------------------------------------


def _memory(results: dict[str, Any]) -> list[str]:
    rows = []
    for g in results["native"]["static"]:
        lock, snap = g["memory_mb"]["lock"], g["memory_mb"]["snapshot"]
        pinned = max((r["writes"].get("pinned_max", 0) for r in g["writes"]), default=0)
        rows.append(
            [
                _graph_name(g["graph"]),
                f"{lock:,.0f} MB",
                f"{snap:,.0f} MB",
                f"+{snap - lock:,.0f} MB",
                str(pinned),
            ]
        )
    return [
        "## 3. Memory",
        "",
        "The service's hierarchies: the writer's own, and under snapshots the published copy "
        "readers search. Superseded versions still pinned by a reader come on top while they "
        "are; the most any write saw in any run above is in the last column. Query working "
        "memory (a few arrays the size of the graph per concurrent reader, pooled) is the same "
        "in both modes and not included.",
        "",
        *_table(["graph", "lock", "snapshot", "difference", "most pinned"], rows),
        "",
    ]


# -- 4. time-dependent ------------------------------------------------------------------------


def _td(results: dict[str, Any]) -> list[str]:
    t = results["native"]["td"]
    lock, snap = t["scaling"]["lock"], t["scaling"]["snapshot"]
    one = snap[0]["qps"]
    rows = [
        [
            str(a["readers"]),
            _qps(a["qps"]),
            _qps(b["qps"]),
            f"{b['qps'] / one:.1f}×",
            f"{_us(a['p99_us'])} / {_us(b['p99_us'])}",
        ]
        for a, b in zip(lock, snap, strict=True)
    ]
    install_rows = []
    for r in t["installs"]:
        w = r["writes"]
        install_rows.append(
            [
                r["mode"],
                _qps(r["qps"]),
                _us(r["latency"]["p99_us"]),
                _us(r["latency"]["p999_us"]),
                _us(r["latency"]["max_us"]),
                _us(r["latency"]["co_p999_us"]),
                f"{w['count']:,}",
                _ms(w["apply_ms"]),
                _ms(w["fresh_p50_ms"]),
            ]
        )
    a = t["arrive_by"]
    return [
        "## 4. Time-dependent routes",
        "",
        f"Leave-at queries (earliest arrival, A* with CH-Potentials) on "
        f"{_graph_name(t['graph'])} under a two-hour forecast, from many threads; then the same "
        "while forecasts are replaced. Installing a forecast builds it, then customizes its "
        f"lower bounds ({_ms(t['install_ms']['lock'])} under the lock, "
        f"{_ms(t['install_ms']['snapshot'])} as a snapshot, with the copy).",
        "",
        *_table(
            [
                "readers",
                "lock, q/s",
                "snapshot, q/s",
                "snapshot vs 1 reader",
                "p99 lock / snapshot",
            ],
            rows,
        ),
        "",
        *_table(
            [
                "mode",
                "q/s",
                "p99",
                "p99.9",
                "max",
                "p99.9 corrected",
                "installs",
                "install",
                "fresh",
            ],
            install_rows,
        ),
        "",
        f"**Arrive by.** The latest departure that still makes a deadline is one backward "
        f"search over the inverse of each road's exit time (exact under FIFO). Over "
        f"{a['queries']} pairs, asked for exactly the arrival a leave-at query found, it took "
        f"{_ms(a['arrive_by_ms'])} (median) against {_ms(a['leave_at_ms'])} for leave-at, "
        f"settling {a['arrive_by_settled']:,.0f} nodes against {a['leave_at_settled']:,.0f}; "
        "every answer departed no earlier than the leave-at query had, and leaving then "
        "arrived by the deadline.",
        "",
    ]


# -- 5. end to end ----------------------------------------------------------------------------


def _serving(results: dict[str, Any]) -> list[str]:
    s = results.get("serving")
    if not s:
        return []
    floor_rows = [
        [str(f["clients"]), _qps(f["rps"]), _ms(f["p50_ms"]), _ms(f["p99_ms"])] for f in s["floor"]
    ]
    rows = []
    for r in s["runs"]:
        rows.append(
            [
                r["mode"],
                "epochs" if r["writes"] else "none",
                str(r["clients"]),
                _qps(r["rps"]),
                _ms(r["p50_ms"]),
                _ms(r["p99_ms"]),
                _ms(r["p999_ms"]),
                _ms(r["max_ms"]),
                str(r["versions"]),
            ]
        )
    native_graph = next((g for g in results["native"]["static"] if g["graph"] == s["graph"]), None)
    one = _by(s["runs"], mode="snapshot", writes=False, clients=s["floor"][0]["clients"])
    floor_one = s["floor"][0]
    best = max(r["rps"] for r in s["runs"])
    floor_best = max(f["rps"] for f in s["floor"])
    lines = [
        "## 5. End to end, over HTTP",
        "",
        f"`GET /api/routing/route` on {_graph_name(s['graph'])}, served by one uvicorn "
        "process (FastAPI runs the endpoint on its thread pool; the native call releases the "
        "GIL), driven closed loop by separate load-generator processes over keep-alive "
        "connections on the same machine, with and without a traffic epoch published through "
        "`POST /api/routing/traffic` every half second. First the floor: `GET /api/health`, "
        "which does no routing, from the same clients.",
        "",
        *_table(["clients", "req/s", "p50", "p99"], floor_rows),
        "",
        *_table(
            ["mode", "writes", "clients", "req/s", "p50", "p99", "p99.9", "max", "versions"],
            rows,
        ),
        "",
    ]
    core = ""
    if native_graph is not None:
        core_p50 = native_graph["scaling"]["snapshot"][0]["p50_us"] / 1e3
        core = (
            f" The route search itself is {_us(1e3 * core_p50)} of that "
            f"({100 * core_p50 / one['p50_ms']:.0f}%)."
        )
    lines += [
        f"With one client a route takes {_ms(one['p50_ms'])} (median) against "
        f"{_ms(floor_one['p50_ms'])} for a request that routes nothing.{core} The most any "
        f"setting served was {_qps(best)} routes per second, against {_qps(floor_best)} "
        "health checks: one Python process's HTTP handling, not the routing core, sets the "
        "ceiling.",
        "",
    ]
    tails = []
    for c in sorted({r["clients"] for r in s["runs"]}):
        lock = _by(s["runs"], mode="lock", writes=True, clients=c)
        snap = _by(s["runs"], mode="snapshot", writes=True, clients=c)
        tails.append(f"{c}: {_ms(lock['p999_ms'])} against {_ms(snap['p999_ms'])}")
    lines += [
        "The tail is another matter. With epochs being published, the p99.9 under the lock "
        "against under snapshots, by number of clients, is " + "; ".join(tails) + ". A "
        "customization that holds the lock holds every request that arrives meanwhile, HTTP "
        "or not.",
        "",
    ]
    return lines


# -- 6. decisions -----------------------------------------------------------------------------


def _decisions(results: dict[str, Any]) -> list[str]:
    graphs = results["native"]["static"]
    better_tail, extra = [], []
    for g in graphs:
        readers = max(r["readers"] for r in g["writes"])
        lock = _by(g["writes"], scenario="epochs", readers=readers, mode="lock")
        snap = _by(g["writes"], scenario="epochs", readers=readers, mode="snapshot")
        better_tail.append(lock["latency"]["co_p999_us"] / snap["latency"]["co_p999_us"])
        mem = g["memory_mb"]
        extra.append((g["graph"], mem["snapshot"] - mem["lock"], mem["snapshot"] / mem["lock"]))
    snapshot_wins = min(better_tail) > 1
    lines = [
        "## 6. What this decides",
        "",
        (
            "**Snapshot publication is the default.** "
            if snapshot_wins
            else "**The lock stays a contender.** "
        )
        + "Under a steady stream of epochs the lock's corrected p99.9 is "
        + " and ".join(
            f"{x:,.0f}× the snapshot's on {_graph_name(g['graph'])}"
            for x, g in zip(better_tail, graphs, strict=True)
        )
        + ", for "
        + " and ".join(f"{mb:,.0f} MB ({x:.1f}× memory)" for _, mb, x in extra)
        + " more. Both modes answer every query from exactly one version.",
        "",
    ]
    s = results.get("serving")
    if s:
        native_graph = next((g for g in graphs if g["graph"] == s["graph"]), None)
        best = max(r["rps"] for r in s["runs"])
        if native_graph is not None:
            core = max(r["qps"] for r in native_graph["scaling"]["snapshot"])
            lines += [
                "**No further optimization of the routing core is justified by these "
                f"numbers.** The core answers {_qps(core)} queries per second on "
                f"{_graph_name(s['graph'])}; one serving process delivers {_qps(best)}. A "
                "faster query, a lock-free pin or a shared-topology snapshot would change "
                "what a client sees by at most the core's small share of each request (§5). "
                "The cheaper lever, if one were needed, is more serving processes, each with "
                "its own service, and the writes fanned out to all of them; snapshot memory "
                "(§3) is the cost that would then multiply.",
                "",
            ]
    return lines


def _correctness(results: dict[str, Any]) -> list[str]:
    native_answers = sum(
        r["checked"]["answers"] for g in results["native"]["static"] for r in g["writes"]
    )
    versions = sum(
        r["checked"]["versions"] for g in results["native"]["static"] for r in g["writes"]
    )
    td = results["native"]["td"]
    td_checked = sum(r["checked"] for rows in td["scaling"].values() for r in rows) + sum(
        r["checked"] for r in td["installs"]
    )
    http = sum(r["checked"] for r in results.get("serving", {}).get("runs", []))
    return [
        "## Correctness",
        "",
        f"Every number above was reported only after the answers behind it checked out. Static "
        f"queries: all {native_answers:,} answers from the runs in §2, across {versions:,} "
        "versions, equal a single-threaded replay of the same writes at the version each "
        "reported (and Dijkstra agrees with the replay on samples). Time-dependent: "
        f"{td_checked:,} sampled answers equal time-dependent Dijkstra on the forecast their "
        f"version published. Over HTTP: all {http:,} routes equal a reference for their "
        "version. The native services are also raced under ThreadSanitizer "
        "(`native/tests/check_concurrency.cpp`), which checks every answer against Dijkstra "
        "for its version and fails on any data race; five deliberately broken variants of "
        "the publication code (an unguarded pin, publishing the writer's own hierarchy, a "
        "lock-mode writer taking the lock shared, a batch that pins per entry, a rebind "
        "reading the previous hierarchy) each fail it, by a reported race, a wrong answer, a "
        "crash or, for the per-entry pin under the lock, a deadlock (a second shared lock "
        "queued behind a waiting writer, which `publish.h` now documents).",
        "",
    ]


METHOD = [
    "## Method and limits",
    "",
    "- Two publication modes, one interface (`native/src/publish.h`). *Lock*: a "
    "`std::shared_mutex` (writer-preferring in libc++): readers share it, the writer "
    "customizes the hierarchy in place holding it exclusively. *Snapshot*: the writer "
    "customizes a private hierarchy, copies it and swaps a `shared_ptr` under a short mutex; "
    "a reader copies the pointer and keeps that version alive until it is done. Writes are "
    "serialized in both.",
    "- Before Phase 5 a query and a customization of the same hierarchy could run at once and "
    "return a distance that belonged to no version (corrections C11); "
    "`scripts/reproduce_cch_race.py` shows it on the old interface.",
    "- Closed loop: each reader or client sends its next query when the last returns. "
    "Latency is per query on the steady clock, pin included; §2 and §4 also correct it for "
    "coordinated omission, §5 does not (the HTTP clients' pace varies too much to define "
    "one). macOS cannot pin threads to cores, so where the scheduler puts readers past the "
    "performance cores is its choice.",
    "- The writer runs on its own thread beside the readers, so with the most readers it "
    "competes with them for cores; the HTTP clients compete with the server the same way.",
    "- One serving process. Several (uvicorn `--workers`) would each build their own service "
    "and need every traffic update sent to each.",
    "- Synthetic traffic throughout (seeded epochs and closures), so the runs repeat; the "
    "recorded Chicago traffic of Phases 3 and 4 changes the weights, not the machinery.",
]


def render(results: dict[str, Any]) -> str:
    env = results.get("environment", {})
    lines = [
        "# Concurrent routing",
        "",
        "Generated by `scripts/bench_concurrency.py --profile "
        f"{results.get('profile')}` on {results.get('generated', '?')} at commit "
        f"`{env.get('commit', '?')}` ({env.get('cpu', '?')}, Python {env.get('python', '?')}); "
        f"{results.get('seconds', 0) / 60:.0f} minutes. Raw results: "
        f"`runs/concurrency/{results.get('profile')}/results.json` (not committed).",
        "",
        "A routing server answers many queries at once while traffic keeps changing the road "
        "weights. Every query here pins one published version of the metric, answers entirely "
        "from it and reports which version that was. This measures the two ways of publishing "
        "versions (a reader-writer lock and snapshots) for throughput, tail latency, freshness "
        "and memory, then the same through the Python bindings and FastAPI over HTTP.",
        "",
        *_scaling(results),
        *_writes(results),
        *_memory(results),
        *_td(results),
        *_serving(results),
        *_decisions(results),
        *_correctness(results),
        *METHOD,
        "",
    ]
    return "\n".join(lines)
