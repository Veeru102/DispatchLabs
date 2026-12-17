"""The routing benchmarks' headline figures, read from the committed reports.

Nothing is measured here: every number comes out of a table in ``docs/routing_*.md``, which
the benchmark scripts generate, so the web UI cannot quote a figure the reports do not hold.
A table that has moved or changed shape is an error, not a silently missing chart
(``tests/unit/test_published.py`` reads the committed reports).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

router = APIRouter(prefix="/api/benchmarks", tags=["benchmarks"])

DOCS_DIR = Path("docs")


@dataclass
class Table:
    heading: str
    #: Bold and italic caption lines since the heading, in order; the last is the table's.
    captions: list[str]
    header: list[str]
    rows: list[list[str]] = field(default_factory=list)

    def column(self, row: list[str], name: str) -> str:
        return row[self.header.index(name)]


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def tables(markdown: str) -> list[Table]:
    """Every pipe table in ``markdown``, with the heading and captions above it."""
    out: list[Table] = []
    heading, captions = "", list[str]()
    lines = markdown.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("#"):
            heading, captions = line.lstrip("#").strip(), []
        elif line.startswith("|") and i + 1 < len(lines) and lines[i + 1].startswith("|---"):
            table = Table(heading, list(captions), _cells(line))
            i += 2
            while i < len(lines) and lines[i].startswith("|"):
                table.rows.append(_cells(lines[i]))
                i += 1
            out.append(table)
            continue
        elif line.startswith("*"):
            captions.append(line)
        i += 1
    return out


_UNITS = {"ns": 1e-3, "us": 1.0, "µs": 1.0, "ms": 1e3, "s": 1e6}


def number(text: str) -> float:
    """The first number in a cell, ``**444,000x**`` 444000 and ``128 k`` 128000; a minus
    sign (ASCII or U+2212) makes it negative."""
    found = re.search(r"([\u2212-]?)([\d,]*\.?\d+)\s*(k\b)?", text)
    if not found:
        raise ValueError(f"no number in {text!r}")
    value = float(found.group(2).replace(",", ""))
    if found.group(3):
        value *= 1e3
    return -value if found.group(1) else value


def micros(text: str) -> float:
    """A duration cell (``20 ms``, ``41.9 us``, ``3.0 s``, ``0.007 ms (partial)``) in µs."""
    found = re.search(r"([\d,]*\.?\d+)\s*(ns|us|µs|ms|s)\b", text)
    if not found:
        raise ValueError(f"no duration in {text!r}")
    return float(found.group(1).replace(",", "")) * _UNITS[found.group(2)]


def _read(name: str) -> tuple[str, dict[str, str]]:
    path = DOCS_DIR / name
    if not path.is_file():
        raise HTTPException(404, f"{path} is missing: run its benchmark script")
    text = path.read_text()
    head = "\n".join(text.splitlines()[:6])
    when = re.search(r"on (\d{4}-\d{2}-\d{2})", head)
    machine = re.search(r"(Apple [^,;)]+|Intel[^,;)]+|AMD[^,;)]+)", head)
    return text, {
        "doc": f"docs/{name}",
        "generated": when.group(1) if when else "",
        "machine": machine.group(1).strip() if machine else "",
    }


def _find(found: list[Table], doc: str, *, header: str, caption: str = "") -> list[Table]:
    hits = [
        t
        for t in found
        if t.header
        and t.header[0] == header
        and (not caption or (t.captions and caption in t.captions[-1]))
    ]
    if not hits:
        raise ValueError(f"{doc}: no table starting {header!r} under {caption!r}")
    return hits


def queries() -> dict[str, Any]:
    """Random point-to-point query latency by engine, per graph (``routing_native.md``)."""
    text, source = _read("routing_native.md")
    (t,) = [x for x in tables(text) if x.heading.startswith("Headline")]
    graphs = []
    for row in t.rows:
        engines = [
            ("Dijkstra, SciPy", "`scipy-fieldcache` p50", None),
            ("Dijkstra, C++", "`native-dijkstra` p50", None),
            ("Contraction hierarchy (ours)", "`ch` p50 / p99", "ours"),
            ("RoutingKit CH", "`routingkit-ch` p50 / p99", "reference"),
        ]
        graphs.append(
            {
                "graph": t.column(row, "graph").strip("`"),
                "junctions": int(number(t.column(row, "junctions"))),
                "engines": [
                    {"name": name, "p50_us": micros(t.column(row, col)), "role": role}
                    for name, col, role in engines
                ],
                "speedup": number(t.column(row, "`ch` vs scipy")),
            }
        )
    return {**source, "graphs": graphs}


def updates() -> dict[str, Any]:
    """Applying a traffic change: our CCH, RoutingKit's, and a static rebuild
    (``routing_traffic.md``)."""
    text, source = _read("routing_traffic.md")
    graphs = []
    for t in _find(tables(text), "routing_traffic.md", header="change"):
        name = re.sub(r"\*\*(.+?)\*\*.*", r"\1", t.captions[-1])
        graphs.append(
            {
                "graph": name,
                "changes": [
                    {
                        "change": t.column(r, "change"),
                        "arcs": int(number(t.column(r, "arcs"))),
                        "partial": "partial" in t.column(r, "our CCH"),
                        "ours_us": micros(t.column(r, "our CCH")),
                        "routingkit_us": micros(t.column(r, "RoutingKit CCH")),
                        "rebuild_us": micros(t.column(r, "static CH rebuild")),
                        "speedup": number(t.column(r, "vs rebuild")),
                    }
                    for r in t.rows
                ],
            }
        )
    return {**source, "graphs": graphs}


def forecasts() -> dict[str, Any]:
    """Long trips planned on each forecast, then driven in the day's traffic
    (``routing_td.md``, section 2): simulated and recorded data."""
    text, source = _read("routing_td.md")
    sets = []
    for t in _find(tables(text), "routing_td.md", header="planner", caption="*Long trips*"):
        dataset = [c for c in t.captions if c.startswith("**")][-1]
        sets.append(
            {
                "dataset": re.sub(r"\*\*(.+?)\*\*.*", r"\1", dataset).rstrip(".:"),
                "real": "recorded" in dataset,
                "trips": t.captions[-1].replace("*", ""),
                "planners": [
                    {
                        "planner": t.column(r, "planner"),
                        "optimal_pct": number(t.column(r, "optimal")),
                        "extra_mean_pct": number(t.column(r, "extra time: mean")),
                        "eta_error_s": number(t.column(r, "ETA error: mean abs")),
                    }
                    for r in t.rows
                ],
            }
        )
    return {**source, "datasets": sets}


def concurrency() -> dict[str, Any]:
    """Readers against writers on Chicago metro, lock and snapshot
    (``routing_concurrency.md``)."""
    text, source = _read("routing_concurrency.md")
    found = tables(text)
    (scaling,) = _find(
        found, "routing_concurrency.md", header="readers", caption="**Chicago metro** ("
    )
    (mixed,) = _find(
        found, "routing_concurrency.md", header="writes", caption="**Chicago metro: readers"
    )
    return {
        **source,
        "graph": "Chicago metro",
        "scaling": [
            {
                "readers": int(number(scaling.column(r, "readers"))),
                "lock_qps": number(scaling.column(r, "lock, q/s")),
                "snapshot_qps": number(scaling.column(r, "snapshot, q/s")),
            }
            for r in scaling.rows
        ],
        "writes": [
            {
                "writes": mixed.column(r, "writes"),
                "readers": int(number(mixed.column(r, "readers"))),
                "mode": mixed.column(r, "mode"),
                "qps": number(mixed.column(r, "q/s")),
                "p99_us": micros(mixed.column(r, "p99")),
                "max_us": micros(mixed.column(r, "max")),
                "p999_corrected_us": micros(mixed.column(r, "p99.9 corrected")),
            }
            for r in mixed.rows
        ],
    }


@router.get("/routing")
def routing() -> dict[str, Any]:
    """The routing engine's published headline figures, straight from the reports."""
    return {
        "queries": queries(),
        "updates": updates(),
        "forecasts": forecasts(),
        "concurrency": concurrency(),
    }
