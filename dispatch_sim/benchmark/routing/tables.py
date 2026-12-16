"""Batched queries: whole distance tables, |S| sources by |T| targets.

A dispatcher rarely wants one distance. Ranking candidates for a pickup is many-to-one;
offering a dasher a set of orders is one-to-many; an assignment batch is many-to-many. The
methods measured here answer the same table in different ways:

- ``ch-buckets``: our bucket many-to-many, |S| + |T| upward searches.
- ``routingkit``: RoutingKit's targets-pinned one-to-many, once per source.
- ``ch-phast``: one PHAST field per row or column, whichever side is smaller.
- ``ch-p2p``: |S| x |T| independent point-to-point queries (small tables only).
- ``scipy``: one full Dijkstra per row or column, whichever side is smaller. This is also
  the reference: every other method must reproduce its table exactly.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.sparse.csgraph import dijkstra

from dispatch_sim.geo.road import RoadGraph

#: Point-to-point is measured only on tables up to this many cells.
P2P_CELL_LIMIT = 20_000
#: scipy fields are computed this many at a time, to bound memory on large graphs.
_CHUNK = 16


@dataclass(frozen=True, slots=True)
class TableSpec:
    sources: int
    targets: int

    @property
    def name(self) -> str:
        return f"{self.sources}x{self.targets}"


@dataclass(slots=True)
class TableResult:
    graph: str
    table: str
    sources: int
    targets: int
    method: str
    seconds: float
    us_per_cell: float
    exact: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def scipy_table(graph: RoadGraph, sources: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """The reference table: full Dijkstras on the smaller side, in integer centimetres."""
    out = np.empty((len(sources), len(targets)), dtype=np.int64)
    by_target = len(targets) <= len(sources)
    side = targets if by_target else sources
    matrix = graph._reverse if by_target else graph._csr
    for start in range(0, len(side), _CHUNK):
        chunk = side[start : start + _CHUNK]
        fields = np.atleast_2d(dijkstra(matrix, directed=True, indices=chunk))
        fields = np.where(np.isfinite(fields), fields, -1).astype(np.int64)
        for k in range(len(chunk)):
            if by_target:
                out[:, start + k] = fields[k][sources]
            else:
                out[start + k, :] = fields[k][targets]
    return out


def _phast_table(backend: Any, sources: np.ndarray, targets: np.ndarray) -> np.ndarray:
    out = np.empty((len(sources), len(targets)), dtype=np.int64)
    if len(targets) <= len(sources):
        for j, t in enumerate(targets.tolist()):
            out[:, j] = backend.field_to(t)[sources]
    else:
        for i, s in enumerate(sources.tolist()):
            out[i, :] = backend.field_from(s)[targets]
    return np.where(out == 2**32 - 1, -1, out)


def _p2p_table(backend: Any, sources: np.ndarray, targets: np.ndarray) -> np.ndarray:
    s = np.repeat(sources, len(targets))
    t = np.tile(targets, len(sources))
    dist, _ = backend.time_batch(s, t)
    return np.asarray(dist, dtype=np.int64).reshape(len(sources), len(targets))


def measure_tables(
    graph: RoadGraph,
    specs: tuple[TableSpec, ...],
    ch: Any,
    routingkit: Any | None,
    *,
    seed: int = 3,
    repeats: int = 3,
    log: Any = print,
) -> list[TableResult]:
    """Time every method on every table spec; raise if any disagrees with scipy."""
    rng = np.random.default_rng(seed)
    results: list[TableResult] = []
    for spec in specs:
        sources = rng.integers(0, len(graph), spec.sources)
        # Routes end at a junction's target node (itself, unless it has turn restrictions).
        targets = graph.target_nodes(rng.integers(0, len(graph), spec.targets))
        started = time.perf_counter()
        reference = scipy_table(graph, sources, targets)
        scipy_seconds = time.perf_counter() - started
        cells = spec.sources * spec.targets

        methods: dict[str, Any] = {
            "ch-buckets": lambda s, t: ch.table(s, t),
            "ch-phast": lambda s, t: _phast_table(ch, s, t),
        }
        if routingkit is not None:
            methods["routingkit"] = lambda s, t: routingkit.table(s, t)
        if cells <= P2P_CELL_LIMIT:
            methods["ch-p2p"] = lambda s, t: _p2p_table(ch, s, t)

        results.append(
            TableResult(
                graph.city,
                spec.name,
                spec.sources,
                spec.targets,
                "scipy",
                scipy_seconds,
                scipy_seconds * 1e6 / cells,
                True,
            )
        )
        for name, method in methods.items():
            best = float("inf")
            exact = True
            for _ in range(repeats):
                started = time.perf_counter()
                table = method(sources, targets)
                best = min(best, time.perf_counter() - started)
                exact &= bool(np.array_equal(table, reference))
            if not exact:
                raise RuntimeError(f"{name} disagrees with scipy on the {spec.name} table")
            results.append(
                TableResult(
                    graph.city,
                    spec.name,
                    spec.sources,
                    spec.targets,
                    name,
                    best,
                    best * 1e6 / cells,
                    exact,
                )
            )
        log(
            f"[{graph.city}] table {spec.name:>10}: "
            + "  ".join(
                f"{r.method} {r.seconds * 1e3:,.1f}ms" for r in results[-len(methods) - 1 :]
            )
        )
    return results
