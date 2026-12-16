"""The native routing core, when it is installed.

``dispatch_native`` (the C++ package in ``native/``) is optional. Without it road mode runs on
scipy exactly as before; with it, :class:`~dispatch_sim.geo.road.graph.RoadGraph` routes on a
contraction hierarchy. Both answer in the same integer centimetres, so a simulation produces
the same numbers either way; ``tests/integration/test_native_routing.py`` holds that line.

A hierarchy is preprocessing, built once per graph and kept next to it on disk
(``data/<city>.ch``). The file records a fingerprint of the graph it came from, so a rebuilt
graph is never routed on a stale hierarchy: the load fails and the hierarchy is rebuilt.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:  # pragma: no cover - exercised by whichever environment the tests run in
    import dispatch_native as _native
except ImportError:  # pragma: no cover
    _native = None

#: Witness searches give up after settling this many nodes. Lower builds faster and adds
#: shortcuts; see docs/routing_native.md for the measured trade-off.
DEFAULT_WITNESS_LIMIT = 500

#: Marks an unreachable node in a one-to-all field.
UNREACHABLE_U32 = 2**32 - 1


def available() -> bool:
    return _native is not None


def module() -> Any:
    if _native is None:
        raise RuntimeError(
            "the native routing core is not installed; install it with  pip install ./native"
        )
    return _native


def hierarchy_path(graph_path: Path) -> Path:
    name = graph_path.name
    stem = name.removesuffix(".roadgraph.npz") if name.endswith(".roadgraph.npz") else name
    return graph_path.with_name(f"{stem}.ch")


@dataclass(slots=True)
class HierarchyInfo:
    path: Path | None
    loaded_from_disk: bool
    seconds: float
    stats: dict[str, Any]
    memory_bytes: int


def native_graph(indptr: np.ndarray, indices: np.ndarray, weights_cm: np.ndarray) -> Any:
    return module().Graph(
        np.ascontiguousarray(indptr, dtype=np.int64),
        np.ascontiguousarray(indices, dtype=np.int32),
        np.ascontiguousarray(weights_cm, dtype=np.uint32),
    )


def load_or_build(
    graph: Any, path: Path | None, *, witness_limit: int = DEFAULT_WITNESS_LIMIT
) -> tuple[Any, HierarchyInfo]:
    """The hierarchy for ``graph``: from ``path`` if it matches, else built (and saved there).

    Saving is best effort: a read-only data directory costs a rebuild per process, not a
    failure.
    """
    dn = module()
    started = time.perf_counter()
    if path is not None and path.is_file():
        try:
            ch = dn.ContractionHierarchy.load(str(path), graph)
        except RuntimeError:
            pass  # stale or foreign: rebuild below
        else:
            if ch.stats["witness_settle_limit"] == witness_limit:
                seconds = time.perf_counter() - started
                return ch, HierarchyInfo(path, True, seconds, ch.stats, ch.memory_bytes)
    ch = dn.ContractionHierarchy.build(graph, witness_settle_limit=witness_limit)
    seconds = time.perf_counter() - started
    if path is not None:
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            ch.save(str(tmp))
            tmp.replace(path)
        except (OSError, RuntimeError):
            tmp.unlink(missing_ok=True)
    return ch, HierarchyInfo(path, False, seconds, ch.stats, ch.memory_bytes)


# -- customizable hierarchies -----------------------------------------------------------------


def order_path(graph_path: Path) -> Path:
    """Where a graph's nested-dissection order is cached: ``data/<city>.order.npz``."""
    name = graph_path.name
    stem = name.removesuffix(".roadgraph.npz") if name.endswith(".roadgraph.npz") else name
    return graph_path.with_name(f"{stem}.order.npz")


def topology_fingerprint(indptr: np.ndarray, indices: np.ndarray) -> str:
    """A hash of the graph's shape alone. An order depends on nothing else, so changed
    weights keep it valid and a changed graph never reuses it."""
    import hashlib

    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(indptr, dtype=np.int64).tobytes())
    digest.update(np.ascontiguousarray(indices, dtype=np.int32).tobytes())
    return digest.hexdigest()


@dataclass(slots=True)
class OrderInfo:
    path: Path | None
    loaded_from_disk: bool
    seconds: float
    stats: dict[str, Any]


def load_or_build_order(
    graph: Any, lat: np.ndarray, lon: np.ndarray, path: Path | None, fingerprint: str
) -> tuple[np.ndarray, OrderInfo]:
    """The metric-independent order for a customizable hierarchy: cached at ``path`` when it
    was computed for this exact topology, else computed (and cached, best effort)."""
    started = time.perf_counter()
    if path is not None and path.is_file():
        try:
            with np.load(path, allow_pickle=False) as blob:
                if str(blob["fingerprint"]) == fingerprint:
                    order = blob["order"].astype(np.uint32)
                    return order, OrderInfo(path, True, time.perf_counter() - started, {})
        except (OSError, KeyError, ValueError):
            pass  # unreadable or foreign: recompute below
    # Longitude scaled by cos(latitude): a local isotropic projection, all inertial flow needs.
    x = np.asarray(lon, dtype=np.float64) * np.cos(np.radians(float(np.mean(lat))))
    y = np.asarray(lat, dtype=np.float64)
    order, stats = module().nested_dissection_order(graph, x, y)
    order = np.asarray(order, dtype=np.uint32)
    if path is not None:
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
        try:
            np.savez(tmp, order=order, fingerprint=np.array(fingerprint))
            tmp.replace(path)
        except OSError:
            tmp.unlink(missing_ok=True)
    return order, OrderInfo(path, False, time.perf_counter() - started, dict(stats))
