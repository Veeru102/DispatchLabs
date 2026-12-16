"""Turn restrictions: which turns a car may not make, and a graph that routes around them.

OpenStreetMap records a turn restriction as a relation: arrive on the ``from`` way, at the
``via`` node, and you may not (``no_*``), or may only (``only_*``), continue onto the ``to``
way. A graph whose nodes are junctions cannot say that: every route through a junction can
take every road out of it. Ignoring restrictions made 3.1% of dispatch-length routes on the
Chicago metro graph include a forbidden turn by distance, and 6.0% by travel time
(``docs/corrections.md``, C9).

**How the router honours them without changing.** Only junctions that have a restriction
are expanded, and every routing algorithm keeps seeing an ordinary graph:

* each road *into* a restricted junction that has a forbidden turn arrives at its own copy
  of the junction, whose outgoing roads are just the permitted ones;
* every restricted junction gets an *arrival* node, reached at no cost from the junction and
  from each copy, with no roads out. A route to the junction ends there.

A route *from* a junction starts at the junction itself and may leave by any road: a dasher
who has stopped there can turn around. Roads into the junction with no forbidden turn still
arrive at the junction itself. On the metro graph this adds a few thousand nodes to 209k.

The graph's public view does not change: junction ids, arc ids, weights, lengths and
geometry all stay in the original numbering, and :class:`RoutingGraph` maps between the two.

**Matching OSM onto the graph** (:func:`match_osm`). The graph does not keep OSM ids, so a
restriction is placed by coordinate: its via node is a junction, and the from-way's node next
to the via node is the second-last shape point of an arc into that junction (the to-way's,
the second shape point of an arc out of it). Both sides hold float32 coordinates converted
the same way, so a match is exact or absent. Restrictions for other vehicles
(``restriction:hgv``), with the car exempted (``except=motorcar``), conditional on time
(``restriction:conditional``) or with a via *way* are counted and not applied.

A restriction set is applied only if every junction can still reach every other: a
restriction whose junction would strand a route is dropped, and counted.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

if TYPE_CHECKING:
    from dispatch_sim.geo.road.graph import RoadGraph

#: Modes a restriction can be scoped to that are not a delivery car.
_CAR_EXEMPTIONS = {"motorcar", "motor_vehicle", "vehicle"}


@dataclass(frozen=True)
class TurnRestrictions:
    """Forbidden turns as ``(from_arc, to_arc)`` pairs in the original arc numbering,
    sorted and unique, and how they were obtained."""

    from_arc: np.ndarray
    to_arc: np.ndarray
    info: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.from_arc.shape != self.to_arc.shape:
            raise ValueError("one to-arc per from-arc")

    def __len__(self) -> int:
        return len(self.from_arc)

    @classmethod
    def from_pairs(cls, pairs: Any, info: dict[str, Any] | None = None) -> TurnRestrictions:
        array = np.unique(np.asarray(list(pairs), dtype=np.int64).reshape(-1, 2), axis=0)
        return cls(array[:, 0].copy(), array[:, 1].copy(), dict(info or {}))

    def without_junctions(self, heads: np.ndarray, junctions: np.ndarray) -> TurnRestrictions:
        keep = ~np.isin(heads[self.from_arc], junctions)
        return TurnRestrictions(self.from_arc[keep], self.to_arc[keep], dict(self.info))


@dataclass(frozen=True)
class RoutingGraph:
    """The graph the router searches. Nodes ``0..n-1`` are the junctions themselves."""

    indptr: np.ndarray
    heads: np.ndarray
    #: The original arc each routing arc stands for; -1 for an arrival arc (cost 0).
    origin: np.ndarray
    #: Per junction, the node a route *to* it ends at (the junction itself if unrestricted).
    target: np.ndarray
    #: Per routing node, the junction it stands for.
    junction_of: np.ndarray
    junctions: int
    #: Per original arc, the copy of its head reached by arriving along it (-1: none).
    copy_of: np.ndarray | None = None

    @property
    def nodes(self) -> int:
        return len(self.indptr) - 1

    @property
    def expanded(self) -> bool:
        return self.nodes != self.junctions

    def weights(self, original: np.ndarray) -> np.ndarray:
        """Routing-arc weights from original-arc weights (0 on arrival arcs)."""
        if not self.expanded:
            return np.asarray(original)
        out = np.zeros(len(self.origin), dtype=original.dtype)
        real = self.origin >= 0
        out[real] = original[self.origin[real]]
        return out

    def start_node(self, junction: int, arrived_by: int | None = None) -> int:
        """Where a route from ``junction`` starts: the junction itself for a dasher who has
        stopped there, or the copy reached along ``arrived_by`` for one passing through."""
        if arrived_by is None or self.copy_of is None or self.copy_of[arrived_by] < 0:
            return junction
        return int(self.copy_of[arrived_by])

    def routing_arcs_of(self, original_arcs: np.ndarray) -> np.ndarray:
        """Every routing arc that stands for one of ``original_arcs``."""
        if not self.expanded:
            return np.asarray(original_arcs, dtype=np.int64)
        return np.flatnonzero(np.isin(self.origin, original_arcs))


def identity(indptr: np.ndarray, heads: np.ndarray) -> RoutingGraph:
    n = len(indptr) - 1
    return RoutingGraph(
        indptr=np.asarray(indptr, dtype=np.int64),
        heads=np.asarray(heads, dtype=np.int64),
        origin=np.arange(len(heads), dtype=np.int64),
        target=np.arange(n, dtype=np.int64),
        junction_of=np.arange(n, dtype=np.int64),
        junctions=n,
    )


def expand(indptr: np.ndarray, heads: np.ndarray, restrictions: TurnRestrictions) -> RoutingGraph:
    """The routing graph for ``restrictions`` over the graph ``(indptr, heads)``."""
    indptr = np.asarray(indptr, dtype=np.int64)
    heads = np.asarray(heads, dtype=np.int64)
    if not len(restrictions):
        return identity(indptr, heads)
    n = len(indptr) - 1
    tails = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
    if (heads[restrictions.from_arc] != tails[restrictions.to_arc]).any():
        raise ValueError("a restriction's arcs do not meet at a junction")

    restricted_in = np.unique(restrictions.from_arc)  # arcs that arrive at a copy
    restricted = np.unique(heads[restricted_in])  # junctions with an arrival node
    copy_of = np.full(len(heads), -1, dtype=np.int64)
    copy_of[restricted_in] = n + np.arange(len(restricted_in))
    arrival = np.full(n, -1, dtype=np.int64)
    arrival[restricted] = n + len(restricted_in) + np.arange(len(restricted))
    forbidden = set(zip(restrictions.from_arc.tolist(), restrictions.to_arc.tolist(), strict=True))

    def head_of(arc: int) -> int:
        return int(copy_of[arc]) if copy_of[arc] >= 0 else int(heads[arc])

    out_heads: list[int] = []
    out_origin: list[int] = []
    counts: list[int] = []

    def node(arcs: list[int], arrive_at: int) -> None:
        for b in arcs:
            out_heads.append(head_of(b))
            out_origin.append(b)
        if arrive_at >= 0:
            out_heads.append(arrive_at)
            out_origin.append(-1)
        counts.append(len(arcs) + (arrive_at >= 0))

    for v in range(n):  # the junction itself: every road out, and its arrival node
        node(list(range(indptr[v], indptr[v + 1])), int(arrival[v]))
    for a in restricted_in.tolist():  # a copy: the roads permitted after arriving by `a`
        v = int(heads[a])
        node(
            [b for b in range(indptr[v], indptr[v + 1]) if (a, b) not in forbidden],
            int(arrival[v]),
        )
    for _ in restricted:  # an arrival node: no roads out
        node([], -1)

    target = np.arange(n, dtype=np.int64)
    target[restricted] = arrival[restricted]
    junction_of = np.concatenate(
        [np.arange(n, dtype=np.int64), heads[restricted_in], restricted.astype(np.int64)]
    )
    return RoutingGraph(
        indptr=np.concatenate(([0], np.cumsum(counts))).astype(np.int64),
        heads=np.asarray(out_heads, dtype=np.int64),
        origin=np.asarray(out_origin, dtype=np.int64),
        target=target,
        junction_of=junction_of,
        junctions=n,
        copy_of=copy_of,
    )


def stranded(routing: RoutingGraph, open_arcs: np.ndarray | None = None) -> np.ndarray:
    """Junctions some other junction can no longer reach, or that can no longer leave.

    Every route starts at a junction node and ends at a target node. Both sets are served
    when the largest strongly connected component is entered by every start and reaches
    every target: then start -> component -> target for any pair.
    """
    m = routing.nodes
    tails = np.repeat(np.arange(m, dtype=np.int64), np.diff(routing.indptr))
    heads = routing.heads
    if open_arcs is not None:  # routing arcs still usable (closures removed)
        tails, heads = tails[open_arcs], heads[open_arcs]
    matrix = csr_matrix((np.ones(len(tails)), (tails, heads)), shape=(m, m))
    _, label = connected_components(matrix, directed=True, connection="strong")
    big = np.bincount(label).argmax()
    inside = label == big
    leaves = np.zeros(m, dtype=bool)  # some arc out of the node enters the component
    np.logical_or.at(leaves, tails, inside[heads])
    entered = np.zeros(m, dtype=bool)  # some arc from the component arrives here
    np.logical_or.at(entered, heads, inside[tails])
    starts = np.arange(routing.junctions)
    ok_start = inside[starts] | leaves[starts]
    ok_end = inside[routing.target] | entered[routing.target]
    return np.flatnonzero(~(ok_start & ok_end))


def connected(
    indptr: np.ndarray, heads: np.ndarray, restrictions: TurnRestrictions
) -> tuple[TurnRestrictions, int]:
    """``restrictions`` without those whose junction would strand a route, and how many
    were dropped. Drops whole junctions until the graph serves every pair."""
    heads = np.asarray(heads, dtype=np.int64)
    dropped = 0
    while True:
        bad = stranded(expand(indptr, heads, restrictions))
        if not len(bad):
            return restrictions, dropped
        # A stranded junction is fixed by lifting restrictions at it or at its neighbours.
        tails = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
        near = np.unique(
            np.concatenate([bad, heads[np.isin(tails, bad)], tails[np.isin(heads, bad)]])
        )
        before = len(restrictions)
        restrictions = restrictions.without_junctions(heads, near)
        if len(restrictions) == before:
            raise ValueError("the graph is not strongly connected even without restrictions")
        dropped += before - len(restrictions)


# -- on disk ----------------------------------------------------------------------------------


def turns_path(graph_path: Path) -> Path:
    """Where a graph's restrictions live: ``data/<city>.turns.npz`` beside the graph."""
    name = Path(graph_path).name
    stem = name.removesuffix(".roadgraph.npz") if name.endswith(".roadgraph.npz") else name
    stem = stem.removesuffix(".npz")
    return Path(graph_path).with_name(f"{stem}.turns.npz")


def fingerprint(indptr: np.ndarray, heads: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(np.asarray(indptr, dtype=np.int64).tobytes())
    digest.update(np.asarray(heads, dtype=np.int64).tobytes())
    return digest.hexdigest()


def save(path: Path, restrictions: TurnRestrictions, indptr: np.ndarray, heads: np.ndarray) -> None:
    import json

    np.savez_compressed(
        path,
        from_arc=restrictions.from_arc.astype(np.int64),
        to_arc=restrictions.to_arc.astype(np.int64),
        fingerprint=np.array(fingerprint(indptr, heads)),
        info=np.array(json.dumps(restrictions.info, sort_keys=True)),
    )


def load(path: Path, indptr: np.ndarray, heads: np.ndarray) -> TurnRestrictions:
    import json

    with np.load(path, allow_pickle=False) as blob:
        if str(blob["fingerprint"]) != fingerprint(indptr, heads):
            raise ValueError(
                f"{path} was built for a different graph. Rebuild it with "
                "python scripts/build_turn_restrictions.py"
            )
        return TurnRestrictions(
            blob["from_arc"].astype(np.int64),
            blob["to_arc"].astype(np.int64),
            json.loads(str(blob["info"])),
        )


# -- from OpenStreetMap -----------------------------------------------------------------------


def _kind(tags: Any) -> tuple[str | None, str]:
    """The restriction a car must obey, or ``None`` and why not."""
    exempt = {m.strip() for m in (tags.get("except") or "").split(";")}
    if exempt & _CAR_EXEMPTIONS:
        return None, "car exempted"
    plain = tags.get("restriction")
    if plain is None:
        for key in ("restriction:motorcar", "restriction:motor_vehicle"):
            plain = tags.get(key)
            if plain is not None:
                break
    if plain is None:
        if tags.get("restriction:conditional") is not None:
            return None, "conditional"
        return None, "other vehicles only"
    if "@" in plain:
        return None, "conditional"
    kind = plain.strip()
    if not kind.startswith(("no_", "only_")):
        return None, "unknown kind"
    return kind, ""


def _objects(path: Path, kind: Any) -> Iterator[Any]:
    """Every object of one kind in an extract (pyosmium's types are too loose to narrow)."""
    import osmium

    yield from osmium.FileProcessor(str(path), kind)


def match_osm(graph: RoadGraph, extracts: list[Path]) -> TurnRestrictions:
    """Every turn restriction in ``extracts`` that binds a car and falls on ``graph``."""
    import osmium

    relations: list[tuple[str, int, int, int]] = []  # kind, from way, via node, to way
    counts: Counter[str] = Counter()
    for path in extracts:
        for r in _objects(path, osmium.osm.RELATION):
            if r.tags.get("type") != "restriction":
                continue
            counts["relations"] += 1
            kind, why = _kind(r.tags)
            if kind is None:
                counts[f"skipped: {why}"] += 1
                continue
            frm = [m.ref for m in r.members if m.role == "from" and m.type == "w"]
            via = [m for m in r.members if m.role == "via"]
            to = [m.ref for m in r.members if m.role == "to" and m.type == "w"]
            if len(frm) != 1 or len(to) != 1 or len(via) != 1 or via[0].type != "n":
                counts["skipped: via a way, or several members"] += 1
                continue
            relations.append((kind, frm[0], via[0].ref, to[0]))

    ways = {w for _, f, _, t in relations for w in (f, t)}
    way_nodes: dict[int, list[int]] = {}
    for path in extracts:
        for w in _objects(path, osmium.osm.WAY):
            if w.id in ways:
                way_nodes[w.id] = [n.ref for n in w.nodes]
    wanted = {n for ns in way_nodes.values() for n in ns}
    where: dict[int, tuple[float, float]] = {}
    for path in extracts:
        for n in _objects(path, osmium.osm.NODE):
            if n.id in wanted and n.location.valid():
                where[n.id] = (float(np.float32(n.location.lat)), float(np.float32(n.location.lon)))

    lat32 = graph.lat.astype(np.float32).astype(np.float64)
    lon32 = graph.lon.astype(np.float32).astype(np.float64)
    junction = {
        (a, b): i for i, (a, b) in enumerate(zip(lat32.tolist(), lon32.tolist(), strict=True))
    }
    first, last = graph.arc_steps()
    offsets, heads = graph.arc_offsets(), graph.arc_heads()
    tails = graph.arc_tails()
    order = np.argsort(heads, kind="stable")
    in_offsets = np.searchsorted(heads[order], np.arange(len(graph) + 1))

    def neighbours(way: int, node: int) -> set[tuple[float, float]]:
        ns = way_nodes.get(way, [])
        return {
            where[ns[j]]
            for i, n in enumerate(ns)
            if n == node
            for j in (i - 1, i + 1)
            if 0 <= j < len(ns) and ns[j] in where
        }

    pairs: set[tuple[int, int]] = set()
    for kind, from_way, via_node, to_way in relations:
        v = junction.get(where.get(via_node, (np.nan, np.nan)))
        if v is None:
            counts["not on the graph"] += 1
            continue
        into = order[in_offsets[v] : in_offsets[v + 1]]
        out_of = np.arange(offsets[v], offsets[v + 1])
        before, after = neighbours(from_way, via_node), neighbours(to_way, via_node)
        entering = [int(a) for a in into if last[a] in before]
        leaving = [int(b) for b in out_of if first[b] in after]
        if not entering or not leaving:
            counts["no matching arcs"] += 1
            continue
        counts["matched"] += 1
        for a in entering:
            if from_way == to_way:
                # The same road in and out: only turning back the way you came counts.
                back = [b for b in leaving if int(heads[b]) == int(tails[a])]
                banned = (
                    back
                    if kind.startswith("no_")
                    else [b for b in out_of.tolist() if b not in back]
                )
            elif kind.startswith("no_"):
                banned = leaving
            else:
                banned = [b for b in out_of.tolist() if b not in leaving]
            pairs.update((a, int(b)) for b in banned)

    restrictions = TurnRestrictions.from_pairs(sorted(pairs), {"osm": dict(sorted(counts.items()))})
    restrictions, dropped = connected(offsets, heads, restrictions)
    restrictions.info["dropped_for_connectivity"] = dropped
    restrictions.info["forbidden_turns"] = len(restrictions)
    return restrictions
