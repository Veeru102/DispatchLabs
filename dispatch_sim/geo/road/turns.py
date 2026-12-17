"""Turn restrictions: which turns a car may not make, and a graph that routes around them.

OpenStreetMap records a turn restriction as a relation: arrive on the ``from`` way, at the
``via`` node, and you may not (``no_*``), or may only (``only_*``), continue onto the ``to``
way. The ``via`` may also be a way: from the ``from`` way, along the ``via`` way (often the
short link across a divided road's median), you may not continue onto the ``to`` way. A via
node gives forbidden *pairs* of arcs; a via way, forbidden *sequences* (the arc in, the arcs
along the via way, the arc out). A graph whose nodes are junctions cannot say that: every
route through a junction can take every road out of it. Ignoring restrictions made 3.1% of
dispatch-length routes on the Chicago metro graph include a forbidden turn by distance, and
6.0% by travel time (``docs/corrections.md``, C9).

**How the router honours them without changing.** Only junctions that have a restriction
are expanded, and every routing algorithm keeps seeing an ordinary graph:

* each road *into* a restricted junction that has a forbidden turn arrives at its own copy
  of the junction, whose outgoing roads are just the permitted ones;
* every restricted junction gets an *arrival* node, reached at no cost from the junction and
  from each copy, with no roads out. A route to the junction ends there.

A route *from* a junction starts at the junction itself and may leave by any road: a dasher
who has stopped there can turn around. Roads into the junction with no forbidden turn still
arrive at the junction itself. A via-way sequence extends the same idea: a copy of each
junction along the via way remembers that the route came in by the restricted road
(:func:`expand` gives the general rule). On the metro graph all this adds 8k nodes to 209k.

The graph's public view does not change: junction ids, arc ids, weights, lengths and
geometry all stay in the original numbering, and :class:`RoutingGraph` maps between the two.

**Matching OSM onto the graph** (:func:`match_osm`). The graph does not keep OSM ids, so a
restriction is placed by coordinate: its via node is a junction, and the from-way's node next
to the via node is the second-last shape point of an arc into that junction (the to-way's,
the second shape point of an arc out of it). Both sides hold float32 coordinates converted
the same way, so a match is exact or absent. Restrictions for other vehicles
(``restriction:hgv``), with the car exempted (``except=motorcar``), conditional on time
(``restriction:conditional``) or with several via members are counted and not applied. A via
way is matched node by node along its length, and only if every step lands on one arc.

A restriction set is applied only if every junction can still reach every other: a
restriction whose junction would strand a route is dropped, and counted.
"""

from __future__ import annotations

import hashlib
import itertools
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
    sorted and unique; forbidden *sequences* of three or more arcs (a via-way restriction:
    the road in, the roads along the via way, the road out), sorted and unique; and how they
    were obtained."""

    from_arc: np.ndarray
    to_arc: np.ndarray
    info: dict[str, Any] = field(default_factory=dict)
    sequences: tuple[tuple[int, ...], ...] = ()

    def __post_init__(self) -> None:
        if self.from_arc.shape != self.to_arc.shape:
            raise ValueError("one to-arc per from-arc")
        if any(len(q) < 3 for q in self.sequences):
            raise ValueError("a forbidden sequence has at least three arcs (two are a pair)")

    def __len__(self) -> int:
        return len(self.from_arc) + len(self.sequences)

    @classmethod
    def from_pairs(
        cls, pairs: Any, info: dict[str, Any] | None = None, sequences: Any = ()
    ) -> TurnRestrictions:
        array = np.unique(np.asarray(list(pairs), dtype=np.int64).reshape(-1, 2), axis=0)
        unique = tuple(sorted({tuple(int(a) for a in q) for q in sequences}))
        return cls(array[:, 0].copy(), array[:, 1].copy(), dict(info or {}), unique)

    def without_junctions(
        self, heads: np.ndarray, junctions: np.ndarray, pairs: bool = True
    ) -> TurnRestrictions:
        """These restrictions without any that turn at one of ``junctions`` (sequences only,
        unless ``pairs``)."""
        keep = (
            ~np.isin(heads[self.from_arc], junctions)
            if pairs
            else np.ones(len(self.from_arc), bool)
        )
        banned = set(np.asarray(junctions).tolist())
        sequences = tuple(
            q for q in self.sequences if not any(int(heads[a]) in banned for a in q[:-1])
        )
        return TurnRestrictions(self.from_arc[keep], self.to_arc[keep], dict(self.info), sequences)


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
    """The routing graph for ``restrictions`` over the graph ``(indptr, heads)``.

    A routing node is a junction plus what the route has just driven, as far as any
    restriction cares: the longest run of recent arcs that begins some forbidden sequence
    (a pair or a via-way sequence). The junction itself stands for "nothing that matters".
    A road is left out of a node when taking it would complete a forbidden sequence. With
    pairs only, the remembered run is the one arc arrived by, which gives the construction
    in the module docstring; via-way sequences add nodes along their via ways.
    """
    indptr = np.asarray(indptr, dtype=np.int64)
    heads = np.asarray(heads, dtype=np.int64)
    if not len(restrictions):
        return identity(indptr, heads)
    n = len(indptr) - 1
    tails = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
    if (heads[restrictions.from_arc] != tails[restrictions.to_arc]).any():
        raise ValueError("a restriction's arcs do not meet at a junction")
    for q in restrictions.sequences:
        if any(int(heads[a]) != int(tails[b]) for a, b in itertools.pairwise(q)):
            raise ValueError(f"forbidden sequence {q} is not a path")

    forbidden: set[tuple[int, ...]] = set(
        zip(restrictions.from_arc.tolist(), restrictions.to_arc.tolist(), strict=True)
    )
    forbidden.update(restrictions.sequences)
    longest = max(len(q) for q in forbidden)
    prefixes = {q[:k] for q in forbidden for k in range(1, len(q))}
    # Single arcs first, in arc order: with pairs only, the numbering is as it always was.
    singles = sorted(p for p in prefixes if len(p) == 1)
    runs = singles + sorted(p for p in prefixes if len(p) > 1)
    node_of = {p: n + i for i, p in enumerate(runs)}
    restricted = np.unique([int(heads[p[-1]]) for p in runs])  # junctions with an arrival node
    arrival = np.full(n, -1, dtype=np.int64)
    arrival[restricted] = n + len(runs) + np.arange(len(restricted))

    def after(run: tuple[int, ...], b: int) -> int:
        """The node reached by taking arc ``b`` after ``run``; -1 if that is forbidden."""
        driven = (*run, b)
        for k in range(2, min(len(driven), longest) + 1):
            if driven[-k:] in forbidden:
                return -1
        for k in range(min(len(driven), longest - 1), 0, -1):
            node = node_of.get(driven[-k:])
            if node is not None:
                return node
        return int(heads[b])

    out_heads: list[int] = []
    out_origin: list[int] = []
    counts: list[int] = []

    def node(run: tuple[int, ...], v: int) -> None:
        count = 0
        for b in range(int(indptr[v]), int(indptr[v + 1])):
            w = after(run, b)
            if w >= 0:
                out_heads.append(w)
                out_origin.append(b)
                count += 1
        if arrival[v] >= 0:
            out_heads.append(int(arrival[v]))
            out_origin.append(-1)
            count += 1
        counts.append(count)

    for v in range(n):  # the junction itself: every road out, and its arrival node
        node((), v)
    for run in runs:  # the roads permitted after driving `run`
        node(run, int(heads[run[-1]]))
    counts.extend(0 for _ in restricted)  # an arrival node: no roads out

    copy_of = np.full(len(heads), -1, dtype=np.int64)
    for i, (a,) in enumerate(singles):
        copy_of[a] = n + i
    target = np.arange(n, dtype=np.int64)
    target[restricted] = arrival[restricted]
    junction_of = np.concatenate(
        [
            np.arange(n, dtype=np.int64),
            np.array([int(heads[p[-1]]) for p in runs], dtype=np.int64),
            restricted.astype(np.int64),
        ]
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
        # Lift via-way sequences there first: a node restriction goes only if they were not
        # the cause.
        restrictions = restrictions.without_junctions(heads, near, pairs=False)
        if len(restrictions) == before:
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

    lengths = [len(q) for q in restrictions.sequences]
    np.savez_compressed(
        path,
        from_arc=restrictions.from_arc.astype(np.int64),
        to_arc=restrictions.to_arc.astype(np.int64),
        sequence_offsets=np.concatenate(([0], np.cumsum(lengths))).astype(np.int64),
        sequence_arcs=np.array([a for q in restrictions.sequences for a in q], dtype=np.int64),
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
        sequences: tuple[tuple[int, ...], ...] = ()
        if "sequence_offsets" in blob:  # files from before via-way restrictions have none
            offsets, arcs = blob["sequence_offsets"], blob["sequence_arcs"].tolist()
            sequences = tuple(tuple(arcs[int(i) : int(j)]) for i, j in itertools.pairwise(offsets))
        return TurnRestrictions(
            blob["from_arc"].astype(np.int64),
            blob["to_arc"].astype(np.int64),
            json.loads(str(blob["info"])),
            sequences,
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
    """Every turn restriction in ``extracts`` that binds a car and falls on ``graph``: via a
    node (a forbidden pair) or via one way (a forbidden sequence along it)."""
    import osmium

    Coord = tuple[float, float]
    # kind, from way, via node or None, via way or None, to way
    relations: list[tuple[str, int, int | None, int | None, int]] = []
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
            if len(frm) != 1 or len(to) != 1 or not via:
                counts["skipped: several from or to members"] += 1
            elif len(via) == 1 and via[0].type == "n":
                relations.append((kind, frm[0], via[0].ref, None, to[0]))
            elif len(via) == 1 and via[0].type == "w":
                relations.append((kind, frm[0], None, via[0].ref, to[0]))
            else:
                counts["skipped: several via members"] += 1

    ways = {w for _, f, _, vw, t in relations for w in (f, t, vw) if w is not None}
    way_nodes: dict[int, list[int]] = {}
    for path in extracts:
        for w in _objects(path, osmium.osm.WAY):
            if w.id in ways:
                way_nodes[w.id] = [n.ref for n in w.nodes]
    wanted = {n for ns in way_nodes.values() for n in ns}
    where: dict[int, Coord] = {}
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

    def into(v: int) -> list[int]:
        return [int(a) for a in order[in_offsets[v] : in_offsets[v + 1]]]

    def out_of(v: int) -> list[int]:
        return list(range(int(offsets[v]), int(offsets[v + 1])))

    def neighbours(way: int, node: int) -> set[Coord]:
        ns = way_nodes.get(way, [])
        return {
            where[ns[j]]
            for i, n in enumerate(ns)
            if n == node
            for j in (i - 1, i + 1)
            if 0 <= j < len(ns) and ns[j] in where
        }

    def along(node_ids: list[int]) -> list[int] | None:
        """The arcs along a run of OSM nodes, junction to junction; None if the run leaves
        the graph or an arc is ambiguous."""
        coords = [where.get(n) for n in node_ids]
        if any(c is None for c in coords):
            return None
        found = [c for c in coords if c is not None]
        stops = [i for i, c in enumerate(found) if c in junction]
        if not stops or stops[0] != 0 or stops[-1] != len(found) - 1:
            return None
        arcs: list[int] = []
        for a, b in itertools.pairwise(stops):
            u, v, step = junction[found[a]], junction[found[b]], found[a + 1]
            match = [e for e in out_of(u) if int(heads[e]) == v and first[e] == step]
            if len(match) != 1:
                return None
            arcs.append(match[0])
        return arcs

    pairs: set[tuple[int, int]] = set()
    sequences: set[tuple[int, ...]] = set()
    for kind, from_way, via_node, via_way, to_way in relations:
        if via_node is not None:
            v = junction.get(where.get(via_node, (np.nan, np.nan)))
            if v is None:
                counts["not on the graph"] += 1
                continue
            middle: list[int] = []
            start = end = v
            ends = (via_node, via_node)
        else:
            assert via_way is not None
            nodes = way_nodes.get(via_way)
            if not nodes:
                counts["via way: not in the extract"] += 1
                continue
            # The via way runs from where the from way meets it to where the to way does.
            f_nodes, t_nodes = set(way_nodes.get(from_way, [])), set(way_nodes.get(to_way, []))
            if nodes[0] in f_nodes and nodes[-1] in t_nodes:
                run = nodes
            elif nodes[-1] in f_nodes and nodes[0] in t_nodes:
                run = nodes[::-1]
            else:
                counts["via way: does not join from and to at its ends"] += 1
                continue
            via_arcs = along(run)
            if via_arcs is None:
                counts["via way: not on the graph"] += 1
                continue
            middle = via_arcs
            start, end = junction[where[run[0]]], junction[where[run[-1]]]
            ends = (run[0], run[-1])
        before, after = neighbours(from_way, ends[0]), neighbours(to_way, ends[1])
        entering = [a for a in into(start) if last[a] in before]
        leaving = [b for b in out_of(end) if first[b] in after]
        if not entering or not leaving:
            counts["no matching arcs"] += 1
            continue
        counts["matched" if via_node is not None else "matched via a way"] += 1
        for a in entering:
            if via_node is not None and from_way == to_way:
                # The same road in and out: only turning back the way you came counts.
                back = [b for b in leaving if int(heads[b]) == int(tails[a])]
                banned = (
                    back if kind.startswith("no_") else [b for b in out_of(end) if b not in back]
                )
            elif kind.startswith("no_"):
                banned = leaving
            else:
                banned = [b for b in out_of(end) if b not in leaving]
            if middle:
                sequences.update((a, *middle, b) for b in banned)
            else:
                pairs.update((a, b) for b in banned)

    restrictions = TurnRestrictions.from_pairs(
        sorted(pairs), {"osm": dict(sorted(counts.items()))}, sorted(sequences)
    )
    restrictions, dropped = connected(offsets, heads, restrictions)
    restrictions.info["dropped_for_connectivity"] = dropped
    restrictions.info["forbidden_turns"] = len(restrictions.from_arc)
    restrictions.info["forbidden_sequences"] = len(restrictions.sequences)
    return restrictions
