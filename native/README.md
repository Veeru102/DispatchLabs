# dispatch-native

The C++ routing core for road mode: contraction hierarchies (CH) over the road graph's
integer-centimetre weights, with Python bindings (nanobind). Optional: without it the
simulation routes on scipy and produces byte-identical results, only slower.

```bash
pip install ./native                         # from the repository root
python -c "import dispatch_native"           # road mode now uses it automatically
DISPATCH_ROUTER=scipy python ...             # force the scipy fallback
```

Measured results are in [`docs/routing_native.md`](../docs/routing_native.md) (routing),
[`docs/routing_dispatch.md`](../docs/routing_dispatch.md) (nearest-dasher search, whole runs),
[`docs/routing_traffic.md`](../docs/routing_traffic.md) (changing weights),
[`docs/routing_td.md`](../docs/routing_td.md) (time-dependent routing) and
[`docs/routing_concurrency.md`](../docs/routing_concurrency.md) (many threads while the
metric changes).

## What is here

| file | |
|---|---|
| `src/ch_build.cpp` | node ordering, witness searches, shortcuts |
| `src/ch_query.cpp` | point-to-point with stall-on-demand, path unpacking, bucket many-to-many, PHAST one-to-all |
| `src/ch_io.cpp` | save/load, with a fingerprint of the graph it was built from |
| `src/nested_dissection.cpp` | metric-independent order by nested dissection (inertial flow, node-split max flow) |
| `src/cch.cpp` | customizable CH: chordal structure, full customization, partial updates of changed arcs |
| `src/knn.cpp` | exact k-nearest objects on the road network over a changing object set: network expansion and CH buckets |
| `src/td.cpp` | time-dependent routing on a FIFO metric: earliest arrival (Dijkstra, A* with CH-Potentials, one-to-many) and latest departure for a deadline (arrive-by) |
| `src/publish.h` | versioned publication of a metric: a reader-writer lock or snapshots, one interface |
| `src/service.cpp` | `RoutingService` and `TDService`: queries and batches from any number of threads, each answered from one version it reports, while writes run |
| `src/dijkstra.h` | point-to-point Dijkstra that stops at the target: the no-preprocessing baseline |
| `src/heap.h` | indexed 4-ary heap |
| `src/routingkit_bindings.cpp` | RoutingKit's CH behind the same interface (benchmark only) |
| `tests/check_ch.cpp` | randomized cross-check of every query against Dijkstra, run under ASan/UBSan |
| `tests/check_concurrency.cpp` | readers racing writes on both services, run under ThreadSanitizer |

## Design decisions

**Exact integers end to end.** Weights are centimetres rounded up, sums are 32-bit with a
saturating add (a sum reaching 2^32 - 1 means "no path"; that is 42,949 km). Any two correct
algorithms therefore agree to the bit, which is what lets every benchmark and test demand
exact equality with scipy instead of a tolerance.

**Rank space.** After contraction, nodes are renumbered by rank and both upward graphs are
stored as CSR in that order, arcs sorted by head. A query only ever moves up in rank, so it
walks memory in one direction, and path unpacking finds an arc by binary search. In
development profiling, latency tracked the number of nodes a query settles almost exactly
(correlation 0.95–0.97, about 100 ns per settled node on the two large graphs), so the tail
is long searches rather than stalls.

**Ordering.** RoutingKit's priority, `1000·level + 1000·added/removed arcs + 1000·added/removed
hops`, with neighbours updated after each contraction. Ties break on node id and nothing is
parallel, so the same graph always produces a byte-identical hierarchy file.

**Witness searches stop when every target is decided.** A witness search from in-neighbour
`u` must settle, for each out-neighbour `w`, whether some path avoiding `v` is no longer than
`u → v → w`. A tentative label is the length of a real path, so the moment one reaches `w`
within its limit, `w` is decided, and the search radius shrinks to the largest limit still
open. The first version ran until every target was *settled*. Profiling showed 92% of build
time in neighbour priority updates, which are almost all witness searches; deciding targets
on relaxation cut the three-state build from 134 s to 94 s, back to back, with an identical
hierarchy. (The full benchmark run measured 94 s on the turn-expanded graph; RoutingKit takes
85 s but peaks about 180 MB higher.)

**The settle limit is not a speed knob.** Below about 100 settled nodes, missed witnesses
leave extra shortcuts, the core densifies, and the build gets *slower*, not faster: on the
metro graph, 162 s at a limit of 25 against 9.1 s at 500, with queries 2.1× slower too.
Between 100 and 1,000 nothing moves by more than ~20%. The default is 500, RoutingKit's.

**Stall-on-demand compares with `<`.** Stalling on ties (`<=`) would also be correct: the
stalling node is higher-ranked, so the tie's highest node is never stalled and carries the
optimum. A mutation test made exactly that change, and the cross-check rightly did not fail.

**One-to-all is PHAST.** One upward search from the target, then one sweep over all nodes in
descending rank: `d(x) = min(label(x), min over upward arcs x→y of w + d(y))`. About 5 ns per
node, so a full distance field costs about 1 ms on the 209k-junction metro graph and 7 ms on
1.31M junctions. A point-to-point query costs about 100 ns per node it settles, so a field is
worth `junctions / 20` settled nodes: the exchange rate the adaptive router uses.

**Rent or buy.** The simulation asks for distances to the same target many times (every idle
dasher to one pickup). `ch-adaptive` answers point-to-point and charges each target the nodes
its queries settle; when a target's bill reaches the price of a field (`junctions / 20`
settled nodes), it computes the field and serves that target from it. That is the classic
ski-rental rule, never worse than twice the better of the two fixed policies in hindsight.
Measured, it was within 1.07× of the fastest router on every run, while always-point-to-point
and always-cache were about 4× and 25× off on some run. Where it loses, it loses for the textbook
reason: `scripts/analyze_rent_or_buy.py` replays the metro `hungarian_batch` trace and finds
71% of bought fields never saved their price, because a pickup stops being asked about once it
is assigned. On Madison, where a field costs four queries, 6% did.

**Two exact kNN indexes, because neither wins everywhere.** The simulation asks "which idle
dashers have the shortest drive *to* this pickup?" while dashers go idle and busy between
queries. `NetworkExpansionKNN` runs Dijkstra backwards from the pickup on the reverse graph
and stops once the k-th dasher is settled: no preprocessing and free updates, but it settles
about `k × junctions / idle dashers` nodes (measured slope 1.0 on both cities), which is
nothing while most of the fleet is idle and most of the region once it is not.
`BucketKNN` is the bucket method of Knopp et al. used as an index: each dasher leaves its
forward upward search space in per-rank buckets, sorted by distance; a query is a backward
upward search from the pickup that scans buckets in order and stops once the heap's minimum
passes the k-th best seen. Its query cost hardly depends on density, but every dasher going
idle costs one upward search (a few hundred nodes on the metro graph) and every dasher going
busy costs removing that many bucket entries; the space is stored per dasher so removal needs
no search. The Python side (`dispatch_sim/geo/road/nearest.py`) runs expansion, builds
buckets when expansion's excess cost would have paid for them, and drops them once their
upkeep would pay for a rebuild: rent or buy again, both sides priced in settled nodes.

**Ties are returned, not broken.** Both indexes return every dasher at or within the k-th
distance, counted with multiplicity (several dashers can stand on one junction). Choosing
among equals is the simulation's rule (lower dasher id), applied once in Python, so the two
backends, the scipy fallback and the H3 index make identical decisions by construction. The
bound has to be the k-th distance *with* multiplicity: a mutation that bounded by distinct
nodes is caught by the cross-check. Expansion sorts its output at the end, because a
zero-weight arc can settle two nodes at one distance out of node order (found by the
cross-check, seed 6).

## Validation

- `tests/check_ch.cpp`: 300 random graphs built to be hostile (few distinct weights, zero
  weights, parallel arcs, self-loops, one-way arcs, several components), witness limits 0, 2
  and 500; every pair through every query type, save/load, refusal of a foreign graph,
  determinism. Clean under AddressSanitizer and UndefinedBehaviorSanitizer. Mutation-tested:
  a witness search that may pass through the contracted node, a stall test that ignores the
  arc weight, swapped unpacking order, an upward PHAST sweep, a bucket bound on the minimum,
  and a shortcut not mirrored into the in-list are each caught. The same graphs drive a random
  stream of adds, removes and queries (with exclusions) through both kNN indexes against
  brute force; a bucket scan or search stop that compares with the wrong inequality, a bound
  that ignores multiplicity, and a query that ignores exclusions are each caught.
- The same graphs drive the customizable hierarchy under three orders (nested dissection,
  shuffled, identity): three rounds of closures, reopenings, slowdowns and speedups, each
  applied as a partial update and compared *bit for bit* (weights and middles) with a fresh
  full customization, then every pair queried and both kNN indexes re-checked. Mutation-tested:
  a non-strict tie in the full pass, skipped input arcs, no propagation to dependent arcs,
  triangles read in the wrong direction, a max-heap, a middle-only change treated as no
  change, a strict tightness filter, and a skipped tightness check are each caught.
- The same graphs drive the time-dependent router: up to six epochs of random arc times
  (zero-time arcs kept at zero throughout, as the turn-expanded graph's arrival arcs are),
  random closures, every pair from a random departure, through Dijkstra, A* and one-to-many,
  against a label-correcting reference with no queue; every returned route is walked and must
  arrive when reported. In Python (`tests/integration/test_td_routing.py`) the same searches
  match brute force over every simple path on tiny graphs and a pure-Python Dijkstra on
  larger ones. Mutation-tested: rounding down at an epoch boundary, entering closed arcs,
  overestimating potentials, inflating the A* key, pruning a node that can still reach the
  target, a potential taken only from the target's tree path, and one-to-many stopping at the
  first target are each caught.
- Arrive-by, on the same graphs: the latest departure for random deadlines against
  bisection over forward Dijkstra (the latest departure whose earliest arrival makes the
  deadline), through Dijkstra and A*, and the returned route driven forward must make it.
  Each arc's inverse exit time is checked directly: leaving at it makes the deadline,
  a centisecond later does not.
- `tests/check_concurrency.cpp` (build with `-DDISPATCH_NATIVE_TSAN=ON`): on random grids,
  four readers issue single queries and two-thread batches while a writer makes 40 partial
  updates and full customizations (closures included), in both publication modes; every
  answer must equal Dijkstra under the version it reports, versions must never go backwards
  for a reader, and the readers must have seen the versions change. The time-dependent
  service the same, for leave-at and arrive-by, while forecasts replace each other. Clean
  under ThreadSanitizer. Mutation-tested: a snapshot pin without its mutex, publishing the
  writer's own hierarchy, a lock-mode writer taking the lock shared, a batch that pins per
  entry, and a rebind that reads the previous (possibly freed) hierarchy are each caught.
- `tests/unit/test_native_ch.py`, `tests/unit/test_native_cch.py`: the Python package against
  scipy, on random graphs and on Madison, before and after closures; RoutingKit agreement,
  closures included (our closed marker is above RoutingKit's infinity, and an unclamped one
  makes it route through the closure: the binding clamps, and a test holds it).
- `tests/integration/test_native_routing.py`: whole simulation runs byte-identical under
  every router, route polylines included.
- `tests/integration/test_road_index.py`: every kNN backend against brute force through the
  Python index, the adaptive backend switching both ways, and whole runs making the same
  decisions under the road index (each backend) as under the H3 index.
- The benchmark checks every answer it times against scipy.

## Limitations

- **No turn costs; time-dependence by search, not by hierarchy.** Any integer metric
  (centimetres or centiseconds). Time-dependent queries run A* over the plain graph with
  potentials from a hierarchy of per-arc lower bounds: exact, and no slower to set up than a
  customization, but a query settles far more nodes than a static hierarchy query does
  (`docs/routing_td.md`). A time-dependent hierarchy (TCH, CATCHUp) would be faster per query
  and would have to be rebuilt for every new forecast. Turn *restrictions* are honoured
  without the core knowing: the Python layer hands it a graph expanded at restricted
  junctions (`dispatch_sim/geo/road/turns.py`). Turn *costs* would need an edge-based graph. The static hierarchy still needs a rebuild on any change (2.9 s metro,
  23 s three states, under travel time); the customizable one absorbs a whole new metric in
  33.6 ms and 215.0 ms ([`docs/routing_traffic.md`](../docs/routing_traffic.md)).
- **A CCH is bigger and, on the largest graph, slower to query.** Chordal shortcuts are not
  witness-pruned: 4x the memory of the static hierarchy, and on the three-state graph
  queries about 2x slower (81.8 µs against 40.1 µs p50). On the metro graph they are level.
- **One writer at a time, and a second hierarchy for snapshots.** Writes are serialized;
  a snapshot write customizes the writer's private hierarchy and publishes a copy, so the
  service holds two (1.5× the lock's memory) and a new metric becomes visible a copy later.
  The lock needs neither, but stops every query for a whole customization
  ([`docs/routing_concurrency.md`](../docs/routing_concurrency.md)). `CHQuery` over a
  `CustomizableCH` is still unsynchronized on purpose: the single-threaded simulation uses
  it directly, and concurrent callers use the services.
- **Serial build.** Contraction is single-threaded, which is also what keeps it
  byte-deterministic. A parallel build would need independent-set rounds and a check that
  the output is still unique.
- **The queries themselves were what was left, not the interpreter.** Under Phase 1's
  dispatch, on the metro `hungarian_batch` trace a query cost 9.75 µs timed inside C++ and
  9.87 µs through the binding, so per-call overhead was about 1%, and its 182,565 queries
  were 1.78 s of the run's 2.14 s. A 100 × 100 bucket table costs 4.8 ms against 290 ms as
  10,000 separate random queries; Phase 2 asks for each batch's cost matrix in one call,
  and the same run now takes 165 ms.
- **The kNN switch is priced on one machine.** The adaptive backend's exchange rates
  (a bucket insert costs about 4 expansion nodes per node it searches, and so on) were
  fitted on an M3 Pro against two graphs. Wrong rates cost speed, never correctness. Its
  rent-or-buy bound shows in the benchmark: on a sparse fleet it pays for expansion until
  buckets are bought, which made it 1.53× slower than buckets alone on that run.
- **Buckets are rebuilt when the metric changes.** Stored search spaces are distances under
  the old metric, so the adaptive index rebuilds them over the idle fleet (141.5 ms for 3,000
  dashers on the metro graph, several times a customization); network expansion just reads
  the new weights. At ten-minute traffic epochs that is noise. The adaptive rent-or-buy does
  not yet charge rebuilds to buckets, which it should if metrics changed every few seconds.
- **No restricted one-to-many.** Our one-to-many is a full PHAST sweep or buckets.
  RoutingKit's pinned targets beat both for one source to 1,000 targets on the three-state
  graph (4.5 ms against 8.3 ms); restricted PHAST would close that.

## RoutingKit baseline

```bash
scripts/fetch_routingkit.sh   # pinned commit, into .deps/ (BSD-2-Clause)
DISPATCH_ROUTINGKIT_DIR=$PWD/.deps/RoutingKit pip install --no-build-isolation ./native
```

Only RoutingKit's contraction hierarchy sources are compiled, with the same flags as ours
(`-O3`, Release), and it is given the same graph and weights.
