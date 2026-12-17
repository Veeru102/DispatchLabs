# Corrections

Correctness problems found by auditing road mode, what each one changed, and how the effect
was measured. These are fixes, not optimisations: where a fix also made road mode faster,
that speed-up is recorded here and is **not** counted towards any later routing technique.
[`routing_baseline.md`](routing_baseline.md) is measured *after* all of them.

"Before" numbers come from commit `d67d41a`, the last commit before these fixes, on the
graph committed with it. They were measured once, on an Apple M3 Pro, and are not
regenerated; the method is given so they can be.

## C1. The H3 index ranked dashers by the wrong direction of travel

`H3GeoIndex.nearest_with_cost` and `k_nearest` computed `travel.distance(pickup, dasher)`.
The engine charges `travel.distance(dasher, pickup)`, the trip the dasher actually drives.
Straight-line distance is symmetric, so every straight-line test passed. Madison's road graph
is not: 98.7% of random junction pairs have different distances in the two directions
(median 0.9%, p95 6.6%).

**Effect on decisions.** In road mode, `h3_greedy` chose a different dasher from the exact
full scan (`naive`) on 30–38% of orders, across 5 seeds at 300 dashers. The README's
statement that the two choose the same dasher held only in straight-line mode. The batch
strategies built their cost matrices from the same reversed distances.

**Effect on speed.** The router caches one backward search per *target*. Reversing the query
made each candidate dasher a separate target, so instead of one search per pickup there was
one per candidate:

| strategy (20-min Madison run, seed 0) | dashers | before | direction fixed | full searches |
|---|---:|---:|---:|---:|
| `h3_greedy` | 300 | 4.51 s | 1.35 s | 2,724 → 799 |
| `h3_greedy` | 1,000 | 24.28 s | 1.48 s | 14,454 → 820 |
| `hungarian_batch` | 1,000 | 77.42 s | 1.54 s | 46,190 → 823 |
| `batched` | 1,000 | 75.40 s | 1.49 s | 44,086 → 823 |

Measured on `d67d41a` by giving the index a travel model with its arguments swapped, so the
graph and everything else were unchanged. Before the fix, the O(n) `naive` scan was the
fastest strategy in road mode.

**Fix and guard.** The index ranks by `distance(dasher, query)`.
`tests/unit/test_h3_direction.py` uses a deliberately asymmetric travel model, and
`tests/integration/test_road_mode.py` asserts that `naive` and `h3_greedy` are byte-identical
on the directed graph and that `k_nearest` reports the distance the engine charges. All of
these fail on the old index.

## C2. The road filter let driveways, parking aisles and bus-only roads into the graph

The build claimed to mirror osmnx's `drive` network but used a denylist that admitted every
`highway=service` way (driveways, parking aisles, drive-throughs), `highway=busway`, and
mis-tagged `bus_stop`/`platform` ways. In Madison those service ways were **22.9% of all
drivable node references**. Routes could cut through car parks, and dashers and orders were
placed in parking aisles.

**Fix.** An allowlist of the classes osmnx's `drive` network admits, plus `area=yes`
excluded. Madison goes from 22,968 to 6,491 junctions: every public street is kept, and the
car-park and driveway clutter is gone (checked visually as well as by tests).

## C1 + C2: a published conclusion that did not hold

The README said road deadhead grows steadily relative to the straight line as the fleet
densifies, reaching 2.06× at 2,000 dashers. Both bugs above fed into that number. To separate
them, the road sweep (`h3_greedy`, uniform demand, 15 minutes, 20 orders/min, seeds 101–105;
mean of per-seed road ÷ straight deadhead) was re-run with the fixed code on the *old* graph,
converted to the new artifact format with each weight rounded up to the centimetre:

| | 100 dashers | 300 | 1,000 | 2,000 |
|---|---:|---:|---:|---:|
| as published (C1 and C2 present) | 1.16× | 1.74× | 1.90× | 2.06× |
| old graph, C1 fixed | 1.19× | 1.68× | 1.63× | 1.56× |
| new graph, all fixes | 1.19× | 1.75× | 1.44× | 1.36× |

The direction bug produced most of the apparent growth: ranking by the reverse direction
picks the wrong dasher more often when candidates are close together, which is the dense-fleet
case. The road filter accounts for the rest. Once C1 is fixed the ratio is not monotonic on
either graph.

The report generator had "the ratio grows with the fleet" as fixed prose, so it went on
asserting the conclusion over data that no longer supported it. That sentence is now computed
from the data (`_trend_sentence`, tested on rising, falling and peaked series), and so are
the circuity-by-distance figures that had been typed in.

## C3. Road distance could be shorter than the straight line

Edge lengths were measured on float64 coordinates, and the coordinates were then stored as
float32. As a result, **35% of edges were shorter than the straight line between their
stored endpoints**, by up to 0.67 m. The `TravelModel` contract, and the H3 index's
exactness proof, require road distance to be at least the straight line, always. The H3
bound's 0.5× safety margin absorbed it, so no result changed. The existing test allowed
1 mm of slack and sampled paths rather than edges, so it never saw the violation.

**Fix.** Coordinates are rounded to float32 *before* anything is measured. Each edge's
weight is stored as integer centimetres, rounded strictly up with 1e-9 relative headroom
for `math` and `numpy` disagreeing in the last bit. The property now holds by construction
and is tested exactly, on every edge. Integer weights also make every routing algorithm
agree to the bit, which the routing benchmark relies on. Rounding up costs at most 1 cm per
edge: measured against the uncontracted graph, junction-to-junction distances are a median
0.35 m and at most 1.2 m long, never short.

## C4. Clipping to the bounding box created roads that do not exist

Nodes outside the box were dropped first and the surviving nodes of each way were then
paired up. A way that left the box and came back therefore gained a straight chord edge
across the gap. Madison had 7. Now only consecutive node pairs with both ends inside the box
become edges.

## C5–C7. Smaller items

- **C5.** `graph.py` quoted "0.34 ms for a bounded backward field", but no search was ever
  bounded. It also had an unused `CIRCUITY_ALLOWANCE = 2.5` claiming road distance "is never
  more than" 2.5× the straight line and describing a fallback that did not exist; on the
  corrected graph, 10% of trips under 250 m exceed 4.4×. Both are gone; the docstring now says
  what the code does.
- **C6.** `highway=motorway` without a `oneway` tag is now one-way, as OSM tagging defines it
  (1 way in Madison).
- **C7.** `nearest_node` compared squared differences in degrees. At Madison's latitude a
  degree of longitude is 0.73 of a degree of latitude, so the nearest junction in degrees is
  not always the nearest on the ground. It now uses a k-d tree on a local metric projection,
  which also removes an O(n) scan per call.

## C8. Equally near dashers were chosen by the index's iteration order

Found in Phase 2, while building a second nearest-dasher index that had to make the same
decisions as the first. When two idle dashers were exactly as far from a pickup (most often
two dashers parked at the same junction), `h3_greedy` took whichever the ring search reached
first and `naive` whichever became idle first. Neither rule is a property of the problem: the
first depends on H3's cell layout, and no other index could reproduce it. `k_nearest`
already broke ties on dasher id, so the batch strategies were unaffected.

Ties now go to the lower dasher id everywhere, and the ring search stops only when its best
distance is *strictly* inside the bound, so a dasher just outside at exactly the same
distance is not ruled out before its id is compared. Measured on one metro run (3,000
dashers, local demand): 18 of 1,492 greedy decisions were ties, and in 2 the old rule picked
a different dasher. On Madison (300 dashers) 6 of 200 were ties, none decided differently.
Straight-line runs are unchanged: exact ties between random points do not occur there.

## C9. Routes made turns that OpenStreetMap forbids

Found in Phase 4, while scoping time-dependent routing: the graph's nodes were junctions, so
every route through a junction could leave by any road, and OSM's turn restrictions (no left
turn here, straight on only there) were ignored. Measured by routing the same random trips
with the restrictions ignored and obeyed (`python scripts/measure_turn_restrictions.py
--city <graph> --metric <metric>`; trips "dispatch-length" are 1-6 km apart in a straight
line, "long" are uniformly random):

| graph, metric | trips with a forbidden turn: dispatch-length / long | extra cost when obeyed: mean / max |
|---|---:|---:|
| Madison, distance | 5.1% / 7.3% | 0.20% / 37.4% |
| Chicago metro, distance | 3.1% / 12.0% | 0.13% / 49.9% |
| Chicago metro, travel time | 6.0% / 17.3% | 0.15% / 25.0% |

Most illegal routes were only slightly shorter than the legal one; a few saved a long detour
by a single forbidden left turn, which is where the maxima come from.

**Fix.** `scripts/build_turn_restrictions.py` matches each OSM restriction onto the graph by
coordinate and writes `data/<city>.turns.npz`; road mode obeys it. Only junctions with a
restriction are expanded (a copy per restricted incoming road, an arrival node per junction),
so every routing algorithm, both nearest-dasher indexes and the traffic machinery run
unchanged on the expanded graph, and the rest of the code keeps its junction and road
numbering. On the metro graph: 4,270 forbidden turns from 4,062 matched relations; 215,459
routing nodes for 208,910 junctions; hierarchy memory up 2% (16.7 to 17.0 MB), build time
and query time unchanged within noise. A restriction is dropped if, with it, some junction
could no longer reach or be reached by every other (12 turns on the metro graph). A dasher
rerouted mid-leg obeys the restrictions of the road it arrived on; one who has stopped may
leave a junction any way.

**Guards.** Every router and both kNN indexes are checked against an oracle that searches
roads rather than junctions (a line graph of allowed turns), on random graphs with closures
and changing weights, and on Madison; no route either returns, and no road a dasher drives in
a traffic run, contains a forbidden turn. Mutation-tested: eight planted bugs (copies keeping
forbidden turns, a missing arrival arc, routing or ranking to the junction instead of its
arrival node, a reroute ignoring its road, a closure check ignoring restrictions, a metric
change skipping copies, a wrong only-turn) are each caught. Without a restrictions file the
routing graph is the original one, and 16 configurations were byte-identical to before.

**Via-way restrictions, added in Phase 5.** Phase 4 left out restrictions through a `via`
way (1,321 of Illinois's relations, 79% of them U-turns across a divided road's median).
Measured before applying them (`python scripts/measure_via_way_restrictions.py` at commit
`3ffae81`), routes broke one on 1.8% / 1.7% of trips on Madison by distance, 0.45% / 1.3% on
the metro graph by distance and 0.65% / 2.3% by travel time, and 0.20% / 0.33% on Illinois +
Indiana + Wisconsin (dispatch-length / long), above the 0.5% set in advance as worth fixing.
Each is now matched node by node along its via way to the arc sequences it forbids (the road
in, the roads along the via way, the road out), and the expansion generalizes from forbidden
pairs to forbidden sequences: a routing node remembers the longest run of recent roads that
begins a forbidden sequence. With pairs only it produces exactly the routing graph it did
before (checked on all three graphs, node numbering included). On the metro graph: 544
sequences, 217,195 routing nodes (from 215,459). Routes break none of them now: 0 of the
same 2,300 trips in each of the four configurations above. Sequences that would strand a
junction are dropped first, before any node restriction near it (3 on the metro graph). Restrictions with several via ways, or ambiguous on the graph, are still counted
and skipped. Guards: every router agrees with an exhaustive oracle that searches over the
last few roads driven, on random graphs with via-way and only-style sequences, before and
after closures; three planted bugs in the expansion (checking pairs only, remembering one
road, remembering the shortest run) are each caught.

**Not applied** (counted by the build): restrictions with several `via`, `from` or `to`
members, restrictions conditional on time (656 in Illinois), and those for other vehicles
or with cars exempted. The routing benchmarks published before this
fix (`routing_baseline.md`, `routing_native.md`, `routing_dispatch.md`, `routing_traffic.md`)
were measured without restrictions and have since been regenerated with them. Doing so found
one more bug, in the benchmark rather than the router: its preprocessing step built and saved
a hierarchy of the unexpanded graph, which the router never loaded, so the preprocessing
table described the wrong graph and every "load from disk" was really a rebuild. Answers were
unaffected (each is checked against Dijkstra); the build and load figures were not.

## C10. Simulated traffic let a later car overtake an earlier one

Found in Phase 4, while scoping time-dependent routing. A leg was driven with each road
taking the time of the epoch the dasher *entered* it in. Wherever a road is faster in the
next epoch, a dasher entering just before the boundary left after one entering just after:
travel was not FIFO, and on such a network no route planner can be exact (setting off later
would sometimes pay). A scoping probe on the metro graph found a time-dependent Dijkstra
beaten by the plain snapshot route on two of its query sets for this reason.

Measured on the metro graph under a three-hour synthetic schedule from 15:00
(`python scripts/measure_fifo.py`; simulated, no closures): 35% of (road, epoch boundary)
pairs broke FIFO and almost every road broke it at some boundary, by 0.6 s on average and
230 s at worst. Over 300 random routes (median 73 minutes) the fix moves the arrival time by
12 s on average (p95 45 s, max 99 s; 4 s earlier on average). On `configs/madison_traffic.yaml`
the leg ETA mean absolute error goes from 4.05 s to 4.31 s.

**Fix.** A dasher moves along a road at each epoch's speed and changes speed at the boundary
mid-road (Ichoua, Gendreau and Potvin 2003; `dispatch_sim/traffic/td.py`), in integer
centiseconds, rounding up at each boundary; a leg sets off at the next whole centisecond. A
closure stops dashers entering a road but no longer applies to one already on it, who drives
on at the road's congested speed. Predicted ETAs are the planned route costed on the same
clock, so under free flow they are still exact.

**Guards.** Departures every 13 s over 50 minutes never arrive in the wrong order, on single
roads and whole routes; drives match an independent arc-by-arc reference using exact
fractions, closures included; mutation-tested (the old rule, rounding down, carrying the
leftover at the old speed, a closure freezing cars already on the road, setting off early).
Runs without traffic are byte-identical to before.

## C11. A query could read the hierarchy while traffic rewrote it

Found in Phase 5, before building concurrent serving. `CustomizableCH.customize` rewrites
the hierarchy's weights in place, and a `CHQuery` over it reads them; both release the GIL,
and nothing stopped them running at once (two Python threads, or a server's thread pool). A
query that raced a customization read a mixture of two metrics and returned a distance that
belonged to no version of the traffic, with no error. The simulation was never affected: it
is one thread and customizes only between queries.

Measured with `python scripts/reproduce_cch_race.py` (4 reader threads, 10 s, while a writer
switches every weight between w and exactly 2w, so every right answer is d or 2d): on
Madison 84.0% of 41.7 million answers were neither, on the metro graph 86.6% of 5.7 million.
With no writer (`--no-writer`), none.

**Fix.** Concurrent use goes through routing services (`native/src/service.h`, and
`dispatch_sim/geo/road/service.py` for Python): every query pins one published version of
the metric, answers entirely from it and reports its number; batches pin once for all their
entries. Versions are published under a reader-writer lock or as snapshots, measured in
[`routing_concurrency.md`](routing_concurrency.md). `CHQuery` and `CustomizableCH` keep
their unsynchronized single-threaded interface, which the simulation uses, and say so.

**Guards.** `native/tests/check_concurrency.cpp` races readers against partial updates, full
customizations and new forecasts under ThreadSanitizer, checks every answer against Dijkstra
for the version it reports and requires the readers to have seen the versions change; five
deliberately broken publication variants each fail it. Through the bindings, Python threads
racing a writer on Madison get only whole-version answers
(`tests/integration/test_route_service.py`), and so do concurrent requests to the routing
endpoints (`tests/integration/test_routing_api.py`).

## Not fixed: known limitations

- **Turn costs** (a left turn taking longer than going straight) are not modelled, nor are
  turn restrictions with several via ways or conditional on time (C9).
- **Service roads are excluded as a class**, including the occasional public access road
  that is tagged `service`. That matches osmnx's `drive` network; osmnx's `drive_service`
  would keep them.
