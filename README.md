# dispatch-sim

![demo](docs/media/demo.gif)

[Full-quality video](docs/media/demo.mp4) (sped up ~2x above to keep the file small)

A discrete-event simulation of on-demand delivery dispatch — the kind of problem behind
apps like DoorDash and Uber Eats: orders show up over time, drivers ("dashers" here) are
idle or busy, and something has to decide who takes each order. This project is about that
decision. It implements four different matching strategies and benchmarks them against each
other under identical conditions, so the comparison is about the algorithms and not about
which one got an easier day.

Everything runs in one Python process on simulated time and is fully deterministic for a
given seed, with a benchmark harness that regenerates
[`docs/benchmark_results.md`](docs/benchmark_results.md) from scratch.

Under the dispatcher sits a road-routing engine in C++: contraction hierarchies, a
customizable hierarchy that absorbs traffic in milliseconds, exact time-dependent A* for
leave-at and arrive-by queries, OpenStreetMap turn restrictions, and versioned services that
answer from many threads while traffic changes. The web UI opens on an interactive route
planner over it.

## Route planner

![route planner](docs/media/route-planner.jpg)

Pick two places on the map and a time on a simulated weekday evening (15:00-20:00: rush hour
and incidents). Three planners route the trip on the real engine, and the panel leads with
the recommended one and what it gains:

- **Time-aware** (recommended): time-dependent A* over the traffic each road will have when
  the car reaches it, leaving at a time or arriving by one (the latest departure that makes it).
- **Current traffic**: the customizable hierarchy holding the traffic in force when the trip
  sets off, as if it would never change. This is what a router without a forecast does.
- **No traffic**: free-flow speeds.

Every route is then driven through the simulated day, so the panel compares when each one
really arrives with what it promised. On the Chicago metro graph's evening-peak example,
planning on live traffic arrives 17.8 minutes later and its ETA is 4.8 minutes optimistic.
The forecast here is the simulated day itself, which is perfect foresight and so an upper
bound; [`docs/routing_td.md`](docs/routing_td.md) measures realistic forecasts. A chart of
trip time against departure time, which doubles as the time control, comes from 31
time-dependent searches spread across four threads.

**Drive it** plays the trip out on the map: two cars set off together, one on the time-aware
route and one that asks the live router again from where it is at every traffic update, as
a navigation app does. Each re-plan, and the search time it took, appears as it happens.
Closing a road ahead of a car mid-drive, from the panel or by clicking the map, reroutes it
from the road it is on, turn restrictions included. Clicking a road outside a drive closes it
both ways in all three services: a partial update for the static hierarchies and a new
forecast for the time-dependent one. A closure takes in the rest of the road it would
otherwise strand (a highway back to the last exit, the ramps that only feed it), so every
junction still open can reach every other.

Three demos open reproducible scenarios: the rush-hour trip above, an arrive-by deadline, and a
closure that lands mid-drive (on the metro graph, 1.8 km of highway 32 minutes in). A fourth,
**Under load**, runs the lock-against-snapshot experiment of
[`docs/routing_concurrency.md`](docs/routing_concurrency.md) live for one second while every
road is re-timed ten times a second, with every answer checked against a single-threaded replay
of the writes. On the metro graph the lock stalls queries for about 30 ms per write, and
snapshots keep them under a millisecond. The engine panel beside the map shows which published
version each answer came from, each write's cost, and labels every figure as measured live on
the server, published in a committed report, or simulated.

The Benchmarks tab charts the committed routing reports: query latency against Dijkstra and
RoutingKit, traffic updates against rebuilding, the lock and snapshots under writes, and
forecast accuracy on simulated and recorded Chicago traffic. The endpoints are in
[`dispatch_sim/api/playground.py`](dispatch_sim/api/playground.py), built on the same
concurrent route service as `/api/routing`. Madison ships with the repository; the metro
graph is built with `scripts/build_road_graph.py` and appears in the city list once present.

## How it works

- **Engine.** A min-heap event queue keyed by `(time, sequence)` drives a `SimulationClock`.
  Events are order arrivals, dispatches, pickups, deliveries and batch-window closes. Nothing
  touches wall-clock time, so the same seed always gives byte-identical output.
- **Matching.** A `MatchingStrategy` looks at pending orders and idle dashers and returns
  assignments; the engine applies them and schedules the travel events. Strategies never
  mutate state themselves.
- **Spatial index.** In straight-line mode idle dashers are indexed by
  [h3-py](https://github.com/uber/h3-py) cell (the hexagonal grid library open-sourced by
  Uber and used by DoorDash). Nearest-dasher lookup is an expanding ring search that keeps
  expanding until the best candidate is provably nearer than anything outside the searched
  disk, so it returns exactly the dasher a full scan would; the cells are re-sized as the
  idle fleet grows and shrinks. In road mode the index works on the road network itself
  (exact k-nearest by drive distance, see below). Either way, ties go to the lower dasher id.
- **Travel.** Distance goes through a `TravelModel`: straight-line haversine by default, or
  shortest-path distance over a preprocessed OpenStreetMap road graph (Madison, WI is
  included).
- **Metrics.** Recorded when events fire, never projected. Results are compared per order,
  not on totals, because strategies serve different numbers of orders.

## Strategies

| name | how it picks a dasher | cost |
|---|---|---|
| `naive` | scans every idle dasher | O(n) per order |
| `h3_greedy` | H3 ring search; same choice as `naive` | ~constant per order |
| `hungarian_batch` | buffers a short window, solves the assignment optimally with `scipy` over the 12 nearest candidates per order | one solve per window |
| `batched` | pairs compatible orders onto one trip first, then solves over trips | plus O(k²) pairing |

## Results

Everything below comes from `python scripts/run_benchmark.py` (10 seeds per configuration,
mean ± spread, strategies compared on identical seeds). The full write-up with method and
caveats is in [`docs/benchmark_results.md`](docs/benchmark_results.md).

**Indexing.** At 10,000 dashers the naive scan compares against all 10,000 per decision;
the H3 index compares against about 11 and picks the same dasher. On my machine that is
about **238× less time per matching decision** (4.2 ms → 18 µs). End to end a
10-minute run is only ~**27× faster**, because building the index is a fixed cost
that dominates a short run.

![lookup cost](docs/plots/lookup_scaling.png)

**Optimal assignment helps under load, and not otherwise.** With the fleet at capacity the
Hungarian solver cuts deadhead (dasher-to-pickup distance) by **46%** versus greedy, and by
**72%** once demand exceeds capacity, on every seed. With plenty of spare dashers a batch
window holds one or two orders and the "optimal" assignment is what greedy already picked,
so the gain is 0%. There is a test asserting that absence so the headline can't be quoted
without its condition.

**Batching trades a little distance for a lot of delay.** Pairing compatible orders onto one
trip cut distance per delivered order by about 5% at capacity and, by freeing dashers
sooner, cut p95 assignment delay from 53 s to 6 s.

**Clustered demand.** Re-running the sweep with pickups concentrated around a few hotspots
(dashers still uniform), **11 of 12** paired conclusions hold. The solver's deadhead win
shrinks (**46% → 13%** at capacity, **72% → 32%** overloaded) because the nearest idle
dashers to a hotspot are all about equally far away; batching's win grows because clustered
pickups are easier to pair.

![clustered vs uniform](docs/plots/clustered_vs_uniform.png)

**Road distance.** On Madison's road network, with dashers and orders on the same junctions
in both arms, road deadhead is 1.20× the straight line at 100 dashers, peaks at 1.75× at 300
and falls to 1.37× at 2,000. It is not a simple density effect: on this graph circuity is
highest for trips of a few hundred metres to a kilometre, and where a fleet's typical
deadhead lands on that curve decides the ratio. (An earlier version of this project reported
a ratio that kept growing to 2.06×. That was mostly an artifact of a bug in which direction
the index measured trips, plus a road filter that let driveways and parking aisles into the
graph; [`docs/corrections.md`](docs/corrections.md) separates the two.)

| strategy (400 dashers, 35 orders/min) | deadhead/order | km per delivered order | orders/trip | p95 assign delay |
|---|---:|---:|---:|---:|
| `naive` | 2,269 m | 5.56 | 1.000 | 78 s |
| `h3_greedy` | 2,269 m | 5.56 | 1.000 | 78 s |
| `hungarian_batch` | 1,215 m | 5.53 | 1.000 | 53 s |
| `batched` | 1,002 m | 5.24 | 1.204 | 6 s |

**Routing.** Road mode now routes on a contraction hierarchy written in C++ (`native/`), and
falls back to scipy, with byte-identical results, when it is not installed. Measured in
[`docs/routing_native.md`](docs/routing_native.md), every answer checked for exact equality
against scipy:

| | Chicago metro (209k junctions) | IL + IN + WI (1.31M junctions) |
|---|---:|---:|
| random query p50, scipy → hierarchy | 20 ms → 41.9 µs (**465×**) | 158 ms → 90.1 µs (**1,748×**) |
| same query on RoutingKit's hierarchy | 39.8 µs | 83.5 µs |
| preprocessing: time, extra memory | 9.2 s, 108 MB | 94 s, 430 MB |
| simulation, 3,000 dashers: `h3_greedy` | 60.5 s → 0.13 s (**461×**) | — |
| simulation, 3,000 dashers: `hungarian_batch` | 59.9 s → 0.17 s (**362×**) | — |

The simulation rows run today's dispatch code, so they include Phase 2's route matrices and
road kNN (below); with Phase 1's dispatch the same runs were 129× and 28× faster than scipy.
Queries are within 8% of RoutingKit, the reference implementation; our build is slower on
the largest graph (94 s against 85 s) but needs about 30% less memory to run. Whether to keep
the old per-target distance cache turned out to depend on the graph. On Madison a cached
field (all distances to one target) costs about as much as four queries, and dropping the
cache makes `naive` 2.6× slower than scipy was. On the metro graph a field costs as much as
over 100 of a local-demand run's short queries, a cached target is asked only 17–62 times, and
caching makes a run up to 25.1× slower. The default router decides per target (rent or buy):
across every measured run it was at most 1.07× slower than the fastest router for that run;
always point-to-point was 3.9× slower on one, always caching 25.1× on another.

**Dispatch at scale.** Phase 2 changed how the simulation asks for distances: route
matrices instead of one query per pair, and nearest-dasher search on the road network
itself instead of H3 rings filtered by road distance. Measured in
[`docs/routing_dispatch.md`](docs/routing_dispatch.md), each change as a variant of the same
run, every variant making identical decisions:

| Chicago metro, whole run | Phase 1 | Phase 2 |
|---|---:|---:|
| 3,000 dashers, 150 orders/min: `hungarian_batch` | 2.33 s | 158 ms (**15×**) |
| 3,000 dashers, 400 orders/min (overloaded): `hungarian_batch` | 6.73 s | 471 ms (**14×**) |
| 10,000 dashers, 500 orders/min, 30 min: `batched` | 65.54 s | 5.64 s (**12×**) |

Road-network k-nearest has two exact backends: network expansion is cheapest while most of
the fleet is idle and up to 40.24× slower than the best once it is not; CH buckets keep
queries flat at any density but charge every dasher going idle or busy, which costs most on
a large fleet with spare capacity. The default switches between them by the same
rent-or-buy rule as the router, and was at
most 1.53× off the fastest on any run. In straight-line mode the H3 cells now follow the
idle fleet, which took an overloaded 10,000-dasher `hungarian_batch` run from 106.07 s to 1.68 s.

**Changing road conditions.** Phase 3 added travel time as a metric, traffic that changes
during a run (a seeded *simulated* schedule, or *recorded* City of Chicago segment speeds), and
road closures. A static hierarchy must be rebuilt for every change; the router now keeps a
customizable one (CCH) and re-customizes instead. Measured in
[`docs/routing_traffic.md`](docs/routing_traffic.md), every answer checked against
RoutingKit's CCH and Dijkstra after every change:

| | Chicago metro | IL + IN + WI |
|---|---:|---:|
| new traffic epoch, every road re-timed: rebuild → re-customize | 3.0 s → 33.6 ms (**89.8×**) | 23.4 s → 215.0 ms (**109×**) |
| the same on RoutingKit's CCH | 46.4 ms | 269.7 ms |
| one road closed | 0.007 ms | 0.006 ms |
| query p50 afterwards: CCH / static CH | 27.0 / 27.7 µs | 81.8 / 40.1 µs |

The trade-off is in the last row and in memory: a CCH's shortcuts are not witness-pruned, so
it holds about 4× the memory of a static hierarchy and, on the three-state graph, answers
about 2× slower. For the smallest updates (a closure, an incident) both implementations take
hundredths of a millisecond, and which one is faster varies by graph and between runs. In whole
dispatch runs on the metro graph (3,000 dashers, an evening hour, three seeds), planning with
the traffic in force rather than free-flow times delivered more orders and fulfilled them
faster on every seed and strategy under the simulated schedule, and cut arrival-time error
from about two minutes to about five seconds. Under the recorded Chicago speeds the same
change is small, because that data covers only City arterials (1.3% of the graph's arcs).

**Time-dependent routing.** Phase 4 asked what planning on a *forecast* of traffic over the
trip is worth, against the Phase 3 snapshot. Two correctness fixes came first: routes now obey
OpenStreetMap's turn restrictions (ignoring them had put a forbidden turn in 3-6% of
dispatch-length routes), and simulated traffic is now FIFO, so a car entering a road later
never leaves it earlier, without which no time-dependent router can be exact
([`docs/corrections.md`](docs/corrections.md), C9 and C10). The router is exact time-dependent
A* with potentials from a customizable hierarchy of lower bounds, checked against brute force.
Forecasts are a profile of other days, and the present fading into it (*blend*); perfect
foresight bounds them all. Measured in [`docs/routing_td.md`](docs/routing_td.md):

| metro graph | snapshot | blend | perfect foresight |
|---|---:|---:|---:|
| simulated, ~70-minute trips: extra drive time / ETA error | 1.24% / 475.4 s | 0.99% / 123.4 s | 0 / 0 |
| simulated, ~10-minute trips: extra drive time / ETA error | 0.05% / 11.0 s | 0.03% / 9.6 s | 0 / 0 |
| real Chicago Tuesdays, ~9-minute trips: extra drive time / ETA error | 0.63% / 7.4 s | 0.65% / 7.4 s | 0 / 0 |
| query p50, long trips: static CCH / time-dependent A* | 27 µs | 3.14 ms | |

Forecasting pays on long trips, mostly in arrival-time accuracy. On dispatch-length trips the
snapshot is already within a fraction of a percent of perfect foresight, so dispatch costs stay
on the snapshot and only each leg's route and ETA use the forecast. On real data the effect is
smaller still, because the recorded speeds cover only City arterials. A time-dependent query
costs over 100× a static one on long trips.

**Concurrent routing.** Phase 5 made the router safe to query from many threads while traffic
changes it. Before, a query that raced a re-customization could return a distance belonging
to no version of the traffic: 84-87% of answers in a stress test
([`docs/corrections.md`](docs/corrections.md), C11). Now every query pins one published
version of the metric, answers from it alone and reports which version it was. Versions are
published either under a reader-writer lock or as snapshots, and both were measured
natively and end to end through FastAPI over HTTP, with every answer checked against its
version ([`docs/routing_concurrency.md`](docs/routing_concurrency.md)):

| Chicago metro, a traffic epoch every 500 ms | lock | snapshot |
|---|---:|---:|
| 10 reader threads: queries per second | 225 k | 199 k |
| p99.9, corrected for coordinated omission / worst query | 31.1 ms / 32.7 ms | 1.7 ms / 4.2 ms |
| new traffic visible after (median) | 31 ms | 37 ms |
| hierarchy memory | 62 MB | 93 MB |
| over HTTP, 4 clients: p99.9 | 32 ms | 1.82 ms |

Under the lock, a query that arrives during a customization waits for all of it; snapshots
trade 1.5× memory and a few milliseconds of freshness for a tail that writes do not touch,
and are the default. Throughput is set by HTTP, not routing: one serving process delivers
4.3 k routes per second against the core's 244 k queries per second, so the measurements
argue against optimizing the core further. Phase 5 also added arrive-by queries (the latest
departure that makes a deadline, by a backward search over each road's inverse travel time),
`/api/routing` endpoints that serve all of this, and turn restrictions through a via way,
which 0.2-2.3% of routes had broken (C9).

## Running it

Requires Python 3.12+.

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev,bench]"

python scripts/run_scenario.py                                  # one scenario, prints a summary
python scripts/run_scenario.py --strategy batched --num-dashers 200
python scripts/run_scenario.py --strategy batched --trace order-000001
python scripts/run_benchmark.py                                 # full comparison, ~90 s
python scripts/run_benchmark.py --profile quick                 # same shape, a few seconds
python scripts/profile_engine.py                                # regenerates docs/profiling.md
```

Scenarios are YAML files in `configs/`; every field can be overridden from the command line.
Each run writes `config.json`, `summary.json`, the final state and an event log under
`runs/<scenario-id>/`.

### Road-network mode

```bash
python scripts/run_scenario.py --config configs/madison_road.yaml
python scripts/run_scenario.py --config configs/madison_road.yaml --travel-model haversine   # same geography, straight-line cost
```

The Madison graph is committed in `data/`, so road mode needs nothing beyond the base install.
Building a graph from OpenStreetMap needs the `build` extra (pyosmium):

```bash
uv pip install -e ".[build]"
python scripts/build_road_graph.py --city madison          # ~7 s; the committed artifact
python scripts/build_road_graph.py --city chicago_metro    # benchmark graph, 209k junctions
python scripts/build_road_graph.py --city il_in_wi         # benchmark graph, three states
```

The build keeps the public street network (the highway classes osmnx's `drive` network
admits; no driveways, parking aisles or bus-only roads), keeps the largest *strongly*
connected component so no position is a one-way trap, and contracts chains of shape points
into single edges carrying their geometry: Madison goes from 53k OSM nodes to 6.5k junctions.
Edge weights are **integer centimetres**, rounded up from the stored coordinates, so a road
path is provably never shorter than the straight line (the H3 index's exactness rests on
that) and any two correct routing algorithms agree on every distance to the bit. A free-flow
travel time from `maxspeed` or the road class is stored alongside; `travel_model: traffic`
routes on it. Dashers and orders are sampled on the graph rather than snapped to it, since a
uniform box over Madison puts a lot of points in the lakes. Map data ©
[OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, ODbL.

Routes obey OpenStreetMap's turn restrictions (no left turn here, straight on only there, no
U-turn through this median crossing) when the graph has a `data/<city>.turns.npz`, committed for Madison and built for the others
with `python scripts/build_turn_restrictions.py --city <graph>`. Ignoring them had made 3-6%
of dispatch-length routes on the metro graph include a forbidden turn
([`docs/corrections.md`](docs/corrections.md), C9).

`demand: local` places each dropoff a short drive (≈2.5 km straight-line on average) from its
own pickup, which is what keeps metropolitan-scale runs realistic: with independent draws, a
delivery across a 100 km region would be tens of kilometres.

### Traffic

```bash
python scripts/run_scenario.py --config configs/madison_traffic.yaml    # simulated evening traffic
python scripts/fetch_chicago_traffic.py --start 17:00 --hours 2         # real speeds, metro graph
python scripts/bench_traffic.py          # regenerates docs/routing_traffic.md, ~7 min
python scripts/prepare_chicago_days.py   # 12 spring-2023 Tuesdays, for profiles and held-out tests
python scripts/bench_td.py               # regenerates docs/routing_td.md, ~3 min
```

`travel_model: traffic` routes by travel time and changes it every ten minutes from a
schedule. `source: synthetic` is a seeded model of rush hours, incidents and closures
(`dispatch_sim/traffic/synthetic.py`); its results show the machinery working, not anything
about a real city, and every result says so. `source: recorded` replays the City of Chicago's
[historical segment speeds](https://data.cityofchicago.org/d/sxs8-h27x): estimated from bus
GPS, City arterials only, with gaps filled and counted. `planning: free-flow` dispatches as if
the roads were empty (closures aside) while dashers still drive in the traffic;
`profile`, `blend` and `oracle` plan each leg, and predict its arrival, on a time-dependent
forecast (synthetic traffic needs a `city_seed` for the profile to mean anything; recorded
traffic a multi-day `recording` and the `day` to replay, profiled from earlier days only).
Each leg is planned when it starts and driven road by road at each epoch's speed, changing
speed mid-road at an epoch boundary; a dasher whose next road has closed plans again from that
junction, obeying the turn restrictions of the road it arrived on. Closures are
never allowed to cut part of the network off. With `traffic` unset, every run is byte-identical
to before.

### Routing benchmark

```bash
python scripts/bench_routing.py                    # regenerates docs/routing_baseline.md
python scripts/bench_routing.py --profile quick    # Madison only, seconds
```

Measures road routing on its own: random pairs, queries by Dijkstra rank, and **traces of
every routing query a real simulation run issued**, replayed in order, against each backend.
It reports p50/p95/p99/p99.9 latency, throughput, preprocessing time and memory, checks
every answer for exact equality against plain Dijkstra, and runs the simulation end to end
for the share of wall time spent routing. [`docs/routing_baseline.md`](docs/routing_baseline.md)
is the current baseline.

### Native routing

```bash
uv pip install ./native                 # C++ core; road mode picks it up automatically
DISPATCH_ROUTER=scipy python ...        # force the scipy fallback (also: ch, ch-fields, ch-adaptive)
DISPATCH_GEO_INDEX=h3 python ...        # road mode: H3 rings instead of the road kNN index
DISPATCH_ROAD_INDEX=buckets python ...  # road kNN backend: adaptive (default), buckets, expansion, scipy

scripts/fetch_routingkit.sh             # optional RoutingKit baseline, pinned commit
DISPATCH_ROUTINGKIT_DIR=$PWD/.deps/RoutingKit uv pip install --no-build-isolation ./native
python scripts/bench_routing.py --profile native   # regenerates docs/routing_native.md, ~40 min
python scripts/bench_dispatch.py                   # regenerates docs/routing_dispatch.md, ~10 min
```

A hierarchy is built on first use and cached next to the graph (`data/<city>.ch`): 9 s for
the metro graph, then 76 ms to load. The file records a fingerprint of the graph it was built
from and is rebuilt if the graph changes. Design notes and validation are in
[`native/README.md`](native/README.md). Every nearest-dasher index decides exactly as the H3
search does, so the scipy fallback (no kNN index: it scans a distance field) stays
byte-identical.

### Web UI

A React + MapLibre front end over a small FastAPI server. It opens on the route planner
(above, needs the native core). The other views run the simulation on demand and replay the
event log on a map: dasher movement interpolated along each leg (road polylines
in road mode), order states, the H3 cell overlay, live metrics, a side-by-side compare view
for two strategies on one seed, and the benchmark report.

```bash
uv pip install -e ".[dev,bench,web]"
npm --prefix web install && npm --prefix web run build
dispatch-api                        # http://127.0.0.1:8000 — API plus the built UI

npm --prefix web run dev            # Vite dev server with hot reload on :5173
npm --prefix web test               # replay-reconstruction tests (vitest)
```

## Tests

```bash
pytest                              # ~950 tests, unit / integration / e2e
ruff check . && ruff format --check . && mypy
```

A few worth knowing about: a 300-configuration test that `h3_greedy` picks the same dasher a
brute-force scan would; a whole-run byte-equality test between `naive` and `h3_greedy`, in
straight-line mode and on the directed road graph (where one-way streets make the direction
of a query observable); a hand-built OSM extract with one case per graph-build rule; an
invariants suite that replays the event log independently of the engine and checks the two
agree; and tests that the committed benchmark write-up and the numbers quoted in this README
match what the harness produces. Under traffic: every router and every road index against
scipy after random closures and slowdowns, the H3 index making the same decisions as the road
index and a brute-force scan while its stopping bound moves with each epoch's fastest road,
and every arc entry of a run with hundreds of closures checked against the schedule.

## Layout

```
dispatch_sim/
  clock.py        event queue and simulation clock
  engine.py       the event loop; applies assignments, schedules travel
  dashers.py      dasher pool and state machine
  generator.py    Poisson order arrivals
  geo/            haversine, H3 index, road graph (OSM build + router), concurrent route service
  travel/         TravelModel: haversine, road, traffic
  traffic/        traffic schedules (synthetic, recorded), forecasts, FIFO time-dependent routing
  world.py        where entities are placed: uniform box or road graph
  demand.py       uniform, clustered or local demand
  matching/       the four strategies
  batching/       batch window, pairing heuristic
  metrics/        collector and summary statistics
  benchmark/      harness, suites, report and plot generation
    routing/      routing benchmark: backends, workloads and traces, tables, reports
  api/            FastAPI server (run, replay, compare, the report, routes under live traffic,
                  the route planner's endpoints)
native/           C++ contraction hierarchies (static and customizable), time-dependent A*,
                  versioned services for concurrent queries, bindings
web/              React + MapLibre UI: route planner, simulation replay
scripts/          entry points
configs/          example scenarios
data/             committed Madison road graph (larger graphs are built, not committed)
docs/             generated benchmark, routing, profiling and preset write-ups; corrections
tests/            unit, integration, e2e
```
