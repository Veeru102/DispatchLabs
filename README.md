# DispatchLab

A road-routing engine written in C++ over OpenStreetMap, and a delivery-dispatch simulator
built on top of it. The engine answers shortest-path queries on the Chicago metro road
network (209k junctions) in about 42 µs, absorbs a change to every road's travel time in
34 ms without rebuilding, plans trips on the traffic each road will have when the car gets
there, and serves all of this from many threads while the traffic keeps changing. The
simulator uses it to compare dispatch strategies on identical, seeded workloads.

[![DispatchLab walkthrough: the Chicago route planner, a simulated drive with a road closure, live lock-vs-snapshot, and dispatch strategies compared](docs/media/dispatchlab-demo.gif)](docs/media/dispatchlab-demo.mp4)

[Full 80-second walkthrough](docs/media/dispatchlab-demo.mp4) (the preview above plays at 1.6× speed). It covers
the route planner and a simulated drive in Chicago, the live lock-vs-snapshot comparison, and
two dispatch strategy comparisons. Everything in it is the running app. Captions mark each figure as **live** (measured on the server while
recording), **published** (from a committed benchmark report) or **simulated** (the traffic
and the orders).

## Results at a glance

All figures are from the committed reports in [`docs/`](docs/), measured on an Apple M3 Pro.
Each report names the script that regenerates it, and tests fail if this README stops
quoting the current numbers.

| | result | conditions |
|---|---|---|
| Shortest path | **42 µs** p50 on Chicago metro, **465×** SciPy's Dijkstra; 90 µs on a 1.31M-junction three-state graph | random point-to-point queries; within 8% of RoutingKit, every answer checked bit-exact against SciPy |
| Traffic updates | every road re-timed in **33.6 ms** instead of a 3.0 s rebuild; one road closed in **7 µs** | customizable contraction hierarchy, Chicago metro |
| Concurrent queries | p99.9 latency **1.7 ms** with snapshots against **31.1 ms** under a reader-writer lock | 10 reader threads, traffic re-published every 500 ms; corrected for coordinated omission |
| Time-dependent planning | ETA error on ~70-minute trips cut from **475 s to 123 s** by planning on a forecast | simulated traffic; small on real Chicago data (see below) |
| Dispatch | optimal batch assignment drives **46%** less empty than greedy at fleet capacity, and gains nothing with spare dashers | 10 seeds per configuration, identical seeds per strategy |
| Whole simulations | **461×** faster on the Chicago road network than routing with SciPy, same decisions | 3,000 dashers, `h3_greedy` |

## What's in it

```mermaid
flowchart LR
    osm["OpenStreetMap extract"] --> build["graph build: public roads,<br/>one-ways, turn restrictions"]
    build --> core
    traffic["traffic: simulated schedule<br/>or recorded Chicago speeds"] --> core
    subgraph core ["C++ core (nanobind)"]
        ch["contraction hierarchy"]
        cch["customizable CH"]
        td["time-dependent A*"]
        knn["road k-nearest"]
        svc["versioned services:<br/>lock or snapshot"]
    end
    core --> sim["dispatch simulator:<br/>event engine, 4 strategies"]
    core --> api["FastAPI"]
    sim --> api
    api --> web["React + MapLibre UI"]
```

- **`native/`**: the C++20 routing core: contraction hierarchies (static and customizable),
  exact time-dependent routing, nearest-dasher search on the road network, and services that
  answer from many threads while writes publish new versions of the traffic.
- **`dispatch_sim/`**: the Python side: OpenStreetMap graph build, traffic models, a
  deterministic discrete-event dispatch simulator, the benchmark harnesses and a FastAPI
  server.
- **`web/`**: a React + MapLibre app. It opens on a route planner over the Chicago metro
  graph; other tabs replay simulations, compare two strategies on one seed, and chart the
  benchmark reports.

## The routing engine

**Contraction hierarchies.** The graph is preprocessed once by contracting junctions in
order of importance and adding shortcuts, so a query only searches upward from both ends and
settles a few hundred nodes where Dijkstra settles a large share of the graph. The upward graphs are stored in
rank order, so a query walks memory in one direction. Weights are integer centimetres (or
centiseconds), rounded up, so any two correct algorithms agree to the bit: every benchmark
and test demands exact equality with SciPy rather than a tolerance. The build is
deterministic down to the byte. Design notes, and where the time goes, are in
[`native/README.md`](native/README.md).

**Traffic without rebuilding.** A static hierarchy has to be rebuilt whenever a weight
changes (3 s for Chicago, 23 s for three states). The router keeps a *customizable*
hierarchy (CCH) instead: its structure comes from a nested-dissection order that ignores
weights, so new traffic only re-computes the shortcut weights, and a closure or incident only
the shortcuts it feeds. The cost is memory (about 4× a static hierarchy) and, on the largest
graph, queries about 2× slower.

**Time-dependent planning.** Leave-at queries are exact time-dependent A*: each road's travel
time depends on when the car enters it, and the A* potentials come from a customizable
hierarchy over per-road lower bounds, so the heuristic is cheap and admissible. Arrive-by
queries search backward over each road's inverse travel time to find the latest departure
that makes a deadline. Both need the traffic model to be FIFO (a car entering a road later
never leaves it earlier), which the first simulated model was not; fixing that is
correction C10 in [`docs/corrections.md`](docs/corrections.md).

**Turn restrictions.** Routes obey OpenStreetMap's turn restrictions, including those through
a via way. The Python layer expands the graph only at restricted junctions, so the C++ core
needs no turn awareness. Ignoring them had put a forbidden turn in 3-6% of dispatch-length
routes (C9).

**Concurrent queries.** A routing server answers many queries while traffic keeps changing.
Each query pins one published version of the metric, answers from it alone and reports which
version it used. Writers publish versions either under a reader-writer lock or as snapshots:
the writer customizes a private hierarchy and swaps in a copy, so readers never wait. Before
this, a query that raced a re-customization returned a distance belonging to no version of
the traffic in 84-87% of answers in a stress test (C11). The checker runs both services
under ThreadSanitizer.

**Nearest dasher on the road network.** "Which idle dashers have the shortest drive to this
pickup?" has two exact answers with opposite cost profiles: Dijkstra expanding backward from
the pickup (free updates, slow once most dashers are busy) and CH buckets (fast queries,
every dasher going idle or busy costs a search). The default switches between them with a
rent-or-buy rule priced in settled nodes, the same rule the router uses to decide when a
one-to-all distance field pays for itself.

## The route planner

![route planner](docs/media/route-planner-chicago.jpg)

Pick two places on the map and a time on a simulated weekday evening (15:00-20:00: rush hour
and incidents). Three planners route the trip on the engine, and the panel leads with the
recommended one and what it gains:

- **Time-aware** (recommended): time-dependent A* over the traffic each road will have when
  the car reaches it, leaving at a time or arriving by one.
- **Current traffic**: the customizable hierarchy holding the traffic in force when the trip
  sets off, as if it would never change. This is what a router without a forecast does.
- **No traffic**: free-flow speeds.

Every route is then driven through the simulated day, so the panel compares when each one
really arrives with what it promised. On the Chicago metro graph's evening-peak example,
planning on live traffic arrives 17.8 minutes later and its ETA is 4.8 minutes optimistic.
The forecast here is the simulated day itself, which is perfect foresight and so an upper
bound; [`docs/routing_td.md`](docs/routing_td.md) measures realistic forecasts. The chart of
trip time against departure time, which is also the time control, comes from 31
time-dependent searches spread across four threads.

**Drive it** plays the trip out: two cars set off together, one on the time-aware route and
one that asks the live router again at every traffic update, as a navigation app does. Each
re-plan and its search time appear as they happen. Closing a road mid-drive, from the panel
or by clicking the map, reroutes a car from the road it is on, turn restrictions included.
Outside a drive, a click closes a road both ways in all three services. A closure takes in
the rest of the road it would otherwise strand (a highway back to the last exit, the ramps
that only feed it), so every open junction can still reach every other.

**Under load** runs the lock-against-snapshot experiment live for one second: four threads
query while every road is re-timed ten times a second, and every answer is checked against a
single-threaded replay of the writes. On the metro graph the lock stalls queries for about
30 ms per write, and snapshots keep them under a millisecond. The engine panel beside the map
labels every figure as measured live on the server, published in a committed report, or
simulated.

## Detailed results

### Shortest-path queries

From [`docs/routing_native.md`](docs/routing_native.md), every answer checked for exact
equality against SciPy:

| | Chicago metro (209k junctions) | IL + IN + WI (1.31M junctions) |
|---|---:|---:|
| random query p50, scipy → hierarchy | 20 ms → 41.9 µs (**465×**) | 158 ms → 90.1 µs (**1,748×**) |
| same query on RoutingKit's hierarchy | 39.8 µs | 83.5 µs |
| preprocessing: time, extra memory | 9.2 s, 108 MB | 94 s, 430 MB |
| simulation, 3,000 dashers: `h3_greedy` | 60.5 s → 0.13 s (**461×**) | — |
| simulation, 3,000 dashers: `hungarian_batch` | 59.9 s → 0.17 s (**362×**) | — |

Queries are within 8% of RoutingKit, the reference implementation. Our build is slower on the
largest graph (94 s against 85 s) but needs about 30% less memory to run. Whether to cache
one-to-all distance fields turned out to depend on the graph: on Madison a field costs about
as much as four queries, while on the metro graph it costs over 100 of a local-demand run's
short queries and caching makes a run up to 25.1× slower. The default router decides per
target (rent or buy): across every measured run it was at most 1.07× slower than the fastest
router for that run; always point-to-point was 3.9× slower on one, always caching 25.1× on
another.

### Dispatch at scale

The simulator asks for whole cost matrices in one call and finds nearest dashers on the road
network itself, instead of one query per pair and H3 rings filtered by road distance.
Measured in [`docs/routing_dispatch.md`](docs/routing_dispatch.md), each change as a variant
of the same run, every variant making identical decisions:

| Chicago metro, whole run | per-pair queries | matrices + road kNN |
|---|---:|---:|
| 3,000 dashers, 150 orders/min: `hungarian_batch` | 2.33 s | 158 ms (**15×**) |
| 3,000 dashers, 400 orders/min (overloaded): `hungarian_batch` | 6.73 s | 471 ms (**14×**) |
| 10,000 dashers, 500 orders/min, 30 min: `batched` | 65.54 s | 5.64 s (**12×**) |

Of the two nearest-dasher backends, network expansion is cheapest while most of the fleet is
idle and up to 40.24× slower than the best once it is not; buckets stay flat at any density
but charge every dasher going idle or busy. The adaptive default was at most 1.53× off the
fastest on any run. In straight-line mode the H3 cells now follow the idle fleet, which took
an overloaded 10,000-dasher `hungarian_batch` run from 106.07 s to 1.68 s.

### Changing traffic

Travel times change during a run, from a seeded *simulated* schedule or *recorded* City of
Chicago segment speeds, and roads close. Measured in
[`docs/routing_traffic.md`](docs/routing_traffic.md), every answer checked against
RoutingKit's CCH and Dijkstra after every change:

| | Chicago metro | IL + IN + WI |
|---|---:|---:|
| new traffic epoch, every road re-timed: rebuild → re-customize | 3.0 s → 33.6 ms (**89.8×**) | 23.4 s → 215.0 ms (**109×**) |
| the same on RoutingKit's CCH | 46.4 ms | 269.7 ms |
| one road closed | 0.007 ms | 0.006 ms |
| query p50 afterwards: CCH / static CH | 27.0 / 27.7 µs | 81.8 / 40.1 µs |

The last row is the trade-off: a CCH's shortcuts are not pruned, so on the three-state graph
it answers about 2× slower. In whole dispatch runs on the metro graph (3,000 dashers, an
evening hour, three seeds), planning with the traffic in force rather than free-flow times
delivered more orders, faster, on every seed and strategy under the simulated schedule, and
cut arrival-time error from about two minutes to about five seconds. Under the recorded
Chicago speeds the effect is small, because that data covers only City arterials (1.3% of the
graph's roads).

### Planning on a forecast

What is it worth to plan on a forecast of traffic over the whole trip rather than a snapshot
of now? Forecasts are a profile of other days, and the present fading into it (*blend*);
perfect foresight bounds them all. Measured in [`docs/routing_td.md`](docs/routing_td.md):

| metro graph | snapshot | blend | perfect foresight |
|---|---:|---:|---:|
| simulated, ~70-minute trips: extra drive time / ETA error | 1.24% / 475.4 s | 0.99% / 123.4 s | 0 / 0 |
| simulated, ~10-minute trips: extra drive time / ETA error | 0.05% / 11.0 s | 0.03% / 9.6 s | 0 / 0 |
| real Chicago Tuesdays, ~9-minute trips: extra drive time / ETA error | 0.63% / 7.4 s | 0.65% / 7.4 s | 0 / 0 |
| query p50, long trips: static CCH / time-dependent A* | 27 µs | 3.14 ms | |

Forecasting pays on long trips, and mostly in arrival-time accuracy rather than route choice.
On dispatch-length trips the snapshot is already within a fraction of a percent of perfect
foresight, so the simulator keeps dispatch costs on the snapshot and uses the forecast only
for each leg's route and ETA. A time-dependent query costs over 100× a static one on long
trips, which is the price of exactness without a time-dependent hierarchy.

### Concurrent routing

Both publication modes were measured natively and end to end through FastAPI over HTTP, with
every answer checked against the version it reported
([`docs/routing_concurrency.md`](docs/routing_concurrency.md)):

| Chicago metro, a traffic epoch every 500 ms | lock | snapshot |
|---|---:|---:|
| 10 reader threads: queries per second | 225 k | 199 k |
| p99.9, corrected for coordinated omission / worst query | 31.1 ms / 32.7 ms | 1.7 ms / 4.2 ms |
| new traffic visible after (median) | 31 ms | 37 ms |
| hierarchy memory | 62 MB | 93 MB |
| over HTTP, 4 clients: p99.9 | 32 ms | 1.82 ms |

Under the lock, a query that arrives during a customization waits for all of it. Snapshots
trade 1.5× memory and a few milliseconds of freshness for a tail that writes do not touch,
and are the default. Throughput is set by HTTP, not routing: one serving process delivers
4.3 k routes per second against the core's 244 k queries per second, so the measurements
argue against optimizing the core further.

### Dispatch strategies

The simulator is a min-heap event queue on simulated time: order arrivals, dispatches,
pickups, deliveries and batch-window closes. Nothing touches the wall clock, so a seed always
gives byte-identical output. A strategy looks at pending orders and idle dashers and returns
assignments; the engine applies them. Metrics are recorded as events fire and compared per
order, since strategies serve different numbers of orders.

| name | how it picks a dasher | cost |
|---|---|---|
| `naive` | scans every idle dasher | O(n) per order |
| `h3_greedy` | H3 ring search; same choice as `naive` | ~constant per order |
| `hungarian_batch` | buffers a short window, solves the assignment optimally with `scipy` over the 12 nearest candidates per order | one solve per window |
| `batched` | pairs compatible orders onto one trip first, then solves over trips | plus O(k²) pairing |

`h3_greedy` indexes idle dashers by [h3-py](https://github.com/uber/h3-py) cell (the
hexagonal grid open-sourced by Uber and used by DoorDash). Its ring search keeps expanding
until the best candidate is provably nearer than anything outside the searched disk, so it
returns exactly the dasher a full scan would. From `python scripts/run_benchmark.py` (10 seeds
per configuration, strategies compared on identical seeds; method and caveats in
[`docs/benchmark_results.md`](docs/benchmark_results.md)):

- **Indexing.** At 10,000 dashers the H3 index compares about 11 dashers per decision instead
  of 10,000 and picks the same one: about **238× less time per matching decision** (4.2 ms →
  18 µs). A whole 10-minute run is only ~**27× faster**, because building the index is a
  fixed cost that dominates a short run.
- **Optimal assignment helps under load, and not otherwise.** At fleet capacity the Hungarian
  solver cuts deadhead (driving empty to a pickup) by **46%** against greedy, and by **72%**
  once demand exceeds capacity, on every seed. With spare dashers a batch window holds one or
  two orders and the optimal assignment is what greedy already picked. A test asserts that
  absence, so the headline can't be quoted without its condition.
- **Batching trades a little distance for a lot of delay.** Pairing compatible orders onto one
  trip cut distance per delivered order by about 5% at capacity and, by freeing dashers
  sooner, cut p95 assignment delay from 53 s to 6 s.
- **Clustered demand.** With pickups concentrated around a few hotspots, **11 of 12** paired
  conclusions hold. The solver's win shrinks (**46% → 13%** at capacity, **72% → 32%**
  overloaded), because the nearest idle dashers to a hotspot are all about equally far away;
  batching's grows, because clustered pickups pair more easily.

| strategy (400 dashers, 35 orders/min) | deadhead/order | km per delivered order | orders/trip | p95 assign delay |
|---|---:|---:|---:|---:|
| `naive` | 2,269 m | 5.56 | 1.000 | 78 s |
| `h3_greedy` | 2,269 m | 5.56 | 1.000 | 78 s |
| `hungarian_batch` | 1,215 m | 5.53 | 1.000 | 53 s |
| `batched` | 1,002 m | 5.24 | 1.204 | 6 s |

![lookup cost](docs/plots/lookup_scaling.png)

## Correctness

Fast routing is easy to get subtly wrong, so most of the test effort goes into checking
answers rather than code paths:

- every router, index and backend against plain Dijkstra or SciPy, bit-exact, including after
  random closures and slowdowns; the C++ checker runs under ASan/UBSan and ThreadSanitizer;
- a whole-run byte-equality test between `naive` and `h3_greedy`, in straight-line mode and on
  the directed road graph, and a 300-configuration test that the H3 search picks the dasher a
  brute-force scan would;
- an invariants suite that replays the event log independently of the engine;
- tests that the numbers in this README and the committed reports match what the harnesses
  produce.

[`docs/corrections.md`](docs/corrections.md) records the bugs that changed a published result,
what each one did to the numbers, and how it was found. One example: an earlier version of
this README reported road deadhead growing to 2.06× the straight line; most of that came from
the index measuring trips in the wrong direction and a road filter that admitted driveways.

## Running it

Requires Python 3.12+, a C++20 compiler and CMake for the native core, and Node 20.19 or
newer for the web app.

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev,bench,web]"
uv pip install ./native                       # C++ core; road mode picks it up automatically

npm --prefix web install && npm --prefix web run build
dispatch-api                                  # http://127.0.0.1:8000: API plus the built UI
```

The Madison road graph is committed in `data/`, so the app and road-mode simulations work on a
clean clone. The route planner opens on the largest graph present (up to 300k junctions); to
get the Chicago metro graph from the video, build it from OpenStreetMap (needs the `build` extra):

```bash
uv pip install -e ".[build]"
python scripts/build_road_graph.py --city chicago_metro      # 209k junctions
python scripts/build_turn_restrictions.py --city chicago_metro
python scripts/build_road_graph.py --city il_in_wi           # three states, benchmarks only
```

Simulations and benchmarks from the command line:

```bash
python scripts/run_scenario.py                                  # one scenario, prints a summary
python scripts/run_scenario.py --config configs/madison_road.yaml
python scripts/run_scenario.py --strategy batched --trace order-000001

python scripts/run_benchmark.py          # dispatch strategies -> docs/benchmark_results.md, ~90 s
python scripts/bench_routing.py --profile native   # -> docs/routing_native.md, ~40 min
python scripts/bench_dispatch.py         # -> docs/routing_dispatch.md, ~10 min
python scripts/bench_traffic.py          # -> docs/routing_traffic.md, ~7 min
python scripts/bench_td.py               # -> docs/routing_td.md, ~3 min
python scripts/bench_concurrency.py      # -> docs/routing_concurrency.md, ~6 min
```

Scenarios are YAML files in `configs/`; every field can be overridden from the command line,
and each run writes its config, summary, final state and event log under `runs/`. The
RoutingKit baseline is optional (`scripts/fetch_routingkit.sh`, then build `native/` with
`DISPATCH_ROUTINGKIT_DIR` set). Recorded traffic needs `scripts/fetch_chicago_traffic.py` and
`scripts/prepare_chicago_days.py`.

Tests and checks:

```bash
pytest                                        # ~960 tests: unit, integration, e2e
ruff check . && ruff format --check . && mypy
npm --prefix web test                         # web: replay and drive logic (vitest)
```

## Limitations

- **Simulated traffic.** The rush hour in the planner and most traffic results come from a
  seeded synthetic model. It exercises the machinery but says nothing about a real city. The
  recorded Chicago speeds are real but cover only City arterials (1.3% of the graph's roads),
  so their measured effects are small.
- **The planner's forecast is perfect foresight**, an upper bound on what forecasting gains;
  the realistic forecasts are measured separately in `docs/routing_td.md`.
- **No turn costs** (a left turn taking longer than going straight), and no turn restrictions
  with several via ways or conditional on time.
- **Time-dependent queries are slow next to static ones** (3.14 ms against 27 µs on long
  trips). A time-dependent hierarchy (TCH, CATCHUp) would be faster per query but would have
  to be rebuilt for every new forecast.
- **One writer at a time**, and snapshots hold a second hierarchy (1.5× memory).
- **Single machine.** All timings are from one Apple M3 Pro; the adaptive backends' cost
  constants were fitted there. Wrong constants cost speed, never correctness.
- **Serial preprocessing.** Contraction is single-threaded, which is also what keeps the output
  byte-deterministic.

## Layout

```
native/           C++20 core: contraction hierarchies (static and customizable), time-dependent
                  A*, road kNN, versioned services for concurrent queries, nanobind bindings
dispatch_sim/
  geo/            haversine, H3 index, road graph (OSM build, turn restrictions, router), route services
  traffic/        traffic schedules (synthetic, recorded), forecasts, time-dependent routing
  travel/         TravelModel: haversine, road, traffic
  engine.py       the event loop; clock.py, dashers.py, generator.py, world.py, demand.py around it
  matching/       the four strategies; batching/ for the batch window and pairing
  metrics/        collector and summary statistics
  benchmark/      harnesses, workloads, report and plot generation
  api/            FastAPI server: simulation runs and replay, routing, the route planner
web/              React + MapLibre UI
scripts/          entry points for builds, scenarios and benchmarks
configs/          example scenarios
data/             committed Madison road graph (larger graphs are built, not committed)
docs/             generated benchmark reports, corrections log
tests/            unit, integration, e2e
```

Map data © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, ODbL. Map
tiles from OpenFreeMap and OpenMapTiles.
