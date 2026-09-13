# dispatch-sim

A single-process discrete-event simulation of DoorDash-style order dispatch, built to
produce **reproducible benchmark numbers** comparing order-to-dasher matching strategies.

The interesting part is not any one algorithm — it is that indexing, assignment and batching
interact, and the tradeoffs between them can be measured rather than asserted. Every number
below comes from `python scripts/run_benchmark.py`, which regenerates
[`docs/benchmark_results.md`](docs/benchmark_results.md) and its plots from scratch.

## Results

Ten seeds per configuration, mean ± spread, strategies compared on **identical** seeds so the
same orders arrive at the same times and places in every arm.

**Spatial indexing makes lookup cost independent of fleet size.** At 10,000 dashers the full
scan compares against all 10,000; the index compares against ~11 and still picks the same
dasher. That is **248× less wall-clock time per matching decision** (3.6 ms → 15 µs on this
machine; the exact multiple is hardware-dependent, the candidate counts behind it are not).

That figure is *per decision*, and it is the honest way to state it: end to end, a 10-minute
10,000-dasher run gets **26× faster** (0.72 s → 0.04 s), because building the index is a
fixed ~18 ms the scan never pays and a short run is mostly that setup. Over 60 minutes it
amortises to ~67×. The per-decision number describes the index; the whole-run number
describes what it is worth for a run of a given length.

![lookup cost](docs/plots/lookup_scaling.png)

**Optimal batch assignment pays off under load, and not otherwise.** At capacity — the fleet
queueing on every seed — it cuts deadhead (dasher-to-pickup distance) by **46%**, and once
demand outruns capacity by **72%**, consistently across all ten seeds in both regimes. When
supply is comfortable, a batching window holds ~2 orders, the optimum over a batch of one *is*
what greedy already picked, and the measured benefit is **0%** — the project asserts that
absence in a test so the headline cannot be quoted as universal. The three load regimes are
measured, not guessed: see [`docs/presets.md`](docs/presets.md).

**Batching trades a little distance for a lot of delay.** Pairing compatible orders onto one
trip cut metres per delivered order by 5% and, by freeing dashers sooner, cut p95 assignment
delay from 53 s to 6 s at capacity.

**The conclusions survive a clustered workload — with different magnitudes.** Re-running the
strategy sweep with pickups drawn around a few tight hotspots and dropoffs around broader
clusters (dashers still uniform, so demand sits where the fleet is not), **11 of 12** paired
conclusions hold on the same seeds. Optimal assignment's deadhead win shrinks — **46% → 13%**
at capacity, **72% → 32%** overloaded, still 10/10 seeds — because a hotspot's nearest idle
dashers are all roughly equally far away and there is less for the solver to rearrange.
Batching's win *grows* — distance per delivered order **5% → 12%**, trips per order
**17% → 23%** — because clustered pickups are pairable pickups. The one row that does not hold
is a claim of *no* effect: batching's distance saving at light load, absent under uniform
demand, appears under clustering (+7%, 10/10). The index stays exact on every seed and
clustered demand makes it work harder: 34–47 candidates per assignment instead of 9–14, the
cost of proving the answer when the nearest dasher is farther away.

![clustered vs uniform](docs/plots/clustered_vs_uniform.png)

**Straight-line distance is least honest exactly where dispatch operates.** On Madison's
OpenStreetMap road network, with dashers and orders placed on the *same* junctions in both
arms, road deadhead is 1.16× the straight line at 100 dashers and **2.06× at 2,000** — the
denser the fleet, the nearer the chosen dasher, and circuity is 1.9× under 250 m against 1.2×
beyond 5 km. Road mode is benchmarked separately at 100–2,000 dashers and no figure is quoted
across the two travel models.

| strategy | deadhead/order | km per delivered order | orders/trip | p95 assign delay |
|---|---:|---:|---:|---:|
| `naive` (O(n) scan) | 2,269 m | 5.56 | 1.000 | 78 s |
| `h3_greedy` | 2,269 m | 5.56 | 1.000 | 78 s |
| `hungarian_batch` | 1,215 m | 5.53 | 1.000 | 53 s |
| `batched` | 1,002 m | 5.24 | 1.204 | 6 s |

*Loaded scenario: 400 dashers, 35 orders/min, 20 simulated minutes, 10 seeds.* `naive` and
`h3_greedy` are byte-identical by construction — indexing changes how the nearest dasher is
found, never which one. [Full results, method and caveats.](docs/benchmark_results.md)

## The four strategies

| name | how it picks | cost |
|---|---|---|
| `naive` | scans every idle dasher | O(n) per order |
| `h3_greedy` | expanding H3 ring search, provably the same choice as `naive` | ~constant per order |
| `hungarian_batch` | buffers a window, solves it optimally with `scipy` over a pruned candidate set | one solve per window |
| `batched` | pairs compatible orders first, then solves over trips | plus O(k²) pairing |

## Built on H3

The geospatial index is [**`h3-py`**](https://github.com/uber/h3-py) — the hexagonal grid
library **DoorDash uses in production** and helped popularise for exactly this problem.
Dashers are indexed by cell and found by expanding ring search.

Ring order is not distance order, so a search that stopped at the first candidate it found
would sometimes return a farther dasher. `H3GeoIndex.min_distance_outside_disk` bounds how
close anything outside the searched disk can be, so expansion stops only once the best
candidate is provably nearest. A 300-configuration test asserts the result matches a
brute-force scan every time.

Worth stating precisely, since the proof is only as good as the bound: the textbook bound
assumes regular hexagons, and real H3 cells are not regular. Sampled globally between 70°S and
70°N it overstates the true clearance by up to **37%** (worst observed ratio 0.63); inside the
city-sized boxes this project actually simulates, up to **26%**. `EDGE_SAFETY_FACTOR = 0.5`
covers both with margin. So the stopping rule is a proof *given* an admissible bound, and the
bound is empirically calibrated rather than derived — which is why the differential test
against brute force is what actually holds the line.

The exactness claim is about `naive` vs `h3_greedy`, which provably agree. `hungarian_batch`
and `batched` solve their batch optimally over a **pruned** candidate set (the 12 nearest
dashers per order), which is not the same as globally optimal over every idle dasher.

## Running it

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev,bench]"

pytest                                          # 469 tests
python scripts/run_scenario.py                  # one scenario
python scripts/run_scenario.py --strategy batched --trace order-000001
python scripts/run_benchmark.py                 # regenerate the full comparison (~25s)
python scripts/run_benchmark.py --profile quick # same shape, ~2s
python scripts/profile_engine.py                # regenerate docs/profiling.md
```

### Where the time actually goes

[`docs/profiling.md`](docs/profiling.md) is generated the same way the benchmark write-up is,
and exists to make optimisation decisions with measurements instead of instinct. At 10,000
dashers the naive scan spends **86% of the run computing distances** and examines 9,640
candidates per order; the indexed run examines 12 and has no single dominant cost.

It also records an optimisation deliberately **not** built. The obvious next move was a sparse
cost matrix for the Hungarian solver — except the matrix is already pruned to the 12 nearest
dashers per order, averages 4×51, and the solver plus its cost construction is **1.7% of the
run**. Replacing it would trade a working infeasibility path for `scipy`'s sparse matcher,
which raises on an infeasible graph, in exchange for nothing measurable.

### Road-network mode

```bash
python scripts/build_road_graph.py --city madison   # once; ~10 s, writes data/madison.roadgraph.npz
python scripts/run_scenario.py --config configs/madison_road.yaml
python scripts/run_scenario.py --config configs/madison_road.yaml --travel-model haversine  # same geography
```

The graph is an OpenStreetMap extract parsed with the standard library — no osmnx, no
geopandas, no new dependency at build time or runtime — contracted from 93,052 nodes to
22,968 junctions (82.6% of OSM nodes are shape points, not decisions) and committed as a
1.2 MB artifact. Routing is `scipy.sparse.csgraph`; a backward Dijkstra from each pickup
answers every candidate dasher's distance in one ~0.3 ms pass. One-way streets are honoured.
Entities are sampled *on* the graph, length-weighted, because sampling the box and snapping
puts a fifth of Madison in its lakes.

Map data © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, ODbL.

### Interactive replay

A React + MapLibre front end over a thin FastAPI control plane. It runs the real engine on
demand, then replays the recorded event log on a map: dashers colour-coded by state, orders
appearing / assigned / picked up / delivered, dasher motion interpolated along each leg — the
straight line the engine integrated, or in road mode the polyline it actually routed — the
H3 cell overlay, and a metrics readout that updates as the clock scrubs. A
Compare tab runs two strategies on the same seed side by side, and the benchmark report is
served in place.

```bash
uv pip install -e ".[dev,bench,web]"
npm --prefix web install && npm --prefix web run build
dispatch-api                                    # http://127.0.0.1:8000 — API + built UI

npm --prefix web run dev                        # dev server with hot reload on :5173
npm --prefix web test                           # replay-reconstruction tests (vitest)
```

## Design notes

**Determinism is foundational.** The event queue is a min-heap keyed by `(time, sequence)`;
the same seed produces byte-identical serialized output, verified across separate processes
with different `PYTHONHASHSEED` values. Random draws come from named streams derived from the
root seed, so changing the dasher count does not perturb the order stream. Anything
wall-clock — solver timings especially — is reported but never serialized.

**Assignments apply synchronously.** A strategy's result mutates the pool inside the handler
that triggered matching; only genuinely future events are queued. Deferring the dispatch by
even zero simulated seconds leaves the dasher visibly idle to other events at the same
timestamp, which double-assigns it.

**Measurement choices that changed the answer.** Comparing *totals* rather than per-order
figures inflated the assignment result from 60% to 80–92%, because the strategies serve
different numbers of orders. A fixed horizon leaves longer trips disproportionately
unfinished, so dividing all metres driven by deliveries made showed batching 7% *worse* when
counting only completed trips shows it 5% better. Both are documented in the report.

## Layout

```
dispatch_sim/
  clock.py        event queue, simulation clock
  engine.py       the orchestrator
  dashers.py      pool and state machine
  geo/            haversine, H3 index, road graph (OSM build + router)
  travel/         TravelModel: haversine, road
  world.py        where entities may be placed: uniform box, road graph
  matching/       the four strategies
  batching/       batch window, pairing heuristic
  metrics/        collectors and summaries
  benchmark/      harness, suites, report generation
  api/            FastAPI control plane (run, replay, compare, serve the report)
web/              React + MapLibre replay UI (Vite, vitest)
scripts/          run_scenario.py, run_benchmark.py, profile_engine.py, build_road_graph.py
data/             committed road graph artifacts
tests/            unit, integration, e2e
docs/             benchmark_results.md and plots
```

See [`PROJECT_SPEC.md`](PROJECT_SPEC.md) for the full design and [`PROGRESS.md`](PROGRESS.md)
for milestone status.
