# Progress

Milestone numbering follows the user's handoff (M1 here bundles spec §11 M0+M1+M2).
A milestone is "done" only when its tests pass and lint/type checks are green.

## Milestone 1 — Foundations (scaffolding, deterministic core, generation) — DONE 2026-09-11
- [x] Repo structure, `pyproject.toml`, `.gitignore`, `CLAUDE.md`, `PROGRESS.md`
- [x] Core models (`Order`, `Dasher`, `Assignment`, `RunSummary`, enums)
- [x] `EventQueue` min-heap with sequence-number tie-breaking
- [x] `SimulationClock` (monotonic, event-driven)
- [x] Seeded randomness plumbing (named streams derived from root seed)
- [x] `OrderGenerator` with Poisson (exponential inter-arrival) arrivals
- [x] `DasherPool` with enforced idle/busy state transitions
- [x] Minimal `SimulationEngine` processing hand-built event lists
- [x] Deterministic serialization (`RunResult.to_json()`, JSONL event log)
- [x] Tests: queue ordering, same-timestamp tie-break, byte-identical determinism,
      pool bookkeeping, Poisson statistical sanity, engine integration
- [x] `ruff` + `mypy` clean
- [x] CLI smoke test (`scripts/run_scenario.py`)

Status: 57 tests passing, `ruff check`/`ruff format --check`/`mypy` clean.
No matching logic yet (by design): every generated order ends `unfulfilled`.

## Milestone 2 — Naive greedy matching + full order lifecycle (spec M3) — DONE 2026-09-11
- [x] `geo/distance.py` — haversine + `trip_distance`, metres
- [x] `geo/__init__.py` — `GeoIndex` Protocol, so the strategy signature is final now
- [x] `matching/base.py` — `MatchingStrategy` ABC + the contract all four must honour
- [x] `matching/naive_greedy.py` — O(n) scan for the nearest idle dasher to pickup
- [x] `matching/__init__.py` — name registry; unbuilt strategies raise `NotImplementedError`
- [x] `metrics/` — `MetricsCollector` + percentile helper, producing a spec §8 `RunSummary`
- [x] Full lifecycle: dispatch → pickup → dropoff, timed from haversine distance at 10 m/s
- [x] Pending-order queue drained on both `OrderArrived` and `DasherIdle`
- [x] CLI prints a `RunSummary`; `summary.json` carries it
- [x] Tests: distance vs known pairs, nearest-not-merely-a-dasher, brute-force cross-check,
      metrics consistency, same-timestamp double-assignment guard, determinism, CLI e2e
- [x] `ruff` + `mypy` clean; 114 tests passing

Status: `naive-s42-d500-r20-t60` assigns 1187/1187 orders with zero queueing latency,
delivers 940 (247 still in flight at the 60-min cutoff), 44.4% utilization.
Undersupplied runs (`--num-dashers 100`) degrade gracefully: 96% utilization, orders queue.

Decisions worth remembering:
- **Assignments apply synchronously**, not via a zero-delay event. Deferring the dispatch
  let two orders at the same timestamp both match the same "idle" dasher.
- **Default config retuned to 500 dashers** (was 100). At 20 orders/min and ~13-min trips,
  100 dashers is ~4x undersupplied and made the default demo look broken.
- Metrics are recorded when events *fire*, never projected at assignment time.

## Milestone 3 — H3 index + H3-greedy strategy (spec M4) — DONE 2026-09-11
- [x] `geo/h3_index.py` — `H3GeoIndex` over `h3-py`: cell → idle dasher ids, ring expansion
- [x] Provable exactness: `min_distance_outside_disk(k)` lets the search stop only once
      everything unexplored is provably farther than the best candidate so far
- [x] Adaptive resolution: `H3GeoIndex.for_scenario` sizes cells to density, which is what
      keeps lookup cost flat as the pool grows
- [x] `matching/h3_greedy.py` — `H3GreedyStrategy`, registered as `h3_greedy`
- [x] `MatchingStrategy.requires_geo` + `candidates_scanned` + `reset_stats()`
- [x] Engine builds the index and keeps it in lockstep with the pool (dispatch removes,
      delivery re-indexes at the dropoff)
- [x] CLI reports lookup cost and index state
- [x] Tests: 300-config brute-force equivalence, bound validated against real H3 geometry,
      scaling (flat vs linear), index/pool sync after *every* event, cross-process
      determinism for `h3_greedy`, cross-strategy e2e comparison
- [x] `ruff` + `mypy` clean; 165 tests passing

Measured, same seed, 20-minute runs (`orders`/`dashers`/`events` byte-identical throughout):

> **Historical, superseded — measured 2026-09-11 at Milestone 3.** These are *whole-run* wall
> times for 20-minute runs on an engine that predates the batch-solver caps and the current
> benchmark harness, and they are not comparable to the numbers quoted elsewhere in this file
> or in the README. Do not cite the 672x. The authoritative figures are in
> `docs/benchmark_results.md`: **243x per matching decision** and **28x whole-run** at 10,000
> dashers. Kept for the record of what was measured when, not as a current claim.

| dashers | naive scans/assign | naive wall | h3 scans/assign | h3 wall | h3 res | speedup |
|--------:|-------------------:|-----------:|----------------:|--------:|-------:|--------:|
|     100 |               36.0 |       5 ms |             8.9 |    6 ms |      7 |    4.1x |
|     500 |              333.2 |      53 ms |            15.7 |   12 ms |      8 |   21.2x |
|   2,000 |            1,542.6 |     640 ms |            13.0 |   39 ms |      9 |  118.9x |
|  10,000 |            7,767.1 |  15,977 ms |            11.6 |  218 ms |     10 |  672.1x |

Decisions worth remembering:
- **The ring search is exact, not best-effort.** Stopping at the first candidate found
  (spec §10.3's suggested shape) returns a farther dasher sometimes; the disk bound fixes it.
- **The idealised hexagon bound is wrong for real H3 cells** — so it is scaled by
  `EDGE_SAFETY_FACTOR = 0.5`. Two numbers, re-measured 2026-09-12 and they are not the same
  measurement: sampled globally (70°S–70°N) the bound overstates true clearance by up to **37%**
  (worst ratio 0.63); inside the city-sized boxes actually simulated here, up to **26%** (worst
  ratio 0.74). The safety factor is calibrated against the global figure. The README previously
  quoted the city-box number while describing real H3 cells in general.
- **Resolution must track density.** At a fixed resolution, lookup cost grows with the pool
  and the "flat query time" claim would be false.
- The index holds **idle dashers only** and is mutated in the same handlers that mutate the
  pool, with a test asserting the two agree after every single event.

## Milestone 4 — Batch window + Hungarian + heuristic batching (spec M5, M6) — DONE 2026-09-11
- [x] `batching/batch_window.py` — on-demand windows; the engine's pending list stays the
      order buffer, so an unplaced order simply waits for the next window (Flow C step 4)
- [x] `matching/hungarian_batch.py` — `scipy.optimize.linear_sum_assignment` over a pruned
      cost matrix; cost is **deadhead**, which is what the greedy strategies also minimise
- [x] `batching/pairing.py` — two independent gates: the pair must save the fleet distance
      versus one dasher doing both trips in sequence, *and* detour neither order past a bound
- [x] `matching/batched.py` — pair first, then solve over trips instead of orders
- [x] Multi-order trips end to end: `Assignment.route`, self-transitions in `DasherPool`,
      `final` flags on stop events, route-walking in `_apply_assignment`
- [x] Trip-aware metrics: one busy stretch per trip, fleet distance counting shared legs
      once, and `distance_per_completed_order` (unbiased by the horizon)
- [x] `H3GeoIndex.k_nearest` for candidate sets, with the same provable stopping rule
- [x] CLI reports trips, batch sizes, pairings and solver time
- [x] `ruff` + `mypy` clean; 253 tests passing

Measured over **10 seeds**, 20-minute runs, 400 dashers, 5s window (mean ± sd):

| | deadhead/order (m) | m per delivered order | orders/trip | p95 assign latency (s) |
|---|---:|---:|---:|---:|
| **Light, 15/min** | | | | |
| naive / h3_greedy | 489.1 ± 20.8 | 5264.9 ± 340.4 | 1.000 | 0.0 |
| hungarian_batch | 488.0 ± 20.4 | 5252.8 ± 342.5 | 1.000 | 5.0 |
| batched | 434.4 ± 21.1 | 5204.6 ± 330.1 | 1.105 | 5.0 |
| **Loaded, 40/min** | | | | |
| naive / h3_greedy | 2661.7 ± 227.5 | 5729.3 ± 244.7 | 1.000 | 182.3 ± 29.7 |
| hungarian_batch | 1057.2 ± 99.8 | 5622.4 ± 223.2 | 1.000 | 145.0 ± 36.7 |
| batched | 1011.2 ± 94.9 | 5322.1 ± 230.2 | 1.270 | 48.1 ± 23.0 |

Headline: **optimal assignment cuts deadhead 60% under load and 0% when idle**; batching
cuts metres per delivered order 5.3% under load and, by needing fewer trips, cuts p95
assignment latency from 182s to 48s.

Decisions worth remembering:
- **The solver's win is entirely a function of batch size.** At ~2 orders per window the
  optimum over a batch of one *is* greedy, so it buys nothing and still pays the window's
  latency. Quoting the loaded number as general would be the §10.4 failure mode.
- **Compare deadhead per order, never totals.** Strategies serve different numbers of
  orders, and a total lets one look better by doing less.
- **`distance_per_completed_order` exists because a fixed horizon is biased.** Longer trips
  are disproportionately unfinished at the cutoff, so all-metres ÷ deliveries penalises
  batching for an artefact. Counting only finished trips removes it.
- **Pairing needs both gates.** Measured: ~2% of random pairs detour acceptably yet still
  drive further than two sequential trips. The sequential baseline must be one dasher doing
  both, not two dashers — otherwise batching is credited with a deadhead it never saves.
- Solver wall time is reported but **never serialized**; it would break byte-determinism.
- Both batch strategies cap work per window (`max_orders_per_solve`, `max_orders_to_pair`),
  oldest-first — which also gives the queue the fairness a pure distance objective lacks.

## Milestone 5 — Benchmark harness + results write-up (spec M7) — DONE 2026-09-12
- [x] `benchmark/harness.py` — run specs, parallel execution, aggregation, paired comparison
- [x] `benchmark/suites.py` — four sweeps, one per claim in spec §16, with `full`/`quick` profiles
- [x] `benchmark/report.py` — generates `docs/benchmark_results.md`, three plots, claims table
- [x] `scripts/run_benchmark.py` — one command reproduces everything (~25s for 198 runs)
- [x] README rewritten: headline results, h3-py/DoorDash attribution (spec §16's last claim)
- [x] Tests: aggregation, pairing, report structure, serial==parallel, README stays current
- [x] `ruff` + `mypy` clean; 303 tests passing

Headline results (10 seeds, 400 dashers, 20 min, mean ± sd):

| | light (15/min) | loaded (40/min) |
|---|---|---|
| lookup at 10,000 dashers | 3,502 us scan vs 14 us indexed — **243x per decision**, 28x whole-run | — |
| optimal vs greedy deadhead | **+0.2%** (no benefit, 6/10 seeds) | **-60.0%** (10/10 seeds) |
| batching vs optimal, distance | -0.9% | **-5.3%** (10/10) |
| batching vs optimal, trips/order | -9.5% | **-21.2%** (10/10) |
| batching vs optimal, p95 delay | 0% | **145s -> 48s** (10/10) |

Decisions worth remembering:
- **Wall-clock suites run serially, simulated-metric suites parallelise.** A timing taken
  while every other core is busy is not comparable to one taken on an idle machine.
- **Error bars on a paired comparison must be the paired spread.** Scenario variation is
  ~4x the effect; an unpaired error bar made a result consistent on 10/10 seeds look like
  noise. The first version of the comparison plot had exactly that bug.
- **The report is generated, never hand-written**, so it cannot drift from the data. A test
  checks the committed document still matches what the code produces.
- The claims table states conditions as part of the claim, and includes a **"not claimed"**
  row for the low-load case where the solver genuinely does nothing.

## Milestone 6 — Hardening pass (spec Day 6) — DONE 2026-09-12
- [x] Coverage 97% -> 99%; `config`, `models`, `h3_index`, `dashers`, `collector`,
      `pairing`, `batch_window`, `base`, `suites` all at 100%
- [x] `tests/integration/test_invariants.py` — universal invariants across a generated
      config sweep, plus an independent event-log replay that must agree with the engine
- [x] `tests/integration/test_contract_guards.py` — every guard provoked deliberately,
      using strategies that each violate one clause of the `MatchingStrategy` contract
- [x] `tests/unit/test_route_validation.py`, `test_config_validation.py` — validation paths
- [x] Dead code removed: `_PLANNED` registry branch, its CLI handler, `push_many`,
      `SimulationEngine.events_processed`
- [x] 303 -> 430 tests, and the suite got *faster* (35s -> 29s)

Bugs found and fixed:
- **Infinite config values hung the simulator.** `gt`/`ge` reject NaN but accept infinity,
  so `duration_minutes=inf` and `arrival_rate_per_min=inf` both looped until killed.
  Now rejected at construction via `allow_inf_nan=False`.
- **A batched trip cut off between its two dropoffs** left `orders_on_completed_trips` below
  `total_delivered`. The metric was right; the invariant assumed of it was wrong. The gap is
  now reported explicitly as `orders_delivered_on_unfinished_trips` and tested.
- **An unknown dasher id was reported as "not idle"**, sending a debugger hunting for a
  phantom trip. Existence is now checked first.
- **The benchmark parallelised tiny workloads**, spending ~6s on pool startup for ~1s of
  work — 7.2s against 1.3s serial. Profiles now declare their own size.
- **A tautological assertion** (`x == total - (total - x)`) in the batch consistency test
  asserted nothing.

Decisions worth remembering:
- **Sweep, do not enumerate.** The batched-trip bug was in a configuration nobody had
  thought to write a test for; a generated grid found it immediately.
- **Replay is the strongest available check.** Rebuilding state and metrics from the event
  log with code that shares nothing with the engine catches accounting slips that any
  single-sided assertion would miss.
- **Predictable beats clever for the parallelism decision.** An adaptive version that timed
  the first spec guessed badly — both suites list their cheapest cells first — and made the
  full benchmark 9x slower with no sign anything was wrong.
- Three of my own assertions were false (p95 >= mean, completed == delivered, and the
  tautology). A hardening pass is as much about auditing the tests as the code.

## Milestone 7 — Replay visualization + control plane (spec M8, plus M9's FastAPI item) — DONE 2026-09-12
- [x] `dispatch_sim/api/` — FastAPI control plane: `POST /api/simulate` runs the real engine
      and returns a replay bundle; `/api/compare` runs two strategies on one seed; `/api/runs`
      reads finished runs back off disk; `/api/benchmarks` serves the generated report
- [x] `web/` — React + MapLibre UI: Simulate (map replay + inspector + live metrics), Compare
      (side-by-side, paired), Benchmarks (the report, in place), Runs (history)
- [x] `web/src/replay/timeline.ts` — event log → per-dasher legs; `stateAt(t)` is a pure
      function of the recorded run, so scrubbing backwards is exact, not accumulated
- [x] Distinct dasher states, order lifecycle, interpolated motion, H3 cell + ring-search
      overlay (opt-in `trace_searches` on `H3GeoIndex`, capped, observation-only)
- [x] `dispatch-api` serves `web/dist` at `/` when it exists — one process is the demo
- [x] `web/node_modules` and `*.tsbuildinfo` untracked (1,835 files had slipped into the
      previous commit); `.gitignore` extended
- [x] Tests: 39 API tests holding "the API is a window onto the engine, never a second
      implementation"; 42 vitest tests on the replay reconstruction against recorded fixtures
- [x] `ruff` + `mypy` clean; 469 pytest + 42 vitest passing

Decisions worth remembering:
- **Replay is derived, never invented.** The engine moves dashers in straight lines at a
  constant speed and schedules arrivals at `distance / speed`, so linear interpolation between
  recorded stops *is* the model — the viewer evaluates the same motion the engine integrated.
  Nothing on screen (ETAs, speeds) that the engine did not track.
- **The UI's p95 uses the same quantile method as `summary.py`**, so the number at the horizon
  equals `summary.json` rather than being merely close to it.
- **Runs are synchronous in the API.** A 20-minute, 400-dasher scenario finishes in well under
  a second; a job queue would be machinery for a problem that does not exist. Scenario size
  is bounded in the request model instead.
- **Search tracing is off everywhere but the UI**, and it only observes — a traced query
  returns the same dasher an untraced one would, so the exactness tests still hold.
- **MapLibre 6 loads its tile worker as a sibling file of its own module**, resolved against
  `import.meta.url`. That breaks twice: in dev under Vite's pre-bundling (fixed by excluding
  it), and in the production bundle where `import.meta.url` is `assets/index-*.js` (fixed by
  `setWorkerUrl` with a Vite-bundled worker). Either way the symptom is a blank map with no
  error beyond one 404 — the first production build shipped exactly that.

## Milestone 8 — CI + claims audit (plan phase 0) — DONE 2026-09-12
- [x] `.github/workflows/ci.yml` — Python job (`ruff check`, `ruff format --check`, `mypy`,
      `pytest`) on 3.12, the declared floor; Node job (`tsc -b`, `vitest`, production build)
- [x] Road-routing scope change recorded in `CLAUDE.md` and `PROJECT_SPEC.md` §4/§6/§15/§17,
      with what stays out (CH preprocessing, traffic, ML ETA, out-of-process routers)
- [x] Claims audit: README and `PROGRESS.md` reconciled against the generated report
- [x] `tests/e2e/test_benchmark_cli.py::test_readme_speedups_match_the_generated_report`
- [x] 469 -> 470 tests; `ruff` + `mypy` clean

Bugs found and fixed:
- **`httpx` was an undeclared test dependency.** `starlette.testclient` prefers `httpx2` and
  falls back to a deprecated `httpx` if it happens to be installed. It was, locally, so the
  39 API tests passed — but on a clean install neither is present and the whole file fails to
  *collect*. CI would have been red on its first run. Now declared as `httpx2` in `dev`,
  which also drops a deprecation warning. Rehearsing CI in a clean 3.12 venv is what caught it.
- **The README quoted the wrong bound-violation number.** It said the idealised hexagon bound
  is violated by "up to 27%" while `h3_index.py` documents a worst ratio of 0.63 (37%). Both
  were real: re-measuring shows **37% globally** (70S-70N, worst ratio 0.63) and **26% inside
  the city-sized boxes actually simulated**. The README had the city-box figure attached to a
  sentence about real H3 cells in general.
- **"Provably exact" was over-broad.** True of `naive` vs `h3_greedy`, which provably agree.
  `hungarian_batch` and `batched` solve optimally over the *pruned* candidate set (12 nearest
  per order), which is not global optimality. The README now says so.
- **243x and 28x were never shown together.** The README quoted only the per-decision figure;
  the whole-run speedup at the same fleet size is 28x. Both now appear, with the distinction
  stated, and a test fails if either drifts from the generated report.
- **`PROGRESS.md` carried a stale 672x table** from M3 — whole-run wall time on a pre-cap
  engine, unlabelled next to a speedup column. Marked historical rather than deleted.

Decisions worth remembering:
- **Rehearse CI in a clean interpreter before committing the workflow.** The local venv had
  accumulated an undeclared dependency; a fresh 3.12 venv found it in one run. Everything the
  workflow does was run start to finish against that venv before the file was committed.
- **Reconcile a claims discrepancy by re-measuring, not by picking a number.** The 27%/0.63
  conflict looked like a typo and was actually two correct measurements of different things.
  Picking one would have deleted a true fact; measuring produced a better-conditioned claim.
- The bound's safety factor is calibrated *globally* while this project only ever simulates
  city-sized boxes, so it is more conservative here than it needs to be. Left as is: the cost
  is an occasional extra ring, and a bound calibrated to the current cities would silently
  become wrong the moment someone adds a city near a pole.

## Milestone 9 — TravelModel + World seams, and a profiler (plan phase 1) — DONE 2026-09-12
- [x] `dispatch_sim/travel/` — `TravelModel` ABC + `HaversineTravelModel` + registry.
      `distance`, `duration_for_distance`, `lower_bound`, `path`, `snap`
- [x] `dispatch_sim/world.py` — `World` ABC + `UniformBoxWorld` + registry; owns every
      coordinate the simulation invents
- [x] Threaded through the engine, all four strategies, `pairing`, and `H3GeoIndex`;
      `from_config` hands one model instance to engine, strategy and index alike
- [x] `ScenarioConfig` gains `travel_model`, `world`, `dasher_speed_ms`; CLI and API expose
      them. Speed was previously reachable only by constructing an engine directly
- [x] `dispatch_sim/benchmark/profiling.py` + `profile_report.py` + `scripts/profile_engine.py`
      → generated `docs/profiling.md`
- [x] 470 -> 516 tests; `ruff` + `mypy` clean

**The refactor is byte-identical.** 20 scenarios (4 strategies x 5 configurations, including
zero dashers and zero orders) produced the same `to_json()` digest before and after the
`TravelModel` change. For the `World` change the config schema legitimately grew, so the
comparison was narrowed to events + orders + dashers + initial positions — also identical.

Measured (`docs/profiling.md`, 10-minute runs):

| scenario | wall | dominant cost | candidates/order |
|---|---:|---|---:|
| 10,000 dashers, `naive` | 2.776s | distance **86.3%** | 9,639.5 |
| 10,000 dashers, `h3_greedy` | 0.028s | h3 lookup 21%, events 21%, distance 19% | 12.1 |
| 1,000 dashers, `hungarian_batch` | 0.029s | distance 50% | 11.9 |

Decisions worth remembering:
- **The sparse-assignment optimisation was measured and not built.** The cost matrix is
  already H3-pruned to 12 candidates per order, averages 4.4x51.1, and solver + cost
  construction is **1.7%** of the run. A sparse formulation would also trade a working
  infeasibility path (sentinel cells discarded) for `min_weight_full_bipartite_matching`,
  which raises instead. Recorded in `docs/profiling.md` so the decision has evidence.
  This does *not* settle the road case, where each cell costs a shortest-path search and the
  expense moves into cost construction — the lever there is candidate count, not the solver.
- **`lower_bound` is the load-bearing method on `TravelModel`.** H3's stopping rule is a proof
  *given* an admissible lower bound. Road distance is never shorter than the great-circle
  line, so a road model can keep the index exact by leaving `lower_bound` as haversine while
  `distance` gets expensive. Weaken it and the ring search silently returns second-best.
- **Where a point may be is a property of the `World`; how far apart two points are is a
  property of the `TravelModel`.** Keeping them separate is what will let road and haversine
  runs share identical geography, so the comparison between them is paired rather than also
  being a different-set-of-orders comparison.
- **`duration_for_distance` exists so the engine does not compute a leg twice.** Free under
  haversine; a second shortest-path search under a road model.
- **A speed that contradicts the travel model now raises.** Silently preferring one would let
  event timings and metrics come from different worlds while the run still looked fine.
- **Profile buckets use `tottime` and route C builtins to their caller.** `math.*` to
  distance, `_heapq.*` to event processing — otherwise a fifth of the run lands in "other".
  That is an attribution choice, sound only because each builtin has one real caller here,
  and it is stated in the report rather than hidden.
- Each scenario is run twice, unprofiled then profiled, so the quoted wall time is not the
  inflated one. `cProfile` roughly doubles the small scenarios.

Bugs found and fixed:
- **`from_config` ignored an explicit `dasher_speed_ms`.** It built the travel model from the
  config and then the constructor found two disagreeing speeds. Caught by an existing test
  asserting that halving the speed doubles trip times.
- **`world.py` and `config.py` imported each other.** Only visible at runtime — mypy is happy
  to typecheck a cycle. Broken with a `TYPE_CHECKING` import.
- **A new invariant test was tautological on its first draft** (`assert promised >= 0`), the
  same failure mode Milestone 6 found. `trip_distance_so_far` is deliberately unserialized,
  so the real comparison needs an event observer, not the event log. Verified by breaking the
  projection 7% on purpose and watching it fail.

## Milestone 10 — Road-network travel model + road benchmark sweep (plan phase 2) — DONE 2026-09-12
- [x] `geo/road/` — OSM extract parsed with the standard library (no osmnx/geopandas),
      contracted from 93,052 nodes to 22,968 junctions, committed as `data/madison.roadgraph.npz`
      (1.2 MB); `scripts/build_road_graph.py --city madison` rebuilds it in ~10 s
- [x] `RoadGraph` routing over `scipy.sparse.csgraph`: one backward Dijkstra per pickup answers
      every candidate's distance in ~0.3 ms; one-way streets honoured; `path` returns the polyline
- [x] `travel/road.py` — `RoadTravelModel`; `lower_bound` stays haversine so the H3 ring search
      stays exact. `world.py` gains `RoadWorld`: entities sampled *on* the graph, length-weighted
- [x] `ScenarioConfig.city`, `configs/madison_road.yaml`, CLI `--travel-model/--world/--city`
- [x] API + replay: road polylines encoded in the event log, drawn in the UI; road fixture tests
- [x] Benchmark: `road_specs` sweep (paired straight-line vs road on the *same* junctions),
      `road_section` in the report, `BenchmarkResults.road`; skipped cleanly if the graph is absent
- [x] Whole-run speedup now reports the ratio of minimums, and states the run length it is for
- [x] Tests: road ≥ straight line on random pairs, road determinism, shared geography across
      travel models, sweep pairing/skip, paired ratio recomputed from records
- [x] `ruff` + `mypy` clean; 516 -> 558 tests

Measured (Madison, `h3_greedy`, 5 seeds, 15-minute runs, road ÷ straight deadhead per order):
100 dashers **1.16x**, 300 **1.74x**, 1,000 **1.90x**, 2,000 **2.06x**.

Decisions worth remembering:
- **Both arms of the road comparison use the road world.** Placing entities in the box for
  the straight-line arm would make it a different-orders comparison too; sampling on the
  graph for both leaves the travel model as the only difference.
- **Sample on the graph, length-weighted, rather than snap.** Uniform-in-box then snap puts a
  fifth of Madison in its lakes and piles entities on the shoreline junctions.
- **Circuity is distance-dependent, so the ratio grows with the fleet.** ~1.2x beyond 5 km,
  ~1.9x under 250 m — the straight line is least honest exactly where a well-supplied
  dispatcher operates. The road sweep is capped at 2,000 dashers (a road run is ~100x the
  cost) and no figure is quoted across travel models.
- **Whole-run speedup is a ratio of minimums.** An indexed 10,000-dasher run is ~10 ms, and a
  single GC pause is a 3x outlier a small-sample mean cannot absorb; the table swung between
  20x and 28x on identical simulated output before the change. The README now also says the
  figure is for a 10-minute run, with index build (~18 ms) being most of the indexed total.

Bugs found and fixed:
- **The benchmark e2e test summed three suites** while `total_runs` counts four; it now sums
  whatever suites the record contains.

## Milestone 11 — Deterministic clustered spatial demand (phase 3) — DONE 2026-09-12
- [x] `dispatch_sim/demand.py` — `DemandProfile`, `Hotspot`, `ClusteredWorld` layered over
      any `World`; `apply_demand` returns the world untouched for `uniform`
- [x] Pickups: few tight hotspots (6 @ σ 400 m); dropoffs: more, broader clusters (12 @
      σ 1,200 m); 15% uniform background so density is never zero. Dashers stay uniform
- [x] Hotspots drawn from a dedicated `demand` RNG stream, centres from the base world (so
      they sit on junctions in road mode); box centres inset by 3σ so clamping is rare
- [x] Fixed draw count per sample: road = 1 (precomputed kernel-weighted junction CDF),
      box = 3 (component pick + Rayleigh radius + angle = exact 2-D Gaussian)
- [x] `ScenarioConfig.demand` / `demand_profile`, `-clustered` id suffix, CLI `--demand`,
      API `demand`, `RunSpec.demand`; `configs/madison_clustered.yaml`,
      `configs/madison_road_clustered.yaml`; realised hotspots in `stats["demand"]`
- [x] Tests: draw count, seed-only dependence, byte determinism, junction validity,
      in-bounds + clamp rate < 1%, concentration vs uniform, invariant sweep gains three
      clustered cells, road/straight pairing holds under clustering
- [x] `ruff` + `mypy` clean; 558 -> 589 tests

**Uniform output is unchanged.** The 20 reference scenarios' events/orders/dashers/summary
digest byte-identically before and after; only the config record grew (`demand`,
`demand_profile`), as with the `World` change in M9.

Decisions worth remembering:
- **Demand is a layer over the world, not a new world.** Geography and travel model are
  untouched, so uniform-vs-clustered, road-vs-straight and strategy-vs-strategy all stay
  paired comparisons on identical seeds.
- **No `rng.gauss`, no `normalvariate`.** The first caches a second value on alternate
  calls, the second rejection-samples; either makes the draw count per order variable and
  shifts every later order in the run. Rayleigh radius + uniform angle is the same
  distribution in exactly two draws.
- **Sample on the graph, weighted by a kernel, rather than sample-then-snap.** The road
  sampler is a single draw against a precomputed CDF and every result is a junction, so the
  "all locations valid for the travel model" requirement holds by construction.
- First clustered smoke run (`madison_clustered.yaml`, 400 dashers, 25/min): `h3_greedy`
  scans **59 candidates per assignment** versus ~12 under uniform demand — the nearest idle
  dasher is farther from a hotspot than from a uniform pickup, so the ring search expands
  more. Worth watching in M14; the decision is still exact.

## Milestone 12 — Measured Light / Loaded / Overloaded presets (phase 3) — DONE 2026-09-12
- [x] `dispatch_sim/presets.py` — cities and loads move out of `api/`; `LoadPreset` carries
      the measured `regime` it is held to; `load_regime_holds` is the single definition
- [x] `scripts/calibrate_presets.py` + `benchmark/presets_report.py` → generated
      `docs/presets.md`: the utilisation / p95 / pending curve, 10–80 orders/min, 5 seeds
- [x] Presets chosen from the curve: **Light 20/min** (p95 0 s, 38% busy), **Loaded 35/min**
      (the knee — every seed queues, p95 71 s, 7.5% pending at horizon), **Overloaded 60/min**
      (p95 438 s, 42% pending and growing)
- [x] The strategy sweep runs one cell per preset; report and plots take their groups from
      `LOAD_PRESETS`; the UI's chips are the same three
- [x] `tests/integration/test_presets.py` re-measures each preset on 3 seeds and asserts its
      regime; the committed `docs/presets.md` must name the same rates
- [x] README re-quoted from the regenerated report, with a new test tying its deadhead
      percentages to the report's paired rows; 589 -> 599 tests

Regenerated results (10 seeds, 400 dashers, 20 min): optimal-vs-greedy deadhead **+0.4%**
light (8/10 seeds — noise), **-46%** loaded (10/10), **-72%** overloaded (10/10); batching cut
p95 assignment delay 53 s -> 6 s at capacity and trips/order 17–22% under load.

Decisions worth remembering:
- **"Loaded" is the knee, not the cliff.** The old 40/min sat past saturation (17% pending);
  35/min is the highest rate at which every seed queues *and* the fleet still clears >85%.
  The Hungarian win is smaller there (46% vs the old 60%) precisely because there is less
  queue to optimise over — which is the honest number for "at capacity". The 72% figure now
  has its own regime label instead of being quoted as "under load".
- **Time-averaged utilisation undercounts saturation.** The fleet queues from 35/min while
  the 20-minute average is only 66%, because the first minutes are empty. Regimes are
  therefore defined on queueing (p95, pending share), with utilisation only as a light-load
  ceiling.
- **The regime, not the rate, is what the test holds.** A future change to speed or trip
  length that moves 35/min out of the knee fails `test_presets.py` rather than leaving a
  UI chip that says "at capacity" over a scenario that is not.

## Milestone 13 — Focused UI pass (phase 3) — DONE 2026-09-12
- [x] **Selected routes only by default.** `SimulationMap` gains `routeMode`; the all-routes
      layer is behind an "All routes" toggle. The selected trip is always drawn
- [x] **Advanced collapsed.** `ScenarioForm` keeps City / Strategy / Travel / Demand / load
      chips / Run visible; dashers, rate, duration, window, seed and tracing sit in a
      `<details>`. A "Custom" chip appears when the numbers match no preset; chips carry the
      measured regime in their tooltip. New Demand selector (uniform / clustered)
- [x] **Contextual overlays.** H3 toggle and legend entry only when the run recorded
      searches; hotspot one-sigma disks (pickup red, dropoff blue) only for clustered runs,
      with their own toggle; a legend note when routes follow the road network
- [x] **Results-first Benchmarks.** `replay/reportSections.ts` lifts the generated claims
      table and plot list out of the report verbatim; the page shows claim cards (with the
      "not claimed" row styled as such), then plots, then the full report folded
- [x] Compare, minimal: the three suggested pairs are the documented claims, each applying
      the load preset it is claimed under and a one-line "what to look for"
- [x] Default form opens on the Loaded preset instead of an unnamed 25/min
- [x] vitest 42 -> 67 (report splitting incl. the committed doc via `?raw`, hotspot
      geometry); `tsc -b`, production build, API tests green

Bugs found and fixed:
- **Map data set before the style loaded was lost.** Effects guarded on `ready.current`
  returned early and never re-ran for props that do not change afterwards — the hotspot
  layer was invisible on first render for exactly that reason. `SimulationMap` now mirrors
  readiness as state and every data effect depends on it.

## Milestone 14 — Benchmark on clustered workloads, conclusions re-checked (phase 3) — DONE 2026-09-12
- [x] `demand` axis on the strategy and load sweeps (`BenchmarkResults.clustered`,
      `.clustered_load`); the road sweep gets clustered arms at its two smaller sizes
- [x] `report.clustered_section` — the per-preset tables again, a **"Do the uniform-demand
      conclusions hold?"** table with a mechanical verdict per paired comparison, the H3
      exactness/cost table, sustained rates side by side; fourth plot
      `clustered_vs_uniform.png`; every claim in the claims table carries its clustered verdict
- [x] Verdict rule (`_judge`): a claimed win must stay a positive win on ≥ 80% of seeds; a
      claimed absence (< 2%) must stay absent; an inconsistent uniform result has nothing to
      hold. Unit-tested on synthetic comparisons
- [x] README gains the clustered paragraph and plot; a test ties "N of M hold" and the
      before/after percentages to the generated report
- [x] 599 -> 613 tests; full benchmark 530 runs in ~90 s

**Verdict: 11 of 12 conclusions hold** (10 seeds, 400 dashers, 20 min, same seeds as uniform):

| conclusion | uniform | clustered | holds |
|---|---:|---:|---|
| H3 picks the same dasher as a full scan | 30/30 seeds | **30/30 seeds** | yes |
| optimal vs greedy deadhead, light | +0.4% (8/10) | +1.1% (9/10) | yes — still no effect |
| optimal vs greedy deadhead, loaded | **-46%** (10/10) | **-13%** (10/10) | yes, much smaller |
| optimal vs greedy deadhead, overloaded | **-72%** (10/10) | **-32%** (10/10) | yes, much smaller |
| batching distance/delivered order, loaded | -5.3% (10/10) | **-12.1%** (10/10) | yes, larger |
| batching trips/order, loaded | -17% (10/10) | **-23%** (10/10) | yes, larger |
| batching p95 delay, loaded | -83% (10/10) | -47% (9/10) | yes |
| batching distance, light | -1.5% (7/10), not claimed | **-6.8% (10/10)** | **no — an effect appears** |
| sustained rate, all strategies | 20/min | 20/min | yes |

Decisions worth remembering:
- **Clustering moves the magnitudes in opposite directions for the two ideas.** Optimal
  assignment's advantage is proportional to how *unequal* the candidate dashers are; around
  a hotspot the nearest idle dashers are all roughly equally far away, so there is less for
  the solver to rearrange (46% -> 13%). Batching's advantage is proportional to how
  *pairable* orders are; clustered pickups are pairable by construction (5% -> 12%). Neither
  reverses, but quoting the uniform magnitudes as general would now be wrong, and the report
  says so on every claim.
- **The verdict is mechanical, not narrative.** The rule is written once, tested on
  synthetic comparisons, and applied to every row — including the one it fails. The failing
  row is a claim of *no* effect that stopped being true; the report and README call that
  "does not hold" rather than spinning it as a bonus.
- **Exactness costs 3–4x more candidates under clustering and is still exact.** The ring
  search's stopping rule is a proof; the price of the proof depends on how far the nearest
  dasher is. This is the cost the `TravelModel.lower_bound` note in M9 warned about, now
  measured: 47 candidates per assignment at light load instead of 14.
- **Nothing new was built.** The clustered results revealed no need for OR-Tools, surge or
  time-varying demand: the existing four strategies order the same way under both workloads.
- The road-vs-straight ratio under clustering (1.24x at 100, 1.50x at 300) is not compared
  with the uniform figure in the report, for the same reason nothing is quoted across travel
  models: the two sweeps place different orders.
