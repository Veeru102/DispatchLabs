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

| dashers | naive scans/assign | naive wall | h3 scans/assign | h3 wall | h3 res | speedup |
|--------:|-------------------:|-----------:|----------------:|--------:|-------:|--------:|
|     100 |               36.0 |       5 ms |             8.9 |    6 ms |      7 |    4.1x |
|     500 |              333.2 |      53 ms |            15.7 |   12 ms |      8 |   21.2x |
|   2,000 |            1,542.6 |     640 ms |            13.0 |   39 ms |      9 |  118.9x |
|  10,000 |            7,767.1 |  15,977 ms |            11.6 |  218 ms |     10 |  672.1x |

Decisions worth remembering:
- **The ring search is exact, not best-effort.** Stopping at the first candidate found
  (spec §10.3's suggested shape) returns a farther dasher sometimes; the disk bound fixes it.
- **The idealised hexagon bound is wrong for real H3 cells** — measured violations up to 27%,
  worst global ratio 0.63 — so it is scaled by `EDGE_SAFETY_FACTOR = 0.5`.
- **Resolution must track density.** At a fixed resolution, lookup cost grows with the pool
  and the "flat query time" claim would be false.
- The index holds **idle dashers only** and is mutated in the same handlers that mutate the
  pool, with a test asserting the two agree after every single event.

## Milestone 4 — Batch window + Hungarian + heuristic batching (spec M5, M6)
- [ ] not started

## Milestone 5 — Benchmark harness + results write-up (spec M7)
- [ ] not started

## Milestone 6 — Hardening pass (spec Day 6)
- [ ] not started

## Milestone 7 — Replay visualization (spec M8, stretch/simplifiable)
- [ ] not started
