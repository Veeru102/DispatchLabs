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

## Milestone 3 — H3 index + H3-greedy strategy (spec M4)
- [ ] not started

## Milestone 4 — Batch window + Hungarian + heuristic batching (spec M5, M6)
- [ ] not started

## Milestone 5 — Benchmark harness + results write-up (spec M7)
- [ ] not started

## Milestone 6 — Hardening pass (spec Day 6)
- [ ] not started

## Milestone 7 — Replay visualization (spec M8, stretch/simplifiable)
- [ ] not started
