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

## Milestone 2 — Naive greedy matching + full order lifecycle (spec M3)
- [ ] not started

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
