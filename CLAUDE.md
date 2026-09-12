# dispatch-lab — project rules for Claude Code

Enduring rules distilled from `PROJECT_SPEC.md`. Read the spec for rationale; treat the
items below as hard constraints unless the user explicitly changes them.

## What this is
A **single-process discrete-event simulation** of DoorDash-style order dispatch, built to
produce reproducible benchmark numbers comparing matching strategies. It is a portfolio /
interview project, not a production logistics platform.

## Hard constraints (do not redesign)
- **Python** for all core simulation + matching logic.
- **`h3-py`** is the geospatial index (not a custom grid, S2, or Geohash).
- **Single process.** No services, message brokers, microservices, or "distributed" framing.
- **Haversine / straight-line distance only.** No road-network routing, OSRM, or ML ETA.
- **In-memory state + flat-file output** (`runs/{run_id}/config.json`, `summary.json`,
  optional event log). No database.
- **Compressed virtual time only** in the core loop. Never sleep or pace the engine by
  wall-clock; replay pacing is a presentation-layer concern.
- **Exactly four core `MatchingStrategy` implementations** in the end state:
  naive greedy, H3-indexed greedy, Hungarian optimal batch (`scipy`), heuristic batched.
  `ortools` capacity-aware batching is lowest-priority stretch.
- **Determinism is foundational.** `EventQueue` is a min-heap keyed by
  `(time, sequence_number)`; same seed ⇒ byte-identical serialized output. Never break this.
- **Benchmark methodology:** same seed across strategies, 5–10 seeds per configuration,
  report mean ± spread. No headline number from a single run. Scale range 100–10,000 dashers.
- **Correctness and test coverage are never traded for schedule.** Do not weaken tests to
  make them pass.

## Working conventions
- Work milestone by milestone (see `PROGRESS.md`). Each milestone leaves the repo runnable
  and green (`pytest`, `ruff check`, `mypy`) before starting the next one.
- Simulated time is a `float` in **seconds**. Config exposes minutes for humans; convert once.
- Random draws go through `dispatch_sim.rng` named streams derived from the root seed so
  changing one component (e.g. dasher count) does not perturb another (e.g. order sequence).
- Serialized output uses `json.dumps(..., sort_keys=True, separators=(",", ":"))` so it can
  be byte-compared.
- Invalid `DasherPool` state transitions must **raise**, never silently succeed.
- **Apply assignments synchronously.** A strategy's result mutates the pool inside the
  handler that triggered matching; only genuinely future events (pickup, delivery) go on
  the queue. Queuing a zero-delay dispatch leaves the dasher visibly idle to other events
  at the same timestamp, which double-assigns it.
- **Strategies decide, the engine applies.** `MatchingStrategy.assign` must not mutate the
  pool or the orders, and must return only currently-idle dashers, at most one per order.
- Record metrics when an event actually fires, never projected forward at assignment time.
- Keep the repository layout from spec §9 (`dispatch_sim/`, `scripts/`, `configs/`, `runs/`,
  `tests/{unit,integration,e2e}`, `docs/`).

## Commands
```
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
mypy
python scripts/run_scenario.py --config configs/default.yaml
```
