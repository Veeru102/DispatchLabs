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
- **A spatial index is an optimisation, never a policy change.** `h3_greedy` must choose the
  same dasher a full scan would; there is a 300-config test and a whole-run byte-equality
  test holding that line. Never trade exactness for speed here — the benchmark's whole
  premise is that strategies are compared on identical decisions.
- **Never assume ring order is distance order.** Stop expanding only when the best candidate
  is nearer than `min_distance_outside_disk(k)`, and keep that bound conservative: real H3
  cells are smaller than `average_hexagon_edge_length` suggests.
- The `GeoIndex` holds **idle dashers only**, and is updated in the same handlers that mutate
  `DasherPool`, so the two can never drift.
- **One trip is one dispatch, however many orders it carries.** A batched trip keeps the
  dasher busy through every stop; only the last dropoff returns it to the idle pool and the
  index. `MetricsCollector` opens one busy stretch per trip, not per order.
- **Compare strategies per order, never on totals.** They serve different numbers of orders,
  so a total lets one look better simply by doing less. Use deadhead-per-order for
  assignment quality and `distance_per_completed_order` for fleet efficiency — the latter
  ignores trips unfinished at the horizon, which otherwise penalise batching for an artefact
  of the cutoff.
- **Never quote a batch-strategy number without its load.** The solver's advantage is a
  function of batch size and is genuinely zero when windows hold ~1 order. Headline numbers
  need 5–10 seeds with spread (spec §10.4), and the no-win case stays covered by a test.
- Anything wall-clock (solver timings especially) may be *reported* but must never enter
  `RunResult.to_json()`.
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
