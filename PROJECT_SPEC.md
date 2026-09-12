# Dispatch & Matching Engine — Implementation Planning Document

## 1. Project Reconstruction

**Core goal:** Build a simulated real-time order-dispatch system modeling how a food-delivery marketplace (DoorDash-style) assigns incoming orders to available couriers ("dashers"). The project's purpose is to demonstrate depth in geospatial indexing, combinatorial optimization, and systems benchmarking — not to build a production logistics platform.

**Target user / use case:** A personal portfolio/resume project for a CS undergraduate targeting SWE roles at logistics-and-marketplace companies (DoorDash primarily; Uber, Instacart, Amazon logistics secondarily). The "user" of the finished artifact is really twofold: (1) the builder, who needs a system worth explaining in a systems-design interview, and (2) a reviewer/recruiter/interviewer, who needs to be able to look at benchmark numbers and a short demo and immediately understand what was built and why it's nontrivial.

**MVP:** A single-process discrete-event simulation that:
- Generates orders and dasher availability over simulated time
- Assigns orders to dashers using at least two competing strategies (naive greedy baseline, and an H3-indexed + optimal-batch strategy)
- Produces a reproducible benchmark comparing those strategies on latency, delivery distance, and throughput

**Important features (beyond bare MVP, in priority order):**
1. H3 geospatial indexing for candidate-dasher lookup (using DoorDash's own open-sourced `h3` library — a deliberate, citable connection to the target company)
2. Optimal batch assignment (Hungarian algorithm / min-cost flow) compared against greedy
3. Order batching (multiple orders to one dasher trip when efficient)
4. Supply/demand imbalance handling ("surge") — stretch
5. Live map visualization — stretch
6. FastAPI control/service layer around the simulation — stretch

**What makes this technically interesting:** It isn't a single algorithm demo — it's a small pipeline where indexing strategy, assignment algorithm, and batching policy all interact, and the interesting result is *quantifying the tradeoffs between them* (e.g., optimal assignment costs more compute but saves delivery distance; H3 indexing wins big as dasher count scales; batching trades a little latency for a lot of efficiency). That's the same shape of tradeoff DoorDash's own engineers discuss publicly, which makes the project legible to an interviewer from that world.

---

## 2. Major Technical Components

1. **Simulation clock / event loop** — advances simulated time and sequences events deterministically
2. **Order generator** — produces orders over time following a configurable arrival process
3. **Dasher agent model** — state machine per dasher (idle → en route to pickup → en route to dropoff → idle)
4. **Geospatial index** — H3-based structure for "find nearby idle dashers" queries
5. **Matching engine** — pluggable strategy interface with at least: naive greedy, H3-indexed greedy, Hungarian/optimal batch
6. **Batching logic** — decides when to combine multiple orders into one dasher trip
7. **Metrics/evaluation harness** — records and aggregates the numbers the whole project exists to produce
8. **Scenario/config system** — defines a reproducible simulation run (arrival rate, dasher count, area size, random seed, strategy under test)
9. **(Stretch) API layer** — FastAPI wrapper to start/stop/configure runs and expose live state
10. **(Stretch) Visualization** — map view of dashers/orders over simulated time
11. **(Stretch) Surge module** — detects zone-level supply/demand imbalance and adjusts dasher supply behavior

---

## 3. System Architecture

### Components and responsibilities

| Component | Responsibility |
|---|---|
| `SimulationClock` | Owns simulated time; advances via discrete events, not wall-clock ticks |
| `OrderGenerator` | Emits `Order` objects at times drawn from a Poisson process; assigns random pickup/dropoff coordinates within the simulated area |
| `DasherPool` | Owns the collection of `Dasher` objects and their state transitions; is the source of truth for "who is idle where" |
| `GeoIndex` | Wraps H3: maintains a mapping of hex cell → set of idle dasher IDs; supports "find candidates near location, expanding search radius if needed" |
| `MatchingStrategy` (interface) | Given a set of unmatched orders and a queryable `DasherPool`/`GeoIndex`, returns a set of `Assignment`s. Three concrete implementations (naive, H3-greedy, batch-optimal) |
| `BatchWindow` | For batch strategies, buffers unmatched orders for a short simulated window before invoking the solver, so the solver sees a real batch instead of one order at a time |
| `SimulationEngine` | The orchestrator: drives the clock, pulls events (order arrival, dasher becomes idle, batch-window closes), calls the active `MatchingStrategy`, applies resulting assignments back to `DasherPool` |
| `MetricsCollector` | Subscribes to simulation events (assignment made, delivery completed) and aggregates: assignment latency, delivery distance, dasher utilization, fulfillment rate |
| `ScenarioConfig` | Immutable description of one run: seed, arrival rate, area bounds, dasher count, strategy name, batching window size |
| API layer (stretch) | Thin FastAPI wrapper exposing `POST /runs`, `GET /runs/{id}/metrics`, `GET /runs/{id}/state` — a control plane over the simulation, not a live production order-intake system |
| Visualization (stretch) | Consumes either a WebSocket stream of state snapshots or a recorded run's JSON output, renders dasher/order positions on a map over time |

### Communication and data flow

This is an important clarification for anyone implementing it: **this is a single-process simulation, not a literal distributed system.** All components talk to each other via normal in-process calls (or, if you want a slightly more "systems" flavor, via an in-process event bus / queue). There is no real network hop between "services" in the MVP. This keeps the project honest — nothing here should be described as "distributed" or "microservices" in the eventual resume bullets, since it isn't. What *is* legitimately being exercised is indexing, optimization, and simulation-under-load, which is plenty.

Data flow per simulated tick/event:
```
OrderGenerator --(new Order)--> EventQueue
DasherPool --(dasher went idle)--> EventQueue
EventQueue --(next event, in time order)--> SimulationEngine
SimulationEngine --(if order-arrival or batch-window-closed)--> MatchingStrategy.assign(orders, geo_index)
MatchingStrategy --(queries)--> GeoIndex.query_nearby(location)
MatchingStrategy --(returns)--> List[Assignment]
SimulationEngine --(applies)--> DasherPool.update_state(assignment)
SimulationEngine --(emits)--> MetricsCollector.record(event)
```

Control flow is a classic discrete-event simulation (DES) loop: a priority queue (min-heap) of timestamped events drives everything; there is no fixed "tick rate," which avoids wasted computation during idle periods and keeps the simulation correct regardless of how fast or slow you want to "play back" simulated time.

### Key interfaces (conceptual, not final code)

- `MatchingStrategy.assign(unmatched_orders, dasher_pool, geo_index, now) -> list[Assignment]`
- `GeoIndex.query_nearby(location, initial_ring=1, max_ring=K) -> list[dasher_id]` (expanding ring search)
- `DasherPool.get_idle_near(cell_ids) -> list[Dasher]`
- `MetricsCollector.record_assignment(order, dasher, assigned_at, distance)`
- `MetricsCollector.summary() -> RunSummary` (aggregated stats at end of run)

---

## 4. Resolved vs. Implied vs. Unresolved Decisions

### Already decided (explicit in our discussion)
- Language: **Python** for simulation + matching logic
- Geospatial indexing: **h3-py** (DoorDash's own open-source library — intentional)
- Optimization libraries: `scipy.optimize.linear_sum_assignment` for Hungarian algorithm; `networkx` or `ortools` as an option for min-cost-flow formulations
- Three strategies to implement and compare: naive greedy, H3-indexed greedy, Hungarian/optimal batch
- Order batching is in scope (not just stretch — it's a named milestone)
- Surge/supply-demand imbalance is explicitly a **stretch** feature, not core MVP
- Visualization (React + deck.gl or Leaflet) is explicitly a **stretch** feature
- FastAPI as the service layer, if/when a service layer is built
- The benchmark metrics that matter: assignment latency at scale, delivery-distance reduction (greedy vs optimal), throughput under load, dasher utilization, batching's effect on trip count vs. delay
- Rough milestone shape: simulation core → geospatial indexing → better matching → batching/surge → evaluation → visualization polish

### Strongly implied (not stated outright, but follows from the above)
- This is a **single-process** simulation, not a literally distributed system (see architecture note above) — this needs to be stated explicitly to whoever implements it, or they may over-build a multi-service architecture that adds complexity without adding to what's actually being demonstrated
- State is **in-memory** for the MVP — the "or just in-memory structures if you want to move faster" framing, combined with the emphasis on shipping in a few weeks, implies in-memory is the default and PostgreSQL/PostGIS is not needed for v1
- Distance calculations use **straight-line / haversine distance**, not real road-network routing. Real routing (OSRM, contraction hierarchies, OpenStreetMap graphs) was explicitly scoped as a *separate* project idea (the ETA/routing engine) earlier in this conversation. This project should not quietly absorb that scope. *(Amended 2026-09-12: in-process shortest-path distance over a cached OSM graph is now in scope by the explicit scope change in §6. The heavy parts this bullet was guarding against — CH preprocessing, traffic, ML ETA, an external routing service — remain out.)*
- The API layer, if built, is a **control plane** (start a run, fetch its results) rather than a live order-intake system a real client would hit — there's no real "customer" submitting real orders

### Genuinely unresolved (needs a decision before/at handoff)
1. Simulated time model: does the simulation run in "compressed" virtual time (e.g., simulate 8 hours of orders in 10 seconds of wall-clock time) or in real-time-synced time (useful for a live visualization demo, but unnecessary for benchmarking)?
2. Whether the FastAPI service layer and visualization are in scope for the initial handoff at all, or should be explicitly deferred until after the core simulation + benchmarking is proven out
3. Whether batching optimization uses `scipy` (simpler, sufficient for bipartite assignment) or `ortools`/`networkx` min-cost-flow (more general, supports batching-with-detour-cost more naturally, but a heavier dependency)
4. Concrete scale targets for benchmarks (how many dashers/orders should the "stress" benchmark actually simulate, given it needs to run on a laptop in reasonable time)
5. Whether persistent storage of run results is needed (for comparing historical runs) or whether writing results to a JSON/CSV file per run is sufficient
6. Exact mechanics of the surge/supply-demand stretch feature, if it's attempted at all

---

## 5. Resolving the Unresolved Items

### (1) Simulated time model
- **Option A — Fully compressed virtual time:** the DES loop just processes events in logical time order as fast as the CPU allows; a full simulated day might run in a couple of seconds. Great for benchmarking many scenarios quickly.
- **Option B — Real-time-paced playback:** the loop sleeps between events so that 1 simulated minute ≈ 1 wall-clock second (or similar), which makes a live map visualization watchable.
- **Recommendation: build Option A as the only mode for the simulation/benchmark core.** For the optional visualization, add a thin "replay" mode that reads a recorded run's event log and paces it artificially for viewing — don't make the core simulation loop itself real-time-paced. This keeps the benchmarking harness fast and deterministic, and keeps "make it watchable" as a presentation-layer concern instead of a simulation-correctness concern.

### (2) Scope of API layer and visualization for v1
- **Option A — Include both in the initial handoff.**
- **Option B — Core simulation + benchmarking only for v1; API and visualization as an explicit phase 2.**
- **Recommendation: Option B.** The entire value of this project — the thing that makes a resume bullet true — is the simulation core and the benchmark numbers it produces. A FastAPI wrapper and a React map are demo polish, not evidence of technical depth, and they meaningfully expand the surface area of what one person has to build correctly in a few weeks. Build and validate the core first; add the demo layer only once there's something worth demoing.

### (3) Batching optimization library
- **Option A — `scipy.optimize.linear_sum_assignment`:** exact Hungarian algorithm for a bipartite assignment (orders × dashers), fast, minimal dependency, but doesn't natively express "one dasher can take two orders" (multi-assignment) — you'd need to model batched-order-pairs as synthetic combined "super-orders" ahead of time.
- **Option B — `ortools` (CP-SAT or min-cost-flow):** more naturally expresses capacity (one dasher, up to N orders) and custom cost functions (detour distance), but is a heavier dependency with a steeper API.
- **Recommendation: use `scipy` Hungarian for the core one-order-per-dasher optimal assignment milestone (keeps that milestone simple and fast to build), then introduce `ortools` specifically for the batching milestone**, where its capacity constraints genuinely earn their complexity. This also gives a natural second "hard part" to talk about in an interview: two different optimization formulations for two related but distinct problems.

### (4) Benchmark scale targets
- **Recommendation:** target dasher counts from 100 up to at least 10,000 and order arrival rates from tens up to several hundred orders/minute, run on a laptop. These numbers are large enough to show the naive O(n) scan degrade clearly against H3 indexing, small enough to run in seconds to low minutes per benchmark, and match the numbers already used in our earlier discussion (so resume bullets and actual results will match).

### (5) Persistence of run results
- **Option A — In-memory only, results only exist for the life of the process.**
- **Option B — Write each run's config + summary metrics to a JSON file on disk.**
- **Recommendation: Option B, but simple.** No database. Each run writes `runs/{run_id}/config.json` and `runs/{run_id}/summary.json` (and optionally a raw event log). This is enough to compare strategies across runs and to regenerate benchmark charts later, without adding Postgres/PostGIS as a dependency for a project whose value has nothing to do with persistence.

### (6) Surge/supply-demand mechanics (stretch)
- **Recommendation (if attempted):** keep it simple. Divide the simulated area into a coarse grid of zones (can reuse H3 at a coarser resolution). Track orders-waiting vs. dashers-idle per zone over a rolling window. When a zone's ratio exceeds a threshold, apply a multiplier to the probability that an idle dasher elsewhere "chooses" to reposition toward that zone in the simulation. This is intentionally a toy incentive model, not a market-design project — its only job is to demonstrate you understand the supply/demand imbalance problem exists and can be mitigated, not to solve it rigorously.

---

## 6. MVP Boundary

**v1 (MVP) supports:**
- Discrete-event simulation of orders arriving and dashers becoming available/unavailable over compressed virtual time
- Straight-line/haversine distance only (no real road routing)
- Three pluggable matching strategies: naive greedy (O(n) scan), H3-indexed greedy, Hungarian optimal batch assignment
- **Basic order batching** (same-direction/same-time-window pairing, simple detour-distance cost check) as part of core v1, not deferred — this was previously listed as phase-2-only; it is now pulled into the core milestone sequence (see updated roadmap, Section 11) because it materially strengthens the technical story and the timeline is being compressed rather than extended
- A configurable scenario system (seed, area size, dasher count, arrival rate, strategy)
- A benchmark harness that runs the same scenario across all four approaches (naive, H3-greedy, Hungarian batch, batched) and produces comparable metrics
- Metrics: assignment latency, total/average delivery distance, dasher utilization, fulfillment rate, throughput at increasing load, trip-count reduction from batching
- Results written to disk (JSON/CSV) per run, suitable for turning into charts

**v1 does NOT support:**
- Real road-network routing or turn-by-turn ETA
- A live API service accepting real order traffic
- A live visualization/map UI
- Any persistent database (Postgres/PostGIS)
- Capacity-aware, detour-cost-optimized batching (the full `ortools` version — see stretch below; core v1 batching is the simpler heuristic)
- Surge/supply-demand modeling
- Authentication, multi-tenancy, or any notion of a "user" beyond the simulation itself

**Optional/stretch (phase 2, only after core MVP + tests are solid):**
- Capacity-aware, `ortools`-based batching with proper detour-cost optimization (a strict upgrade over the simple pairing heuristic in core v1 — not required, but a strong stretch if time allows)
- Surge/supply-demand imbalance module
- FastAPI control-plane service around the simulation
- Abstract 2D canvas visualization (replayed from a recorded run's event log), built to a real visual-design bar: distinct dasher states, smooth interpolated movement, live metrics readout — simplify this milestone first if the timeline gets tight, since it's polish, not evidence

**Explicitly postponed (not part of this project at all — belongs to a different project idea already discussed):**
- ~~Real road-network shortest-path routing (contraction hierarchies / A* over OpenStreetMap data) and ML-based ETA prediction~~ — **partially superseded 2026-09-12, see the scope-change note below**

---

### Scope change — road-network distance (2026-09-12)

This document originally placed road routing out of scope in §4, §6, §15 and §17, on the
reasoning that a matching project should not quietly absorb a routing project. That reasoning
was sound and is not being discarded; the boundary is being moved deliberately and narrowly.

**Now in scope:** shortest-path *distance* over a preprocessed, cached city road graph
(OpenStreetMap extract → CSR adjacency, Dijkstra/A*), snapping generated points to the graph,
and route geometry for replay. Travel time remains `road_metres / speed` at the existing
constant speed.

**Still out of scope**, on the original reasoning: contraction hierarchies or comparable
preprocessing pipelines, traffic and time-of-day speed models, ML-based ETA prediction, and any
out-of-process routing service (OSRM and friends) — the project stays single-process.

**Why the boundary moved.** Straight-line distance does not merely look wrong on a map with a
lake in the middle of it; it changes *which dasher is nearest*, which is the decision the whole
project is about. With a real cost function the H3 index stops being a way to compute the same
cheap number faster and becomes a way to avoid computing an expensive one — prune spatially,
evaluate the true cost only on candidates. That is how production dispatch systems are actually
built, and it is not demonstrable under a metric where the prune and the cost are the same
function.

**What it costs.** Haversine remains the benchmark baseline and keeps the 100–10,000 dasher
scaling claim; road mode is benchmarked separately at 100–2,000 and no figure is quoted across
both. Every claim states its travel model.

---

## 7. End-to-End Flows

### Flow A — Single order, naive greedy strategy
1. `OrderGenerator` draws an inter-arrival time from the Poisson process, produces an `Order` with a random pickup/dropoff location, pushes an `OrderArrived` event onto the `EventQueue` at time `t`.
2. `SimulationEngine` pops the event at time `t`, sees it's an order arrival under the naive strategy (no batch window), and immediately calls `NaiveGreedyStrategy.assign([order], dasher_pool)`.
3. The strategy does a linear scan of every dasher in `DasherPool` currently `idle`, computes haversine distance to the order's pickup, and picks the minimum.
4. `SimulationEngine` applies the resulting `Assignment`: dasher status → `en_route_pickup`, schedules a future `ArrivedAtPickup` event, then later a `DeliveryCompleted` event based on distance/assumed speed.
5. `MetricsCollector` records: time-to-assign = (assignment time − order arrival time), distance = haversine(dasher, pickup) + haversine(pickup, dropoff).
6. When `DeliveryCompleted` fires, dasher status → `idle` again, and a `DasherIdle` event is emitted (relevant for strategies that react to dasher availability changes).

### Flow B — Same order, H3-indexed strategy
Same as Flow A, except step 3 is replaced: the strategy computes the H3 cell of the order's pickup location, queries `GeoIndex` for idle dashers starting at ring distance 1 and expanding outward until at least one candidate is found (or a max ring is hit, in which case fall back to "no dasher available, order queued"). This bounds the search to nearby cells instead of scanning the whole pool — this is the specific behavior the "query latency vs. dasher count" benchmark is built to expose.

### Flow C — Batch window, Hungarian optimal strategy
1. Instead of assigning orders immediately on arrival, the `SimulationEngine` (when configured for a batch strategy) buffers arriving orders in a `BatchWindow` for a fixed simulated duration (e.g., 5 seconds).
2. When the window closes (`BatchWindowClosed` event), `HungarianBatchStrategy.assign(buffered_orders, dasher_pool, geo_index)` is called once with the *whole batch*.
3. The strategy builds a cost matrix (orders × candidate dashers, using H3 to prune to a reasonable candidate set rather than every dasher in the city) and calls `scipy.optimize.linear_sum_assignment` to get the globally optimal one-to-one assignment for this batch.
4. Assignments are applied exactly as in Flow A/B; unmatched orders (more orders than available dashers in the batch) are re-queued into the next window.
5. `MetricsCollector` additionally records batch size and solve time for this window, since "assignment quality vs. compute cost" is one of the headline comparisons.

### Flow D — Running a benchmark comparison
1. A benchmark script defines a `ScenarioConfig` (fixed seed, dasher count, arrival rate, area).
2. For each strategy in `[naive, h3_greedy, hungarian_batch]`, the script runs the *same* scenario (same seed → same sequence of orders and dasher availability) end-to-end and calls `MetricsCollector.summary()`.
3. Results across strategies are written to a comparison table/CSV and can be plotted (assignment latency, total distance, utilization, fulfillment rate, all side-by-side per strategy).
4. This flow — same random seed across strategies — is the thing that makes the eventual "reduced distance by X%" claim scientifically honest rather than cherry-picked.

---

## 8. Internal Abstractions and Interfaces

**Core data models (dataclasses):**
```
Order:
  id, created_at, pickup_location(lat,lon), dropoff_location(lat,lon), status

Dasher:
  id, current_location(lat,lon), status (idle | en_route_pickup | en_route_dropoff),
  current_order_ids: list

Assignment:
  order_id, dasher_id, assigned_at, projected_distance

RunSummary:
  strategy_name, scenario_id, total_orders, total_assigned, unassigned_count,
  avg_assignment_latency, p95_assignment_latency, avg_delivery_distance,
  avg_dasher_utilization, throughput_per_min
```

**Enums:** `OrderStatus{PENDING, ASSIGNED, IN_TRANSIT, DELIVERED, UNFULFILLED}`, `DasherStatus{IDLE, EN_ROUTE_PICKUP, EN_ROUTE_DROPOFF}`

**Interfaces:**
```
class MatchingStrategy(ABC):
    def assign(self, orders: list[Order], pool: DasherPool, geo: GeoIndex, now: float) -> list[Assignment]: ...

class GeoIndex:
    def index_dasher(self, dasher: Dasher) -> None: ...
    def remove_dasher(self, dasher_id: str) -> None: ...
    def query_nearby(self, location: tuple[float,float], start_ring=1, max_ring=8) -> list[str]: ...

class DasherPool:
    def get(self, dasher_id) -> Dasher: ...
    def get_idle_ids(self) -> set[str]: ...
    def update_status(self, dasher_id, status) -> None: ...
```

**Simulation engine:**
```
class EventQueue:  # min-heap keyed by event.time
    def push(event) / def pop() -> Event

class SimulationEngine:
    def run(self, config: ScenarioConfig, strategy: MatchingStrategy) -> RunSummary: ...
```

**Scenario/config schema (YAML or Pydantic model):**
```
ScenarioConfig:
  seed: int
  duration_minutes: int
  area_bounds: {min_lat, max_lat, min_lon, max_lon}
  num_dashers: int
  arrival_rate_per_min: float
  strategy: "naive" | "h3_greedy" | "hungarian_batch"
  batch_window_seconds: float (only used by batch strategies)
```

**(Stretch) API schema (FastAPI/Pydantic):**
```
POST /runs { config: ScenarioConfig } -> { run_id }
GET  /runs/{run_id}/status -> { state: "running"|"complete", progress }
GET  /runs/{run_id}/summary -> RunSummary
GET  /runs/{run_id}/events (paginated, for replay/visualization)
```

---

## 9. Proposed Repository Structure

```
dispatch-engine/
├── dispatch_sim/                # core package
│   ├── models.py                # Order, Dasher, Assignment, enums
│   ├── clock.py                 # SimulationClock, EventQueue, Event types
│   ├── generator.py             # OrderGenerator (Poisson arrivals)
│   ├── dashers.py                # DasherPool, movement/state transitions
│   ├── geo/
│   │   ├── h3_index.py          # GeoIndex implementation over h3-py
│   │   └── distance.py          # haversine + helpers
│   ├── matching/
│   │   ├── base.py              # MatchingStrategy ABC
│   │   ├── naive_greedy.py
│   │   ├── h3_greedy.py
│   │   └── hungarian_batch.py
│   ├── batching/
│   │   └── batch_window.py
│   ├── metrics/
│   │   ├── collector.py
│   │   └── summary.py
│   ├── engine.py                 # SimulationEngine orchestrator
│   └── config.py                 # ScenarioConfig (pydantic)
├── scripts/
│   ├── run_scenario.py           # single run, prints/saves summary
│   └── run_benchmark.py          # runs all strategies on same seed, produces comparison
├── configs/
│   └── default.yaml
├── runs/                         # output dir, gitignored except .gitkeep
├── api/                          # stretch: FastAPI app
│   └── main.py
├── viz/                          # stretch: React + map frontend
├── tests/
│   ├── unit/
│   ├── integration/
│   └── e2e/
├── docs/
│   └── benchmark_results.md      # write-up of findings, for the demo/README
├── pyproject.toml
└── README.md
```

---

## 10. Hardest Technical Parts

1. **Discrete-event simulation correctness.** Getting tie-breaking, event ordering, and time-advancement right is easy to get subtly wrong (e.g., two events at the same timestamp processed in the wrong order can silently corrupt results). *Approach:* use a min-heap with a monotonically increasing sequence number as a tiebreaker so event order is always deterministic given a fixed seed. *Failure mode:* nondeterministic results across runs with the same seed — this should be caught by a specific unit test that runs the same config twice and asserts identical output.

2. **Correctly formulating the assignment problem, especially for batching.** The one-order-per-dasher case is a standard bipartite assignment problem; batching (one dasher, multiple orders, detour-aware cost) is not — it's closer to a vehicle-routing-with-capacity problem. *Approach:* start with pairwise "would combining these two orders save distance vs. two separate trips" heuristics before attempting a general capacity-constrained optimizer. *Failure mode:* an "optimizer" that technically runs but produces worse real-world outcomes than greedy because the cost function doesn't actually capture detour cost correctly — this needs to be tested against hand-constructed small cases with a known correct answer.

3. **H3 ring-expansion search tuning.** Starting ring size and max ring size trade off "found a candidate fast" against "found the truly closest candidate." *Approach:* start at ring 1, expand geometrically, and once at least K candidates are found, stop expanding but do an exact distance comparison among just those candidates (never assume ring order equals distance order). *Failure mode:* silently returning a suboptimal (farther) dasher because ring expansion stopped too early — needs a correctness test comparing H3 search results against a brute-force linear scan on the same random dasher set.

4. **Producing benchmark numbers that are actually meaningful, not cherry-picked.** *Approach:* fixed seeds shared across strategy comparisons (Flow D above), multiple seeds averaged for headline numbers, and explicit reporting of scenario parameters alongside every number. *Failure mode:* a single lucky/unlucky random scenario making one strategy look artificially better — mitigate by running each comparison across at least 5–10 seeds and reporting mean ± spread.

5. **(If attempted) Live visualization synced to a compressed-time simulation.** Recorded event logs need to be replayed at a human-watchable pace, which is a separate concern from the simulation's actual (compressed) clock. *Approach:* the simulation writes a timestamped event log; a separate replay script paces emission of those events for the frontend. *Failure mode:* conflating simulation time with wall-clock time inside the core engine, which then contaminates the benchmark numbers with rendering/sleep delays.

---

## 11. Dependency-Ordered Implementation Roadmap (revised: ~1 week, aggressive pace)

**Planning basis for the compression:** the timeline moved from "a few weeks" to "roughly one week," on the explicit understanding that (a) Claude Code will do the implementation work autonomously in large chunks, running and fixing tests as it goes, rather than this being manually typed by one person, and (b) core correctness and test coverage are **not** to be cut to make the timeline — the compression comes from execution speed, not from scope-cutting the technically substantive parts. The one part of the plan that is explicitly allowed to be simplified under time pressure is visualization/polish, which is now sequenced last and treated as separable from the core deliverable.

Milestones below are grouped into day-sized chunks as a *target pace*, not a hard schedule — a fast agentic session may complete more than one milestone group in a single day, and that's fine; the dependency order matters far more than the day boundaries. Each milestone must still leave the project in a runnable, tested state before moving to the next — that discipline is what makes an aggressive pace safe rather than reckless.

**Day 1 — Foundations: scaffolding, deterministic core, generation**
- *M0 — Scaffolding:* repo structure, `pyproject.toml`, empty modules. *Acceptance:* `pytest` runs clean with zero tests, no import errors.
- *M1 — Core models + deterministic event loop:* `models.py`, `clock.py` (EventQueue with deterministic tiebreak via sequence number), `engine.py` skeleton processing a hand-built event list with no matching logic yet. *Acceptance:* unit test with out-of-order events popping in correct time order; a same-seed-twice test proving byte-identical output (determinism is foundational — verify it here, before anything is built on top of it).
- *M2 — Order generation + dasher pool:* `generator.py` (Poisson arrivals), `dashers.py` (idle/busy state; no movement/geometry yet). *Acceptance:* order count within statistical tolerance of `arrival_rate * duration`; dasher pool idle-count bookkeeping correct under randomized state-transition sequences.
- *End-of-day state:* a simulation that generates orders and tracks dasher availability, fully event-driven, fully deterministic, fully unit-tested. No assignment logic yet — intentionally, so the event/timing substrate is proven correct in isolation first.

**Day 2 — First working end-to-end strategy: naive greedy**
- *M3 — Naive greedy matching:* `matching/base.py` (the `MatchingStrategy` interface — get this right, since three more strategies plug into it), `matching/naive_greedy.py`, `distance.py` (haversine), and the full order lifecycle (idle → en route pickup → en route dropoff → idle) with distance-based timing.
- *Acceptance:* every order in a scenario with sufficient dasher supply reaches `DELIVERED`; a hand-built 3-dasher/1-order unit test verifies the strategy actually picks the nearest dasher, not just *a* dasher; an integration test runs a full small scenario end-to-end and checks internal metric consistency (utilization ≤ 100%, no negative latencies, etc).
- *Demo:* run a scenario end-to-end, print a `RunSummary`. **This is the first fully demoable milestone** and the one every later strategy will be compared against — worth being genuinely solid here rather than rushing past it.

**Day 3 — Geospatial indexing: the first real systems win**
- *M4 — H3 indexing + H3-greedy strategy:* `geo/h3_index.py`, `matching/h3_greedy.py`.
- *Acceptance:* a correctness test comparing H3-greedy's chosen dasher against brute-force linear scan across 100+ randomized configurations — must match every time (same or provably equal distance); a scaling benchmark test showing query time roughly flat vs. dasher count from 100 → 10,000 while the naive scan grows linearly.
- *Demo:* same scenario as Day 2, run through H3-greedy — same fulfillment quality, measurably faster at scale. **First real benchmark chart, and the centerpiece "why indexing matters" result.**

**Day 4 — Optimal assignment and batching (both core, back-to-back since they share the batch-window machinery)**
- *M5 — Batch window + Hungarian optimal assignment:* `batching/batch_window.py`, `matching/hungarian_batch.py` (using `scipy.optimize.linear_sum_assignment`).
- *Acceptance:* a hand-built cost-matrix test case with a known optimal answer verifies the solver finds it; a same-seed scenario test shows total distance ≤ naive/H3-greedy.
- *M6 — Basic order batching (heuristic, now core v1):* same-direction/same-time-window pairing on top of the batch window from M5, with a simple detour-distance check (accept a pairing only if combined detour is below a threshold) rather than a full capacity-aware optimizer.
- *Acceptance:* unit test on a hand-built pair of orders with an obviously-good and an obviously-bad pairing candidate, verifying the heuristic accepts/rejects correctly; scenario-level test showing reduced average trip count vs. non-batched, without materially increasing average delivery delay (assert a concrete bound, not just "did something change").
- *Demo:* four-way comparison, same seed: naive / H3-greedy / Hungarian batch / batched — a real table of tradeoffs.

**Day 5 — Full benchmark harness and the actual deliverable numbers**
- *M7 — Benchmark harness + results write-up:* `scripts/run_benchmark.py` running all four approaches across the 100–10,000 dasher range, multiple seeds per configuration (5–10, per the earlier methodology decision) with mean ± spread reported, not single-run numbers; results and plots written to `runs/` and `docs/benchmark_results.md`.
- *Acceptance:* one command reproduces the complete comparison from scratch; every headline number has a corresponding test or benchmark script that produced it (this is what makes Section 16's claims-table actually true).
- *Demo:* this is the milestone that produces everything that goes on the resume. Treat it as the true "core deliverable is done" checkpoint — everything after this is enhancement.

**Day 6 — Hardening pass (explicitly protected time, not a stretch item)**
- Dedicated to closing test gaps, edge cases (zero dashers, zero orders, undersupplied scenarios, simultaneous-timestamp events), and any correctness issues surfaced by wider benchmark runs. Given the instruction to prioritize correctness over hitting the date, this day should not be silently skipped or merged into "spare time for polish" — it's core scope. If Days 1–5 ran faster than expected (plausible at an aggressive agentic pace), use the slack here rather than pulling it forward into visualization work.

**Day 7 (stretch, simplifiable) — Visualization**
- *M8 — Abstract 2D replay visualization:* consumes the recorded event log from a completed run (no live API needed — a static replay is sufficient and simpler) and renders it on an abstract 2D canvas: distinct visual states for dasher status, orders appearing/being assigned/being delivered, smooth interpolated movement between position updates, and a live-updating metrics readout alongside the canvas.
- This is the only milestone explicitly authorized to be cut down in scope if time runs out — e.g., falling back to static before/after snapshots instead of smooth animated replay, or a simpler charting-only view instead of a full canvas — without that being a deviation from plan. It is not authorized to be cut *entirely* without checking in first, since a visual demo materially helps the project land in a resume/portfolio context.
- *M9 (further stretch, only if M8 lands early) — Capacity-aware `ortools` batching* and/or a thin FastAPI control-plane layer over the benchmark harness. Lowest priority items in the whole plan; include only if Day 7 finishes with room to spare.

---

## 12. Testing Strategy

- **Unit tests:** `EventQueue` ordering/determinism; haversine distance correctness against known coordinate pairs; H3 ring-search correctness vs. brute force; Hungarian solver correctness on hand-built small cost matrices; `DasherPool` state transitions (invalid transitions should raise, not silently succeed)
- **Integration tests:** full `SimulationEngine.run()` on a small scenario (e.g., 5 dashers, 10 orders) asserting all orders reach a terminal status and metrics are internally consistent (e.g., utilization ≤ 100%, latency ≥ 0)
- **End-to-end tests:** run each of the three strategies against the *same* fixed-seed scenario and assert expected relative ordering (e.g., Hungarian total distance ≤ naive total distance) — this test doubles as a regression guard against the benchmark claims silently becoming false after a refactor
- **Failure/edge cases:** zero dashers (all orders should end `UNFULFILLED`, not crash); zero orders (run completes trivially); a dasher pool that never has enough capacity (system should degrade — orders queue — not error); simultaneous events at identical timestamps
- **Performance/benchmark tests:** parametrized test/script sweeping dasher count (100 → 10,000) recording query time for naive vs. H3, saved as a plot — this is both a test and a deliverable

---

## 13. Observability and Debugging

- **Structured per-event logging** (JSON lines) during a run: event type, timestamp, relevant IDs — cheap to add via the `EventQueue`/`SimulationEngine`, invaluable for debugging a specific order's lifecycle
- **Single-order trace mode:** a debug flag that prints the full lifecycle of one specific `order_id` as it moves through states — much faster to debug than reading a full run log
- **Metrics summary printed at end of every run** (not just written to file) so quick iteration doesn't require opening a JSON file
- **Benchmark plots** (matplotlib, saved as PNGs) for: latency vs. dasher count (naive vs. H3), total distance by strategy, utilization over time — these are also your resume/README assets
- **(Stretch) Live state snapshot endpoint** for visualization debugging, independent of the full replay pipeline

---

## 14. Local Development and Demo Workflow

**Setup:**
```
python -m venv .venv && source .venv/bin/activate
pip install -e .
```
No external services required for the MVP — no database, no Docker, no message broker. This is a deliberate simplicity win worth keeping.

**Running a single scenario:**
```
python scripts/run_scenario.py --config configs/default.yaml --strategy h3_greedy
```

**Running the full benchmark:**
```
python scripts/run_benchmark.py --config configs/default.yaml
# writes runs/{timestamp}/comparison.csv and benchmark_plots/*.png
```

**Config/env:** everything lives in a checked-in YAML scenario file plus CLI overrides — no secrets, no environment variables needed for MVP.

**Seed/sample data:** none needed beyond the random seed itself — the whole point is synthetic, reproducible generation, not real datasets.

**5–10 minute demo script:**
1. (1 min) Explain the problem: DoorDash-style dispatch, why naive nearest-match isn't good enough at scale
2. (2 min) Run the naive strategy live, show the summary output
3. (2 min) Run the H3 strategy on the same seed, show the latency-vs-scale chart — the "why indexing matters" moment
4. (2 min) Run the Hungarian batch strategy, show the distance-reduction number
5. (1–2 min) Show the final comparison table/chart and state the headline resume-ready numbers
6. (optional, if built) show the live map briefly as a "and here's what it looks like" close

---

## 15. Things We Should Not Build Yet

- ~~Real road-network routing (OSRM/OpenStreetMap graph search) — belongs to the separate ETA/routing project idea, not this one~~ — **amended 2026-09-12**: in-process shortest-path distance over a cached OSM graph is now in scope; CH preprocessing, traffic models, ML ETA and out-of-process routers remain out. See the scope-change note in §6.
- A production-style microservice split (separate deployable services, message broker, service discovery) — this is a single-process simulation; pretending otherwise adds complexity without adding to what's being demonstrated
- Any persistent database (Postgres/PostGIS) — flat files are sufficient for MVP
- Authentication, multi-tenant accounts, or any notion of real "users"
- A real payment or gig-economy earnings model
- ML-based ETA prediction (that's a different, model-centric project)
- Kubernetes/container orchestration for what is, functionally, a script
- A polished production frontend — the visualization, if built at all, is a debugging/demo aid, not a product
- Real-time multi-user collaboration or multi-client support for the API

---

## 16. Implementation Claims and the Evidence Needed to Support Them

| Claim (resume-bullet style) | Evidence required |
|---|---|
| "Reduced dasher-lookup latency by X% at 10K dashers using H3 geospatial indexing" | Benchmark script sweeping dasher count for both naive and H3 strategies, recording wall-clock query time, same hardware, multiple trials averaged, plotted |
| "Reduced total delivery distance by X% using optimal batch assignment vs. greedy" | Same-seed paired comparison (Flow D) across ≥5–10 seeds, reporting mean and spread, not a single lucky run |
| "Simulated sustained throughput of N orders/min with sub-Xms p95 assignment latency" | Benchmark run at that arrival rate with p95 explicitly computed from the per-order latency distribution (not just the mean) |
| "Order batching reduced average dasher trip count by X% while keeping delivery delay under Y minutes" | Requires Milestone 7 (batching) to actually be built with a defined trip-count metric and delay metric tracked simultaneously — this claim is not available until that milestone ships |
| "Built and benchmarked against DoorDash's own open-sourced H3 library" | True as soon as `h3-py` is actually the library used (it already is in the plan) — just make sure the README explicitly says so, since that's the credibility hook in an interview |

---

## 17. Decisions the Coding Agent Should Preserve

- Python for the entire core simulation and matching logic
- `h3-py` as the geospatial indexing library (not a custom grid, not S2, not Geohash) — this is a deliberate DoorDash-relevant choice
- A single-process discrete-event simulation architecture — no premature distribution into services
- The `MatchingStrategy` interface with exactly **four** core implementations: naive greedy, H3-indexed greedy, Hungarian optimal batch, and heuristic-batched — batching is core v1 scope, not deferred
- Travel cost is selected through a `TravelModel`; haversine is the default and the benchmark baseline. In-process road-network distance was added 2026-09-12 by the explicit scope change in §6 — the point of the original rule was that the boundary must not expand *quietly*, and that still holds for anything further (CH, traffic, ML ETA, external routers)
- Benchmarking-with-fixed-seeds-across-strategies, averaged over 5–10 seeds per configuration, as the required methodology for any comparative claim — no headline number should come from a single run
- Benchmark scale range: 100–10,000 dashers; exact arrival rates left to implementation to tune for reasonable laptop runtime within that range
- In-memory state + flat-file run output for MVP — no database
- `scipy` Hungarian for the core optimal-assignment milestone; the heuristic (non-`ortools`) approach for core batching; `ortools` capacity-aware batching is a lowest-priority stretch item, not core
- **Correctness and test coverage are not to be traded away for schedule** — the one-week timeline is a compression of execution speed (enabled by autonomous agentic implementation with tests run continuously), not a scope cut on the core system. Day 6 of the roadmap is protected hardening time, not overflow buffer for other work.
- Visualization is core-scope-but-last and explicitly the one piece allowed to be simplified (not cut entirely without checking in) if time runs short: abstract 2D canvas, replayed from a recorded event log — no real map, no live API dependency required to build it
- No FastAPI service layer is required for the deliverable to be complete; it's a lowest-priority stretch addition, not something the visualization or benchmark harness should be built to depend on

---

## 18. Remaining Questions Before Handoff

All open questions from the previous draft have been resolved:
- Scale target: **100–10,000 dashers**, exact rates left to implementation
- Visualization: **abstract 2D canvas**, held to a real visual-design bar (distinct states, smooth interpolated movement, live metrics) rather than a rough debug view
- Batching: **included in core v1**, not deferred, using the simpler heuristic approach (capacity-aware `ortools` batching remains a stretch upgrade)
- Timeline: **~1 week**, aggressive agentic build pace, with core correctness/testing explicitly protected from being cut to hit the date, and visualization/polish as the sole area allowed to flex

No further questions are needed before handoff. This document is ready to be condensed into a Claude Code handoff prompt whenever you'd like — just say the word.
