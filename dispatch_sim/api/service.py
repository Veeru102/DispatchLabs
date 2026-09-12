"""Running simulations for the web layer, and reading them back off disk.

This module is deliberately thin. It does not decide anything about dispatch: it builds a
``ScenarioConfig``, hands it to the same :class:`SimulationEngine` the CLI and the benchmark
harness use, and reshapes the result into one JSON payload a browser can replay.

The replay payload is *derived*, never invented. Everything in it is either recorded by the
engine (the event stream, order records, run statistics) or a pure restatement of it. In
particular the viewer reconstructs dasher motion by interpolating between recorded stop
times — the engine already moves dashers in straight lines at a constant speed, so that
reconstruction is the model, not an approximation of it.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dispatch_sim.api.models import SimulationRequest, StrategyInfo, TravelModelInfo
from dispatch_sim.api.presets import CITY_PRESETS, CityPreset, get_city
from dispatch_sim.config import ScenarioConfig
from dispatch_sim.engine import RunResult, SimulationEngine
from dispatch_sim.geo.h3_index import H3GeoIndex
from dispatch_sim.matching import build_strategy
from dispatch_sim.travel import DEFAULT_TRAVEL_MODEL
from dispatch_sim.travel.haversine import DEFAULT_SPEED_MS

#: Where runs are written. The same directory the CLI uses, so a run made in the browser and
#: a run made from the terminal are the same kind of artifact and show up in the same list.
DEFAULT_RUNS_DIR = Path("runs")

#: Written alongside the engine's own artifacts to hold what the engine deliberately does
#: not: which city preset was chosen, and how long the run took in wall-clock terms. Wall
#: time is machine-dependent and must never enter the deterministic run output.
META_FILENAME = "meta.json"


STRATEGIES: tuple[StrategyInfo, ...] = (
    StrategyInfo(
        name="naive",
        label="Naive greedy",
        description=(
            "Scans every idle dasher on each order and takes the nearest. Correct, and the "
            "baseline every other strategy is measured against, but the scan grows with the "
            "size of the fleet."
        ),
        uses_geo_index=False,
        uses_batch_window=False,
    ),
    StrategyInfo(
        name="h3_greedy",
        label="H3-indexed greedy",
        description=(
            "Same choice as naive greedy, reached by expanding H3 rings outward from the "
            "pickup until the nearest dasher is provably found. Identical assignments, far "
            "fewer candidates examined."
        ),
        uses_geo_index=True,
        uses_batch_window=False,
    ),
    StrategyInfo(
        name="hungarian_batch",
        label="Hungarian optimal batch",
        description=(
            "Holds arriving orders for a short window, then solves the whole batch at once "
            "with the Hungarian algorithm, minimising total deadhead rather than choosing "
            "greedily order by order."
        ),
        uses_geo_index=True,
        uses_batch_window=True,
    ),
    StrategyInfo(
        name="batched",
        label="Heuristic batching",
        description=(
            "Pairs orders that can share one trip without a large detour, then solves over "
            "trips instead of orders. Fewer trips for the same deliveries."
        ),
        uses_geo_index=True,
        uses_batch_window=True,
    ),
)


@dataclass(frozen=True, slots=True)
class CompletedRun:
    """A finished run plus the non-simulation facts the viewer wants alongside it."""

    run_id: str
    result: RunResult
    city: CityPreset | None
    wall_seconds: float
    created_at: str

    def bundle(self) -> dict[str, Any]:
        return _bundle(
            run_id=self.run_id,
            scenario_id=self.result.scenario_id,
            config=self.result.config,
            stats=self.result.stats,
            summary=self.result.summary.to_record() if self.result.summary else None,
            orders=self.result.orders,
            initial_dashers=self.result.initial_dashers,
            events=self.result.events,
            geo_traces=self.result.geo_traces,
            route_legs=self.result.route_legs,
            city=self.city,
            wall_seconds=self.wall_seconds,
            created_at=self.created_at,
            solve_seconds=self.result._solve_seconds,
        )


def run_simulation(
    request: SimulationRequest,
    *,
    runs_dir: Path | None = DEFAULT_RUNS_DIR,
) -> CompletedRun:
    """Execute one scenario with the real engine and persist it.

    ``runs_dir=None`` runs without writing anything, which is what the tests use.
    """
    config = request.to_config()
    return run_config(
        config,
        city_id=request.city,
        runs_dir=runs_dir,
        trace_geo=request.trace_geo,
    )


def run_config(
    config: ScenarioConfig,
    *,
    city_id: str | None = None,
    runs_dir: Path | None = DEFAULT_RUNS_DIR,
    trace_geo: bool = False,
) -> CompletedRun:
    """Run a ``ScenarioConfig`` exactly as the CLI would, and capture it for replay."""
    engine = _build_engine(config, trace_geo=trace_geo)
    started = time.perf_counter()
    result = engine.run()
    wall_seconds = time.perf_counter() - started
    # Display only. Never reaches RunResult.to_json(), which must stay byte-reproducible.
    if engine.strategy is not None and hasattr(engine.strategy, "solve_seconds"):
        result._solve_seconds = engine.strategy.solve_seconds

    created_at = datetime.now(UTC).isoformat(timespec="seconds")
    run_id = f"{result.scenario_id}-{time.strftime('%Y%m%dT%H%M%S')}"
    city = get_city(city_id) if city_id else None

    if runs_dir is not None:
        out = Path(runs_dir) / run_id
        result.write(out)
        (out / META_FILENAME).write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "city": city_id,
                    "created_at": created_at,
                    # Wall time lives here, never in summary.json: it varies between machines
                    # and the deterministic artifacts have to stay byte-comparable.
                    "wall_seconds": wall_seconds,
                    "solve_seconds": result._solve_seconds,
                },
                indent=2,
            )
            + "\n"
        )
        if result.route_legs:
            (out / "route_geometry.json").write_text(
                json.dumps({"legs": result.route_legs}, separators=(",", ":")) + "\n"
            )
        if result.geo_traces:
            (out / "geo_traces.json").write_text(
                json.dumps({"traces": result.geo_traces}, separators=(",", ":")) + "\n"
            )

    return CompletedRun(
        run_id=run_id,
        result=result,
        city=city,
        wall_seconds=wall_seconds,
        created_at=created_at,
    )


def _build_engine(config: ScenarioConfig, *, trace_geo: bool) -> SimulationEngine:
    """``SimulationEngine.from_config``, plus tracing when the viewer asked for it.

    Tracing only records; a traced run returns the same assignments, and the same
    ``to_json()`` bytes, as an untraced one.
    """
    if not trace_geo:
        return SimulationEngine.from_config(config)
    strategy = build_strategy(config.strategy)
    if not strategy.requires_geo:
        return SimulationEngine.from_config(config, strategy=strategy)
    geo = H3GeoIndex.for_scenario(config.area_bounds, config.num_dashers)
    geo.trace_searches = True
    return SimulationEngine.from_config(config, strategy=strategy, geo=geo)


def _bundle(
    *,
    run_id: str,
    scenario_id: str,
    config: dict[str, Any] | None,
    stats: dict[str, Any],
    summary: dict[str, Any] | None,
    orders: list[dict[str, Any]],
    initial_dashers: list[dict[str, Any]],
    events: list[dict[str, Any]],
    geo_traces: list[dict[str, Any]],
    route_legs: list[dict[str, Any]],
    city: CityPreset | None,
    wall_seconds: float | None,
    created_at: str,
    solve_seconds: float | None,
) -> dict[str, Any]:
    """Assemble the single payload the viewer replays.

    Every field is recorded data or a restatement of it. Nothing here is modelled, smoothed,
    or filled in.
    """
    horizon = stats.get("horizon")
    # A run read back off disk may predate these fields, so fall back to what the engine
    # would have used at the time rather than leaving the viewer to guess.
    travel_model = TravelModelInfo.describe(
        (config or {}).get("travel_model", DEFAULT_TRAVEL_MODEL),
        (config or {}).get("dasher_speed_ms", DEFAULT_SPEED_MS),
    )
    return {
        "run_id": run_id,
        "scenario_id": scenario_id,
        "config": config,
        "strategy": stats.get("strategy"),
        "city": city.to_record() if city is not None else None,
        "created_at": created_at,
        "horizon_seconds": horizon if horizon is not None else stats.get("final_time", 0.0),
        "final_time": stats.get("final_time", 0.0),
        "summary": summary,
        "stats": stats,
        "orders": orders,
        "initial_dashers": initial_dashers,
        "events": events,
        "geo_traces": geo_traces,
        # Encoded road polylines, one per travelled leg. Empty under straight-line
        # travel, where the route is the two stops the viewer already has.
        "route_legs": route_legs,
        "travel_model": travel_model.model_dump(),
        # Wall-clock, explicitly separated from everything simulated above so a reader
        # cannot mistake compute time for simulated time.
        "compute": {
            "wall_seconds": wall_seconds,
            "solve_seconds": solve_seconds,
            "note": "Wall-clock compute time. Machine-dependent; not part of run output.",
        },
    }


# -- reading runs back off disk ------------------------------------------------------------


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def is_run_dir(path: Path) -> bool:
    """A run directory is one the engine wrote: it has a config and a summary."""
    return path.is_dir() and (path / "config.json").is_file() and (path / "summary.json").is_file()


def list_runs(runs_dir: Path | None = DEFAULT_RUNS_DIR) -> list[dict[str, Any]]:
    """Recent runs, newest first. Directories that are not runs are skipped silently."""
    root = Path(runs_dir or DEFAULT_RUNS_DIR)
    if not root.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for path in root.iterdir():
        if not is_run_dir(path):
            continue
        try:
            config = _read_json(path / "config.json")
            summary_doc = _read_json(path / "summary.json")
        except (OSError, json.JSONDecodeError):
            # A half-written or hand-edited directory should not take down the listing.
            continue
        meta = {}
        meta_path = path / META_FILENAME
        if meta_path.is_file():
            try:
                meta = _read_json(meta_path)
            except (OSError, json.JSONDecodeError):
                meta = {}
        entries.append(
            {
                "run_id": path.name,
                "scenario_id": summary_doc.get("scenario_id", path.name),
                "strategy": (config or {}).get("strategy"),
                "city": meta.get("city") or _infer_city(config),
                "created_at": meta.get("created_at")
                or datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(timespec="seconds"),
                "wall_seconds": meta.get("wall_seconds"),
                "config": config,
                "summary": summary_doc.get("summary"),
                "has_events": (path / "events.jsonl").is_file(),
            }
        )
    entries.sort(key=lambda e: e["created_at"], reverse=True)
    return entries


def _infer_city(config: dict[str, Any] | None) -> str | None:
    """Match a run's bounds back to a city preset, for runs written before meta.json."""
    bounds = (config or {}).get("area_bounds")
    if not bounds:
        return None
    for city in CITY_PRESETS:
        if city.bounds.model_dump() == bounds:
            return city.id
    return None


class RunNotFoundError(LookupError):
    """Raised when a run id does not name a readable run directory."""


def load_run(run_id: str, runs_dir: Path | None = DEFAULT_RUNS_DIR) -> dict[str, Any]:
    """Rebuild a replay bundle from artifacts on disk."""
    root = Path(runs_dir or DEFAULT_RUNS_DIR)
    # Resolve and confine: a run id arrives from a URL, so it must not be able to walk out
    # of the runs directory.
    path = (root / run_id).resolve()
    if not str(path).startswith(str(root.resolve())) or not is_run_dir(path):
        raise RunNotFoundError(run_id)

    config = _read_json(path / "config.json")
    summary_doc = _read_json(path / "summary.json")
    final_state = _read_json(path / "final_state.json")
    meta: dict[str, Any] = {}
    if (path / META_FILENAME).is_file():
        meta = _read_json(path / META_FILENAME)

    initial_dashers: list[dict[str, Any]] = []
    if (path / "initial_state.json").is_file():
        initial_dashers = _read_json(path / "initial_state.json").get("dashers", [])

    events: list[dict[str, Any]] = []
    events_path = path / "events.jsonl"
    if events_path.is_file():
        with events_path.open() as fh:
            events = [json.loads(line) for line in fh if line.strip()]

    route_legs: list[dict[str, Any]] = []
    if (path / "route_geometry.json").is_file():
        route_legs = json.loads((path / "route_geometry.json").read_text()).get("legs", [])
    geo_traces: list[dict[str, Any]] = []
    if (path / "geo_traces.json").is_file():
        geo_traces = _read_json(path / "geo_traces.json").get("traces", [])

    city_id = meta.get("city") or _infer_city(config)
    return _bundle(
        run_id=path.name,
        scenario_id=summary_doc.get("scenario_id", path.name),
        config=config,
        stats=summary_doc.get("stats", {}),
        summary=summary_doc.get("summary"),
        orders=final_state.get("orders", []),
        initial_dashers=initial_dashers,
        events=events,
        geo_traces=geo_traces,
        route_legs=route_legs,
        city=get_city(city_id) if city_id else None,
        wall_seconds=meta.get("wall_seconds"),
        created_at=meta.get("created_at")
        or datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(timespec="seconds"),
        solve_seconds=meta.get("solve_seconds"),
    )
