"""FastAPI control plane over the simulation.

A control plane, not an order-intake service: it starts runs, reads finished ones back, and
serves the benchmark artifacts the harness already produced. There is no live order traffic,
no database, and no simulation logic — every endpoint that produces numbers gets them from
:class:`SimulationEngine` or from files the engine and the benchmark harness wrote.

Runs are synchronous. A 20-minute scenario with 400 dashers completes in well under a
second, so a background-job queue with polling would be machinery bought for a problem this
does not have. The one guard that *is* needed is a bound on scenario size, which
``SimulationRequest`` enforces before anything starts running.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from dispatch_sim.api.models import ComparisonRequest, SimulationRequest
from dispatch_sim.api.playground import router as playground_router
from dispatch_sim.api.presets import presets_payload
from dispatch_sim.api.published import router as published_router
from dispatch_sim.api.routing import router as routing_router
from dispatch_sim.api.service import (
    DEFAULT_RUNS_DIR,
    STRATEGIES,
    RunNotFoundError,
    list_runs,
    load_run,
    run_config,
    run_simulation,
)

#: Where the benchmark harness writes, and where the generated write-up lives.
BENCHMARK_DIR = Path("runs/benchmark")
BENCHMARK_DOC = Path("docs/benchmark_results.md")

app = FastAPI(
    title="dispatch-lab control plane",
    version="1.0.0",
    summary="Run, replay and compare the dispatch simulation.",
)

# The Vite dev server runs on a different port, so the browser needs this to call the API.
# Local development only — there is no auth here and nothing to protect.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _json_safe(value: Any) -> Any:
    """Render a validation-error payload as something JSON can actually carry.

    Two things in ``exc.errors()`` are not JSON values: the echoed input, which may be a
    non-finite float (JSON has no ``Infinity``), and ``ctx["error"]``, which is a live
    exception object. Either one would fail the encoder *while the server was in the middle
    of explaining the caller's mistake* — turning a clear 422 into an unhandled 500.
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (str, int, bool, type(None))):
        return value
    return str(value)


@app.exception_handler(RequestValidationError)
def validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": _json_safe(exc.errors())})


app.include_router(routing_router)
app.include_router(playground_router)
app.include_router(published_router)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/strategies")
def strategies() -> dict[str, Any]:
    """The four matching strategies, with what each one needs from the engine."""
    return {"strategies": [s.model_dump() for s in STRATEGIES]}


@app.get("/api/presets")
def presets() -> dict[str, Any]:
    """City boxes and load shapes the UI offers as starting points."""
    return presets_payload()


@app.post("/api/simulate")
def simulate(request: SimulationRequest) -> dict[str, Any]:
    """Run one scenario with the real engine and return everything needed to replay it."""
    completed = run_simulation(request, runs_dir=DEFAULT_RUNS_DIR)
    return completed.bundle()


@app.post("/api/compare")
def compare(request: ComparisonRequest) -> dict[str, Any]:
    """Run two strategies over one shared scenario.

        Both sides are built from a single ``ScenarioConfig`` with only ``strategy`` differing,
        so the two runs see the same orders arriving at the same times in the same places from
        the same dasher fleet. That is the whole basis on which their metrics can be compared
    ; constructing the two configs separately would risk them drifting apart.
    """
    if request.strategy_a == request.strategy_b:
        raise HTTPException(
            status_code=422, detail="strategy_a and strategy_b must name different strategies"
        )
    runs = {}
    for side, strategy in (("a", request.strategy_a), ("b", request.strategy_b)):
        config = request.config_for(strategy)
        completed = run_config(
            config,
            city_id=request.city,
            runs_dir=DEFAULT_RUNS_DIR,
            trace_geo=request.trace_geo,
        )
        runs[side] = completed.bundle()

    shared = request.to_config().model_dump(mode="json")
    shared.pop("strategy", None)
    return {
        "shared_scenario": shared,
        "a": runs["a"],
        "b": runs["b"],
    }


@app.get("/api/runs")
def runs(limit: int = Query(default=50, ge=1, le=500)) -> dict[str, Any]:
    """Recent runs on disk, newest first. Includes runs made from the CLI."""
    return {"runs": list_runs(DEFAULT_RUNS_DIR)[:limit]}


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    """Rebuild a previous run's replay bundle from its artifacts."""
    try:
        return load_run(run_id, DEFAULT_RUNS_DIR)
    except RunNotFoundError:
        raise HTTPException(status_code=404, detail=f"no run {run_id!r}") from None


@app.get("/api/runs/{run_id}/summary")
def get_run_summary(run_id: str) -> dict[str, Any]:
    """Just the config, summary and statistics — no event log."""
    try:
        bundle = load_run(run_id, DEFAULT_RUNS_DIR)
    except RunNotFoundError:
        raise HTTPException(status_code=404, detail=f"no run {run_id!r}") from None
    return {key: bundle[key] for key in ("run_id", "scenario_id", "config", "summary", "stats")}


@app.get("/api/runs/{run_id}/events")
def get_run_events(run_id: str) -> dict[str, Any]:
    """The recorded event log, exactly as written."""
    try:
        bundle = load_run(run_id, DEFAULT_RUNS_DIR)
    except RunNotFoundError:
        raise HTTPException(status_code=404, detail=f"no run {run_id!r}") from None
    return {"run_id": bundle["run_id"], "events": bundle["events"]}


@app.get("/api/benchmarks")
def benchmarks() -> dict[str, Any]:
    """The committed benchmark artifacts, read verbatim.

    Nothing is recomputed here. These numbers come from the multi-seed harness
    (``python scripts/run_benchmark.py``); recomputing them on request would produce a
    single-run figure wearing a multi-seed result's clothes.
    """
    results: dict[str, Any] | None = None
    results_path = BENCHMARK_DIR / "results.json"
    if results_path.is_file():
        results = json.loads(results_path.read_text())
    report = BENCHMARK_DOC.read_text() if BENCHMARK_DOC.is_file() else None
    return {
        "available": results is not None or report is not None,
        "results": results,
        "report_markdown": report,
        "source": {
            "results": str(results_path),
            "report": str(BENCHMARK_DOC),
            "command": "python scripts/run_benchmark.py",
        },
    }


#: Plot images referenced by the generated report.
DOCS_DIR = Path("docs")
_IMAGE_TYPES = {".png": "image/png", ".svg": "image/svg+xml", ".jpg": "image/jpeg"}


@app.get("/api/docs/{asset:path}")
def docs_asset(asset: str) -> FileResponse:
    """Serve a plot from ``docs/``, so the benchmark report renders with its figures."""
    path = (DOCS_DIR / asset).resolve()
    root = DOCS_DIR.resolve()
    # The path arrives from a URL: confine it to docs/, and to image types only.
    if not str(path).startswith(str(root)) or not path.is_file():
        raise HTTPException(status_code=404, detail=f"no asset {asset!r}")
    media_type = _IMAGE_TYPES.get(path.suffix.lower())
    if media_type is None:
        raise HTTPException(status_code=404, detail="not an image")
    return FileResponse(path, media_type=media_type)


#: The production build of the web UI (``npm --prefix web run build``).
WEB_DIST = Path("web/dist")


def mount_web_ui(application: FastAPI, dist: Path = WEB_DIST) -> bool:
    """Serve the built UI at ``/`` so one process is the whole demo.

    Mounted last so every ``/api`` route above takes precedence. In development the Vite dev
    server serves the UI instead and proxies ``/api`` here, so a missing build is not an
    error — the API is complete without it.
    """
    if not (dist / "index.html").is_file():
        return False
    from fastapi.staticfiles import StaticFiles

    application.mount("/", StaticFiles(directory=dist, html=True), name="web")
    return True


mount_web_ui(app)
