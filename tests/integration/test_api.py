"""The control layer must be a window onto the engine, never a second implementation.

Every test here exists to hold one line: what the API returns is what
:class:`SimulationEngine` produced, for the configuration the caller actually asked for.
The failure these guard against is subtle — an API that quietly runs a *slightly* different
scenario still returns plausible numbers, and nothing about them looks wrong.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h3
import pytest
from fastapi.testclient import TestClient

from dispatch_sim.api import service
from dispatch_sim.api.app import app
from dispatch_sim.api.models import ComparisonRequest, SimulationRequest
from dispatch_sim.api.presets import CITY_PRESETS, DEFAULT_CITY, get_city
from dispatch_sim.engine import SimulationEngine


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture
def isolated_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the API's run storage at a temporary directory.

    Without this the suite would write into the real ``runs/`` and its own history would
    pollute what a user sees.
    """
    runs = tmp_path / "runs"
    runs.mkdir()
    monkeypatch.setattr(service, "DEFAULT_RUNS_DIR", runs)
    monkeypatch.setattr("dispatch_sim.api.app.DEFAULT_RUNS_DIR", runs)
    return runs


SMALL: dict[str, Any] = {
    "city": "madison",
    "strategy": "h3_greedy",
    "seed": 7,
    "num_dashers": 60,
    "arrival_rate_per_min": 12.0,
    "duration_minutes": 5.0,
}


# -- the configuration the caller asked for is the one that runs ---------------------------


def test_request_builds_the_config_the_caller_described() -> None:
    request = SimulationRequest(**SMALL)
    config = request.to_config()
    assert config.seed == 7
    assert config.num_dashers == 60
    assert config.arrival_rate_per_min == 12.0
    assert config.duration_minutes == 5.0
    assert config.strategy == "h3_greedy"
    # The city is not a free-form box: it must be exactly the preset's bounds.
    assert config.area_bounds == get_city("madison").bounds
    assert config.demand == "uniform"


def test_request_can_ask_for_clustered_demand() -> None:
    config = SimulationRequest(**SMALL, demand="clustered").to_config()
    assert config.demand == "clustered"
    assert config.scenario_id().endswith("-clustered")


@pytest.mark.parametrize("city", [c.id for c in CITY_PRESETS])
def test_every_city_preset_produces_a_runnable_config(city: str) -> None:
    config = SimulationRequest(city=city).to_config()
    assert config.area_bounds == get_city(city).bounds
    assert config.area_bounds.min_lat < config.area_bounds.max_lat


def test_default_city_is_madison() -> None:
    assert DEFAULT_CITY == "madison"
    assert SimulationRequest().city == "madison"


def test_api_summary_matches_running_the_engine_directly(
    client: TestClient, isolated_runs: Path
) -> None:
    """The strongest statement available: same config, same numbers, byte for byte.

    If the API ever grew its own notion of how to set a run up, this is where it shows.
    """
    response = client.post("/api/simulate", json=SMALL)
    assert response.status_code == 200
    bundle = response.json()

    direct = SimulationEngine.from_config(SimulationRequest(**SMALL).to_config()).run()
    assert direct.summary is not None
    assert bundle["summary"] == direct.summary.to_record()
    assert bundle["stats"] == direct.stats
    assert bundle["orders"] == direct.orders
    assert bundle["events"] == direct.events
    assert bundle["initial_dashers"] == direct.initial_dashers


def test_identical_requests_stay_deterministic(client: TestClient, isolated_runs: Path) -> None:
    first = client.post("/api/simulate", json=SMALL).json()
    second = client.post("/api/simulate", json=SMALL).json()
    for key in ("summary", "stats", "orders", "events", "initial_dashers"):
        assert first[key] == second[key], f"{key} differed between identical requests"


def test_tracing_does_not_change_the_simulation(client: TestClient, isolated_runs: Path) -> None:
    """The overlay may observe the search; it may not influence it."""
    plain = client.post("/api/simulate", json={**SMALL, "trace_geo": False}).json()
    traced = client.post("/api/simulate", json={**SMALL, "trace_geo": True}).json()
    assert traced["orders"] == plain["orders"]
    assert traced["events"] == plain["events"]
    assert traced["summary"] == plain["summary"]
    assert plain["geo_traces"] == []
    assert len(traced["geo_traces"]) > 0


def test_traces_describe_real_searches(client: TestClient, isolated_runs: Path) -> None:
    bundle = client.post("/api/simulate", json={**SMALL, "trace_geo": True}).json()
    assigned = {o["id"] for o in bundle["orders"] if o["dasher_id"]}
    chosen = {t["chosen"] for t in bundle["geo_traces"] if t["chosen"]}
    assert chosen <= {d["id"] for d in bundle["initial_dashers"]}
    assert assigned  # the scenario actually assigned something
    for trace in bundle["geo_traces"]:
        # The index re-sizes its cells as the idle fleet changes, so each search records
        # the resolution it ran at; the overlay draws from the trace's own cell.
        assert trace["resolution"] == h3.get_resolution(trace["cell"])
        assert trace["rings_searched"] >= 0
        assert trace["candidates_examined"] >= 0
        if trace["chosen"] is not None:
            assert trace["distance_m"] >= 0


# -- invalid configurations are refused, not clamped ---------------------------------------


@pytest.mark.parametrize(
    ("payload", "why"),
    [
        ({"num_dashers": -1}, "negative fleet"),
        ({"num_dashers": 10_001}, "above the size the viewer can serve"),
        ({"duration_minutes": 0}, "zero-length run"),
        ({"duration_minutes": -5}, "negative duration"),
        ({"duration_minutes": 10_000}, "above the duration cap"),
        ({"arrival_rate_per_min": -1}, "negative arrival rate"),
        ({"arrival_rate_per_min": 1e9}, "above the rate cap"),
        ({"seed": -1}, "negative seed"),
        ({"batch_window_seconds": -1}, "negative batch window"),
        ({"strategy": "not_a_strategy"}, "unknown strategy"),
        ({"nonsense_field": 1}, "unknown field"),
    ],
)
def test_invalid_configs_are_rejected(
    client: TestClient, payload: dict[str, Any], why: str
) -> None:
    response = client.post("/api/simulate", json={**SMALL, **payload})
    assert response.status_code == 422, f"should reject {why}: {payload}"


def test_unknown_city_is_rejected_as_a_bad_request(client: TestClient) -> None:
    """Naming a city that does not exist is a caller mistake, not a server fault."""
    response = client.post("/api/simulate", json={**SMALL, "city": "atlantis"})
    assert response.status_code == 422
    assert "atlantis" in response.text


@pytest.mark.parametrize(
    "field", ["duration_minutes", "arrival_rate_per_min", "batch_window_seconds"]
)
def test_infinite_values_are_rejected(client: TestClient, field: str) -> None:
    """Infinity passes a ``gt``/``ge`` bound and then hangs the run, so it must not get in.

    Sent as the bare JSON literal ``Infinity``, which is what a JavaScript client
    serialising ``Number.POSITIVE_INFINITY`` actually puts on the wire.
    """
    body = ", ".join(f'"{k}": {json.dumps(v)}' for k, v in SMALL.items() if k != field)
    response = client.post(
        "/api/simulate",
        content=f'{{{body}, "{field}": Infinity}}',
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 422, f"{field}=Infinity must be rejected, got {response.text}"


# -- comparison runs share one scenario ----------------------------------------------------


def test_comparison_configs_differ_only_in_strategy() -> None:
    """The property the whole comparison rests on."""
    request = ComparisonRequest(**SMALL, strategy_a="naive", strategy_b="batched")
    a = request.config_for("naive").model_dump()
    b = request.config_for("batched").model_dump()
    assert a.pop("strategy") == "naive"
    assert b.pop("strategy") == "batched"
    assert a == b


def test_comparison_runs_the_same_orders_through_both_strategies(
    client: TestClient, isolated_runs: Path
) -> None:
    response = client.post(
        "/api/compare", json={**SMALL, "strategy_a": "naive", "strategy_b": "h3_greedy"}
    )
    assert response.status_code == 200
    body = response.json()

    def arrivals(bundle: dict[str, Any]) -> list[tuple[str, float, list[float]]]:
        return [(o["id"], o["created_at"], o["pickup_location"]) for o in bundle["orders"]]

    # Same seed means the same demand: identical orders, at identical times and places.
    assert arrivals(body["a"]) == arrivals(body["b"])
    assert body["a"]["initial_dashers"] == body["b"]["initial_dashers"]
    assert "strategy" not in body["shared_scenario"]


def test_indexing_changes_cost_not_decisions(client: TestClient, isolated_runs: Path) -> None:
    """naive and h3_greedy must assign every order to the same dasher.

    This is the project's central indexing claim, asserted through the API surface a viewer
    actually reads: an index is an optimisation, never a policy change.
    """
    body = client.post(
        "/api/compare", json={**SMALL, "strategy_a": "naive", "strategy_b": "h3_greedy"}
    ).json()
    a, b = body["a"], body["b"]
    assert [o["dasher_id"] for o in a["orders"]] == [o["dasher_id"] for o in b["orders"]]
    assert a["summary"]["avg_delivery_distance"] == b["summary"]["avg_delivery_distance"]
    # ...at a fraction of the candidates examined.
    assert b["stats"]["candidates_scanned"] < a["stats"]["candidates_scanned"]


def test_comparison_rejects_one_strategy_against_itself(client: TestClient) -> None:
    response = client.post(
        "/api/compare", json={**SMALL, "strategy_a": "naive", "strategy_b": "naive"}
    )
    assert response.status_code == 422


# -- runs on disk --------------------------------------------------------------------------


def test_run_is_written_and_can_be_replayed_from_disk(
    client: TestClient, isolated_runs: Path
) -> None:
    fresh = client.post("/api/simulate", json={**SMALL, "trace_geo": True}).json()
    run_id = fresh["run_id"]

    listing = client.get("/api/runs").json()["runs"]
    assert [entry["run_id"] for entry in listing] == [run_id]
    assert listing[0]["city"] == "madison"
    assert listing[0]["strategy"] == "h3_greedy"

    reloaded = client.get(f"/api/runs/{run_id}").json()
    # Reading a run back off disk must reproduce what the run returned when it was made.
    for key in ("summary", "stats", "orders", "events", "initial_dashers", "geo_traces"):
        assert reloaded[key] == fresh[key], f"{key} did not survive the round trip"
    assert reloaded["city"]["id"] == "madison"


def test_missing_run_is_a_404(client: TestClient, isolated_runs: Path) -> None:
    assert client.get("/api/runs/no-such-run").status_code == 404
    assert client.get("/api/runs/no-such-run/summary").status_code == 404
    assert client.get("/api/runs/no-such-run/events").status_code == 404


def test_run_id_cannot_escape_the_runs_directory(client: TestClient, isolated_runs: Path) -> None:
    """A run id arrives from a URL, so it must not be usable to read elsewhere on disk."""
    for attempt in ("../../etc", "..%2f..%2fetc", "../benchmark"):
        assert client.get(f"/api/runs/{attempt}").status_code in (404, 422)


def test_listing_ignores_directories_that_are_not_runs(isolated_runs: Path) -> None:
    (isolated_runs / "benchmark").mkdir()
    (isolated_runs / "benchmark" / "results.json").write_text("{}")
    (isolated_runs / "half-written").mkdir()
    (isolated_runs / "half-written" / "config.json").write_text("{ broken")
    assert service.list_runs(isolated_runs) == []


def test_cli_written_runs_appear_in_the_listing(isolated_runs: Path) -> None:
    """The CLI and the web app write the same artifacts, so each can read the other's runs."""
    config = SimulationRequest(**SMALL).to_config()
    result = SimulationEngine.from_config(config).run()
    result.write(isolated_runs / "cli-made-run")

    (entry,) = service.list_runs(isolated_runs)
    assert entry["run_id"] == "cli-made-run"
    # No meta.json, so the city is recovered by matching the bounds back to a preset.
    assert entry["city"] == "madison"

    bundle = service.load_run("cli-made-run", isolated_runs)
    assert bundle["orders"] == result.orders
    assert bundle["events"] == result.events
    assert bundle["initial_dashers"] == result.initial_dashers


def test_wall_time_is_reported_but_never_in_the_deterministic_output(
    client: TestClient, isolated_runs: Path
) -> None:
    bundle = client.post("/api/simulate", json=SMALL).json()
    assert bundle["compute"]["wall_seconds"] >= 0
    # Machine-dependent timings must not have leaked into anything byte-compared.
    assert "wall_seconds" not in json.dumps(bundle["stats"])
    assert "wall_seconds" not in json.dumps(bundle["summary"])
    summary_on_disk = json.loads((isolated_runs / bundle["run_id"] / "summary.json").read_text())
    assert "wall_seconds" not in json.dumps(summary_on_disk)


# -- static endpoints ----------------------------------------------------------------------


def test_strategies_endpoint_lists_exactly_the_four_implemented(client: TestClient) -> None:
    names = [s["name"] for s in client.get("/api/strategies").json()["strategies"]]
    assert names == ["naive", "h3_greedy", "hungarian_batch", "batched"]


def test_presets_endpoint_describes_cities_and_loads(client: TestClient) -> None:
    body = client.get("/api/presets").json()
    assert body["default_city"] == "madison"
    assert [c["id"] for c in body["cities"]] == ["madison", "chicago", "san_francisco"]
    for city in body["cities"]:
        assert city["bounds"]["min_lat"] < city["bounds"]["max_lat"]
        assert city["bounds"]["min_lon"] < city["bounds"]["max_lon"]
        # The camera must sit inside the box it is meant to frame.
        assert city["bounds"]["min_lat"] <= city["center"]["lat"] <= city["bounds"]["max_lat"]
    assert [p["id"] for p in body["loads"]] == ["light", "loaded", "overloaded"]


def test_bundle_states_the_travel_model(client: TestClient, isolated_runs: Path) -> None:
    """A viewer drawing straight lines on a street map must be able to say why.

    ``kind`` deliberately shares its vocabulary with ``config.travel_model`` rather than
    being prose of its own, so the bundle cannot describe one model while having run another.
    """
    bundle = client.post("/api/simulate", json=SMALL).json()
    model = bundle["travel_model"]
    assert model["kind"] == "haversine"
    assert model["kind"] == bundle["config"]["travel_model"]
    assert model["speed_m_per_s"] == bundle["config"]["dasher_speed_ms"]
    assert model["speed_m_per_s"] > 0
    assert "no road network" in model["note"].lower()


def test_travel_model_and_speed_reach_the_engine(client: TestClient, isolated_runs: Path) -> None:
    """The request's travel settings must be the ones that actually ran."""
    slow = client.post("/api/simulate", json={**SMALL, "dasher_speed_ms": 4.0}).json()
    assert slow["config"]["dasher_speed_ms"] == 4.0
    assert slow["travel_model"]["speed_m_per_s"] == 4.0

    fast = client.post("/api/simulate", json={**SMALL, "dasher_speed_ms": 12.0}).json()
    # Same seed, same orders; a slower fleet simply finishes fewer of them.
    assert slow["summary"]["total_orders"] == fast["summary"]["total_orders"]
    assert slow["stats"]["delivery_count"] < fast["stats"]["delivery_count"]


def test_bad_travel_settings_are_rejected(client: TestClient) -> None:
    for payload in (
        {"travel_model": "osrm"},
        {"dasher_speed_ms": 0},
        {"dasher_speed_ms": -1},
        {"dasher_speed_ms": 1e9},
    ):
        response = client.post("/api/simulate", json={**SMALL, **payload})
        assert response.status_code == 422, payload


def test_benchmarks_endpoint_reads_artifacts_without_recomputing(client: TestClient) -> None:
    body = client.get("/api/benchmarks").json()
    assert body["source"]["command"] == "python scripts/run_benchmark.py"
    if body["available"] and body["report_markdown"]:
        assert "benchmark" in body["report_markdown"].lower()


# -- the built UI is served from the same process ----------------------------------------


def test_web_ui_is_mounted_only_when_a_build_exists(tmp_path: Path) -> None:
    from fastapi import FastAPI

    from dispatch_sim.api.app import mount_web_ui

    bare = FastAPI()
    assert mount_web_ui(bare, dist=tmp_path / "missing") is False
    assert TestClient(bare).get("/").status_code == 404

    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<title>dispatch-lab</title>")
    built = FastAPI()

    @built.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    assert mount_web_ui(built, dist=dist) is True
    served = TestClient(built)
    assert served.get("/").text == "<title>dispatch-lab</title>"
    # API routes registered before the mount still win over the static files.
    assert served.get("/api/health").json() == {"status": "ok"}


# -- road mode over HTTP --------------------------------------------------------------------


def _road_graph_built() -> bool:
    from dispatch_sim.geo.road import RoadGraph

    return "madison" in RoadGraph.available()


@pytest.mark.skipif(not _road_graph_built(), reason="madison road graph not built")
def test_road_mode_runs_and_returns_route_geometry(client: TestClient, isolated_runs: Path) -> None:
    payload = {**SMALL, "travel_model": "road", "world": "road", "city": "madison"}
    bundle = client.post("/api/simulate", json=payload).json()

    assert bundle["config"]["travel_model"] == "road"
    assert bundle["config"]["world"] == "road"
    assert bundle["travel_model"]["kind"] == "road"
    assert "OpenStreetMap" in bundle["travel_model"]["note"]
    assert bundle["route_legs"], "road mode must ship the polylines it drove"

    leg = bundle["route_legs"][0]
    assert set(leg) >= {
        "dasher_id",
        "order_id",
        "kind",
        "start_time",
        "end_time",
        "distance_m",
        "polyline",
    }
    assert leg["end_time"] > leg["start_time"]
    assert leg["distance_m"] > 0


@pytest.mark.skipif(not _road_graph_built(), reason="madison road graph not built")
def test_road_geometry_survives_a_round_trip_through_disk(
    client: TestClient, isolated_runs: Path
) -> None:
    payload = {**SMALL, "travel_model": "road", "world": "road", "city": "madison"}
    live = client.post("/api/simulate", json=payload).json()
    reloaded = client.get(f"/api/runs/{live['run_id']}").json()
    assert reloaded["route_legs"] == live["route_legs"]


def test_straight_line_runs_carry_no_route_geometry(
    client: TestClient, isolated_runs: Path
) -> None:
    """The viewer derives straight legs from the stops; shipping them again would be payload
    with nothing in it."""
    bundle = client.post("/api/simulate", json=SMALL).json()
    assert bundle["route_legs"] == []


def test_road_mode_without_a_built_graph_is_a_422(client: TestClient) -> None:
    response = client.post(
        "/api/simulate", json={**SMALL, "travel_model": "road", "city": "chicago"}
    )
    assert response.status_code == 422
    assert "build_road_graph" in response.text
