"""The routing endpoints answer what the routers answer, for the version they report.

Madison, with its turn restrictions. The concurrent test calls the endpoint functions from
threads directly (FastAPI would run them on its thread pool the same way) while traffic
epochs are published; ``docs/routing_concurrency.md`` measures the same over real HTTP.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dispatch_sim.api import routing
from dispatch_sim.api.app import app
from dispatch_sim.geo.road import RoadGraph, native
from dispatch_sim.geo.road.graph import UnreachableError
from dispatch_sim.traffic import synthetic_schedule, td

pytestmark = [
    pytest.mark.skipif(not native.available(), reason="needs the native routing core"),
    pytest.mark.skipif("madison" not in RoadGraph.available(), reason="no graph"),
]


@pytest.fixture(params=["snapshot", "lock"])
def client(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("DISPATCH_ROUTING_CITY", "madison")
    monkeypatch.setenv("DISPATCH_ROUTING_MODE", request.param)
    routing.reset()
    yield TestClient(app)
    routing.reset()


@pytest.fixture(scope="module")
def reference() -> RoadGraph:
    return RoadGraph.for_city("madison", metric="time", router="scipy")


def _pairs(k: int, seed: int) -> list[tuple[int, int]]:
    rng = np.random.default_rng(seed)
    n = len(RoadGraph.for_city("madison", metric="time"))
    return [(int(a), int(b)) for a, b in rng.integers(0, n, (k, 2))]


def test_status_names_the_service(client: TestClient) -> None:
    body = client.get("/api/routing").json()
    assert body["city"] == "madison"
    assert body["mode"] in ("snapshot", "lock")
    assert (body["version"], body["forecast_version"]) == (1, 2)


def test_fastest_routes_match_an_independent_router(
    client: TestClient, reference: RoadGraph
) -> None:
    graph = RoadGraph.for_city("madison", metric="time")
    for s, t in _pairs(15, seed=1):
        r = client.get("/api/routing/route", params={"source": s, "target": t})
        try:
            want, _ = reference.route_edges(s, t)
        except UnreachableError:
            assert r.status_code == 404
            continue
        body = r.json()
        assert body["kind"] == "fastest" and body["version"] == 1
        assert body["seconds"] == pytest.approx(want, abs=1e-9)
        path = body["path"]
        assert len(path) == body["roads"] + 1
        assert path[0] == pytest.approx([graph.lat[s], graph.lon[s]], abs=1e-6)
        assert path[-1] == pytest.approx([graph.lat[t], graph.lon[t]], abs=1e-6)


def test_leave_at_and_arrive_by_follow_the_forecast(client: TestClient) -> None:
    graph = RoadGraph.for_city("madison", metric="time")
    day = synthetic_schedule(
        graph, seed=routing.FORECAST_SEED, duration_s=routing.FORECAST_HOURS * 3600
    )
    router = td.Router(graph)
    router.use(td.oracle(day, np.asarray(graph.free_flow), 0.0))
    for s, t in _pairs(10, seed=2):
        if s == t:
            continue
        leave = client.get("/api/routing/route", params={"source": s, "target": t, "depart_s": 900})
        try:
            want, _ = router.route(s, t, 900 * 100)
        except UnreachableError:
            assert leave.status_code == 404
            continue
        body = leave.json()
        assert body["kind"] == "leave_at" and body["version"] == 2
        assert body["arrive_s"] == want / 100
        back = client.get(
            "/api/routing/route",
            params={"source": s, "target": t, "arrive_by_s": body["arrive_s"], "geometry": False},
        ).json()
        assert back["kind"] == "arrive_by" and "path" not in back
        # Leaving at 900 s makes the deadline, so the latest departure is no earlier.
        assert back["depart_s"] >= 900
        assert (
            back["depart_s"]
            == router.latest_departure(s, t, round(body["arrive_s"] * 100))[0] / 100
        )


def test_closing_a_road_reroutes_and_reopening_restores(client: TestClient) -> None:
    s, t = next((s, t) for s, t in _pairs(50, seed=3) if s != t)
    before = client.get("/api/routing/route", params={"source": s, "target": t}).json()
    graph = RoadGraph.for_city("madison", metric="time")
    # Close the first road of the route: the new one avoids it and costs no less.
    first = int(graph.arc_offsets()[s])
    path = before["path"]
    candidates = [
        a
        for a in range(first, int(graph.arc_offsets()[s + 1]))
        if [graph.lat[graph.arc_heads()[a]], graph.lon[graph.arc_heads()[a]]]
        == pytest.approx(path[1], abs=1e-6)
    ]
    assert candidates
    closed = client.post("/api/routing/traffic", json={"close": candidates}).json()
    assert closed["version"] == 2 and closed["freshness_ms"] >= 0
    detour = client.get("/api/routing/route", params={"source": s, "target": t})
    if detour.status_code == 200:
        body = detour.json()
        assert body["version"] == 2
        assert body["seconds"] >= before["seconds"]
        assert body["path"][1] != pytest.approx(path[1], abs=1e-6) or body["roads"] == 0
    else:
        assert detour.status_code == 404
    client.post("/api/routing/traffic", json={"reopen": candidates})
    again = client.get("/api/routing/route", params={"source": s, "target": t}).json()
    assert (again["seconds"], again["version"]) == (before["seconds"], 3)


def test_an_epoch_replaces_every_weight(client: TestClient, reference: RoadGraph) -> None:
    report = client.post("/api/routing/traffic", json={"epoch_seed": 4}).json()
    assert report["version"] == 2 and report["full_customization"]
    graph = RoadGraph.for_city("madison", metric="time", router="scipy")
    schedule = synthetic_schedule(graph, seed=4, duration_s=1200, closures_per_hour=20)
    graph.set_weights(schedule.weights(1, np.asarray(graph.free_flow)))
    for s, t in _pairs(10, seed=4):
        r = client.get("/api/routing/route", params={"source": s, "target": t, "geometry": False})
        try:
            want, _ = graph.route_edges(s, t)
        except UnreachableError:
            assert r.status_code == 404
            continue
        assert r.json()["seconds"] == pytest.approx(want, abs=1e-9)


@pytest.mark.parametrize(
    ("params", "body"),
    [
        ({"source": -1, "target": 0}, None),
        ({"source": 0, "target": 10**9}, None),
        ({"source": 0, "target": 1, "depart_s": 1, "arrive_by_s": 2}, None),
        ({"source": 0, "target": 1, "depart_s": -1}, None),
        (None, {}),
        (None, {"close": [10**9]}),
        (None, {"close": [1], "epoch_seed": 3}),
    ],
)
def test_bad_requests_are_refused(
    client: TestClient, params: dict[str, int] | None, body: dict[str, object] | None
) -> None:
    if params is not None:
        r = client.get("/api/routing/route", params=params)
    else:
        r = client.post("/api/routing/traffic", json=body)
    assert r.status_code == 422, r.text


def test_concurrent_requests_answer_for_the_version_they_report(
    client: TestClient, reference: RoadGraph
) -> None:
    """Request threads while epochs alternate between two seeds: every answer must be the
    cost under its version's epoch, never a mixture."""
    client.get("/api/routing")  # build the service
    pairs = [(s, t) for s, t in _pairs(40, seed=5) if s != t]
    graphs = {}
    for seed in (6, 7):
        g = RoadGraph.for_city("madison", metric="time", router="scipy")
        schedule = synthetic_schedule(g, seed=seed, duration_s=1200, closures_per_hour=20)
        g.set_weights(schedule.weights(1, np.asarray(g.free_flow)))
        graphs[seed] = g

    def cost(g: RoadGraph, s: int, t: int) -> float | None:
        try:
            return g.route_edges(s, t)[0]
        except UnreachableError:
            return None

    want = {seed: {p: cost(g, *p) for p in pairs} for seed, g in graphs.items()}
    want[0] = {p: cost(reference, *p) for p in pairs}
    seed_of = {1: 0}
    seen: list[tuple[tuple[int, int], float | None, int]] = []
    stop = threading.Event()

    def reader() -> None:
        while not stop.is_set():
            for s, t in pairs:
                try:
                    body = routing.route(s, t, depart_s=None, arrive_by_s=None, geometry=False)
                    seen.append(((s, t), body["seconds"], body["version"]))
                except Exception as exc:  # 404: no route under that version
                    assert getattr(exc, "status_code", None) == 404
                    seen.append(((s, t), None, -1))

    threads = [threading.Thread(target=reader) for _ in range(4)]
    for th in threads:
        th.start()
    for k in range(8):
        seed = (6, 7)[k % 2]
        report = routing.traffic(routing.TrafficUpdate(epoch_seed=seed))
        seed_of[report["version"]] = seed
    stop.set()
    for th in threads:
        th.join()
    versions = {v for _, _, v in seen if v > 0}
    assert len(versions) > 2, "the requests never raced the writes"
    for p, got, v in seen:
        if v > 0:
            assert got == pytest.approx(want[seed_of[v]][p], abs=1e-9), (p, v)
