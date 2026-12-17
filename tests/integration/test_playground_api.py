"""The navigation playground's endpoints, on Madison, under both publication modes.

Every route is checked against an independent reference: the forecast's against driving its
arcs through the simulated day (perfect foresight, so exact) and against every other route
it is compared with (none may arrive sooner); the live and free-flow ones against a separate
graph re-weighted to the version they report.
"""

from __future__ import annotations

import gzip
import itertools
import threading
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dispatch_sim.api import playground
from dispatch_sim.api.app import app
from dispatch_sim.geo.road import RoadGraph, native, turns
from dispatch_sim.geo.road.graph import CLOSED
from dispatch_sim.traffic.schedule import reverse_arcs

pytestmark = pytest.mark.skipif(not native.available(), reason="needs the native core")

CITY = "/api/playground/madison"


@pytest.fixture(params=["snapshot", "lock"])
def client(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("DISPATCH_ROUTING_MODE", request.param)
    playground.reset()
    yield TestClient(app)
    playground.reset()


@pytest.fixture(scope="module")
def reference() -> RoadGraph:
    return RoadGraph.for_city("madison", metric="time")


def _pairs(k: int, seed: int) -> list[tuple[int, int]]:
    n = len(RoadGraph.for_city("madison"))
    rng = np.random.default_rng(seed)
    out: list[tuple[int, int]] = []
    while len(out) < k:
        s, t = (int(v) for v in rng.integers(0, n, 2))
        if s != t:
            out.append((s, t))
    return out


def _static_cost(graph: RoadGraph, epoch: int, closed: np.ndarray, s: int, t: int) -> float:
    p = playground.playground("madison")
    weights = p.reality.times[epoch].copy() if epoch >= 0 else p.free_flow.copy()
    weights[closed] = CLOSED
    graph.set_weights(weights)
    cost, _ = graph.route_edges(s, t)
    return float(cost)


def _assert_path(graph: RoadGraph, route: dict[str, Any], s: int, t: int) -> None:
    arcs = np.array(route["arcs"], dtype=np.int64)
    tails, heads = graph.arc_tails()[arcs], graph.arc_heads()[arcs]
    assert tails[0] == s and heads[-1] == t
    assert np.array_equal(tails[1:], heads[:-1])
    line = np.array(route["line"]).reshape(-1, 2)
    assert len(route["ends"]) == len(arcs) and route["ends"][-1] == len(line) - 1
    assert line[0] == pytest.approx([graph.lon[s], graph.lat[s]], abs=1e-5)
    assert line[-1] == pytest.approx([graph.lon[t], graph.lat[t]], abs=1e-5)
    assert route["km"] == pytest.approx(graph.lengths_cm[arcs].sum() / 1e5)


def _assert_times(p: playground.Playground, r: dict[str, Any]) -> None:
    """``times[i]``: when the route's ``i``-th arc is left, driving the day from departure."""
    arcs, times = np.array(r["route"]["arcs"]), np.array(r["route"]["times"])
    t, expected = round(r["depart_s"] * 100), []
    for arc in arcs.tolist():
        t = p.reality.exit(t, arc)
        expected.append(t / 100)
    assert times == pytest.approx(expected, abs=0.006)
    assert times[-1] == pytest.approx(r["arrive_s"], abs=0.006)


def test_overview_and_status(client: TestClient) -> None:
    body = client.get("/api/playground").json()
    assert "madison" in [c["id"] for c in body["cities"]]
    assert body["window"] == {"start_hour": 15.0, "hours": 5.0}
    status = client.get(CITY).json()
    assert status["junctions"] == 6491 and status["turn_restrictions"] > 0
    assert status["mode"] in ("snapshot", "lock") and status["closures"] == []
    assert [e["id"] for e in status["examples"]] == ["rush", "deadline", "closure"]
    graph = RoadGraph.for_city("madison")
    for e in status["examples"]:
        assert e["source_at"] == [float(graph.lat[e["source"]]), float(graph.lon[e["source"]])]
    assert client.get("/api/playground/atlantis").status_code == 404


def test_leave_at_routes_against_references(client: TestClient, reference: RoadGraph) -> None:
    p = playground.playground("madison")
    none = np.zeros(len(p.free_flow), dtype=bool)
    for (s, t), depart in zip(_pairs(12, 1), np.linspace(0, 5 * 3600, 12), strict=True):
        body = client.get(f"{CITY}/trip", params={"source": s, "target": t, "depart_s": depart})
        assert body.status_code == 200, body.text
        trip = body.json()
        f = trip["forecast"]
        _assert_path(reference, f["route"], s, t)
        for name in ("forecast", "live", "free"):
            _assert_times(p, trip[name])
        driven = p.reality.arrival(np.array(f["route"]["arcs"]), round(depart * 100)) / 100
        assert f["arrive_s"] == pytest.approx(driven, abs=1e-9)
        epoch = p.day.epoch_at(depart)
        for name, at in (("live", epoch), ("free", -1)):
            r = trip[name]
            _assert_path(reference, r["route"], s, t)
            assert r["seconds"] == pytest.approx(_static_cost(reference, at, none, s, t))
            assert r["predicted_arrive_s"] == pytest.approx(depart + r["seconds"])
            real = p.reality.arrival(np.array(r["route"]["arcs"]), round(depart * 100)) / 100
            assert r["arrive_s"] == pytest.approx(real)
            assert f["arrive_s"] <= r["arrive_s"] + 1e-9  # nothing beats the forecast's route
        assert trip["live"]["traffic_at_s"] == p.day.starts[epoch]
        assert trip["service"]["versions"]["live"] >= trip["live"]["version"]
        meaning = p.meaning("live", trip["live"]["version"])
        assert meaning is not None and meaning.epoch == epoch


def test_arrive_by_is_the_latest_departure_that_makes_it(client: TestClient) -> None:
    p = playground.playground("madison")
    for s, t in _pairs(8, 2):
        deadline = 3 * 3600.0
        trip = client.get(
            f"{CITY}/trip", params={"source": s, "target": t, "arrive_by_s": deadline}
        )
        f = trip.json()["forecast"]
        arcs = np.array(f["route"]["arcs"])
        depart_cs = round(f["depart_s"] * 100)
        assert p.reality.arrival(arcs, depart_cs) <= deadline * 100
        # A centisecond later, even the best route misses it.
        later = client.get(
            f"{CITY}/trip", params={"source": s, "target": t, "depart_s": depart_cs / 100 + 0.01}
        )
        assert later.json()["forecast"]["arrive_s"] > deadline
        for name in ("live", "free"):
            r = trip.json()[name]
            assert r["predicted_arrive_s"] == pytest.approx(deadline)
            assert r["depart_s"] == pytest.approx(deadline - r["seconds"])


def test_profile_is_fifo_and_matches_single_trips(client: TestClient) -> None:
    s, t = _pairs(1, 3)[0]
    body = client.get(f"{CITY}/profile", params={"source": s, "target": t}).json()
    points = body["points"]
    assert len(points) == 31 and body["queries"] == 31 and body["threads"] == 4
    arrivals = [q["depart_s"] + q["duration_s"] for q in points]
    # Leave later, arrive no sooner.
    assert all(a <= b + 1e-9 for a, b in itertools.pairwise(arrivals))
    for q in points[::6]:
        trip = client.get(
            f"{CITY}/trip", params={"source": s, "target": t, "depart_s": q["depart_s"]}
        )
        assert trip.json()["forecast"]["arrive_s"] == pytest.approx(q["depart_s"] + q["duration_s"])


def test_closing_a_road_reroutes_every_service(client: TestClient, reference: RoadGraph) -> None:
    p = playground.playground("madison")
    s, t = _pairs(1, 4)[0]
    params = {"source": s, "target": t, "depart_s": 9000.0}
    before = client.get(f"{CITY}/trip", params=params).json()
    versions = client.get(CITY).json()["versions"]
    # A road both the forecast's and the live route take, so reopening it shows in both.
    shared = set(before["forecast"]["route"]["arcs"]) & set(before["live"]["route"]["arcs"])
    road = sorted(shared)[len(shared) // 2]
    reply = client.post(f"{CITY}/closures", json={"close": [road]})
    assert reply.status_code == 200, reply.text
    body = reply.json()
    both = set(np.union1d([road], reverse_arcs(reference, np.array([road]))).tolist())
    assert {a for c in body["closures"] for a in c["arcs"]} == both
    assert body["versions"]["forecast"] == versions["forecast"] + 1
    assert body["versions"]["free"] == versions["free"] + 1
    assert body["last"]["closure"]["full"] is False  # a partial update, not a re-customization
    after = client.get(f"{CITY}/trip", params=params).json()
    closed = np.zeros(len(p.free_flow), dtype=bool)
    closed[list(both)] = True
    for name in ("forecast", "live", "free"):
        assert not both & set(after[name]["route"]["arcs"]), name
    assert after["forecast"]["arrive_s"] >= before["forecast"]["arrive_s"]
    assert after["forecast"]["closures"] == len(both)
    epoch = p.day.epoch_at(9000.0)
    assert after["live"]["seconds"] == pytest.approx(_static_cost(reference, epoch, closed, s, t))
    assert after["free"]["seconds"] == pytest.approx(_static_cost(reference, -1, closed, s, t))
    # Reopening everything restores the original answers.
    assert client.delete(f"{CITY}/closures").json()["closures"] == []
    again = client.get(f"{CITY}/trip", params=params).json()
    for name in ("forecast", "live", "free"):
        assert again[name]["arrive_s"] == pytest.approx(before[name]["arrive_s"])
        assert again[name]["route"]["arcs"] == before[name]["route"]["arcs"]
    for name in ("live", "free"):
        assert again[name]["seconds"] == pytest.approx(before[name]["seconds"])


def test_a_route_from_traffic_published_meanwhile_is_asked_again(
    client: TestClient, reference: RoadGraph, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another request moves the traffic in force between this one publishing its epoch and
    querying: the answer it gets is from the wrong epoch, and must not be returned."""
    p = playground.playground("madison")
    s, t = _pairs(1, 6)[0]
    route = p.live.route
    raced: list[bool] = []

    def racing(source: int, target: int, arrived_by: int | None = None) -> object:
        if not raced:
            raced.append(True)
            p.set_epoch(29)  # traffic at 19:50, published by "someone else"
        return route(source, target, arrived_by)

    monkeypatch.setattr(p.live, "route", racing)
    trip = p.trip(s, t, 0.0, None)
    none = np.zeros(len(p.free_flow), dtype=bool)
    assert raced and trip["live"]["traffic_at_s"] == 0.0
    assert trip["live"]["seconds"] == pytest.approx(_static_cost(reference, 0, none, s, t))
    assert trip["live"]["seconds"] != pytest.approx(_static_cost(reference, 29, none, s, t))


def _cut_off(graph: RoadGraph, closed: np.ndarray) -> np.ndarray:
    """Junctions with a road still open that some route can no longer start or end at."""
    routing = graph.routing
    open_arcs = (routing.origin < 0) | ~np.isin(routing.origin, closed)
    lost = turns.stranded(routing, open_arcs)
    shut = np.isin(np.arange(len(graph.arc_heads())), closed)
    tails, heads = graph.arc_tails(), graph.arc_heads()
    has_open = np.zeros(len(graph), dtype=bool)
    has_open[tails[~shut]] = True
    has_open[heads[~shut]] = True
    out: np.ndarray = lost[has_open[lost]]
    return out


def test_a_closure_takes_in_the_road_it_would_cut_off(
    client: TestClient, reference: RoadGraph, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Closing one arc of a one-way chain strands the chain behind it: the closure grows to
    the whole chain, so every junction still open can reach every other."""
    offsets = reference.arc_offsets()
    chains = [
        int(offsets[j])
        for j in np.flatnonzero(np.diff(offsets) == 1)[:200].tolist()
        if len(_cut_off(reference, np.array([offsets[j]])))
    ]
    assert chains
    reply = client.post(f"{CITY}/closures", json={"close": chains[:1]})
    assert reply.status_code == 200, reply.text
    closed = np.array([a for road in reply.json()["closures"] for a in road["arcs"]])
    assert chains[0] in closed and len(closed) > 1
    assert not len(_cut_off(reference, closed))
    assert client.delete(f"{CITY}/closures").json()["closures"] == []

    monkeypatch.setattr(playground, "MAX_GROWTH", 0)
    reply = client.post(f"{CITY}/closures", json={"close": chains[:1]})
    assert reply.status_code == 409
    assert client.get(CITY).json()["closures"] == []
    assert client.post(f"{CITY}/closures", json={"close": [10**9]}).status_code == 422


def test_answers_name_the_version_they_came_from_under_concurrent_writes(
    client: TestClient, reference: RoadGraph
) -> None:
    """Trips in four threads at different departure epochs, while closures come and go:
    every live answer must equal the reference for the epoch and closures it reports."""
    p = playground.playground("madison")
    s, t = _pairs(1, 5)[0]
    first = client.get(f"{CITY}/trip", params={"source": s, "target": t, "depart_s": 0.0}).json()
    road = first["live"]["route"]["arcs"][len(first["live"]["route"]["arcs"]) // 2]
    both = np.union1d([road], reverse_arcs(reference, np.array([road])))
    states = {0: np.zeros(len(p.free_flow), dtype=bool)}
    states[len(both)] = states[0].copy()
    states[len(both)][both] = True
    seen: list[tuple[int, int, float]] = []
    errors: list[BaseException] = []
    stop = threading.Event()

    def reader(k: int) -> None:
        try:
            i = 0
            while not stop.is_set():
                depart = float((k * 7 + i) % 30) * 600
                i += 1
                trip = p.trip(s, t, depart, None)
                live = trip["live"]
                seen.append((p.day.epoch_at(depart), live["closures"], live["seconds"]))
                assert live["traffic_at_s"] == p.day.starts[p.day.epoch_at(depart)]
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=reader, args=(k,)) for k in range(4)]
    for th in threads:
        th.start()
    for _ in range(10):
        p.change_closures(both, np.empty(0, dtype=np.int64))
        p.change_closures(np.empty(0, dtype=np.int64), both)
    stop.set()
    for th in threads:
        th.join()
    assert not errors, errors[0]
    assert len(seen) > 40
    assert {c for _, c, _ in seen} <= set(states)
    for epoch, closures, seconds in set(seen):
        want = _static_cost(reference, epoch, states[closures], s, t)
        assert seconds == pytest.approx(want), (epoch, closures)


def test_rerouting_a_car_part_way_along(client: TestClient, reference: RoadGraph) -> None:
    """From the head of the arc the car is on, as it leaves it, turning only where that arc
    allows: the forecast keeps its own plan (it already knew the traffic); live traffic plans
    on the traffic in force by then."""
    p = playground.playground("madison")
    none = np.zeros(len(p.free_flow), dtype=bool)
    for s, t in _pairs(6, 5):
        trip = client.get(f"{CITY}/trip", params={"source": s, "target": t, "depart_s": 7200})
        f = trip.json()["forecast"]
        k = len(f["route"]["arcs"]) // 2
        via, at = f["route"]["arcs"][k], f["route"]["times"][k]
        if int(reference.arc_heads()[via]) == t:
            continue
        query = {"via": via, "at_s": at, "target": t}
        again = client.get(f"{CITY}/reroute", params={**query, "planner": "forecast"}).json()
        assert again["arrive_s"] == pytest.approx(f["arrive_s"], abs=0.01)
        _assert_path(reference, again["route"], int(reference.arc_heads()[via]), t)
        _assert_times(p, again)
        live = client.get(f"{CITY}/reroute", params={**query, "planner": "live"}).json()
        epoch = p.day.epoch_at(at)
        assert live["traffic_at_s"] == p.day.starts[epoch]
        assert p.meaning("live", live["version"]).epoch == epoch  # type: ignore[union-attr]
        weights = p.reality.times[epoch].copy()
        weights[none] = CLOSED
        reference.set_weights(weights)
        cost, _ = reference.route_edges(int(reference.arc_heads()[via]), t, arrived_by=via)
        assert live["seconds"] == pytest.approx(cost)
        assert live["predicted_arrive_s"] == pytest.approx(at + cost)
        _assert_times(p, live)
        assert again["arrive_s"] <= live["arrive_s"] + 1e-9
    bad = client.get(f"{CITY}/reroute", params={"via": -1, "at_s": 0, "target": 1})
    assert bad.status_code == 422
    planner = client.get(
        f"{CITY}/reroute", params={"via": 0, "at_s": 0, "target": 1, "planner": "x"}
    )
    assert planner.status_code == 422


def test_the_closure_scenario_reroutes_the_car(client: TestClient) -> None:
    """The scenario's stretch is ahead of the car when it closes, closing it strands nobody,
    and the car's new route from where it is avoids it."""
    p = playground.playground("madison")
    e = {x["id"]: x for x in client.get(CITY).json()["examples"]}["closure"]
    trip = client.get(
        f"{CITY}/trip",
        params={"source": e["source"], "target": e["target"], "depart_s": e["depart_s"]},
    ).json()
    route = trip["forecast"]["route"]
    closure = e["closure"]
    k = int(np.searchsorted(route["times"], closure["at_s"]))  # the arc the car is on
    ahead = route["arcs"][k + 1 :]
    assert set(closure["arcs"]) <= set(ahead)
    reply = client.post(f"{CITY}/closures", json={"close": closure["arcs"]})
    assert reply.status_code == 200, reply.text
    services = {h["service"] for h in reply.json()["history"][-3:]}
    assert services == {"live", "free", "forecast"}
    again = client.get(
        f"{CITY}/reroute",
        params={"via": route["arcs"][k], "at_s": route["times"][k], "target": e["target"]},
    ).json()
    assert not set(again["route"]["arcs"]) & set(p.closed.nonzero()[0].tolist())
    assert again["closures"] == int(p.closed.sum())
    assert again["arrive_s"] >= trip["forecast"]["arrive_s"] - 1e-9
    client.delete(f"{CITY}/closures")


def test_traffic_layer(client: TestClient) -> None:
    raw = client.get(f"{CITY}/layer", headers={"accept-encoding": "gzip"})
    assert raw.status_code == 200
    body = raw.json()
    p = playground.playground("madison")
    assert body["epochs"] == p.day.epochs == 30 and body["epoch_s"] == 600
    assert body["roads"] == len(body["arcs"]) == len(body["line"]) == len(body["slow"])
    assert body["classes"] == ["local", "collector", "arterial", "highway"]
    covered = sorted(a for arcs in body["arcs"] for a in arcs)
    assert covered == list(range(len(p.free_flow)))  # every arc drawn once, on Madison
    slow = np.array(body["slow"])
    assert slow.shape == (body["roads"], 30) and slow.min() >= 100
    assert slow.max() > 200  # incidents show
    plain = client.get(f"{CITY}/layer", headers={"accept-encoding": "identity"})
    assert plain.json() == body
    assert gzip.decompress(p.layer_gz) == plain.content


def test_snap_and_validation(client: TestClient, reference: RoadGraph) -> None:
    j = 1234
    body = client.get(
        f"{CITY}/snap", params={"lat": float(reference.lat[j]), "lon": float(reference.lon[j])}
    ).json()
    assert (body["lat"], body["lon"]) == (float(reference.lat[j]), float(reference.lon[j]))
    for params in (
        {"source": 1, "target": 2},
        {"source": 1, "target": 2, "depart_s": 0, "arrive_by_s": 100},
        {"source": 1, "target": 1, "depart_s": 0},
        {"source": -1, "target": 2, "depart_s": 0},
        {"source": 1, "target": 2, "depart_s": 6 * 3600},
    ):
        assert client.get(f"{CITY}/trip", params=params).status_code == 422, params


def test_contention_experiment_checks_every_answer(client: TestClient) -> None:
    body = client.post(f"{CITY}/contention", json={"seconds": 0.2, "interval_ms": 20}).json()
    assert body["bin_ms"] == 10 and set(body["modes"]) == {"lock", "snapshot"}
    for mode, run in body["modes"].items():
        assert run["checked"] == sum(run["count"]) > 0, mode
        assert len(run["writes"]) >= 2 and run["versions"] >= 2
        assert len(run["worst_us"]) == len(run["count"]) == 20
        assert run["max_us"] == pytest.approx(max(run["worst_us"]), abs=0.1)
    assert body["modes"]["snapshot"]["memory_mb"] > body["modes"]["lock"]["memory_mb"]


@pytest.mark.skipif(
    "chicago_metro" not in playground.cities(), reason="the metro graph is built, not shipped"
)
def test_readme_quotes_the_metro_example() -> None:
    from pathlib import Path

    playground.reset()
    try:
        p = playground.playground("chicago_metro")
        e = p.examples[0]
        trip = p.trip(e["source"], e["target"], e["depart_s"], None)
    finally:
        playground.reset()
    live = trip["live"]
    later = (live["arrive_s"] - trip["forecast"]["arrive_s"]) / 60
    optimistic = (live["arrive_s"] - live["predicted_arrive_s"]) / 60
    readme = " ".join(Path("README.md").read_text().split())
    assert (
        f"planning on live traffic arrives {later:.1f} minutes later and its ETA is "
        f"{optimistic:.1f} minutes optimistic" in readme
    )
