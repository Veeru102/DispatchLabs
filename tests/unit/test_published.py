"""The routing benchmarks' headline figures, read from the committed reports."""

from __future__ import annotations

import pytest

from dispatch_sim.api import published


def test_cells_parse() -> None:
    assert published.number("**444,000\u00d7**") == 444_000
    assert published.number("128 k") == 128_000
    assert published.number("\u22122,296.5 s") == -2296.5
    assert published.micros("20 ms") == 20_000
    assert published.micros("0.007 ms (partial)") == pytest.approx(7)
    assert published.micros("41.9 us / 57.5 us") == pytest.approx(41.9)
    assert published.micros("3.0 s") == 3e6
    with pytest.raises(ValueError):
        published.micros("—")


def test_the_committed_reports_hold_every_figure_the_ui_shows() -> None:
    body = published.routing()
    q = body["queries"]
    assert q["generated"] and q["machine"].startswith("Apple")
    assert [g["graph"] for g in q["graphs"]] == ["madison", "chicago_metro", "il_in_wi"]
    for g in q["graphs"]:
        scipy, dijkstra, ours, routingkit = (e["p50_us"] for e in g["engines"])
        assert scipy > dijkstra > ours and ours < 2 * routingkit
        assert g["speedup"] == pytest.approx(scipy / ours, rel=0.05)
    graphs = body["updates"]["graphs"]
    assert [g["graph"] for g in graphs] == ["Chicago metro", "Illinois + Indiana + Wisconsin"]
    for g in graphs:
        first, *_, epoch = g["changes"]
        assert first["partial"] and not epoch["partial"]
        assert first["ours_us"] < epoch["ours_us"] < epoch["rebuild_us"]
    sets = body["forecasts"]["datasets"]
    assert [d["real"] for d in sets] == [False, True]
    for d in sets:
        names = [x["planner"] for x in d["planners"]]
        assert names[0] == "free flow" and names[-1].startswith("oracle")
        assert d["planners"][-1]["eta_error_s"] == 0
    c = body["concurrency"]
    assert c["scaling"][0]["readers"] == 1
    saturated = {
        w["mode"]: w
        for w in c["writes"]
        if w["writes"] == "traffic epochs back to back" and w["readers"] == 4
    }
    assert saturated["snapshot"]["qps"] > 100 * saturated["lock"]["qps"]
    assert saturated["snapshot"]["max_us"] < saturated["lock"]["max_us"]


def test_a_missing_report_is_a_404(monkeypatch: pytest.MonkeyPatch, tmp_path: object) -> None:
    from fastapi import HTTPException

    monkeypatch.setattr(published, "DOCS_DIR", tmp_path)
    with pytest.raises(HTTPException) as caught:
        published.queries()
    assert caught.value.status_code == 404
