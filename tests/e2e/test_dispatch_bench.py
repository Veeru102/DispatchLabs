"""The dispatch benchmark runs, guards its own correctness, and matches its write-up.

The quick profile runs here for real (Madison and a small straight-line box, seconds). The
guards are tested by breaking things: a replayed answer that differs from the H3 index's, and
a road index that orders dashers differently, must each fail the benchmark rather than be
timed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from dispatch_sim.benchmark.routing import dispatch
from dispatch_sim.geo.road import RoadGraph, native
from dispatch_sim.geo.road import nearest as road_nearest

DOC = Path("docs/routing_dispatch.md")

needs_native = pytest.mark.skipif(not native.available(), reason="needs the native routing core")


def _quick(tmp_path: Path) -> str:
    import importlib.util

    spec = importlib.util.spec_from_file_location("bench_dispatch", "scripts/bench_dispatch.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main(["--profile", "quick", "--out-dir", str(tmp_path), "--quiet"]) == 0
    return (tmp_path / "docs" / "routing_dispatch.md").read_text()


@needs_native
def test_the_quick_profile_runs_and_every_variant_agrees(tmp_path: Path) -> None:
    doc = _quick(tmp_path)
    assert "| yes |" in doc
    assert "**NO**" not in doc
    if DOC.exists():
        # The committed write-up must be one this code produces: same sections, in order.
        headings = [ln for ln in DOC.read_text().splitlines() if ln.startswith("#")]
        assert headings == [ln for ln in doc.splitlines() if ln.startswith("#")]


@needs_native
def test_a_wrong_replayed_answer_fails_the_benchmark() -> None:
    scenario = next(s for s in dispatch.PROFILES["quick"].scenarios if s.name == "madison-peak")
    graph = RoadGraph.for_city("madison")
    stream, arrays = dispatch.record_stream(scenario, "hungarian_batch", graph)
    assert stream.queries > 0 and stream.adds > 0 and stream.removes > 0
    dispatch.replay_stream(stream, arrays, graph, repeats=1)  # as recorded: agrees
    i = next(i for i, answer in enumerate(arrays["answers"]) if answer)
    arrays["answers"][i] = (arrays["answers"][i][0] + 1, *arrays["answers"][i][1:])
    with pytest.raises(RuntimeError, match="disagreed with the H3 index on 1 queries"):
        dispatch.replay_stream(stream, arrays, graph, repeats=1)


@needs_native
def test_a_variant_that_decides_differently_fails_the_benchmark(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exact = road_nearest.RoadNearestIndex.k_nearest

    def rotated(self, location, k, exclude=frozenset()):  # type: ignore[no-untyped-def]
        out = exact(self, location, k, exclude)
        return out[1:] + out[:1]

    monkeypatch.setattr(road_nearest.RoadNearestIndex, "k_nearest", rotated)
    with pytest.raises(RuntimeError, match="variants made different decisions"):
        dispatch.run("quick", lambda _: None)


def test_the_phase1_variant_really_asks_one_query_per_distance() -> None:
    """The baseline must be what it says: no route matrices, so the attribution holds."""
    graph = RoadGraph.for_city("madison")
    model = dispatch.SingleQueryRoadModel(graph=graph, speed_ms=8.0)
    stops = [graph.location_of(v) for v in range(0, 600, 60)]
    before = graph.table_cells
    matrix = model.distance_matrix(stops[:4], stops[4:])
    column = model.distances_to(stops[0], stops[1:])
    assert graph.table_cells == before
    full = dispatch.RoadNetworkTravelModel(graph=graph, speed_ms=8.0)
    assert matrix == full.distance_matrix(stops[:4], stops[4:])
    assert column == full.distances_to(stops[0], stops[1:])
    if graph.router not in ("scipy", "ch-fields"):  # those answer matrices from fields
        assert graph.table_cells > before  # so the counter above could have moved


# -- the README quotes the current write-up ---------------------------------------------

TIMES = chr(0xD7)  # MULTIPLICATION SIGN


def _row(scenario: str, strategy: str) -> dict[str, str]:
    lines = DOC.read_text().splitlines()
    header = next(
        i for i, ln in enumerate(lines) if ln.startswith("| scenario | strategy | `phase1`")
    )
    names = [c.replace("`", "").strip() for c in lines[header].strip("|").split("|")]
    for line in lines[header + 2 :]:
        if not line.startswith("|"):
            break
        cells = [c.replace("`", "").strip().strip("*") for c in line.strip("|").split("|")]
        row = dict(zip(names, cells, strict=True))
        if (row["scenario"], row["strategy"]) == (scenario, strategy):
            return row
    raise AssertionError(f"no row for {scenario} {strategy}")


@pytest.mark.skipif(not DOC.exists(), reason="dispatch report not generated")
@pytest.mark.parametrize(
    ("scenario", "strategy"),
    [
        ("metro-normal", "hungarian_batch"),
        ("metro-peak", "hungarian_batch"),
        ("metro-large", "batched"),
    ],
)
def test_readme_quotes_the_current_phase2_speedups(scenario: str, strategy: str) -> None:
    row = _row(scenario, strategy)
    readme = Path("README.md").read_text()
    assert row["identical"] == "yes"
    quoted = f"| {row['phase1']} | {row['+road-index']} (**{row['Phase 2 vs Phase 1']}**) |"
    assert quoted in readme, f"README is missing {quoted}"


@pytest.mark.skipif(not DOC.exists(), reason="dispatch report not generated")
def test_readme_quotes_the_current_backend_and_h3_verdicts() -> None:
    doc, readme = DOC.read_text(), Path("README.md").read_text()
    verdict = next(ln for ln in doc.splitlines() if ln.startswith("Over ") and "worst run" in ln)
    adaptive = verdict.split("adaptive ")[1].split(TIMES)[0] + TIMES
    expansion = verdict.split("expansion only ")[1].split(TIMES)[0] + TIMES
    assert f"most {adaptive} off" in readme
    assert f"up to {expansion} slower" in readme
    assert adaptive in Path("native/README.md").read_text()
    peak = next(
        ln for ln in doc.splitlines() if ln.startswith("| `straight-peak` | `hungarian_batch`")
    )
    fixed, adaptive_cells = (c.strip() for c in peak.strip("|").split("|")[2:4])
    assert f"from {fixed} to {adaptive_cells}" in readme
