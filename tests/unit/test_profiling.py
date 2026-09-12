"""The profiler has to be trustworthy before its conclusions are worth anything."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dispatch_sim.benchmark.profile_cli import QUICK_SPECS, main
from dispatch_sim.benchmark.profile_report import build_markdown, write_report
from dispatch_sim.benchmark.profiling import (
    BUCKETS,
    DEFAULT_SPECS,
    ProfileSpec,
    _bucket_for,
    profile_run,
)

SMALL = ProfileSpec("test", "h3_greedy", 60, 20.0, 3.0)


def test_buckets_are_tried_in_order_and_fall_through_to_other() -> None:
    assert _bucket_for("dispatch_sim/geo/h3_index.py:1(nearest)") == "h3 lookup"
    assert _bucket_for("dispatch_sim/geo/distance.py:18(haversine)") == "distance"
    assert _bucket_for("~:0(<built-in method math.radians>)") == "distance"
    assert _bucket_for("~:0(<built-in method _heapq.heappush>)") == "event processing"
    assert _bucket_for("something/entirely/unknown.py:1(f)") == "other"


def test_bucket_names_are_unique() -> None:
    names = [name for name, _ in BUCKETS]
    assert len(names) == len(set(names))


def test_a_profile_attributes_essentially_all_of_the_run() -> None:
    """`other` is allowed to exist but not to dominate — a large one means wrong buckets."""
    result = profile_run(SMALL)
    shares = result.shares()
    assert sum(shares.values()) == pytest.approx(1.0)
    assert shares.get("other", 0.0) < 0.25


def test_counts_are_deterministic_across_profiles() -> None:
    """Times vary run to run; counts must not, or nothing in the report is reproducible."""
    first = profile_run(SMALL)
    second = profile_run(SMALL)
    assert first.counts == second.counts


def test_the_clean_wall_time_is_not_the_profiled_one() -> None:
    """Quoting a profiled time as the cost of a run would overstate it, sometimes severalfold."""
    result = profile_run(SMALL)
    assert result.wall_seconds > 0
    assert result.profiled_seconds > 0
    assert result.wall_seconds != result.profiled_seconds


def test_batch_strategies_report_solver_shape() -> None:
    """The evidence for the sparse-solver decision has to actually be collected."""
    result = profile_run(ProfileSpec("batch", "hungarian_batch", 200, 40.0, 5.0))
    assert result.counts["solver_calls"] > 0
    assert result.counts["solver_rows"] > 0
    assert result.counts["solver_cols"] > 0


def test_report_includes_the_solver_section_only_when_measured() -> None:
    greedy_only = [profile_run(SMALL)]
    assert "Is the assignment solver worth optimising?" not in build_markdown(greedy_only)

    with_batch = [*greedy_only, profile_run(ProfileSpec("b", "hungarian_batch", 120, 40.0, 3.0))]
    assert "Is the assignment solver worth optimising?" in build_markdown(with_batch)


def test_write_report_produces_a_document_and_its_data(tmp_path: Path) -> None:
    doc, data = tmp_path / "profiling.md", tmp_path / "results.json"
    payload = write_report([profile_run(SMALL)], doc_path=doc, data_path=data)

    assert doc.exists() and data.exists()
    assert "# Where the time goes" in doc.read_text()
    # Through the same encoding on both sides: top_functions holds tuples, which JSON has no
    # way to represent and reads back as lists.
    assert json.loads(data.read_text()) == json.loads(json.dumps(payload))
    assert payload["profiles"][0]["label"] == "test"


def test_quick_specs_are_a_subset_of_the_full_set() -> None:
    assert set(QUICK_SPECS) <= set(DEFAULT_SPECS)
    assert 0 < len(QUICK_SPECS) < len(DEFAULT_SPECS)
    # A batch strategy must survive the trim, or --quick cannot exercise the solver table.
    assert any(spec.strategy in ("hungarian_batch", "batched") for spec in QUICK_SPECS)


def test_cli_writes_where_it_is_told(tmp_path: Path) -> None:
    doc, data = tmp_path / "p.md", tmp_path / "p.json"
    assert main(["--quick", "--quiet", "--docs", str(doc), "--out", str(data)]) == 0
    assert doc.exists() and data.exists()


def test_the_committed_report_is_current(tmp_path: Path) -> None:
    """Same rule as the benchmark write-up: generated, never hand-edited.

    Structure only. The numbers are wall-clock and legitimately move between machines, so
    pinning them would make this fail for everyone but the author.
    """
    committed = Path("docs/profiling.md")
    assert committed.exists(), "the profiling report is a deliverable and belongs in the repo"

    doc = tmp_path / "regenerated.md"
    assert main(["--quick", "--quiet", "--docs", str(doc), "--out", str(tmp_path / "d.json")]) == 0
    committed_headings = [ln for ln in committed.read_text().splitlines() if ln.startswith("#")]
    generated_headings = [ln for ln in doc.read_text().splitlines() if ln.startswith("#")]
    assert committed_headings == generated_headings
