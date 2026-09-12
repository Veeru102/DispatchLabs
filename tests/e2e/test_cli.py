"""The command line the demo actually runs (spec §14)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dispatch_sim.cli import main

ARGS = ["--duration-minutes", "5", "--num-dashers", "40", "--arrival-rate", "6"]


def test_run_scenario_prints_a_summary_and_writes_artifacts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([*ARGS, "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out

    assert "strategy       : naive" in out
    assert "--- RunSummary ---" in out
    for line in ("assigned", "delivered", "assign lat", "utilization", "throughput"):
        assert line in out

    (run_dir,) = list(tmp_path.iterdir())
    assert {p.name for p in run_dir.iterdir()} == {
        "config.json",
        "summary.json",
        "final_state.json",
        "events.jsonl",
    }
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["summary"]["strategy_name"] == "naive"
    assert summary["summary"]["total_assigned"] > 0
    assert summary["stats"]["order_status_counts"]["delivered"] > 0

    # The event log records a real lifecycle, not just arrivals.
    kinds = {json.loads(line)["kind"] for line in (run_dir / "events.jsonl").read_text().split()}
    assert {"order_arrived", "dasher_dispatched", "arrived_at_pickup"} <= kinds


def test_repeated_invocations_report_the_same_digest(
    capsys: pytest.CaptureFixture[str],
) -> None:
    digests = []
    for _ in range(2):
        assert main([*ARGS, "--no-write"]) == 0
        digests.append(
            next(line for line in capsys.readouterr().out.splitlines() if "sha256" in line).split(
                ":"
            )[1]
        )
    assert digests[0] == digests[1]


def test_trace_follows_one_order_through_its_lifecycle(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main([*ARGS, "--no-write", "--quiet", "--trace", "order-000001"]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("[trace]")]
    # "[trace] t=     8.795 order_arrived        status=assigned" -> the padded time is its
    # own token, so the event kind lands at index 3.
    kinds = [line.split()[3] for line in lines]
    assert all(line.split()[4].startswith("status=") for line in lines)
    assert kinds[:2] == ["order_arrived", "dasher_dispatched"]
    assert "arrived_at_pickup" in kinds


def test_unimplemented_strategy_exits_cleanly(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([*ARGS, "--no-write", "--strategy", "hungarian_batch"]) == 2
    assert "Milestone 4" in capsys.readouterr().err


def test_quiet_suppresses_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([*ARGS, "--quiet", "--out", str(tmp_path)]) == 0
    assert capsys.readouterr().out == ""
    assert list(tmp_path.iterdir())  # artifacts still written
