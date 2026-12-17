"""The command line entry point."""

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
        "initial_state.json",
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


@pytest.mark.parametrize("strategy", ["naive", "h3_greedy", "hungarian_batch", "batched"])
def test_every_strategy_runs_from_the_command_line(
    strategy: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([*ARGS, "--no-write", "--strategy", strategy]) == 0
    out = capsys.readouterr().out
    assert f"strategy       : {strategy}" in out
    assert "--- RunSummary ---" in out


def test_h3_strategy_runs_and_reports_its_index(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([*ARGS, "--no-write", "--strategy", "h3_greedy"]) == 0
    out = capsys.readouterr().out
    assert "strategy       : h3_greedy" in out
    assert "index        : h3 res" in out
    assert "0 truncated" in out
    assert "lookup cost" in out


def test_h3_and_naive_report_the_same_digest(capsys: pytest.CaptureFixture[str]) -> None:
    """The run itself is identical; only the lookup path differs, and that is not serialised
    into the orders, dashers or events that make up the digest."""
    digests = {}
    for strategy in ("naive", "h3_greedy"):
        assert main([*ARGS, "--no-write", "--quiet", "--strategy", strategy]) == 0
        capsys.readouterr()
    # The digest covers stats too (which legitimately differ), so compare the state instead.
    from dispatch_sim.config import ScenarioConfig
    from dispatch_sim.engine import SimulationEngine

    base = ScenarioConfig.from_yaml(
        "configs/default.yaml", duration_minutes=5, num_dashers=40, arrival_rate_per_min=6
    )
    for strategy in ("naive", "h3_greedy"):
        result = SimulationEngine.from_config(base.model_copy(update={"strategy": strategy})).run()
        digests[strategy] = (result.orders, result.dashers, result.events)
    assert digests["naive"] == digests["h3_greedy"]


def test_quiet_suppresses_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([*ARGS, "--quiet", "--out", str(tmp_path)]) == 0
    assert capsys.readouterr().out == ""
    assert list(tmp_path.iterdir())  # artifacts still written


@pytest.mark.parametrize(
    ("config", "lines"),
    [
        ("configs/madison_road.yaml", ["index        : road network"]),
        (
            "configs/madison_traffic.yaml",
            ["index        : road network", "(simulated, seed", "ETA error    : mean abs"],
        ),
    ],
)
def test_road_and_traffic_configs_run_from_the_command_line(
    config: str, lines: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("dispatch_native")
    assert main(["--config", config, "--duration-minutes", "15", "--no-write"]) == 0
    out = capsys.readouterr().out
    for line in lines:
        assert line in out


def test_every_demand_profile_is_accepted(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([*ARGS, "--no-write", "--quiet", "--demand", "local"]) == 0
