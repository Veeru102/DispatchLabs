# dispatch-sim

A single-process discrete-event simulation of a DoorDash-style order dispatch and
matching engine. See `PROJECT_SPEC.md` for the full design and `PROGRESS.md` for status.

```
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
pytest
python scripts/run_scenario.py --config configs/default.yaml
```
