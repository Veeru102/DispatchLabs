#!/usr/bin/env python
"""Run a single scenario. Thin wrapper over ``dispatch_sim.cli``.

python scripts/run_scenario.py --config configs/default.yaml --seed 7
"""

from __future__ import annotations

import sys

from dispatch_sim.cli import main

if __name__ == "__main__":
    sys.exit(main())
