#!/usr/bin/env python3
"""Entry point: benchmark road routing and regenerate docs/routing_baseline.md."""

from __future__ import annotations

import sys

from dispatch_sim.benchmark.routing.cli import main

if __name__ == "__main__":
    sys.exit(main())
