#!/usr/bin/env python3
"""Entry point: regenerate the full benchmark comparison and its write-up."""

from __future__ import annotations

import sys

from dispatch_sim.benchmark.cli import main

if __name__ == "__main__":
    sys.exit(main())
