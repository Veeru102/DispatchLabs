"""Build a city's road graph from an OpenStreetMap extract. Offline; run once."""

from __future__ import annotations

import sys

from dispatch_sim.geo.road.cli import main

if __name__ == "__main__":
    sys.exit(main())
