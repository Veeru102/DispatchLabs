"""Geospatial subpackage: distance helpers and the nearest-dasher index interface.

``GeoIndex`` is the contract strategies are written against, so they depend on neither
implementation: the H3 ring search (``geo/h3_index.py``) or the road-network index
(``geo/road/nearest.py``). Strategies that do not use an index receive ``None``.
"""

from __future__ import annotations

from dispatch_sim.geo.nearest import NearestDasherIndex

#: The name strategies and the engine use for whichever index serves them.
GeoIndex = NearestDasherIndex

__all__ = ["GeoIndex", "NearestDasherIndex"]
