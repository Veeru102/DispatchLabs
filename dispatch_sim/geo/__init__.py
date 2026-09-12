"""Geospatial subpackage: distance helpers and the ``GeoIndex`` interface.

``GeoIndex`` is declared here (spec §8) so the ``MatchingStrategy`` signature can be final
from Milestone 2 onward — three more strategies plug into it, and churning that signature
later would touch every one of them. The concrete H3-backed implementation lands in
``geo/h3_index.py`` in Milestone 3; until then the parameter is simply ``None``.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from dispatch_sim.models import Dasher, Location


@runtime_checkable
class GeoIndex(Protocol):
    """Spatial index over idle dashers, supporting expanding-ring nearby queries."""

    def index_dasher(self, dasher: Dasher) -> None:
        """Add (or move) ``dasher`` in the index at its current location."""
        ...

    def remove_dasher(self, dasher_id: str) -> None:
        """Drop ``dasher_id`` from the index. Missing ids are ignored."""
        ...

    def query_nearby(self, location: Location, start_ring: int = 1, max_ring: int = 8) -> list[str]:
        """Candidate dasher ids near ``location``, expanding outward until some are found.

        Ring order is *not* distance order — callers must still compare exact distances
        among the returned candidates (spec §10.3).
        """
        ...
