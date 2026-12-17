"""Travel along a real road network.

The method that carries the exactness guarantee is :meth:`RoadNetworkTravelModel.lower_bound`,
which stays *straight-line* while :meth:`distance` becomes a shortest-path search.

That is not a shortcut — it is what keeps ``H3GeoIndex`` exact under road costs. The index
stops expanding rings once the best candidate found is nearer than
``min_distance_outside_disk(k)``, a bound on the straight-line distance to anything still
unexplored. A road path is never shorter than the great-circle line between its endpoints, so

    road(u, q) >= haversine(u, q) >= min_distance_outside_disk(k)

for every unexplored ``u``, and a candidate whose *road* distance already beats that bound
still provably beats everything outside the disk. The stopping rule survives the change of
metric untouched; it simply expands further, because road distance runs 1.2-1.35x the
straight line at the median on Madison (by trip length: ``docs/benchmark_results.md``), so
the inequality takes longer to satisfy.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from dispatch_sim.geo.distance import haversine
from dispatch_sim.geo.road import DATA_DIR, RoadGraph
from dispatch_sim.models import Location
from dispatch_sim.travel.base import TravelModel
from dispatch_sim.travel.haversine import DEFAULT_SPEED_MS


class RoadNetworkTravelModel(TravelModel):
    """Shortest-path road distance at a constant speed.

    Distance is road metres; travel time is those metres over the same constant speed the
    straight-line model uses. Per-road-class speeds and traffic are deliberately out of scope:
    they would turn every metric in the project from metres into seconds, and the comparison
    being made is between *matching strategies*, not ETA models.
    """

    name = "road"
    has_routes = True

    def __init__(
        self,
        *,
        speed_ms: float = DEFAULT_SPEED_MS,
        graph: RoadGraph | None = None,
        city: str = "madison",
        data_dir: Path = DATA_DIR,
    ) -> None:
        super().__init__(speed_ms=speed_ms)
        self.graph = graph if graph is not None else RoadGraph.for_city(city, data_dir=data_dir)

    def distance(self, a: Location, b: Location) -> float:
        return self.graph.distance(a, b)

    def distance_matrix(
        self, origins: Sequence[Location], destinations: Sequence[Location]
    ) -> list[list[float]]:
        return self.graph.distance_matrix(origins, destinations).tolist()  # type: ignore[no-any-return]

    def distances_to(self, destination: Location, origins: Sequence[Location]) -> list[float]:
        if not origins:
            return []
        return self.graph.distance_matrix(origins, (destination,))[:, 0].tolist()  # type: ignore[no-any-return]

    def lower_bound(self, a: Location, b: Location) -> float:
        """Straight-line distance — admissible, and far cheaper than the real thing.

        See the module docstring: this is the property H3's stopping proof rests on.
        """
        return haversine(a, b)

    def path(self, a: Location, b: Location) -> Sequence[Location]:
        """The polyline actually driven, shape points and all."""
        return self.graph.path_geometry(a, b)

    def snap(self, location: Location) -> Location:
        return self.graph.location_of(self.graph.node_for(location))

    def __repr__(self) -> str:
        return (
            f"RoadNetworkTravelModel(city={self.graph.city!r}, "
            f"junctions={len(self.graph):,}, speed_ms={self.speed_ms})"
        )
