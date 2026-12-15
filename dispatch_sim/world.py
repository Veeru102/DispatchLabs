"""Where things can be: the source of every coordinate the simulation invents.

The distinction that matters, and the reason this is separate from :mod:`dispatch_sim.travel`:

    **Where a point may be is a property of the world. How far apart two points are is a
    property of the travel model.**

Keeping them apart is what lets a road-network scenario and a straight-line scenario run on
*identical* geography and differ only in how travel is costed — which is the only way the
comparison between them is a fair one. Collapse the two and every haversine-vs-road number
would also be a different-set-of-orders number.

A world owes its caller one guarantee: ``sample`` is a pure function of the RNG stream it is
given, so the same seed yields the same coordinates. Anything a world needs to know that is
not in the stream — a road graph, a set of hotspots — must be fixed before sampling starts.
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from dispatch_sim.models import Location

if TYPE_CHECKING:
    # Import-time only: ScenarioConfig names a world, so a runtime import here would be
    # circular. AreaBounds is pure geometry and arguably belongs in models, but moving it
    # would touch every config import for no behavioural gain.
    from dispatch_sim.config import AreaBounds
    from dispatch_sim.geo.road import RoadGraph


class World(ABC):
    """The set of positions a scenario is allowed to place things at."""

    #: Registry key, and what a scenario config names.
    name: str = "base"

    def __init__(self, bounds: AreaBounds, **kwargs: Any) -> None:
        #: The scenario's box. A world may place things anywhere within it, and is not
        #: required to use the whole of it — the road world only ever returns junctions.
        self.bounds = bounds

    @abstractmethod
    def sample(self, rng: random.Random) -> Location:
        """Draw one valid position.

        Must consume a fixed number of values from ``rng`` per call, whatever it returns:
        the generator interleaves location draws with arrival-gap draws in one stream, so a
        world that sometimes drew twice would shift every later order in the run.
        """

    def sample_pickup(self, rng: random.Random) -> Location:
        """Where an order is collected. Distinct from :meth:`sample_dropoff` because demand
        is not symmetric in reality — restaurants cluster far more tightly than homes do."""
        return self.sample(rng)

    def sample_dropoff(self, rng: random.Random) -> Location:
        """Where an order is delivered."""
        return self.sample(rng)

    def sample_dropoff_for(self, rng: random.Random, pickup: Location) -> Location:
        """Where an order collected at ``pickup`` is delivered.

        What the generator calls. Most worlds draw dropoffs independently of the pickup, so
        the default ignores it; a world modelling local delivery places the dropoff relative
        to it. Same fixed-draw contract as :meth:`sample`.
        """
        return self.sample_dropoff(rng)

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class UniformBoxWorld(World):
    """Uniform over a lat/lon rectangle.

    Uniform in degrees rather than in area, which slightly over-samples the poleward edge of
    the box. At city scale that bias is far below anything the simulation resolves.

    Validity is enforced by choosing the box, not by checking points — the city presets are
    drawn around built-up areas so that uniform samples mostly land on land. "Mostly" is
    doing real work in that sentence, and is the reason a road-backed world exists.
    """

    name = "uniform_box"

    def __init__(self, bounds: AreaBounds) -> None:
        super().__init__(bounds)

    def sample(self, rng: random.Random) -> Location:
        b = self.bounds
        return Location(
            lat=rng.uniform(b.min_lat, b.max_lat),
            lon=rng.uniform(b.min_lon, b.max_lon),
        )

    def __repr__(self) -> str:
        return f"UniformBoxWorld({self.bounds!r})"


class RoadNetworkWorld(World):
    """Positions drawn from a road graph's junctions, weighted by incident road length.

    Sampling *on* the network rather than sampling a box and snapping afterwards. That choice
    came out of a measurement: uniform points in Madison's bounding box snap to the road
    network with a p95 offset of 1,513 m and a worst case of 2,609 m, because the box contains
    Lakes Mendota and Monona. Snapping would have quietly relocated a fifth of the demand to
    the nearest shoreline. Drawing from the junctions makes the offset zero by construction,
    and it is also faster — nothing has to be snapped at all.

    Weighted by incident road length rather than uniformly over junctions, because junction
    density is not demand density: a grid of short downtown blocks has many junctions per
    square kilometre and a suburban arterial has few, so uniform-over-junctions would
    concentrate everything downtown.

    One consequence worth stating: no entity is ever placed on a cul-de-sac circle, because
    the build step drops loop chains that return to their own junction (14.1 km of Madison's
    2,148 km). Those roads cannot lie on a shortest path, so routing is unaffected.
    """

    name = "road"

    def __init__(
        self,
        bounds: AreaBounds,
        graph: RoadGraph | None = None,
        city: str = "madison",
    ) -> None:
        from dispatch_sim.geo.road import RoadGraph as _RoadGraph

        super().__init__(bounds)
        self.graph = graph if graph is not None else _RoadGraph.for_city(city)
        cumulative = np.cumsum(self.graph.outgoing_length())
        self._cumulative = cumulative
        self._total = float(cumulative[-1]) if len(cumulative) else 0.0

    def sample(self, rng: random.Random) -> Location:
        # Exactly one draw, whatever it returns: the order generator interleaves position
        # draws with arrival-gap draws in one stream, so a variable count would shift the
        # whole run.
        target = rng.random() * self._total
        node = int(np.searchsorted(self._cumulative, target, side="left"))
        return self.graph.location_of(min(node, len(self.graph) - 1))

    def __repr__(self) -> str:
        return f"RoadNetworkWorld(city={self.graph.city!r}, junctions={len(self.graph):,})"


def build_world(name: str, *, bounds: AreaBounds, **kwargs: Any) -> World:
    """Construct a world by name, mirroring ``build_strategy`` and ``build_travel_model``."""
    try:
        world_type = _REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"unknown world {name!r}; available: {', '.join(available_worlds())}"
        ) from None
    return world_type(bounds, **kwargs)


def available_worlds() -> list[str]:
    return sorted(_REGISTRY)


_REGISTRY: dict[str, type[World]] = {
    UniformBoxWorld.name: UniformBoxWorld,
    RoadNetworkWorld.name: RoadNetworkWorld,
}

#: What a scenario gets when it does not name one.
DEFAULT_WORLD: Final = "uniform_box"
