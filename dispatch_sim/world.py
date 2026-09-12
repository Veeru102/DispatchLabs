"""Where things can be: the source of every coordinate the simulation invents.

Dasher spawn points and order pickup/dropoff points used to be drawn inline, each by its own
``rng.uniform`` over the scenario's bounding box. That made "somewhere in this box" an
assumption baked into two unrelated modules rather than a property of the simulated world.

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
from typing import TYPE_CHECKING, Final

from dispatch_sim.models import Location

if TYPE_CHECKING:
    # Import-time only: ScenarioConfig names a world, so a runtime import here would be
    # circular. AreaBounds is pure geometry and arguably belongs in models, but moving it
    # would touch every config import for no behavioural gain.
    from dispatch_sim.config import AreaBounds


class World(ABC):
    """The set of positions a scenario is allowed to place things at."""

    #: Registry key, and what a scenario config names.
    name: str = "base"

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

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class UniformBoxWorld(World):
    """Uniform over a lat/lon rectangle — the original behaviour, unchanged.

    Uniform in degrees rather than in area, which slightly over-samples the poleward edge of
    the box. At city scale that bias is far below anything the simulation resolves, and
    matching the previous draw order exactly matters more: changing it would renumber every
    order in every existing run.

    Validity is enforced by choosing the box, not by checking points — the city presets are
    drawn around built-up areas so that uniform samples mostly land on land. "Mostly" is
    doing real work in that sentence, and is the reason a road-backed world exists.
    """

    name = "uniform_box"

    def __init__(self, bounds: AreaBounds) -> None:
        self.bounds = bounds

    def sample(self, rng: random.Random) -> Location:
        b = self.bounds
        return Location(
            lat=rng.uniform(b.min_lat, b.max_lat),
            lon=rng.uniform(b.min_lon, b.max_lon),
        )

    def __repr__(self) -> str:
        return f"UniformBoxWorld({self.bounds!r})"


def build_world(name: str, *, bounds: AreaBounds) -> World:
    """Construct a world by name, mirroring ``build_strategy`` and ``build_travel_model``."""
    try:
        world_type = _REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"unknown world {name!r}; available: {', '.join(available_worlds())}"
        ) from None
    return world_type(bounds)


def available_worlds() -> list[str]:
    return sorted(_REGISTRY)


_REGISTRY: dict[str, type[UniformBoxWorld]] = {
    UniformBoxWorld.name: UniformBoxWorld,
}

#: What a scenario gets when it does not name one.
DEFAULT_WORLD: Final = "uniform_box"
