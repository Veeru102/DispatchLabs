"""Spatial demand: which of a world's valid points orders are drawn from.

Uniform demand — every point in the world equally likely — is the baseline every benchmark
so far has used. Real demand is not like that: restaurants sit in rows and food courts, and
homes come in dense blocks. This module layers a clustered profile over an existing
:class:`~dispatch_sim.world.World` without changing what the world *is*:

    **The world says where a point may be. The demand profile says how likely it is.**

Keeping demand a layer rather than a new world is what keeps every comparison paired. A
clustered road run and a clustered straight-line run share their geography (same junctions,
same hotspots); a clustered and a uniform run share their world and differ only in where the
orders fall. Dashers are *not* clustered — supply keeps spawning from the base world — so a
clustered run tests the strategies against demand concentrating where the fleet is not.

Two facts about the sampling are load-bearing for determinism:

- **Hotspots are drawn from a dedicated RNG stream** (``"demand"``), so changing the fleet
  size or the strategy never moves them, and the same seed always produces the same layout.
- **Every ``sample_*`` call consumes a fixed number of draws** from the order stream, which
  is the :meth:`World.sample` contract. That rules out ``random.gauss`` (it caches a second
  value on alternate calls) and ``normalvariate`` (rejection sampling). A 2-D isotropic
  Gaussian is instead drawn as a Rayleigh radius and a uniform angle — exactly two draws,
  and exactly the same distribution.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Final, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from dispatch_sim.geo.distance import haversine
from dispatch_sim.models import Location
from dispatch_sim.world import RoadNetworkWorld, World

DemandName = Literal["uniform", "clustered", "local"]

#: Spread of a ``local`` delivery around its pickup. The straight-line delivery distance is
#: then Rayleigh-distributed with mean sigma * sqrt(pi / 2), about 2.5 km, which on a road
#: network is a 3-4 km drive: the range a food-delivery market actually serves.
LOCAL_DELIVERY_SIGMA_M: Final = 2_000.0

#: What a scenario gets when it does not name one.
DEFAULT_DEMAND: Final = "uniform"

#: Metres per degree of latitude; longitude is scaled by cos(lat) at the hotspot.
_M_PER_DEG_LAT: Final = 111_320.0


class DemandProfile(BaseModel):
    """The shape of clustered demand. Pickups are few and tight (restaurant rows); dropoffs
    are more numerous and broader (residential blocks). ``background_fraction`` of each is
    drawn uniformly from the world so that density is never zero anywhere."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pickup_hotspots: int = Field(default=6, ge=1, le=64)
    pickup_sigma_m: float = Field(default=400.0, gt=0, le=20_000, allow_inf_nan=False)
    dropoff_clusters: int = Field(default=12, ge=1, le=64)
    dropoff_sigma_m: float = Field(default=1_200.0, gt=0, le=20_000, allow_inf_nan=False)
    background_fraction: float = Field(default=0.15, ge=0, le=1, allow_inf_nan=False)


DEFAULT_PROFILE: Final = DemandProfile()


@dataclass(frozen=True, slots=True)
class Hotspot:
    centre: Location
    sigma_m: float
    #: Share of the clustered (non-background) mass this hotspot carries.
    weight: float

    def to_record(self) -> dict[str, Any]:
        return {
            "lat": self.centre.lat,
            "lon": self.centre.lon,
            "sigma_m": self.sigma_m,
            "weight": self.weight,
        }


def _draw_hotspots(base: World, count: int, sigma_m: float, rng: random.Random) -> list[Hotspot]:
    """Centres from the base world (so they are valid there — junctions in road mode),
    weights from normalised uniforms so the clusters are unequal."""
    centres = [_inset(base, base.sample(rng), 3.0 * sigma_m) for _ in range(count)]
    raw = [rng.random() + 0.25 for _ in range(count)]  # +0.25 keeps every hotspot alive
    total = sum(raw)
    return [Hotspot(c, sigma_m, w / total) for c, w in zip(centres, raw, strict=True)]


def _inset(base: World, point: Location, margin_m: float) -> Location:
    """Squash a box-world point inward so a hotspot's 3-sigma disk stays inside the box.

    Only for the box: a road junction is valid wherever it is, and the road sampler never
    leaves the graph. Clamping is what the box sampler does for the tail beyond 3 sigma, and
    the inset keeps that a rare event rather than piling demand on the edges.
    """
    if isinstance(base, RoadNetworkWorld):
        return point
    b = base.bounds
    dlat = margin_m / _M_PER_DEG_LAT
    dlon = margin_m / (_M_PER_DEG_LAT * math.cos(math.radians((b.min_lat + b.max_lat) / 2)))
    # If the box is smaller than the margin, fall back to its centre line.
    dlat = min(dlat, (b.max_lat - b.min_lat) / 2)
    dlon = min(dlon, (b.max_lon - b.min_lon) / 2)
    flat = (point.lat - b.min_lat) / (b.max_lat - b.min_lat)
    flon = (point.lon - b.min_lon) / (b.max_lon - b.min_lon)
    return Location(
        lat=b.min_lat + dlat + flat * (b.max_lat - b.min_lat - 2 * dlat),
        lon=b.min_lon + dlon + flon * (b.max_lon - b.min_lon - 2 * dlon),
    )


class _Cluster:
    """One demand component: a mixture of hotspots plus a uniform background."""

    def __init__(self, base: World, hotspots: list[Hotspot], background: float) -> None:
        self.base = base
        self.hotspots = hotspots
        self.background = background
        # Cumulative mixture weights. The background takes the tail of the unit interval so
        # a single draw both picks the component and, for the background, is then reused.
        weights = [(1.0 - background) * h.weight for h in hotspots]
        self._cumulative = list(np.cumsum(weights))
        # Road world: the per-junction weight is precomputed once, and a sample is a single
        # draw against the cumulative array — the same shape as the base world's sampler,
        # and valid by construction because every result is a junction.
        self._junction_cumulative: np.ndarray | None = None
        self._junction_total = 0.0
        self._graph = base.graph if isinstance(base, RoadNetworkWorld) else None
        if self._graph is not None:
            graph = self._graph
            length = graph.outgoing_length()
            kernel = np.zeros(len(graph))
            for h in hotspots:
                dlat = (graph.lat - h.centre.lat) * _M_PER_DEG_LAT
                dlon = (
                    (graph.lon - h.centre.lon)
                    * _M_PER_DEG_LAT
                    * math.cos(math.radians(h.centre.lat))
                )
                d2 = dlat * dlat + dlon * dlon
                kernel += h.weight * np.exp(-d2 / (2.0 * h.sigma_m * h.sigma_m))
            clustered = length * kernel
            uniform = length
            weight = (1.0 - background) * clustered / max(clustered.sum(), 1e-12) + (
                background * uniform / uniform.sum()
            )
            self._junction_cumulative = np.cumsum(weight)
            self._junction_total = float(self._junction_cumulative[-1])

    #: Draws consumed per sample, by world kind — asserted by the tests.
    @property
    def draws_per_sample(self) -> int:
        return 1 if self._junction_cumulative is not None else 3

    def sample(self, rng: random.Random) -> Location:
        if self._junction_cumulative is not None and self._graph is not None:
            target = rng.random() * self._junction_total
            node = int(np.searchsorted(self._junction_cumulative, target, side="left"))
            return self._graph.location_of(min(node, len(self._graph) - 1))
        # Box world: always three draws, whichever branch is taken.
        pick, u, v = rng.random(), rng.random(), rng.random()
        for i, edge in enumerate(self._cumulative):
            if pick < edge:
                h = self.hotspots[i]
                radius = h.sigma_m * math.sqrt(-2.0 * math.log(1.0 - u))
                angle = 2.0 * math.pi * v
                lat = h.centre.lat + radius * math.cos(angle) / _M_PER_DEG_LAT
                lon = h.centre.lon + radius * math.sin(angle) / (
                    _M_PER_DEG_LAT * math.cos(math.radians(h.centre.lat))
                )
                b = self.base.bounds
                return Location(
                    lat=min(max(lat, b.min_lat), b.max_lat),
                    lon=min(max(lon, b.min_lon), b.max_lon),
                )
        # Background: uniform over the box, from the two spare draws.
        b = self.base.bounds
        return Location(
            lat=b.min_lat + u * (b.max_lat - b.min_lat),
            lon=b.min_lon + v * (b.max_lon - b.min_lon),
        )


class ClusteredWorld(World):
    """A world whose pickups and dropoffs concentrate around seeded hotspots.

    ``sample`` — used for dasher spawns — is the base world's, untouched.
    """

    name = "clustered"

    def __init__(
        self,
        base: World,
        profile: DemandProfile,
        rng: random.Random,
    ) -> None:
        super().__init__(base.bounds)
        self.base = base
        self.profile = profile
        pickups = _draw_hotspots(base, profile.pickup_hotspots, profile.pickup_sigma_m, rng)
        dropoffs = _draw_hotspots(base, profile.dropoff_clusters, profile.dropoff_sigma_m, rng)
        self._pickup = _Cluster(base, pickups, profile.background_fraction)
        self._dropoff = _Cluster(base, dropoffs, profile.background_fraction)

    @property
    def pickup_hotspots(self) -> list[Hotspot]:
        return self._pickup.hotspots

    @property
    def dropoff_clusters(self) -> list[Hotspot]:
        return self._dropoff.hotspots

    def sample(self, rng: random.Random) -> Location:
        return self.base.sample(rng)

    def sample_pickup(self, rng: random.Random) -> Location:
        return self._pickup.sample(rng)

    def sample_dropoff(self, rng: random.Random) -> Location:
        return self._dropoff.sample(rng)

    def to_record(self) -> dict[str, Any]:
        return {
            "profile": self.profile.model_dump(mode="json"),
            "pickup_hotspots": [h.to_record() for h in self.pickup_hotspots],
            "dropoff_clusters": [h.to_record() for h in self.dropoff_clusters],
        }

    def __repr__(self) -> str:
        return f"ClusteredWorld({self.base!r}, {self.profile!r})"


class LocalDeliveryWorld(World):
    """Pickups from the base world; each dropoff a short drive from its own pickup.

    The other demand profiles draw pickup and dropoff independently, which on a city box is
    harmless but on a metropolitan graph makes the typical delivery tens of kilometres —
    a workload no dispatcher sees, and one that would make every routing measurement on a
    large graph a measurement of cross-region queries. This profile keeps delivery local
    however large the world is.

    Each dropoff is the pickup moved by an isotropic Gaussian offset — a Rayleigh radius and
    a uniform angle, exactly two draws — then snapped to the nearest junction in road mode
    or clamped to the box otherwise. Dashers spawn from the base world, as in every profile.
    """

    name = "local"

    def __init__(self, base: World, sigma_m: float = LOCAL_DELIVERY_SIGMA_M) -> None:
        super().__init__(base.bounds)
        self.base = base
        self.sigma_m = sigma_m
        self._graph = base.graph if isinstance(base, RoadNetworkWorld) else None

    def sample(self, rng: random.Random) -> Location:
        return self.base.sample(rng)

    def sample_pickup(self, rng: random.Random) -> Location:
        return self.base.sample_pickup(rng)

    def sample_dropoff(self, rng: random.Random) -> Location:
        raise TypeError("local demand places a dropoff relative to its pickup: sample_dropoff_for")

    def sample_dropoff_for(self, rng: random.Random, pickup: Location) -> Location:
        u, v = rng.random(), rng.random()
        radius = self.sigma_m * math.sqrt(-2.0 * math.log(1.0 - u))
        angle = 2.0 * math.pi * v
        lat = pickup.lat + radius * math.cos(angle) / _M_PER_DEG_LAT
        lon = pickup.lon + radius * math.sin(angle) / (
            _M_PER_DEG_LAT * math.cos(math.radians(pickup.lat))
        )
        if self._graph is not None:
            return self._graph.location_of(self._graph.nearest_node(Location(lat, lon)))
        b = self.bounds
        return Location(min(max(lat, b.min_lat), b.max_lat), min(max(lon, b.min_lon), b.max_lon))

    def to_record(self) -> dict[str, Any]:
        return {"delivery_sigma_m": self.sigma_m}

    def __repr__(self) -> str:
        return f"LocalDeliveryWorld({self.base!r}, sigma_m={self.sigma_m})"


def apply_demand(
    world: World,
    demand: str,
    rng: random.Random,
    profile: DemandProfile | None = None,
) -> World:
    """Wrap ``world`` in the named demand profile. ``uniform`` returns it unchanged, so a
    scenario that names no demand is exactly the scenario it always was."""
    if demand == "uniform":
        return world
    if demand == "clustered":
        return ClusteredWorld(world, profile or DEFAULT_PROFILE, rng)
    if demand == "local":
        return LocalDeliveryWorld(world)
    raise ValueError(f"unknown demand {demand!r}; available: clustered, local, uniform")


def concentration(points: list[Location], hotspots: list[Hotspot]) -> float:
    """Mean distance from each point to its nearest hotspot, in metres. A diagnostic used by
    the tests to show clustered demand really is clustered."""
    if not points or not hotspots:
        return math.nan
    return sum(min(haversine(p, h.centre) for h in hotspots) for p in points) / len(points)
