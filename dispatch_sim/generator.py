"""OrderGenerator: Poisson-process order arrivals with random pickup/dropoff locations.

Arrivals follow a homogeneous Poisson process with rate ``rate_per_sec``: inter-arrival gaps
are i.i.d. Exponential(rate). The generator is *lazy* — it produces one order at a time from
its own RNG stream — so the engine can schedule the next arrival only when the current one
is processed (classic DES style) without holding a whole day of orders in memory.

Because all draws come from one stream in a fixed order (gap, pickup lat/lon, dropoff
lat/lon), lazy and eager generation yield identical sequences for the same seed.
"""

from __future__ import annotations

import random
from collections.abc import Iterator

from dispatch_sim.config import AreaBounds
from dispatch_sim.models import Order
from dispatch_sim.world import UniformBoxWorld, World


class OrderGenerator:
    def __init__(
        self,
        rate_per_sec: float,
        bounds: AreaBounds,
        rng: random.Random,
        horizon: float,
        start: float = 0.0,
        id_width: int = 6,
        world: World | None = None,
    ) -> None:
        if rate_per_sec < 0:
            raise ValueError("rate_per_sec must be non-negative")
        if horizon < start:
            raise ValueError("horizon must be >= start")
        self.rate_per_sec = rate_per_sec
        self.bounds = bounds
        #: Where orders may be placed. Defaults to the bounding box, which is what this
        #: generator did inline before worlds existed.
        self.world = world or UniformBoxWorld(bounds)
        self.horizon = horizon
        self._rng = rng
        self._clock = start
        self._count = 0
        self._id_width = id_width
        self._exhausted = rate_per_sec == 0.0

    @property
    def count(self) -> int:
        """Number of orders produced so far."""
        return self._count

    @property
    def exhausted(self) -> bool:
        """True once the process has advanced past ``horizon`` (no more orders will come)."""
        return self._exhausted

    def next_order(self) -> Order | None:
        """Draw the next arrival. Returns ``None`` once the next arrival would exceed ``horizon``.

        Arrivals at exactly ``horizon`` are excluded; the interval is ``[start, horizon)``.
        """
        if self._exhausted:
            return None
        self._clock += self._rng.expovariate(self.rate_per_sec)
        if self._clock >= self.horizon:
            self._exhausted = True
            return None
        self._count += 1
        order = Order(
            id=f"order-{self._count:0{self._id_width}d}",
            created_at=self._clock,
            pickup_location=self.world.sample_pickup(self._rng),
            dropoff_location=self.world.sample_dropoff(self._rng),
        )
        return order

    def __iter__(self) -> Iterator[Order]:
        while (order := self.next_order()) is not None:
            yield order

    def generate_all(self) -> list[Order]:
        """Eagerly drain the process up to ``horizon``. Handy for tests and offline analysis."""
        return list(self)
