"""Seeded randomness plumbing.

Every random draw in the simulation comes from a named stream derived from a single root
seed. Streams are independent of each other, so e.g. changing ``num_dashers`` re-seeds the
"dashers" stream without perturbing the "orders" stream. That property is what lets the
benchmark compare strategies on *identical* order sequences (spec Flow D).

``random.Random`` (Mersenne Twister) is used rather than numpy so results are stable across
platforms and numpy versions.
"""

from __future__ import annotations

import hashlib
import random


def derive_seed(root_seed: int, stream: str) -> int:
    """Deterministically derive a 64-bit sub-seed for ``stream`` from ``root_seed``."""
    digest = hashlib.sha256(f"{root_seed}:{stream}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


class RandomStreams:
    """Factory for named, independently seeded ``random.Random`` instances."""

    def __init__(self, root_seed: int) -> None:
        self.root_seed = root_seed
        self._streams: dict[str, random.Random] = {}

    def stream(self, name: str) -> random.Random:
        """Return the stream for ``name``, creating it on first use.

        Repeated calls return the same object so consumers share position in the stream.
        """
        rng = self._streams.get(name)
        if rng is None:
            rng = random.Random(derive_seed(self.root_seed, name))
            self._streams[name] = rng
        return rng

    def fresh(self, name: str) -> random.Random:
        """Return a brand-new stream for ``name`` at its initial state (never cached)."""
        return random.Random(derive_seed(self.root_seed, name))
