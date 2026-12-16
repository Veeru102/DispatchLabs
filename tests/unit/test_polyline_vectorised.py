"""The vectorised polyline encoder writes exactly what the point-by-point one did."""

from __future__ import annotations

import random

import numpy as np

from dispatch_sim.geo.polyline import decode, encode, encode_arrays
from dispatch_sim.models import Location


def _reference(points: list[Location]) -> str:
    out: list[str] = []
    previous_lat = previous_lon = 0
    for point in points:
        lat, lon = round(point.lat * 100_000), round(point.lon * 100_000)
        for delta in (lat - previous_lat, lon - previous_lon):
            value = ~(delta << 1) if delta < 0 else (delta << 1)
            while value >= 0x20:
                out.append(chr((0x20 | (value & 0x1F)) + 63))
                value >>= 5
            out.append(chr(value + 63))
        previous_lat, previous_lon = lat, lon
    return "".join(out)


def test_matches_the_reference_on_random_and_awkward_inputs() -> None:
    rng = random.Random(0)
    cases: list[list[Location]] = [
        [],
        [Location(0.0, 0.0)],
        [Location(38.5, -120.2), Location(40.7, -120.95), Location(43.252, -126.453)],
        # Exact halves at five decimals: rounding must go to even, as round() does.
        [Location(0.000005, -0.000005), Location(0.000015, -0.000025)],
        [Location(89.99999, 179.99999), Location(-89.99999, -179.99999)],
    ]
    for _ in range(300):
        n = rng.randint(1, 60)
        lat, lon = rng.uniform(-80, 80), rng.uniform(-170, 170)
        points = []
        for _ in range(n):
            lat += rng.choice([0.0, rng.gauss(0, 1e-4), rng.gauss(0, 0.5)])
            lon += rng.choice([0.0, rng.gauss(0, 1e-4), rng.gauss(0, 0.5)])
            points.append(Location(float(np.float32(lat)), float(np.float32(lon))))
        cases.append(points)
    for points in cases:
        assert encode(points) == _reference(points)
        lat = np.array([p.lat for p in points])
        lon = np.array([p.lon for p in points])
        assert encode_arrays(lat, lon) == _reference(points)
        assert len(decode(encode(points))) == len(points)
