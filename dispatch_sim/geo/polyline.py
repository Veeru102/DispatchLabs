"""Google encoded-polyline: route geometry small enough to ship to a browser.

A road leg in Madison averages about 390 coordinates. As JSON that is roughly 8.6 KB, so a
thousand-leg run would carry 8.6 MB of geometry — more than the entire replay bundle costs
today. Delta-encoded to five decimal places it is 951 bytes a leg, 0.95 MB for the run, and
the format is the one every mapping library already reads.

Five decimals is about 1.1 m at these latitudes, which is finer than the float32 the graph
stores its shape points in, so the encoding is not the lossy step.
"""

from __future__ import annotations

import numpy as np

from dispatch_sim.models import Location

PRECISION = 5
_FACTOR = 10**PRECISION


def encode(points: list[Location] | tuple[Location, ...]) -> str:
    """Encode a polyline. Empty input gives an empty string."""
    if not points:
        return ""
    lat = np.fromiter((p.lat for p in points), dtype=np.float64, count=len(points))
    lon = np.fromiter((p.lon for p in points), dtype=np.float64, count=len(points))
    return encode_arrays(lat, lon)


def encode_arrays(lat: np.ndarray, lon: np.ndarray) -> str:
    """:func:`encode` for coordinates already in arrays, all at once.

    The same characters as encoding point by point: ``np.rint`` rounds half to even on the
    exact double, as Python's ``round`` does, and the rest is integer arithmetic.
    """
    if not len(lat):
        return ""
    fixed = np.empty((len(lat), 2), dtype=np.int64)
    fixed[:, 0] = np.rint(np.asarray(lat, dtype=np.float64) * _FACTOR)
    fixed[:, 1] = np.rint(np.asarray(lon, dtype=np.float64) * _FACTOR)
    deltas = np.diff(fixed, axis=0, prepend=np.zeros((1, 2), dtype=np.int64)).ravel()
    values = np.where(deltas < 0, ~(deltas << 1), deltas << 1)
    # Five bits a character, least significant first; all but the last carry 0x20.
    chunks = np.ones(len(values), dtype=np.int64)
    rest = values >> 5
    while rest.any():
        chunks += rest > 0
        rest >>= 5
    owner = np.repeat(np.arange(len(values)), chunks)
    position = np.arange(int(chunks.sum())) - np.repeat(np.cumsum(chunks) - chunks, chunks)
    codes = ((values[owner] >> (5 * position)) & 0x1F) | np.where(
        position < chunks[owner] - 1, 0x20, 0
    )
    return (codes + 63).astype(np.uint8).tobytes().decode("ascii")


def decode(encoded: str) -> list[Location]:
    """Decode a polyline back to locations."""
    points: list[Location] = []
    index = lat = lon = 0
    while index < len(encoded):
        for axis in range(2):
            shift = result = 0
            while True:
                byte = ord(encoded[index]) - 63
                index += 1
                result |= (byte & 0x1F) << shift
                shift += 5
                if byte < 0x20:
                    break
            delta = ~(result >> 1) if result & 1 else result >> 1
            if axis == 0:
                lat += delta
            else:
                lon += delta
        points.append(Location(lat / _FACTOR, lon / _FACTOR))
    return points
