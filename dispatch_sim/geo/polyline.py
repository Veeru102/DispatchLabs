"""Google encoded-polyline: route geometry small enough to ship to a browser.

A road leg in Madison averages about 390 coordinates. As JSON that is roughly 8.6 KB, so a
thousand-leg run would carry 8.6 MB of geometry — more than the entire replay bundle costs
today. Delta-encoded to five decimal places it is 951 bytes a leg, 0.95 MB for the run, and
the format is the one every mapping library already reads.

Five decimals is about 1.1 m at these latitudes, which is finer than the float32 the graph
stores its shape points in, so the encoding is not the lossy step.
"""

from __future__ import annotations

from dispatch_sim.models import Location

PRECISION = 5
_FACTOR = 10**PRECISION


def encode(points: list[Location] | tuple[Location, ...]) -> str:
    """Encode a polyline. Empty input gives an empty string."""
    out: list[str] = []
    previous_lat = previous_lon = 0
    for point in points:
        lat, lon = round(point.lat * _FACTOR), round(point.lon * _FACTOR)
        for delta in (lat - previous_lat, lon - previous_lon):
            value = ~(delta << 1) if delta < 0 else (delta << 1)
            while value >= 0x20:
                out.append(chr((0x20 | (value & 0x1F)) + 63))
                value >>= 5
            out.append(chr(value + 63))
        previous_lat, previous_lon = lat, lon
    return "".join(out)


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
