/**
 * Google encoded-polyline decoder. Mirrors `dispatch_sim.geo.polyline`.
 *
 * A road leg averages ~390 coordinates; as JSON that would more than double the replay
 * bundle. Delta-encoded to five decimals (~1.1 m at Madison's latitude — finer than the
 * float32 the graph stores) it is about 9.5x smaller, and every mapping library reads it.
 */

import type { LatLon } from '../api/types'

const PRECISION = 5
const FACTOR = 10 ** PRECISION

export function decodePolyline(encoded: string): LatLon[] {
  const points: LatLon[] = []
  let index = 0
  let lat = 0
  let lon = 0
  while (index < encoded.length) {
    for (let axis = 0; axis < 2; axis += 1) {
      let shift = 0
      let result = 0
      let byte: number
      do {
        byte = encoded.charCodeAt(index) - 63
        index += 1
        result |= (byte & 0x1f) << shift
        shift += 5
      } while (byte >= 0x20)
      const delta = result & 1 ? ~(result >> 1) : result >> 1
      if (axis === 0) lat += delta
      else lon += delta
    }
    points.push([lat / FACTOR, lon / FACTOR])
  }
  return points
}

/**
 * Cumulative straight-line distance at each vertex of a polyline, starting at 0.
 * Used to walk a dasher along a road at constant speed: position at fraction `f` of the
 * leg is wherever `f * total` metres lands, not the lerp of the endpoints.
 */
export function cumulativeDistances(
  path: LatLon[],
  distance: (a: LatLon, b: LatLon) => number,
): number[] {
  const out: number[] = [0]
  for (let i = 1; i < path.length; i += 1) {
    out.push(out[i - 1]! + distance(path[i - 1]!, path[i]!))
  }
  return out
}

/** Position `metres` along the polyline, clamped to its ends. */
export function pointAlong(path: LatLon[], cumulative: number[], metres: number): LatLon {
  const total = cumulative.at(-1) ?? 0
  if (path.length === 0) return [0, 0]
  if (path.length === 1 || metres <= 0) return path[0]!
  if (metres >= total) return path.at(-1)!

  // Binary search for the segment containing `metres`.
  let lo = 0
  let hi = cumulative.length - 1
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1
    if (cumulative[mid]! <= metres) lo = mid
    else hi = mid
  }
  const segment = cumulative[hi]! - cumulative[lo]!
  const f = segment > 0 ? (metres - cumulative[lo]!) / segment : 0
  const a = path[lo]!
  const b = path[hi]!
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f]
}
