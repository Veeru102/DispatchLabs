import { describe, expect, it } from 'vitest'

import type { LatLon } from '../api/types'
import { cumulativeDistances, decodePolyline, pointAlong } from './polyline'
import { haversine } from './timeline'

describe('polyline', () => {
  it('decodes the reference example from the format spec', () => {
    // Google's documented example: three points, five decimals.
    const points = decodePolyline('_p~iF~ps|U_ulLnnqC_mqNvxq`@')
    expect(points).toHaveLength(3)
    expect(points[0]![0]).toBeCloseTo(38.5, 5)
    expect(points[0]![1]).toBeCloseTo(-120.2, 5)
    expect(points[2]![0]).toBeCloseTo(43.252, 5)
    expect(points[2]![1]).toBeCloseTo(-126.453, 5)
  })

  it('decodes an empty string to no points', () => {
    expect(decodePolyline('')).toEqual([])
  })

  it('accumulates distance along a path starting from zero', () => {
    const path: LatLon[] = [
      [43.07, -89.4],
      [43.08, -89.4],
      [43.08, -89.39],
    ]
    const cumulative = cumulativeDistances(path, haversine)
    expect(cumulative[0]).toBe(0)
    expect(cumulative[1]).toBeCloseTo(haversine(path[0]!, path[1]!), 6)
    expect(cumulative[2]).toBeCloseTo(cumulative[1]! + haversine(path[1]!, path[2]!), 6)
  })

  it('walks a point along the path by metres, not by vertex index', () => {
    // Two segments of very different length: the midpoint by distance sits well inside the
    // long first segment, not at the shared vertex a lerp over vertices would give.
    const path: LatLon[] = [
      [43.0, -89.4],
      [43.09, -89.4], // ~10 km north
      [43.09, -89.399], // ~80 m east
    ]
    const cumulative = cumulativeDistances(path, haversine)
    const total = cumulative.at(-1)!
    const mid = pointAlong(path, cumulative, total / 2)
    expect(mid[1]).toBeCloseTo(-89.4, 6) // still on the first, north-running segment
    expect(mid[0]).toBeGreaterThan(43.0)
    expect(mid[0]).toBeLessThan(43.09)
  })

  it('clamps to the endpoints', () => {
    const path: LatLon[] = [
      [43.0, -89.4],
      [43.01, -89.4],
    ]
    const cumulative = cumulativeDistances(path, haversine)
    expect(pointAlong(path, cumulative, -5)).toEqual(path[0])
    expect(pointAlong(path, cumulative, 1e9)).toEqual(path[1])
  })
})
