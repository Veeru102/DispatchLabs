import { describe, expect, it } from 'vitest'

import type { Layer, PlannedRoute, RouteGeometry, Trip } from './api'
import {
  clockLabel,
  closuresGeoJSON,
  compareTrip,
  epochAt,
  headline,
  layerGeoJSON,
  micros,
  middleArc,
  nearestArc,
  profileExtremes,
  signedMinutes,
  slowColor,
  slowColorExpression,
  tripLength,
} from './model'

describe('time labels', () => {
  it('reads seconds from the window start as a clock', () => {
    expect(clockLabel(0, 15)).toBe('15:00')
    expect(clockLabel(9000, 15)).toBe('17:30')
    expect(clockLabel(5 * 3600, 15)).toBe('20:00')
    expect(clockLabel(-600, 15)).toBe('14:50')
    expect(clockLabel(10 * 3600, 15)).toBe('01:00')
    expect(clockLabel(29.9, 15)).toBe('15:00')
    expect(clockLabel(30, 15)).toBe('15:01')
  })

  it('phrases lengths and differences', () => {
    expect(tripLength(49 * 60 + 10)).toBe('49 min')
    expect(tripLength(72 * 60)).toBe('1 h 12 min')
    expect(signedMinutes(17.8 * 60)).toBe('+17.8 min')
    expect(signedMinutes(-30)).toBe('−0.5 min')
    expect(signedMinutes(2)).toBe('0 min')
    expect(micros(6.4)).toBe('6.4 µs')
    expect(micros(292)).toBe('292 µs')
    expect(micros(6510)).toBe('6.51 ms')
    expect(micros(31_463)).toBe('31.5 ms')
    expect(micros(140_000)).toBe('140 ms')
  })

  it('finds the epoch in force, holding the last after the window', () => {
    expect(epochAt(0, 600, 30)).toBe(0)
    expect(epochAt(599, 600, 30)).toBe(0)
    expect(epochAt(600, 600, 30)).toBe(1)
    expect(epochAt(99_999, 600, 30)).toBe(29)
    expect(epochAt(-5, 600, 30)).toBe(0)
  })
})

function planned(depart: number, predicted: number, arrive: number, arcs: number[]): PlannedRoute {
  return {
    depart_s: depart,
    predicted_arrive_s: predicted,
    arrive_s: arrive,
    route: { arcs, ends: arcs.map((_, i) => i + 1), line: [], km: arcs.length },
    version: 1,
    closures: 0,
    query_us: 10,
  }
}

function trip(kind: Trip['kind'], f: PlannedRoute, l: PlannedRoute, n: PlannedRoute): Trip {
  const versions = { live: 1, forecast: 1, free: 1 }
  return {
    kind,
    source: 1,
    target: 2,
    forecast: f,
    live: l,
    free: n,
    service: { versions, last: {} },
  }
}

describe('comparing the planners', () => {
  it('measures each against its own promise and against the time-aware route', () => {
    const t = trip(
      'leave_at',
      planned(9000, 13752, 13752, [1, 2, 3]),
      planned(9000, 14532, 14826, [1, 4, 3]),
      planned(9000, 11412, 13794, [1, 2, 3]),
    )
    const rows = compareTrip(t, null)
    expect(rows.map((r) => r.id)).toEqual(['forecast', 'live', 'free'])
    const [f, l, n] = rows
    expect(f!.etaError_s).toBe(0)
    expect(f!.vsForecast_s).toBe(0)
    expect(l!.etaError_s).toBe(294)
    expect(l!.vsForecast_s).toBe(1074)
    expect(l!.sameRouteAsForecast).toBe(false)
    expect(n!.sameRouteAsForecast).toBe(true)
    expect(n!.late_s).toBeNull()
    expect(headline(rows, 'leave_at')).toBe(
      'Planning on the traffic ahead saves 18 min over live traffic.',
    )
  })

  it('reports lateness against an arrive-by deadline', () => {
    const deadline = 12600
    const t = trip(
      'arrive_by',
      planned(8232, deadline, deadline, [1]),
      planned(8508, deadline, 12774, [1]),
      planned(10380, deadline, 14520, [2]),
    )
    const rows = compareTrip(t, deadline)
    expect(rows[1]!.late_s).toBe(174)
    expect(rows[2]!.late_s).toBe(1920)
    expect(headline(rows, 'arrive_by')).toBe(
      'Leaving when live traffic says makes you 3 min late.',
    )
  })

  it('says so when traffic changes nothing', () => {
    const same = planned(0, 600, 600, [1])
    const rows = compareTrip(trip('leave_at', same, same, same), null)
    expect(headline(rows, 'leave_at')).toMatch(/barely changes/)
  })

  it('finds the best and worst departures', () => {
    const points = [
      { depart_s: 0, duration_s: 4000 },
      { depart_s: 600, duration_s: 5400 },
      { depart_s: 1200, duration_s: 3500 },
    ]
    const profile = {
      points,
      versions: [1],
      queries: 3,
      threads: 4,
      wall_ms: 1,
      query_ms_total: 3,
      settled_mean: 10,
    }
    const x = profileExtremes(profile)!
    expect(x.best.depart_s).toBe(1200)
    expect(x.worst.depart_s).toBe(600)
  })
})

describe('the traffic layer', () => {
  const layer: Layer = {
    city: 'test',
    epochs: 2,
    epoch_s: 600,
    start_hour: 15,
    classes: ['arterial', 'highway'],
    roads: 2,
    arcs: [[0, 1], [2]],
    band: [3, 2],
    line: [
      [-87.6, 41.8, -87.5, 41.9],
      [-87.4, 41.7, -87.3, 41.7, -87.2, 41.6],
    ],
    slow: [
      [100, 180],
      [130, 260],
    ],
  }

  it('turns roads into features carrying every epoch', () => {
    const geo = layerGeoJSON(layer)
    expect(geo.features).toHaveLength(2)
    expect(geo.features[1]!.properties).toEqual({ road: 1, band: 2, e0: 130, e1: 260 })
    expect(geo.features[1]!.geometry.coordinates).toEqual([
      [-87.4, 41.7],
      [-87.3, 41.7],
      [-87.2, 41.6],
    ])
    expect(geo.features[0]!.id).toBe(0)
  })

  it('colours by slowdown band, the same in JS and in the map expression', () => {
    expect(slowColor(100)).toBe('#34a853')
    expect(slowColor(149)).toBe('#34a853')
    expect(slowColor(150)).toBe('#fbbc04')
    expect(slowColor(250)).toBe('#ea4335')
    expect(slowColor(400)).toBe('#8b1a10')
    expect(slowColorExpression(7)).toEqual([
      'step',
      ['get', 'e7'],
      '#34a853',
      150,
      '#fbbc04',
      200,
      '#ea4335',
      300,
      '#8b1a10',
    ])
  })

  it('draws closures', () => {
    const geo = closuresGeoJSON([{ arcs: [4, 5], line: [1, 2, 3, 4] }])
    expect(geo.features[0]!.properties.arcs).toBe('4,5')
    expect(geo.features[0]!.geometry.coordinates).toEqual([
      [1, 2],
      [3, 4],
    ])
  })
})

describe('picking an arc of a route', () => {
  // Three arcs along a line of six points: 0-1-2 (arc 10), 2-3 (arc 11), 3-4-5 (arc 12).
  const route: RouteGeometry = {
    arcs: [10, 11, 12],
    ends: [2, 3, 5],
    line: [0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0],
    km: 1,
  }

  it('finds the arc whose stretch passes closest to the click', () => {
    expect(nearestArc(route, 0.5, 0.1)).toBe(10)
    expect(nearestArc(route, 1.9, -0.1)).toBe(10)
    expect(nearestArc(route, 2.5, 0.2)).toBe(11)
    expect(nearestArc(route, 3.1, 0)).toBe(12)
    expect(nearestArc(route, 9, 9)).toBe(12)
    expect(nearestArc({ ...route, arcs: [], ends: [] }, 0, 0)).toBeNull()
  })

  it('finds the middle arc', () => {
    expect(middleArc(route)).toBe(11)
    expect(middleArc({ ...route, arcs: [], ends: [] })).toBeNull()
  })
})
