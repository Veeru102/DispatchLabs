/**
 * Pure logic behind the navigation playground: time labels, how the three planners compare,
 * the traffic layer's GeoJSON and colours, and which arc of a route a click landed on.
 * Nothing here touches the map or the network, so all of it is unit-tested.
 */

import type { ClosedRoad, Layer, Planner, Profile, RouteGeometry, Trip } from './api'

// -- time ---------------------------------------------------------------------------------

/** Seconds from the window's start as a 24-hour clock time, `17:30`. Rounded to the minute. */
export function clockLabel(seconds: number, startHour: number): string {
  const total = Math.round(startHour * 60 + seconds / 60)
  const day = ((total % 1440) + 1440) % 1440
  return `${String(Math.floor(day / 60)).padStart(2, '0')}:${String(day % 60).padStart(2, '0')}`
}

/** A trip length: `49 min`, `1 h 12 min`. */
export function tripLength(seconds: number): string {
  const minutes = Math.round(seconds / 60)
  if (minutes < 60) return `${minutes} min`
  return `${Math.floor(minutes / 60)} h ${minutes % 60} min`
}

/** A signed difference in minutes, one decimal: `+17.8 min`, `−0.5 min`, `0 min`. */
export function signedMinutes(seconds: number): string {
  const m = seconds / 60
  if (Math.abs(m) < 0.05) return '0 min'
  return `${m > 0 ? '+' : '−'}${Math.abs(m).toFixed(1)} min`
}

/** The epoch in force `seconds` into the window (the last one holds after the window). */
export function epochAt(seconds: number, epochSeconds: number, epochs: number): number {
  return Math.min(epochs - 1, Math.max(0, Math.floor(seconds / epochSeconds)))
}

/** A server-side duration in microseconds, phrased at a sensible scale. */
export function micros(us: number): string {
  if (us < 1000) return `${us < 10 ? us.toFixed(1) : Math.round(us)} µs`
  if (us < 100_000) return `${(us / 1000).toFixed(us < 10_000 ? 2 : 1)} ms`
  return `${Math.round(us / 1000)} ms`
}

export function millis(ms: number): string {
  return micros(ms * 1000)
}

// -- comparing the planners ---------------------------------------------------------------

export const PLANNERS: Array<{ id: Planner; name: string; blurb: string }> = [
  {
    id: 'forecast',
    name: 'Time-aware',
    blurb: 'Plans on the traffic each road will have when the car reaches it.',
  },
  {
    id: 'live',
    name: 'Live traffic',
    blurb: 'Plans on the traffic in force when the trip starts, as if it would never change.',
  },
  { id: 'free', name: 'No traffic', blurb: 'Plans on free-flow speeds.' },
]

export interface PlannerRow {
  id: Planner
  name: string
  blurb: string
  depart_s: number
  predicted_arrive_s: number
  arrive_s: number
  km: number
  /** How much later than promised it really arrives (negative: earlier). */
  etaError_s: number
  /** How much later than the time-aware route it arrives. */
  vsForecast_s: number
  /** Arrive-by only: how late against the deadline (negative: early). */
  late_s: number | null
  sameRouteAsForecast: boolean
}

function sameArcs(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((x, i) => x === b[i])
}

export function compareTrip(trip: Trip, deadline_s: number | null): PlannerRow[] {
  const forecast = trip.forecast
  return PLANNERS.map((planner) => {
    const r = trip[planner.id]
    return {
      ...planner,
      depart_s: r.depart_s,
      predicted_arrive_s: r.predicted_arrive_s,
      arrive_s: r.arrive_s,
      km: r.route.km,
      etaError_s: r.arrive_s - r.predicted_arrive_s,
      vsForecast_s: r.arrive_s - forecast.arrive_s,
      late_s: deadline_s === null ? null : r.arrive_s - deadline_s,
      sameRouteAsForecast: sameArcs(r.route.arcs, forecast.route.arcs),
    }
  })
}

/** The one sentence the comparison comes down to. */
export function headline(rows: PlannerRow[], kind: Trip['kind']): string {
  const live = rows.find((r) => r.id === 'live')
  if (!live) return ''
  if (kind === 'arrive_by' && live.late_s !== null) {
    if (live.late_s > 30) {
      return `Leaving when live traffic says makes you ${tripLength(live.late_s)} late.`
    }
    if (live.late_s < -30) {
      return `Live traffic has you leave ${tripLength(-live.late_s)} earlier than needed.`
    }
    return 'Live traffic gets the departure about right for this trip.'
  }
  if (live.vsForecast_s >= 30) {
    return `Planning on the traffic ahead saves ${tripLength(live.vsForecast_s)} over live traffic.`
  }
  if (Math.abs(live.etaError_s) >= 60) {
    const way = live.etaError_s > 0 ? 'optimistic' : 'pessimistic'
    return `Same trip time, but the live-traffic ETA is ${tripLength(Math.abs(live.etaError_s))} ${way}.`
  }
  return 'Traffic barely changes this trip: every planner agrees within a minute.'
}

/** Best and worst departures in a profile. */
export function profileExtremes(profile: Profile): {
  best: { depart_s: number; duration_s: number }
  worst: { depart_s: number; duration_s: number }
} | null {
  const points = profile.points
  if (!points.length) return null
  let best = points[0]!
  let worst = points[0]!
  for (const p of points) {
    if (p.duration_s < best.duration_s) best = p
    if (p.duration_s > worst.duration_s) worst = p
  }
  return { best, worst }
}

// -- traffic colours ----------------------------------------------------------------------

/**
 * Slowdown bands, as percent of free-flow time, and the colour each is drawn in. Simulated
 * congestion runs from about 1.3x off-peak to 3x on highways at the evening peak, incidents
 * beyond, so the bands split there rather than at "any slowdown at all".
 */
export const SLOW_LEVELS: Array<{ from: number; color: string; label: string }> = [
  { from: 0, color: '#34a853', label: 'under 1.5×' },
  { from: 150, color: '#fbbc04', label: '1.5–2×' },
  { from: 200, color: '#ea4335', label: '2–3×' },
  { from: 300, color: '#8b1a10', label: '3×+' },
]

export function slowColor(percent: number): string {
  let color = SLOW_LEVELS[0]!.color
  for (const level of SLOW_LEVELS) if (percent >= level.from) color = level.color
  return color
}

export const slowProperty = (epoch: number): string => `e${epoch}`

/** MapLibre `line-color` for the traffic layer at `epoch`. */
export function slowColorExpression(epoch: number): unknown[] {
  const expr: unknown[] = ['step', ['get', slowProperty(epoch)], SLOW_LEVELS[0]!.color]
  for (const level of SLOW_LEVELS.slice(1)) expr.push(level.from, level.color)
  return expr
}

/**
 * MapLibre `line-opacity`: major roads always (green means "moving"), minor ones only when
 * slowed, so a city of green side streets does not drown the map.
 */
export function slowOpacityExpression(epoch: number): unknown[] {
  return [
    'case',
    ['>=', ['get', 'band'], 2],
    0.85,
    ['>=', ['get', slowProperty(epoch)], SLOW_LEVELS[1]!.from],
    0.75,
    0,
  ]
}

// -- GeoJSON ------------------------------------------------------------------------------

type Position = [number, number]

export interface LineFeature<P> {
  type: 'Feature'
  id?: number
  properties: P
  geometry: { type: 'LineString'; coordinates: Position[] }
}

export interface Collection<P> {
  type: 'FeatureCollection'
  features: Array<LineFeature<P>>
}

export function pairs(flat: number[]): Position[] {
  const out: Position[] = []
  for (let i = 0; i + 1 < flat.length; i += 2) out.push([flat[i]!, flat[i + 1]!])
  return out
}

export type RoadProperties = { road: number; band: number } & Record<string, number>

/** One feature per road, with its slowdown in every epoch as `e0`, `e1`, ... */
export function layerGeoJSON(layer: Layer): Collection<RoadProperties> {
  const features: Array<LineFeature<RoadProperties>> = []
  for (let road = 0; road < layer.roads; road++) {
    const properties: RoadProperties = { road, band: layer.band[road]! } as RoadProperties
    const slow = layer.slow[road]!
    for (let e = 0; e < slow.length; e++) properties[slowProperty(e)] = slow[e]!
    features.push({
      type: 'Feature',
      id: road,
      properties,
      geometry: { type: 'LineString', coordinates: pairs(layer.line[road]!) },
    })
  }
  return { type: 'FeatureCollection', features }
}

export function closuresGeoJSON(closures: ClosedRoad[]): Collection<{ arcs: string }> {
  return {
    type: 'FeatureCollection',
    features: closures.map((c) => ({
      type: 'Feature',
      properties: { arcs: c.arcs.join(',') },
      geometry: { type: 'LineString', coordinates: pairs(c.line) },
    })),
  }
}

export function routeGeoJSON(
  routes: Array<{ planner: Planner | 'before'; route: RouteGeometry }>,
): Collection<{ planner: string }> {
  return {
    type: 'FeatureCollection',
    features: routes.map(({ planner, route }) => ({
      type: 'Feature',
      properties: { planner },
      geometry: { type: 'LineString', coordinates: pairs(route.line) },
    })),
  }
}

// -- picking ------------------------------------------------------------------------------

/** Squared distance from `p` to segment `a`–`b`, in a local equirectangular frame. */
function segmentDistance2(p: Position, a: Position, b: Position, cosLat: number): number {
  const ax = (a[0] - p[0]) * cosLat
  const ay = a[1] - p[1]
  const bx = (b[0] - p[0]) * cosLat
  const by = b[1] - p[1]
  const dx = bx - ax
  const dy = by - ay
  const len2 = dx * dx + dy * dy
  const t = len2 === 0 ? 0 : Math.max(0, Math.min(1, -(ax * dx + ay * dy) / len2))
  const x = ax + t * dx
  const y = ay + t * dy
  return x * x + y * y
}

/** The arc of `route` whose stretch of the line passes closest to `[lon, lat]`. */
export function nearestArc(route: RouteGeometry, lon: number, lat: number): number | null {
  const points = pairs(route.line)
  if (points.length < 2 || !route.arcs.length) return null
  const cosLat = Math.cos((lat * Math.PI) / 180)
  let bestSegment = 0
  let best = Infinity
  for (let i = 0; i + 1 < points.length; i++) {
    const d = segmentDistance2([lon, lat], points[i]!, points[i + 1]!, cosLat)
    if (d < best) {
      best = d
      bestSegment = i
    }
  }
  // Segment i runs from point i to i + 1: it belongs to the first arc ending at or after i + 1.
  const k = route.ends.findIndex((end) => end >= bestSegment + 1)
  return route.arcs[k === -1 ? route.arcs.length - 1 : k] ?? null
}

/** The arc in the middle of a route by point count: where a demo incident goes. */
export function middleArc(route: RouteGeometry): number | null {
  if (!route.arcs.length) return null
  const half = (route.ends[route.ends.length - 1] ?? 0) / 2
  const k = route.ends.findIndex((end) => end >= half)
  return route.arcs[k === -1 ? 0 : k] ?? null
}
