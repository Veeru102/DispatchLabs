/** The navigation playground's endpoints (`dispatch_sim/api/playground.py`). */

import { request } from '../api/client'

export interface PlaygroundCity {
  id: string
  name: string
  junctions: number
}

export interface Overview {
  cities: PlaygroundCity[]
  default: string | null
  native: boolean
  window: { start_hour: number; hours: number }
}

/** One write to a route service, as the service timed it. */
export interface Publication {
  what: string
  version: number
  wait_ms: number
  apply_ms: number
  publish_ms: number
  /** From asking for the write to readers being able to see it. */
  visible_ms: number
  /** A full re-customization, as opposed to a partial update of changed arcs. */
  full: boolean
  at: number
}

export interface Versions {
  live: number
  forecast: number
  free: number
}

export interface ClosedRoad {
  arcs: number[]
  /** Flat `[lon, lat, lon, lat, ...]`. */
  line: number[]
}

export interface Example {
  id: 'rush' | 'deadline' | 'closure'
  label: string
  detail: string
  source: number
  target: number
  depart_s?: number
  arrive_by_s?: number
  /** `[lat, lon]` of each end. */
  source_at: [number, number]
  target_at: [number, number]
  /** The closure scenario: a stretch of road ahead that closes `at_s` into the window. */
  closure?: { at_s: number; arcs: number[] }
}

/** A write in the playground's recent history, with the service it went to. */
export type HistoryEntry = Publication & { service: 'live' | 'forecast' | 'free' }

export interface ServiceState {
  versions: Versions
  last: Partial<Record<'live' | 'forecast' | 'closure', Publication>>
  history: HistoryEntry[]
}

export interface Status {
  city: string
  name: string
  junctions: number
  arcs: number
  routing_arcs: number
  turn_restrictions: number
  mode: 'snapshot' | 'lock'
  memory_mb: number
  bounds: [number, number, number, number]
  window: { start_hour: number; hours: number; epoch_s: number }
  traffic_at_s: number
  versions: Versions
  closures: ClosedRoad[]
  last: ServiceState['last']
  history: HistoryEntry[]
  examples: Example[]
  readers: number
}

export interface Layer {
  city: string
  epochs: number
  epoch_s: number
  start_hour: number
  classes: string[]
  roads: number
  arcs: number[][]
  band: number[]
  line: number[][]
  /** Per road, per epoch: travel time as a percentage of free flow (100 = free flow). */
  slow: number[][]
}

export interface RouteGeometry {
  arcs: number[]
  /** `ends[i]` is the index of the point in `line` where `arcs[i]` ends. */
  ends: number[]
  line: number[]
  km: number
  /** `times[i]`: when `arcs[i]` is left, driving the simulated day (s from the window's start). */
  times: number[]
}

export interface PlannedRoute {
  depart_s: number
  /** When the planner said it would arrive. */
  predicted_arrive_s: number
  /** When it does arrive, driven through the simulated day. */
  arrive_s: number
  route: RouteGeometry
  version: number
  closures: number | null
  /** Server-side time of the search, including the Python wrapper. */
  query_us: number
  settled?: number
  seconds?: number
  traffic_at_s?: number | null
}

export type Planner = 'forecast' | 'live' | 'free'

export interface Trip {
  kind: 'leave_at' | 'arrive_by'
  source: number
  target: number
  forecast: PlannedRoute
  live: PlannedRoute
  free: PlannedRoute
  service: ServiceState
}

/** A route planned again from a car part way along: from the head of arc `via`. */
export interface Reroute extends PlannedRoute {
  planner: 'forecast' | 'live'
  via: number
  service: ServiceState
}

export interface Profile {
  points: Array<{ depart_s: number; duration_s: number }>
  versions: number[]
  queries: number
  threads: number
  wall_ms: number
  query_ms_total: number
  settled_mean: number
}

export interface Snap {
  junction: number
  lat: number
  lon: number
}

export interface ContentionRun {
  qps: number
  p50_us: number
  p99_us: number
  p999_us: number
  max_us: number
  /** Queries that took over a millisecond. */
  stalled: number
  /** Per bin: the slowest query that finished in it, µs (0 if none did). */
  worst_us: number[]
  count: number[]
  writes: Array<{ asked_ms: number; visible_ms: number; apply_ms: number; wait_ms: number }>
  checked: number
  versions: number
  memory_mb: number
}

export interface Contention {
  seconds: number
  interval_ms: number
  readers: number
  bin_ms: number
  modes: { lock: ContentionRun; snapshot: ContentionRun }
}

export interface ClosureReply extends ServiceState {
  closures: ClosedRoad[]
}

const base = (city: string): string => `/api/playground/${encodeURIComponent(city)}`

export interface TripQuery {
  source: number
  target: number
  kind: 'leave_at' | 'arrive_by'
  /** Seconds from the window's start: the departure, or the deadline. */
  at: number
}

export const playgroundApi = {
  overview: () => request<Overview>('/api/playground'),
  status: (city: string) => request<Status>(base(city)),
  layer: (city: string) => request<Layer>(`${base(city)}/layer`),
  snap: (city: string, lat: number, lon: number) =>
    request<Snap>(`${base(city)}/snap?lat=${lat}&lon=${lon}`),
  trip: (city: string, q: TripQuery) => {
    const when = q.kind === 'leave_at' ? `depart_s=${q.at}` : `arrive_by_s=${q.at}`
    return request<Trip>(`${base(city)}/trip?source=${q.source}&target=${q.target}&${when}`)
  },
  profile: (city: string, source: number, target: number) =>
    request<Profile>(`${base(city)}/profile?source=${source}&target=${target}`),
  closures: (city: string, change: { close?: number[]; reopen?: number[] }) =>
    request<ClosureReply>(`${base(city)}/closures`, {
      method: 'POST',
      body: JSON.stringify({ close: change.close ?? [], reopen: change.reopen ?? [] }),
    }),
  reroute: (city: string, planner: 'forecast' | 'live', via: number, atS: number, target: number) =>
    request<Reroute>(
      `${base(city)}/reroute?planner=${planner}&via=${via}&at_s=${atS}&target=${target}`,
    ),
  reopenAll: (city: string) =>
    request<ClosureReply>(`${base(city)}/closures`, { method: 'DELETE' }),
  contention: (city: string, seconds = 1, intervalMs = 100) =>
    request<Contention>(`${base(city)}/contention`, {
      method: 'POST',
      body: JSON.stringify({ seconds, interval_ms: intervalMs }),
    }),
}
