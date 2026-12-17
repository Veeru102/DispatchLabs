/**
 * The routing engine's published benchmark figures (`dispatch_sim/api/published.py`), read
 * from the committed reports in `docs/`. Shown as published results, never as live ones.
 */

import { request } from '../api/client'

interface Source {
  doc: string
  generated: string
  machine: string
}

export interface QueryEngine {
  name: string
  p50_us: number
  role: 'ours' | 'reference' | null
}

export interface PublishedRouting {
  queries: Source & {
    graphs: Array<{ graph: string; junctions: number; engines: QueryEngine[]; speedup: number }>
  }
  updates: Source & {
    graphs: Array<{
      graph: string
      changes: Array<{
        change: string
        arcs: number
        partial: boolean
        ours_us: number
        routingkit_us: number
        rebuild_us: number
        speedup: number
      }>
    }>
  }
  forecasts: Source & {
    datasets: Array<{
      dataset: string
      real: boolean
      trips: string
      planners: Array<{ planner: string; optimal_pct: number; extra_mean_pct: number; eta_error_s: number }>
    }>
  }
  concurrency: Source & {
    graph: string
    scaling: Array<{ readers: number; lock_qps: number; snapshot_qps: number }>
    writes: Array<{
      writes: string
      readers: number
      mode: 'lock' | 'snapshot'
      qps: number
      p99_us: number
      max_us: number
      p999_corrected_us: number
    }>
  }
}

export const publishedApi = {
  routing: () => request<PublishedRouting>('/api/benchmarks/routing'),
}

/** The saturated case: whole-metric traffic updates back to back, `readers` readers. */
export function saturated(p: PublishedRouting, readers = 4) {
  const rows = p.concurrency.writes.filter((w) => w.writes === 'traffic epochs back to back' && w.readers === readers)
  return { lock: rows.find((r) => r.mode === 'lock'), snapshot: rows.find((r) => r.mode === 'snapshot') }
}

/** Human name for a graph id in the reports. */
export const GRAPH_NAMES: Record<string, string> = {
  madison: 'Madison',
  chicago_metro: 'Chicago metro',
  il_in_wi: 'Illinois + Indiana + Wisconsin',
}
