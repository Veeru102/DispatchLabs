/** Shared formatting. Kept in one place so the same quantity reads the same everywhere. */

/** Simulated seconds as `mm:ss`, the unit the scrubber and clock both speak. */
export function clock(seconds: number): string {
  const total = Math.max(0, Math.floor(seconds))
  const minutes = Math.floor(total / 60)
  return `${String(minutes).padStart(2, '0')}:${String(total % 60).padStart(2, '0')}`
}

/** A duration in simulated seconds, phrased for a reader rather than a parser. */
export function duration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined) return '—'
  if (seconds < 60) return `${seconds.toFixed(1)}s`
  const minutes = Math.floor(seconds / 60)
  return `${minutes}m ${Math.round(seconds % 60)}s`
}

export function km(metres: number | null | undefined): string {
  if (metres === null || metres === undefined) return '—'
  if (metres < 1000) return `${Math.round(metres)} m`
  const k = metres / 1000
  // Two decimals for short distances, fewer as they grow: digits past the useful ones are noise.
  return `${k.toFixed(k < 10 ? 2 : k < 1000 ? 1 : 0)} km`
}

export function percent(fraction: number | null | undefined, places = 1): string {
  if (fraction === null || fraction === undefined) return '—'
  return `${(fraction * 100).toFixed(places)}%`
}

export function count(value: number | null | undefined): string {
  if (value === null || value === undefined) return '—'
  return value.toLocaleString()
}

export function decimal(value: number | null | undefined, places = 2): string {
  if (value === null || value === undefined) return '—'
  return value.toFixed(places)
}

/** Wall-clock compute time, always labelled as such elsewhere in the UI. */
export function millis(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined) return '—'
  if (seconds < 1) return `${(seconds * 1000).toFixed(0)} ms`
  return `${seconds.toFixed(2)} s`
}

export const STRATEGY_LABELS: Record<string, string> = {
  naive: 'Naive greedy',
  h3_greedy: 'H3-indexed greedy',
  hungarian_batch: 'Hungarian optimal',
  batched: 'Heuristic batching',
}

export const STATUS_LABELS: Record<string, string> = {
  idle: 'Idle',
  en_route_pickup: 'To pickup',
  en_route_dropoff: 'Delivering',
  pending: 'Waiting',
  assigned: 'Assigned',
  in_transit: 'In transit',
  delivered: 'Delivered',
  unfulfilled: 'Never matched',
}
