/**
 * The H3 indexing overlay.
 *
 * `h3_greedy` finds the nearest idle dasher by expanding rings outward from the pickup cell
 * until everything still unexplored is provably farther than the best candidate so far. The
 * overlay draws exactly that: the cells the search actually covered, at the resolution the
 * run actually used, taken from a trace the engine recorded while it happened.
 *
 * The ring count comes from the recorded trace, never from a guess. When a run was made
 * without tracing there is no overlay — showing a plausible-looking disk would be inventing
 * the very thing the overlay claims to reveal.
 */

import { cellToBoundary, latLngToCell, gridDisk, gridDistance } from 'h3-js'

import type { GeoTrace } from '../api/types'

export interface OverlayCells {
  cells: Array<{ cell: string; boundary: Array<[number, number]>; ring: number }>
  center: [number, number]
}

/** Cap on drawn cells: ring k holds 3k²+3k+1 cells, which grows fast enough to matter. */
const MAX_CELLS = 600

/** Build the cell polygons for one recorded search. */
export function overlayForTrace(trace: GeoTrace): OverlayCells | null {
  if (!trace.cell) return null
  const rings = Math.max(0, trace.rings_searched)
  let cells: string[]
  try {
    cells = gridDisk(trace.cell, rings)
  } catch {
    return null
  }
  if (cells.length > MAX_CELLS) {
    // A search that expanded this far says more as a number than as a wall of polygons.
    return null
  }
  return {
    cells: cells.map((cell) => ({
      cell,
      boundary: cellToBoundary(cell) as Array<[number, number]>,
      ring: safeRingDistance(trace.cell, cell),
    })),
    center: [trace.location[0], trace.location[1]],
  }
}

function safeRingDistance(origin: string, cell: string): number {
  try {
    return gridDistance(origin, cell)
  } catch {
    // Across an icosahedron edge the grid distance can be undefined; the cell is still real
    // and worth drawing, just without a ring shade.
    return 0
  }
}

/**
 * Index the recorded traces by the pickup they were searching from.
 *
 * Traces carry the query location rather than an order id — the index never sees orders — so
 * they are matched back by coordinate. Both sides come from the same float, so an exact key
 * is safe and avoids a nearest-match that could silently pair a trace with the wrong order.
 */
export function traceIndex(traces: GeoTrace[]): Map<string, GeoTrace> {
  const byLocation = new Map<string, GeoTrace>()
  for (const trace of traces) {
    byLocation.set(locationKey(trace.location[0], trace.location[1]), trace)
  }
  return byLocation
}

export function locationKey(lat: number, lon: number): string {
  return `${lat},${lon}`
}

/** The H3 cell a location falls in, for showing an order's cell without a recorded trace. */
export function cellFor(lat: number, lon: number, resolution: number): string | null {
  try {
    return latLngToCell(lat, lon, resolution)
  } catch {
    return null
  }
}
