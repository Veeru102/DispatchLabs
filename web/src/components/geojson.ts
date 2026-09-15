/**
 * Turning replay state into the GeoJSON the map draws.
 *
 * Everything is a feature collection fed to a handful of map layers, never a DOM marker per
 * entity: MapLibre draws these on the GPU, so 10,000 dashers cost roughly what 100 do,
 * whereas 10,000 absolutely positioned elements would not survive a single frame.
 *
 * The simulation speaks `[lat, lon]` and GeoJSON speaks `[lon, lat]`. That conversion happens
 * here and nowhere else.
 */

import type { HotspotRecord, LatLon } from '../api/types'
import type { DasherState, OrderState } from '../replay/state'
import type { Trip } from '../replay/timeline'

export interface PointCollection {
  type: 'FeatureCollection'
  features: Array<{
    type: 'Feature'
    geometry: { type: 'Point'; coordinates: [number, number] }
    properties: Record<string, string | number | boolean>
  }>
}

export interface LineCollection {
  type: 'FeatureCollection'
  features: Array<{
    type: 'Feature'
    geometry: { type: 'LineString'; coordinates: Array<[number, number]> }
    properties: Record<string, string | number | boolean>
  }>
}

export const EMPTY_POINTS: PointCollection = { type: 'FeatureCollection', features: [] }
export const EMPTY_LINES: LineCollection = { type: 'FeatureCollection', features: [] }

/** `[lat, lon]` (simulation) to `[lon, lat]` (GeoJSON). */
export function toLngLat(location: LatLon): [number, number] {
  return [location[1], location[0]]
}

export function dasherPoints(dashers: DasherState[]): PointCollection {
  return {
    type: 'FeatureCollection',
    features: dashers.map((dasher) => ({
      type: 'Feature' as const,
      geometry: { type: 'Point' as const, coordinates: toLngLat(dasher.location) },
      properties: {
        id: dasher.id,
        status: dasher.status,
        orders: dasher.orderIds.length,
        batched: dasher.orderIds.length > 1,
      },
    })),
  }
}

/**
 * Orders that are still sitting at their pickup: waiting for a dasher, or claimed by one
 * that is on its way.
 *
 * Once an order is picked up it travels with the dasher, so its pickup marker is dropped —
 * drawing it would leave a dot at a restaurant nothing is happening at. Delivered orders are
 * dropped for the same reason; at the end of a busy run they would be most of the map.
 */
export function orderPoints(orders: OrderState[]): PointCollection {
  const features: PointCollection['features'] = []
  for (const order of orders) {
    if (order.status === 'in_transit' || order.status === 'delivered') continue
    features.push({
      type: 'Feature',
      geometry: { type: 'Point', coordinates: toLngLat(order.pickup) },
      properties: {
        id: order.id,
        status: order.status,
        waitingSince: order.createdAt,
      },
    })
  }
  return { type: 'FeatureCollection', features }
}

/**
 * Deliveries completed within the last `windowSeconds` of simulated time, at their dropoff.
 *
 * `age` runs 0 → 1 over the window so the map can fade the marker out: a brief flash where
 * the order landed, without accumulating a permanent dot.
 */
export function recentDeliveries(
  orders: OrderState[],
  t: number,
  windowSeconds: number,
): PointCollection {
  const features: PointCollection['features'] = []
  if (windowSeconds <= 0) return { type: 'FeatureCollection', features }
  for (const order of orders) {
    if (order.status !== 'delivered' || order.deliveredAt === null) continue
    const age = (t - order.deliveredAt) / windowSeconds
    if (age < 0 || age >= 1) continue
    features.push({
      type: 'Feature',
      geometry: { type: 'Point', coordinates: toLngLat(order.dropoff) },
      properties: { id: order.id, age },
    })
  }
  return { type: 'FeatureCollection', features }
}

/** Where deliveries have landed, as a heat-free scatter of completed dropoffs. */
export function deliveredPoints(orders: OrderState[]): PointCollection {
  const features: PointCollection['features'] = []
  for (const order of orders) {
    if (order.status !== 'delivered') continue
    features.push({
      type: 'Feature',
      geometry: { type: 'Point', coordinates: toLngLat(order.dropoff) },
      properties: { id: order.id, deliveredAt: order.deliveredAt ?? 0 },
    })
  }
  return { type: 'FeatureCollection', features }
}

/**
 * The road ahead of a dasher on its current leg, from where it stands to the leg's end.
 *
 * Under a routed model this is the tail of the leg's polyline; under straight-line travel
 * it is the segment from the dasher to the stop, which is the model. Either way it is what
 * the engine charged for — never a prettier path it did not compute.
 */
function remainingLegPath(
  dasher: DasherState,
  legIndex: number,
  t: number,
): Array<[number, number]> {
  const trip = dasher.trip
  // A trip whose first arrival is past the horizon has no recorded legs, but the engine
  // routed its deadhead at dispatch; draw that rather than a chord.
  const leg =
    trip?.legs[legIndex] ??
    (trip?.legs.length === 0 && trip.plannedFirstStop
      ? {
          path: trip.plannedFirstStop.path,
          cumulative: trip.plannedFirstStop.cumulative,
          startTime: trip.dispatchedAt,
          endTime: trip.plannedFirstStop.at,
        }
      : undefined)
  if (!leg?.path || !leg.cumulative) return [toLngLat(dasher.location)]
  const total = leg.cumulative.at(-1) ?? 0
  const span = leg.endTime - leg.startTime
  const travelled = span > 0 ? Math.max(0, Math.min(1, (t - leg.startTime) / span)) * total : total
  // First vertex at or past the dasher's position, then the rest of the road.
  let start = leg.cumulative.findIndex((d) => d > travelled)
  if (start < 0) start = leg.path.length
  return [toLngLat(dasher.location), ...leg.path.slice(start).map(toLngLat)]
}

/**
 * Each busy dasher's path to its next stop only — the current leg from where it stands.
 *
 * A lighter version of `activeRoutes` for drawing on by default: it answers "where is that
 * dot going?" without the full itinerary, which past a few hundred dashers is unreadable.
 */
export function nextLegPaths(dashers: DasherState[], t: number): LineCollection {
  const features: LineCollection['features'] = []
  for (const dasher of dashers) {
    if (!dasher.trip || !dasher.nextStop) continue
    const legIndex = dasher.trip.stops.findIndex((stop) => stop.at >= dasher.nextStop!.at)
    const coordinates = remainingLegPath(dasher, legIndex, t)
    const end = toLngLat(dasher.nextStop.location)
    const last = coordinates.at(-1)
    if (!last || last[0] !== end[0] || last[1] !== end[1]) coordinates.push(end)
    if (coordinates.length < 2) continue
    features.push({
      type: 'Feature',
      geometry: { type: 'LineString', coordinates },
      properties: {
        dasherId: dasher.id,
        status: dasher.status,
        batched: dasher.trip.isBatched,
      },
    })
  }
  return { type: 'FeatureCollection', features }
}

export function activeRoutes(dashers: DasherState[], t: number): LineCollection {
  const features: LineCollection['features'] = []
  for (const dasher of dashers) {
    if (!dasher.trip || !dasher.nextStop) continue
    const stops = dasher.trip.stops
    const legIndex = stops.findIndex((stop) => stop.at >= dasher.nextStop!.at)
    const coordinates = remainingLegPath(dasher, legIndex, t)
    const remaining = stops.filter((stop) => stop.at >= dasher.nextStop!.at)
    if (remaining.length === 0) coordinates.push(toLngLat(dasher.nextStop.location))
    else {
      // Legs after the current one are drawn in full, road or straight as the run was.
      remaining.forEach((stop, i) => {
        const later = dasher.trip!.legs[legIndex + i]
        if (i > 0 && later?.path) coordinates.push(...later.path.slice(1).map(toLngLat))
        else coordinates.push(toLngLat(stop.location))
      })
    }
    if (coordinates.length < 2) continue
    features.push({
      type: 'Feature',
      geometry: { type: 'LineString', coordinates },
      properties: {
        dasherId: dasher.id,
        status: dasher.status,
        batched: dasher.trip.isBatched,
      },
    })
  }
  return { type: 'FeatureCollection', features }
}

/** The full route of one selected trip, from where the dasher set off to its last stop. */
export function tripRoute(trip: Trip): LineCollection {
  const coordinates: Array<[number, number]> = [toLngLat(trip.origin)]
  trip.legs.forEach((leg, i) => {
    // A routed leg contributes its whole polyline; a straight one just its endpoint. The
    // first vertex of a polyline is the previous stop, already present.
    if (leg.path) coordinates.push(...leg.path.slice(1).map(toLngLat))
    else coordinates.push(toLngLat(trip.stops[i]?.location ?? leg.to))
  })
  if (trip.stops.length === 0 && trip.plannedFirstStop) {
    const planned = trip.plannedFirstStop
    if (planned.path) coordinates.push(...planned.path.slice(1).map(toLngLat))
    else coordinates.push(toLngLat(planned.location))
  }
  if (coordinates.length < 2) return EMPTY_LINES
  return {
    type: 'FeatureCollection',
    features: [
      {
        type: 'Feature',
        geometry: { type: 'LineString', coordinates },
        properties: { dasherId: trip.dasherId, batched: trip.isBatched },
      },
    ],
  }
}

/** Numbered stops of one trip, so a batched route reads as an ordered itinerary. */
export function tripStops(trip: Trip): PointCollection {
  return {
    type: 'FeatureCollection',
    features: trip.stops.map((stop, index) => ({
      type: 'Feature' as const,
      geometry: { type: 'Point' as const, coordinates: toLngLat(stop.location) },
      properties: {
        label: String(index + 1),
        kind: stop.kind,
        orderId: stop.orderId,
        at: stop.at,
      },
    })),
  }
}

/** Pickup and dropoff of one selected order, for the inspector. */
export function orderEndpoints(order: OrderState): PointCollection {
  return {
    type: 'FeatureCollection',
    features: [
      {
        type: 'Feature',
        geometry: { type: 'Point', coordinates: toLngLat(order.pickup) },
        properties: { kind: 'pickup', id: order.id },
      },
      {
        type: 'Feature',
        geometry: { type: 'Point', coordinates: toLngLat(order.dropoff) },
        properties: { kind: 'dropoff', id: order.id },
      },
    ],
  }
}

/** H3 cell boundaries as polygons, for the indexing overlay. */
export function cellPolygons(
  cells: Array<{ cell: string; boundary: Array<[number, number]>; ring: number }>,
): {
  type: 'FeatureCollection'
  features: Array<{
    type: 'Feature'
    geometry: { type: 'Polygon'; coordinates: Array<Array<[number, number]>> }
    properties: { cell: string; ring: number }
  }>
} {
  return {
    type: 'FeatureCollection',
    features: cells.map(({ cell, boundary, ring }) => ({
      type: 'Feature' as const,
      geometry: {
        type: 'Polygon' as const,
        // h3-js hands back [lat, lng] pairs; close the ring for GeoJSON.
        coordinates: [[...boundary.map(([lat, lng]) => [lng, lat] as [number, number]), [boundary[0]?.[1] ?? 0, boundary[0]?.[0] ?? 0] as [number, number]]],
      },
      properties: { cell, ring },
    })),
  }
}


const M_PER_DEG_LAT = 111_320

/**
 * A hotspot's one-sigma disk as a polygon, so clustered demand is visible on the map as the
 * soft region it was drawn from rather than as a marker. `kind` colours pickups and dropoffs
 * differently; `weight` scales the fill.
 */
export function hotspotDisks(
  hotspots: HotspotRecord[],
  kind: 'pickup' | 'dropoff',
  segments = 36,
): {
  type: 'FeatureCollection'
  features: Array<{
    type: 'Feature'
    geometry: { type: 'Polygon'; coordinates: Array<Array<[number, number]>> }
    properties: { kind: 'pickup' | 'dropoff'; weight: number; sigma_m: number }
  }>
} {
  return {
    type: 'FeatureCollection',
    features: hotspots.map((h) => {
      const dLat = h.sigma_m / M_PER_DEG_LAT
      const dLon = h.sigma_m / (M_PER_DEG_LAT * Math.cos((h.lat * Math.PI) / 180))
      const ring: Array<[number, number]> = []
      for (let i = 0; i <= segments; i += 1) {
        const a = (2 * Math.PI * i) / segments
        ring.push([h.lon + dLon * Math.cos(a), h.lat + dLat * Math.sin(a)])
      }
      return {
        type: 'Feature' as const,
        geometry: { type: 'Polygon' as const, coordinates: [ring] },
        properties: { kind, weight: h.weight, sigma_m: h.sigma_m },
      }
    }),
  }
}
