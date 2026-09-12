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

import type { LatLon } from '../api/types'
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
 * Orders still waiting or in progress, drawn at their pickup.
 *
 * Delivered orders are dropped: at the end of a busy run they would be most of the points on
 * the map, all of them describing something that already finished.
 */
export function orderPoints(orders: OrderState[]): PointCollection {
  const features: PointCollection['features'] = []
  for (const order of orders) {
    if (order.status === 'delivered') continue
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
 * The remaining route of every dasher currently on a trip.
 *
 * Straight segments, because straight segments are the model: the engine measures
 * great-circle distance and moves at a constant speed along it. Drawing a road-shaped path
 * would be a picture of something the simulation never computed.
 */
export function activeRoutes(dashers: DasherState[]): LineCollection {
  const features: LineCollection['features'] = []
  for (const dasher of dashers) {
    if (!dasher.trip || !dasher.nextStop) continue
    const remaining = dasher.trip.stops.filter((stop) => stop.at >= dasher.nextStop!.at)
    const coordinates: Array<[number, number]> = [toLngLat(dasher.location)]
    if (remaining.length === 0) coordinates.push(toLngLat(dasher.nextStop.location))
    else for (const stop of remaining) coordinates.push(toLngLat(stop.location))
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
  for (const stop of trip.stops) coordinates.push(toLngLat(stop.location))
  if (trip.stops.length === 0 && trip.plannedFirstStop) {
    coordinates.push(toLngLat(trip.plannedFirstStop.location))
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
