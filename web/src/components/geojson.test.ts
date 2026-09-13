import { describe, expect, it } from 'vitest'

import { activeRoutes, dasherPoints, orderPoints, hotspotDisks } from './geojson'
import type { DasherState, OrderState } from '../replay/state'

describe('hotspotDisks', () => {
  it('draws a closed ring roughly one sigma across', () => {
    const disks = hotspotDisks([{ lat: 43.07, lon: -89.4, sigma_m: 400, weight: 0.5 }], 'pickup')
    expect(disks.features).toHaveLength(1)
    const ring = disks.features[0]!.geometry.coordinates[0]!
    expect(ring[0]).toEqual(ring[ring.length - 1])
    const lats = ring.map(([, lat]) => lat)
    const spanM = (Math.max(...lats) - Math.min(...lats)) * 111_320
    expect(spanM).toBeCloseTo(800, -1)
    expect(disks.features[0]!.properties).toEqual({ kind: 'pickup', weight: 0.5, sigma_m: 400 })
  })

  it('is empty for no hotspots', () => {
    expect(hotspotDisks([], 'dropoff').features).toEqual([])
  })
})

describe('activeRoutes', () => {
  it('draws nothing for idle dashers, so an empty pool produces an empty layer', () => {
    const idle: DasherState = {
      id: 'dasher-0000',
      status: 'idle',
      location: [43.07, -89.4],
      orderIds: [],
      trip: null,
      nextStop: null,
    } as unknown as DasherState
    expect(activeRoutes([idle], 0).features).toEqual([])
  })
})

describe('order rendering', () => {
  it('renders assigned and in_transit orders as purple (status → assigned color)', () => {
    const orders: OrderState[] = [
      {
        id: 'order-1',
        status: 'assigned',
        pickup: [43.07, -89.4],
        dropoff: [43.08, -89.3],
        createdAt: 0,
        assignedAt: 10,
        pickedUpAt: null,
        deliveredAt: null,
        dasherId: 'dasher-1',
        tripId: 'trip-1',
      },
      {
        id: 'order-2',
        status: 'in_transit',
        pickup: [43.07, -89.4],
        dropoff: [43.08, -89.3],
        createdAt: 0,
        assignedAt: 10,
        pickedUpAt: 20,
        deliveredAt: null,
        dasherId: 'dasher-1',
        tripId: 'trip-1',
      },
      {
        id: 'order-3',
        status: 'pending',
        pickup: [43.07, -89.4],
        dropoff: [43.08, -89.3],
        createdAt: 0,
        assignedAt: null,
        pickedUpAt: null,
        deliveredAt: null,
        dasherId: null,
        tripId: null,
      },
    ]
    const points = orderPoints(orders)
    expect(points.features).toHaveLength(3)
    // Check statuses are preserved in the GeoJSON properties
    const statuses = points.features.map((f) => f.properties.status)
    expect(statuses).toEqual(['assigned', 'in_transit', 'pending'])
  })

  it('does not render delivered orders', () => {
    const orders: OrderState[] = [
      {
        id: 'order-delivered',
        status: 'delivered',
        pickup: [43.07, -89.4],
        dropoff: [43.08, -89.3],
        createdAt: 0,
        assignedAt: 10,
        pickedUpAt: 20,
        deliveredAt: 30,
        dasherId: 'dasher-1',
        tripId: 'trip-1',
      },
      {
        id: 'order-pending',
        status: 'pending',
        pickup: [43.07, -89.4],
        dropoff: [43.08, -89.3],
        createdAt: 0,
        assignedAt: null,
        pickedUpAt: null,
        deliveredAt: null,
        dasherId: null,
        tripId: null,
      },
    ]
    const points = orderPoints(orders)
    expect(points.features).toHaveLength(1)
    expect(points.features[0]!.properties.status).toBe('pending')
  })
})

describe('dasher batching indicator', () => {
  it('marks dasher as batched only when carrying multiple orders', () => {
    const single: DasherState = {
      id: 'dasher-1',
      status: 'en_route_pickup',
      location: [43.07, -89.4],
      orderIds: ['order-1'],
      trip: null,
      nextStop: null,
      completedTrips: 0,
    }
    const batched: DasherState = {
      id: 'dasher-2',
      status: 'en_route_pickup',
      location: [43.07, -89.4],
      orderIds: ['order-1', 'order-2'],
      trip: null,
      nextStop: null,
      completedTrips: 0,
    }
    const singlePoints = dasherPoints([single])
    const batchedPoints = dasherPoints([batched])

    expect(singlePoints.features[0]!.properties.batched).toBe(false)
    expect(batchedPoints.features[0]!.properties.batched).toBe(true)
  })

  it('derives batched from orderIds.length, not from strategy name', () => {
    // The batched property is computed per-dasher as orderIds.length > 1,
    // not from the strategy. This ensures it only appears when a dasher
    // actually has multiple orders, even if a strategy can produce batches.
    const idle: DasherState = {
      id: 'dasher-1',
      status: 'idle',
      location: [43.07, -89.4],
      orderIds: [],
      trip: null,
      nextStop: null,
      completedTrips: 0,
    }
    const points = dasherPoints([idle])
    expect(points.features[0]!.properties.batched).toBe(false)
  })
})
