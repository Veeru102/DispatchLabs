import { describe, expect, it } from 'vitest'

import { activeRoutes, hotspotDisks } from './geojson'
import type { DasherState } from '../replay/state'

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
