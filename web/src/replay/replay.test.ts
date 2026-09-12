/**
 * The replay engine must agree with the simulation that produced the log.
 *
 * The fixtures here are real output from the Python `SimulationEngine` — not hand-written
 * samples — so these tests compare the viewer's reconstruction against what actually
 * happened, including a run with batched multi-order trips. The strongest assertion is that
 * the metrics reconstructed at the horizon equal the ones in `summary.json`: the viewer and
 * the engine compute them from the same events by completely separate code, so agreement is
 * real evidence rather than a restatement.
 */

import { describe, expect, it } from 'vitest'

import type { RunBundle } from '../api/types'
import { activeRoutes } from '../components/geojson'
import { percentile, stateAt } from './state'
import { buildTimeline, haversine } from './timeline'

import batchedFixture from './__fixtures__/batched.json'
import h3Fixture from './__fixtures__/h3.json'
import naiveFixture from './__fixtures__/naive.json'
import roadFixture from './__fixtures__/road.json'

const naive = naiveFixture as unknown as RunBundle
const batched = batchedFixture as unknown as RunBundle
const h3 = h3Fixture as unknown as RunBundle
const road = roadFixture as unknown as RunBundle

const FIXTURES: ReadonlyArray<readonly [string, RunBundle]> = [
  ['naive', naive],
  ['batched', batched],
  ['h3_greedy', h3],
  ['road (batched)', road],
]

/** Metres of slack when comparing reconstructed distances to recorded ones. */
const DISTANCE_TOLERANCE_M = 1e-6

describe('fixtures are real engine output', () => {
  it.each(FIXTURES)('%s carries a complete run', (_name, bundle) => {
    expect(bundle.events.length).toBeGreaterThan(0)
    expect(bundle.orders.length).toBeGreaterThan(0)
    expect(bundle.initial_dashers.length).toBeGreaterThan(0)
    expect(bundle.summary).not.toBeNull()
    // Spawn positions, not final ones — this is what makes replay possible at all.
    expect(bundle.initial_dashers.every((d) => d.status === 'idle')).toBe(true)
  })

  it('the batched fixture actually contains shared trips', () => {
    // Otherwise the multi-order assertions below would pass vacuously.
    expect(batched.stats.metrics?.shared_trips).toBeGreaterThan(0)
  })
})

describe('timeline reconstruction', () => {
  it.each(FIXTURES)('%s: every trip begins at a pickup and ends at a dropoff', (_n, bundle) => {
    const timeline = buildTimeline(bundle)
    expect(timeline.trips.length).toBe(bundle.stats.dispatch_count)

    for (const trip of timeline.trips) {
      expect(trip.orderIds.length).toBeGreaterThan(0)
      // A trip dispatched close to the horizon can be cut off before reaching its first
      // pickup, so having no stops at all is legitimate — but any stop it did reach must
      // fit the route rules.
      if (trip.stops.length > 0) expect(trip.stops[0]?.kind).toBe('pickup')
      // Nothing is dropped off before it is collected.
      const picked = new Set<string>()
      for (const stop of trip.stops) {
        if (stop.kind === 'pickup') picked.add(stop.orderId)
        else expect(picked.has(stop.orderId)).toBe(true)
      }
      if (trip.completedAt !== null) {
        expect(trip.stops.at(-1)?.kind).toBe('dropoff')
        // A finished trip delivered everything it collected.
        const dropped = trip.stops.filter((s) => s.kind === 'dropoff').map((s) => s.orderId)
        expect(new Set(dropped)).toEqual(new Set(trip.orderIds))
      }
    }
  })

  it.each(FIXTURES)('%s: stops are in non-decreasing time order', (_n, bundle) => {
    for (const trip of buildTimeline(bundle).trips) {
      let previous = trip.dispatchedAt
      for (const stop of trip.stops) {
        expect(stop.at).toBeGreaterThanOrEqual(previous)
        previous = stop.at
      }
    }
  })

  it('reconstructs multi-order trips with interleaved stops', () => {
    const timeline = buildTimeline(batched)
    const shared = timeline.trips.filter((t) => t.isBatched)
    expect(shared.length).toBe(batched.stats.metrics?.shared_trips)

    const completed = shared.filter((t) => t.completedAt !== null)
    expect(completed.length, 'no shared trip finished before the horizon').toBeGreaterThan(0)

    for (const trip of completed) {
      expect(trip.orderIds.length).toBeGreaterThan(1)
      // The route the pairing heuristic builds collects both orders before delivering
      // either, which is precisely what makes the shared legs shared.
      const kinds = trip.stops.map((s) => s.kind)
      const firstDropoff = kinds.indexOf('dropoff')
      const pickups = kinds.filter((k) => k === 'pickup').length
      expect(firstDropoff).toBe(pickups)
    }
  })

  it('a trip distance is the sum of its legs', () => {
    for (const [, bundle] of FIXTURES) {
      for (const trip of buildTimeline(bundle).trips) {
        const summed = trip.legs.reduce((total, leg) => total + leg.distanceM, 0)
        expect(Math.abs(trip.distanceM - summed)).toBeLessThan(DISTANCE_TOLERANCE_M)
      }
    }
  })

  it('deadhead is the leg from where the dasher stood to its first pickup', () => {
    const timeline = buildTimeline(naive)
    for (const trip of timeline.trips) {
      const firstStop = trip.stops[0]
      if (!firstStop) continue
      const expected = haversine(trip.origin, firstStop.location)
      expect(Math.abs(trip.deadheadM - expected)).toBeLessThan(DISTANCE_TOLERANCE_M)
    }
  })

  it('total reconstructed deadhead matches what the run recorded', () => {
    // The engine sums deadhead as it dispatches; the viewer recomputes it from positions it
    // reconstructed independently. They must land on the same number.
    for (const [, bundle] of FIXTURES) {
      const timeline = buildTimeline(bundle)
      const summed = timeline.trips.reduce((total, trip) => total + trip.deadheadM, 0)
      const recorded = bundle.stats.metrics?.total_deadhead ?? 0
      expect(Math.abs(summed - recorded)).toBeLessThan(1e-6 * Math.max(1, recorded))
    }
  })
})

describe('order lifecycle', () => {
  it.each(FIXTURES)('%s: statuses at the horizon match the recorded run', (_n, bundle) => {
    const timeline = buildTimeline(bundle)
    const state = stateAt(timeline, timeline.horizon)
    const byId = new Map(state.orders.map((o) => [o.id, o]))

    for (const record of bundle.orders) {
      const reconstructed = byId.get(record.id)
      expect(reconstructed, `order ${record.id} missing from replay`).toBeDefined()
      expect(reconstructed?.status, `order ${record.id}`).toBe(record.status)
    }
  })

  it('an order moves pending -> assigned -> in_transit -> delivered, and never back', () => {
    const timeline = buildTimeline(naive)
    const RANK = { pending: 0, unfulfilled: 0, assigned: 1, in_transit: 2, delivered: 3 } as const

    const delivered = [...timeline.ordersById.values()].filter((o) => o.deliveredAt !== null)
    expect(delivered.length).toBeGreaterThan(0)

    const sampled = delivered.slice(0, 20)
    for (const entry of sampled) {
      let previous = -1
      for (let step = 0; step <= 60; step += 1) {
        const t = (timeline.horizon * step) / 60
        const order = stateAt(timeline, t).orders.find((o) => o.id === entry.order.id)
        if (!order) continue
        const rank = RANK[order.status]
        expect(rank, `${entry.order.id} regressed at t=${t}`).toBeGreaterThanOrEqual(previous)
        previous = rank
      }
    }
  })

  it('an order is never reported before it has arrived', () => {
    const timeline = buildTimeline(naive)
    const latest = Math.max(...[...timeline.ordersById.values()].map((o) => o.createdAt))
    const early = stateAt(timeline, latest / 2)
    for (const order of early.orders) {
      expect(order.createdAt).toBeLessThanOrEqual(latest / 2)
    }
  })

  it('pickup times come from the event log, not the order record', () => {
    // `Order.to_record()` has no pickup timestamp; it exists only as an event.
    const timeline = buildTimeline(naive)
    const withPickup = [...timeline.ordersById.values()].filter((o) => o.pickedUpAt !== null)
    expect(withPickup.length).toBeGreaterThan(0)
    for (const entry of withPickup) {
      expect(entry.pickedUpAt).toBeGreaterThanOrEqual(entry.assignedAt ?? 0)
      if (entry.deliveredAt !== null) {
        expect(entry.pickedUpAt).toBeLessThanOrEqual(entry.deliveredAt)
      }
    }
  })
})

describe('dasher reconstruction', () => {
  it.each(FIXTURES)('%s: dasher statuses at the horizon match the recorded run', (_n, bundle) => {
    const timeline = buildTimeline(bundle)
    const state = stateAt(timeline, timeline.horizon)
    const counts: Record<string, number> = { idle: 0, en_route_pickup: 0, en_route_dropoff: 0 }
    for (const dasher of state.dashers) counts[dasher.status] = (counts[dasher.status] ?? 0) + 1
    expect(counts).toEqual(bundle.stats.dasher_status_counts)
  })

  it('every dasher starts idle at its spawn position', () => {
    const timeline = buildTimeline(naive)
    const state = stateAt(timeline, 0)
    expect(state.dashers.length).toBe(naive.initial_dashers.length)
    for (const [i, dasher] of state.dashers.entries()) {
      const spawn = naive.initial_dashers[i]
      expect(dasher.status).toBe('idle')
      expect(dasher.location).toEqual(spawn?.current_location)
    }
  })

  it('a dasher sits exactly on each stop at the moment it reaches it', () => {
    const timeline = buildTimeline(batched)
    const trip = timeline.trips.find((t) => t.isBatched && t.completedAt !== null)
    expect(trip).toBeDefined()
    if (!trip) return

    for (const stop of trip.stops) {
      const dasher = stateAt(timeline, stop.at).dashers.find((d) => d.id === trip.dasherId)
      expect(dasher).toBeDefined()
      const distance = haversine(dasher?.location ?? [0, 0], stop.location)
      expect(distance, `at t=${stop.at} the dasher was ${distance}m from its stop`).toBeLessThan(1)
    }
  })

  it('a dasher partway along a leg is between its endpoints', () => {
    const timeline = buildTimeline(naive)
    const trip = timeline.trips.find((t) => (t.legs[0]?.distanceM ?? 0) > 500)
    expect(trip).toBeDefined()
    const leg = trip?.legs[0]
    if (!trip || !leg) return

    const midpoint = (leg.startTime + leg.endTime) / 2
    const dasher = stateAt(timeline, midpoint).dashers.find((d) => d.id === trip.dasherId)
    const travelled = haversine(leg.from, dasher?.location ?? [0, 0])
    const remaining = haversine(dasher?.location ?? [0, 0], leg.to)
    // Halfway in time is halfway in distance: the engine moves at a constant speed.
    expect(Math.abs(travelled - remaining)).toBeLessThan(leg.distanceM * 0.01)
    expect(travelled + remaining).toBeCloseTo(leg.distanceM, 0)
  })

  it('an idle dasher stands where its last delivery left it', () => {
    const timeline = buildTimeline(naive)
    const trip = timeline.trips.find((t) => t.completedAt !== null)
    expect(trip).toBeDefined()
    if (!trip || trip.completedAt === null) return

    const justAfter = stateAt(timeline, trip.completedAt + 0.001).dashers.find(
      (d) => d.id === trip.dasherId,
    )
    const finalStop = trip.stops.at(-1)
    if (justAfter?.status === 'idle' && finalStop) {
      expect(haversine(justAfter.location, finalStop.location)).toBeLessThan(1)
    }
  })

  it('a dasher carries only orders it has not yet delivered', () => {
    const timeline = buildTimeline(batched)
    const trip = timeline.trips.find((t) => t.isBatched && t.completedAt !== null)
    if (!trip) return
    const dropoffs = trip.stops.filter((s) => s.kind === 'dropoff')
    const firstDropoff = dropoffs[0]
    if (!firstDropoff || dropoffs.length < 2) return

    const after = stateAt(timeline, firstDropoff.at + 0.001).dashers.find(
      (d) => d.id === trip.dasherId,
    )
    expect(after?.orderIds).not.toContain(firstDropoff.orderId)
    expect(after?.orderIds.length).toBe(trip.orderIds.length - 1)
  })
})

describe('metrics reconstructed at the horizon match summary.json', () => {
  it.each(FIXTURES)('%s', (_name, bundle) => {
    const timeline = buildTimeline(bundle)
    const { metrics } = stateAt(timeline, timeline.horizon)
    const summary = bundle.summary
    const recorded = bundle.stats.metrics
    expect(summary).not.toBeNull()
    if (!summary || !recorded) return

    expect(metrics.delivered).toBe(recorded.total_delivered)
    expect(metrics.trips).toBe(recorded.total_trips)
    expect(metrics.ordersArrived).toBe(bundle.stats.orders_total)

    // Utilization is an integral over the run, accumulated by a completely separate
    // implementation here. Agreeing to ten decimal places means the viewer is not merely
    // close — it is computing the same quantity.
    expect(metrics.utilization).toBeCloseTo(summary.avg_dasher_utilization, 10)
    expect(metrics.p95AssignmentLatency).toBeCloseTo(summary.p95_assignment_latency, 6)
    expect(metrics.avgAssignmentLatency).toBeCloseTo(summary.avg_assignment_latency, 6)
    expect(metrics.deliveriesPerMin).toBeCloseTo(summary.throughput_per_min, 8)
    expect(metrics.cumulativeDeadheadM).toBeCloseTo(recorded.total_deadhead as number, 4)
    expect(metrics.fleetDistanceM).toBeCloseTo(recorded.total_fleet_distance as number, 4)
    expect(metrics.ordersPerTrip).toBeCloseTo(recorded.avg_orders_per_trip as number, 10)
  })

  it('assigned counts agree with the run summary', () => {
    for (const [, bundle] of FIXTURES) {
      const timeline = buildTimeline(bundle)
      const state = stateAt(timeline, timeline.horizon)
      const everAssigned = state.orders.filter((o) => o.assignedAt !== null).length
      expect(everAssigned).toBe(bundle.summary?.total_assigned)
    }
  })
})

describe('scrubbing is deterministic', () => {
  it('state at t does not depend on how the viewer arrived there', () => {
    const timeline = buildTimeline(batched)
    const t = timeline.horizon * 0.43

    // Reached directly.
    const direct = stateAt(timeline, t)
    // Reached after visiting the end and scrubbing back — the path playback would never
    // take, and the one most likely to expose accumulated state.
    stateAt(timeline, timeline.horizon)
    stateAt(timeline, 0)
    const afterScrubbing = stateAt(timeline, t)

    expect(afterScrubbing.metrics).toEqual(direct.metrics)
    expect(afterScrubbing.dashers).toEqual(direct.dashers)
    expect(afterScrubbing.orders).toEqual(direct.orders)
  })

  it('cumulative metrics never decrease as time advances', () => {
    const timeline = buildTimeline(h3)
    let previous = stateAt(timeline, 0).metrics
    for (let step = 1; step <= 50; step += 1) {
      const current = stateAt(timeline, (timeline.horizon * step) / 50).metrics
      expect(current.delivered).toBeGreaterThanOrEqual(previous.delivered)
      expect(current.trips).toBeGreaterThanOrEqual(previous.trips)
      expect(current.ordersArrived).toBeGreaterThanOrEqual(previous.ordersArrived)
      expect(current.cumulativeDeadheadM).toBeGreaterThanOrEqual(previous.cumulativeDeadheadM)
      expect(current.fleetDistanceM).toBeGreaterThanOrEqual(previous.fleetDistanceM)
      previous = current
    }
  })

  it('time outside the run is clamped to it', () => {
    const timeline = buildTimeline(naive)
    expect(stateAt(timeline, -100).time).toBe(0)
    expect(stateAt(timeline, timeline.horizon * 10).time).toBe(timeline.horizon)
    expect(stateAt(timeline, timeline.horizon * 10).metrics).toEqual(
      stateAt(timeline, timeline.horizon).metrics,
    )
  })

  it('every dasher is accounted for at every instant', () => {
    const timeline = buildTimeline(batched)
    for (let step = 0; step <= 40; step += 1) {
      const state = stateAt(timeline, (timeline.horizon * step) / 40)
      expect(state.dashers.length).toBe(timeline.numDashers)
      expect(state.metrics.idleDashers + state.metrics.activeDashers).toBe(timeline.numDashers)
    }
  })

  it('utilization stays within [0, 1]', () => {
    // Counting a batched trip's busy stretch once per order rather than once per trip would
    // push this above 1, so it is a real guard and not a tautology.
    for (const [, bundle] of FIXTURES) {
      const timeline = buildTimeline(bundle)
      for (let step = 1; step <= 40; step += 1) {
        const { utilization } = stateAt(timeline, (timeline.horizon * step) / 40).metrics
        expect(utilization).toBeGreaterThanOrEqual(0)
        expect(utilization).toBeLessThanOrEqual(1)
      }
    }
  })
})

describe('percentile matches the Python implementation', () => {
  it('interpolates linearly, like numpy and dispatch_sim.metrics.summary', () => {
    expect(percentile([1, 2, 3, 4], 0.5)).toBe(2.5)
    expect(percentile([], 0.95)).toBe(0)
    expect(percentile([7], 0.95)).toBe(7)
    expect(percentile([0, 10], 0.95)).toBeCloseTo(9.5, 10)
  })
})

describe('haversine matches the engine', () => {
  it('reproduces a known distance', () => {
    // San Francisco to Los Angeles, ~559 km great-circle.
    const distance = haversine([37.7749, -122.4194], [34.0522, -118.2437])
    expect(distance / 1000).toBeGreaterThan(558)
    expect(distance / 1000).toBeLessThan(560)
  })

  it('is zero for a point against itself', () => {
    expect(haversine([43.07, -89.4], [43.07, -89.4])).toBe(0)
  })
})

describe('batch windows', () => {
  it('groups the trips a single solver call produced', () => {
    const timeline = buildTimeline(batched)
    expect(timeline.batchWindows.length).toBe(batched.stats.batching?.windows_closed)

    const productive = timeline.batchWindows.filter((w) => w.tripIds.length > 0)
    expect(productive.length).toBeGreaterThan(0)
    for (const window of productive) {
      // Everything in a window was dispatched at the instant that window closed.
      for (const tripId of window.tripIds) {
        expect(timeline.tripsById.get(tripId)?.dispatchedAt).toBe(window.closedAt)
      }
    }
  })

  it('a greedy run has no batch windows', () => {
    expect(buildTimeline(naive).batchWindows.length).toBe(0)
  })
})

describe('road-mode replay follows the road, not the crow', () => {
  it('every travelled leg carries the polyline the engine charged for', () => {
    const timeline = buildTimeline(road)
    const legs = timeline.trips.flatMap((t) => t.legs)
    expect(legs.length).toBeGreaterThan(0)
    for (const leg of legs) {
      expect(leg.path).toBeDefined()
      expect(leg.cumulative).toBeDefined()
      expect(leg.path!.length).toBeGreaterThanOrEqual(2)
    }
  })

  it('a polyline starts and ends at the stops it connects', () => {
    const timeline = buildTimeline(road)
    for (const trip of timeline.trips) {
      for (const leg of trip.legs) {
        if (!leg.path) continue
        // Five-decimal encoding, so allow ~2 m at each end.
        expect(haversine(leg.path[0]!, leg.from)).toBeLessThan(2)
        expect(haversine(leg.path.at(-1)!, leg.to)).toBeLessThan(2)
      }
    }
  })

  it('the polyline length is the road distance, not the straight line', () => {
    const timeline = buildTimeline(road)
    let curved = 0
    for (const trip of timeline.trips) {
      for (const leg of trip.legs) {
        if (!leg.cumulative) continue
        const walked = leg.cumulative.at(-1)!
        // What is drawn must be what was charged for (float32 shape points, encoded to 5 dp).
        expect(walked).toBeCloseTo(leg.distanceM, -1)
        if (walked > haversine(leg.from, leg.to) * 1.05) curved += 1
      }
    }
    // Roads are not straight lines. If none of them curved, the geometry is not being used.
    expect(curved).toBeGreaterThan(0)
  })

  it('a dasher partway along a road leg is on the road', () => {
    const timeline = buildTimeline(road)
    const trip = timeline.trips.find((t) => {
      const leg = t.legs[0]
      return leg?.path && leg.distanceM > haversine(leg.from, leg.to) * 1.2
    })
    expect(trip).toBeDefined()
    const leg = trip!.legs[0]!
    const midpoint = (leg.startTime + leg.endTime) / 2
    const dasher = stateAt(timeline, midpoint).dashers.find((d) => d.id === trip!.dasherId)!

    // On the road means collinear with one of its segments: for that segment the two
    // partial distances sum to the whole. Nearest-vertex would be the wrong test — the dasher
    // is interpolated *between* vertices and can sit half a segment from any of them.
    const path = leg.path!
    let onRoad = false
    for (let i = 1; i < path.length; i += 1) {
      const a = path[i - 1]!
      const b = path[i]!
      const detour = haversine(a, dasher.location) + haversine(dasher.location, b) - haversine(a, b)
      if (detour < 0.5) {
        onRoad = true
        break
      }
    }
    expect(onRoad).toBe(true)
    // And off the straight chord between the stops, which is the whole point.
    const chord = leg.from
    const chordDetour =
      haversine(chord, dasher.location) + haversine(dasher.location, leg.to) - haversine(chord, leg.to)
    expect(chordDetour).toBeGreaterThan(10)
  })

  it('straight-line fixtures carry no road geometry', () => {
    for (const bundle of [naive, batched, h3]) {
      const timeline = buildTimeline(bundle)
      for (const trip of timeline.trips) {
        for (const leg of trip.legs) expect(leg.path).toBeUndefined()
      }
    }
  })
})

describe('a trip cut off before its first pickup still follows the road', () => {
  it('draws and moves along the routed deadhead, not a chord', () => {
    // Deliberately short horizon, so some deadheads outlive the run. The engine routed them
    // at dispatch; nothing else — no arrival event — will ever attach that geometry. Without
    // this, those dashers crossed Lake Mendota in a straight line.
    const cut: RunBundle = { ...road, horizon_seconds: 90, events: road.events.filter((e) => e.time <= 90) }
    const timeline = buildTimeline(cut)
    const unfinished = timeline.trips.filter((t) => t.stops.length === 0 && t.plannedFirstStop)
    expect(unfinished.length).toBeGreaterThan(0)

    let routed = 0
    for (const trip of unfinished) {
      const planned = trip.plannedFirstStop!
      if (!planned.path) continue
      routed += 1
      const mid = (trip.dispatchedAt + planned.at) / 2
      const dasher = stateAt(timeline, mid).dashers.find((d) => d.id === trip.dasherId)!
      // Collinear with some segment of the road it was given.
      const onRoad = planned.path.some((_, i) => {
        if (i === 0) return false
        const a = planned.path![i - 1]!
        const b = planned.path![i]!
        return haversine(a, dasher.location) + haversine(dasher.location, b) - haversine(a, b) < 0.5
      })
      expect(onRoad).toBe(true)
      // And the drawn route is the polyline, not two points.
      const feature = activeRoutes([dasher], mid).features[0]
      expect(feature).toBeDefined()
      expect(feature!.geometry.coordinates.length).toBeGreaterThan(2)
    }
    expect(routed).toBeGreaterThan(0)
  })
})
