/**
 * The visualisation's state at one logical instant.
 *
 * `stateAt(timeline, t)` is a pure function of the recorded run: the same `t` always yields
 * the same state, and it is reached the same way whether the viewer scrubbed backwards to it
 * or played forwards into it. Playback holds no accumulating state of its own, which is what
 * makes the scrubber trustworthy — there is no drift to accumulate.
 */

import type { DasherStatus, LatLon, OrderStatus } from '../api/types'
import type { Checkpoint, Stop, Timeline, Trip } from './timeline'
import { pointAlong } from './polyline'
import { checkpointIndexAt, interpolate } from './timeline'

export interface DasherState {
  id: string
  status: DasherStatus
  location: LatLon
  /** The trip in progress, or `null` when idle. */
  trip: Trip | null
  /** The stop the dasher is currently driving toward. */
  nextStop: Stop | null
  orderIds: string[]
  completedTrips: number
}

export interface OrderState {
  id: string
  status: OrderStatus
  pickup: LatLon
  dropoff: LatLon
  createdAt: number
  assignedAt: number | null
  pickedUpAt: number | null
  deliveredAt: number | null
  dasherId: string | null
  tripId: string | null
}

export interface LiveMetrics {
  time: number
  ordersArrived: number
  /** Arrived but not yet assigned. */
  waiting: number
  assigned: number
  inTransit: number
  delivered: number
  idleDashers: number
  activeDashers: number
  /** Busy dasher-seconds ÷ total dasher-seconds, the same ratio `summary.json` reports. */
  utilization: number
  cumulativeDeadheadM: number
  fleetDistanceM: number
  deliveriesPerMin: number
  trips: number
  ordersPerTrip: number
  avgAssignmentLatency: number
  p95AssignmentLatency: number
}

export interface ReplayState {
  time: number
  dashers: DasherState[]
  orders: OrderState[]
  metrics: LiveMetrics
}

/**
 * The `q`-quantile by linear interpolation.
 *
 * Deliberately identical to `dispatch_sim.metrics.summary.percentile` (numpy's default
 * "linear" method) so the p95 shown at the horizon is the p95 in `summary.json`, rather than
 * a number that is merely close to it.
 */
export function percentile(sorted: number[], q: number): number {
  if (sorted.length === 0) return 0
  if (sorted.length === 1) return sorted[0] as number
  const pos = q * (sorted.length - 1)
  const low = Math.floor(pos)
  const high = Math.min(low + 1, sorted.length - 1)
  const frac = pos - low
  const a = sorted[low] as number
  const b = sorted[high] as number
  return a + (b - a) * frac
}

export function mean(values: number[]): number {
  if (values.length === 0) return 0
  let total = 0
  for (const v of values) total += v
  return total / values.length
}

/** Where a dasher is partway through a trip, and what it is doing. */
function dasherAt(
  trip: Trip,
  t: number,
): { location: LatLon; status: DasherStatus; nextStop: Stop | null } {
  for (let i = 0; i < trip.legs.length; i += 1) {
    const leg = trip.legs[i]
    const stop = trip.stops[i]
    if (!leg || !stop) continue
    // Strictly before the end: at the arrival instant itself the dasher has *reached* the
    // stop, and the engine has already transitioned it, so that moment belongs to the next
    // leg (or to the post-arrival case below).
    if (t < leg.endTime) {
      const span = leg.endTime - leg.startTime
      // A zero-length leg — a dasher already standing on the pickup — has no fraction to
      // take; it is at the far end the moment it begins.
      const f = span > 0 ? (t - leg.startTime) / span : 1
      // Constant speed along the road, so the fraction of the leg's *time* elapsed is the
      // fraction of its *distance* covered. Along a polyline that is a walk by metres; on a
      // straight leg the two coincide and the lerp is exact.
      const location =
        leg.path && leg.cumulative
          ? pointAlong(leg.path, leg.cumulative, f * (leg.cumulative.at(-1) ?? 0))
          : interpolate(leg.from, leg.to, f)
      return {
        location,
        // Heading to a pickup until the last pickup is collected; delivering thereafter.
        status: stop.kind === 'pickup' ? 'en_route_pickup' : 'en_route_dropoff',
        nextStop: stop,
      }
    }
  }

  const last = trip.stops.at(-1)
  if (last === undefined) {
    // Dispatched, but the horizon arrived before its first pickup. The deadhead leg is
    // still known — the engine scheduled it at dispatch — so the dasher is genuinely in
    // motion rather than frozen on the spot.
    const planned = trip.plannedFirstStop
    if (planned) {
      const span = planned.at - trip.dispatchedAt
      const f = span > 0 ? (t - trip.dispatchedAt) / span : 1
      // Along the road when there is one. This is the case that put a dasher in the
      // middle of Lake Mendota: a leg too long to finish before the horizon has no arrival
      // event, so nothing else ever attaches its geometry.
      const location =
        planned.path && planned.cumulative
          ? pointAlong(planned.path, planned.cumulative, f * (planned.cumulative.at(-1) ?? 0))
          : interpolate(trip.origin, planned.location, f)
      return {
        location,
        status: 'en_route_pickup',
        nextStop: { kind: 'pickup', orderId: trip.orderIds[0] ?? '', location: planned.location, at: planned.at, final: trip.orderIds.length === 1 },
      }
    }
    return { location: trip.origin, status: 'en_route_pickup', nextStop: null }
  }

  // Past every recorded stop with the trip still open: the horizon fell mid-leg, and the
  // next stop is unknown (on a batched trip the engine reveals the stop order only as it
  // reaches them). The dasher holds at its last known position rather than being invented
  // somewhere further on. Its phase follows the same rule as `DasherPool`: a *final* pickup
  // switches it to delivering, and any other stop leaves it where it was.
  const status: DasherStatus =
    last.kind === 'pickup' && !last.final ? 'en_route_pickup' : 'en_route_dropoff'
  return { location: last.location, status, nextStop: null }
}

/** The trip a dasher is on at `t`, found by binary search over its chronological trips. */
function activeTrip(trips: Trip[], t: number): { trip: Trip | null; completed: number } {
  let low = 0
  let high = trips.length - 1
  let index = -1
  while (low <= high) {
    const mid = (low + high) >> 1
    const trip = trips[mid]
    if (trip !== undefined && trip.dispatchedAt <= t) {
      index = mid
      low = mid + 1
    } else {
      high = mid - 1
    }
  }
  if (index < 0) return { trip: null, completed: 0 }
  const candidate = trips[index]
  if (!candidate) return { trip: null, completed: 0 }
  // Still running if it never completed, or completed after `t`.
  const running = candidate.completedAt === null || candidate.completedAt > t
  return { trip: running ? candidate : null, completed: running ? index : index + 1 }
}

function orderStatusAt(
  timeline: { createdAt: number; assignedAt: number | null; pickedUpAt: number | null; deliveredAt: number | null },
  t: number,
  horizon: number,
  finalStatus: OrderStatus,
): OrderStatus {
  if (t < timeline.createdAt) return 'pending'
  if (timeline.deliveredAt !== null && t >= timeline.deliveredAt) return 'delivered'
  if (timeline.pickedUpAt !== null && t >= timeline.pickedUpAt) return 'in_transit'
  if (timeline.assignedAt !== null && t >= timeline.assignedAt) return 'assigned'
  // At the horizon an order that was never matched is unfulfilled, which is what the run
  // records; before the horizon the same order is simply still waiting.
  if (t >= horizon && finalStatus === 'unfulfilled') return 'unfulfilled'
  return 'pending'
}

/** Reconstruct everything the viewer draws at logical time `t`. */
export function stateAt(timeline: Timeline, t: number): ReplayState {
  const clamped = Math.max(0, Math.min(t, timeline.horizon))

  const orders: OrderState[] = []
  let waiting = 0
  let assigned = 0
  let inTransit = 0
  for (const entry of timeline.ordersById.values()) {
    if (clamped < entry.createdAt) continue
    const status = orderStatusAt(entry, clamped, timeline.horizon, entry.order.status)
    if (status === 'pending' || status === 'unfulfilled') waiting += 1
    else if (status === 'assigned') assigned += 1
    else if (status === 'in_transit') inTransit += 1
    orders.push({
      id: entry.order.id,
      status,
      pickup: entry.order.pickup_location,
      dropoff: entry.order.dropoff_location,
      createdAt: entry.createdAt,
      // Only report a timestamp the run has actually reached.
      assignedAt: entry.assignedAt !== null && entry.assignedAt <= clamped ? entry.assignedAt : null,
      pickedUpAt: entry.pickedUpAt !== null && entry.pickedUpAt <= clamped ? entry.pickedUpAt : null,
      deliveredAt:
        entry.deliveredAt !== null && entry.deliveredAt <= clamped ? entry.deliveredAt : null,
      dasherId: entry.assignedAt !== null && entry.assignedAt <= clamped ? entry.order.dasher_id : null,
      tripId: entry.assignedAt !== null && entry.assignedAt <= clamped ? entry.tripId : null,
    })
  }

  const dashers: DasherState[] = []
  let idleDashers = 0
  for (const record of timeline.dashers) {
    const trips = timeline.tripsByDasher.get(record.id)
    if (!trips || trips.length === 0) {
      idleDashers += 1
      dashers.push({
        id: record.id,
        status: 'idle',
        location: record.current_location,
        trip: null,
        nextStop: null,
        orderIds: [],
        completedTrips: 0,
      })
      continue
    }
    const { trip, completed } = activeTrip(trips, clamped)
    if (trip === null) {
      // Idle: standing wherever its last completed trip left it, or its spawn point.
      const previous = completed > 0 ? trips[completed - 1] : undefined
      const location = previous?.stops.at(-1)?.location ?? record.current_location
      idleDashers += 1
      dashers.push({
        id: record.id,
        status: 'idle',
        location,
        trip: null,
        nextStop: null,
        orderIds: [],
        completedTrips: completed,
      })
      continue
    }
    const { location, status, nextStop } = dasherAt(trip, clamped)
    // Orders still aboard: picked up (or awaiting pickup) but not yet dropped off.
    const aboard = trip.orderIds.filter((id) => {
      const entry = timeline.ordersById.get(id)
      return !entry || entry.deliveredAt === null || entry.deliveredAt > clamped
    })
    dashers.push({
      id: record.id,
      status,
      location,
      trip,
      nextStop,
      orderIds: aboard,
      completedTrips: completed,
    })
  }

  return {
    time: clamped,
    dashers,
    orders,
    metrics: metricsAt(timeline, clamped, {
      waiting,
      assigned,
      inTransit,
      idleDashers,
    }),
  }
}

const EMPTY_CHECKPOINT: Checkpoint = {
  time: 0,
  ordersArrived: 0,
  ordersAssigned: 0,
  ordersDelivered: 0,
  trips: 0,
  busyDashers: 0,
  busySeconds: 0,
  deadheadM: 0,
  fleetDistanceM: 0,
  latencyCount: 0,
}

/** Live metrics at `t`, read from the precomputed checkpoints. */
export function metricsAt(
  timeline: Timeline,
  t: number,
  counts: { waiting: number; assigned: number; inTransit: number; idleDashers: number },
): LiveMetrics {
  const index = checkpointIndexAt(timeline.checkpoints, t)
  const cp = index >= 0 ? (timeline.checkpoints[index] as Checkpoint) : EMPTY_CHECKPOINT

  // Charge the dashers currently on a trip for the time since the last event, exactly as
  // `MetricsCollector.close()` charges open busy stretches at the horizon.
  const busySeconds = cp.busySeconds + cp.busyDashers * Math.max(0, t - cp.time)
  const capacity = timeline.numDashers * t
  const latencies = timeline.latenciesByTime.slice(0, cp.latencyCount)
  const sorted = [...latencies].sort((a, b) => a - b)

  return {
    time: t,
    ordersArrived: cp.ordersArrived,
    waiting: counts.waiting,
    assigned: counts.assigned,
    inTransit: counts.inTransit,
    delivered: cp.ordersDelivered,
    idleDashers: counts.idleDashers,
    activeDashers: timeline.numDashers - counts.idleDashers,
    utilization: capacity > 0 ? busySeconds / capacity : 0,
    cumulativeDeadheadM: cp.deadheadM,
    fleetDistanceM: cp.fleetDistanceM,
    deliveriesPerMin: t > 0 ? cp.ordersDelivered / (t / 60) : 0,
    trips: cp.trips,
    ordersPerTrip: cp.trips > 0 ? cp.ordersAssigned / cp.trips : 0,
    avgAssignmentLatency: mean(latencies),
    p95AssignmentLatency: percentile(sorted, 0.95),
  }
}
