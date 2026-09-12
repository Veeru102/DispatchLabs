/**
 * Turning a recorded event log into something scrubbable.
 *
 * The engine records *what happened and when*; it does not record where anything was in
 * between, because in a discrete-event simulation there is no "in between" — the state only
 * changes at events. A viewer needs continuous positions, so this module reconstructs them.
 *
 * That reconstruction is exact rather than approximate, and it is worth being precise about
 * why. The engine moves a dasher from stop to stop in a straight line at a constant speed,
 * and schedules each arrival at `distance / speed` after the previous one. So a dasher's
 * position partway through a leg *is* the linear interpolation between its endpoints. The
 * viewer is not smoothing over missing data; it is evaluating the same motion the engine
 * integrated when it scheduled the events.
 *
 * Everything here is built once per run. `stateAt(t)` is then a handful of binary searches,
 * which is what makes scrubbing a 10,000-dasher run feel immediate.
 */

import type {
  DasherRecord,
  LatLon,
  OrderRecord,
  RouteLeg,
  RunBundle,
  SimEvent,
} from '../api/types'
import { cumulativeDistances, decodePolyline } from './polyline'

/** One straight-line segment of a trip, with the times the dasher enters and leaves it. */
export interface Leg {
  from: LatLon
  to: LatLon
  startTime: number
  endTime: number
  distanceM: number
  /**
   * The road actually driven, when the run was routed. Absent under straight-line travel,
   * where the leg *is* the segment from `from` to `to`. When present, `distanceM` is the road
   * distance the engine charged for and `cumulative[i]` is metres along `path` at vertex `i`,
   * so a position at time `t` is found by distance travelled rather than by lerping the ends.
   */
  path?: LatLon[]
  cumulative?: number[]
}

export type StopKind = 'pickup' | 'dropoff'

export interface Stop {
  kind: StopKind
  orderId: string
  location: LatLon
  at: number
  /** False on a batched trip's non-final stops, exactly as the engine recorded it. */
  final: boolean
}

/**
 * One dispatch and everything that followed it.
 *
 * A trip is the unit batching reduces: one dispatch, one busy stretch, however many orders.
 */
export interface Trip {
  id: string
  dasherId: string
  orderIds: string[]
  dispatchedAt: number
  /** Where the dasher stood when it was dispatched — the start of the deadhead leg. */
  origin: LatLon
  stops: Stop[]
  legs: Leg[]
  /** Time of the final dropoff, or `null` when the horizon cut the trip short. */
  completedAt: number | null
  /** Dasher to first pickup: the distance assignment strategies actually minimise. */
  deadheadM: number
  /** Metres from dispatch to the last recorded stop. */
  distanceM: number
  isBatched: boolean
  /**
   * The deadhead leg as the engine scheduled it, known at dispatch rather than on arrival.
   *
   * An `Assignment` must begin by collecting its lead order, so the first stop of any trip
   * is that order's pickup — no event needs to fire for the viewer to know where the dasher
   * set off to, or when it was due. That matters for the trips the horizon cuts off before
   * their first pickup: without this they would appear frozen on the spot, and their
   * deadhead would go uncounted even though the run charged it at dispatch.
   */
  plannedFirstStop: {
    location: LatLon
    at: number
    /** The road to it, when the run was routed. The engine computed this at dispatch, so
     * it is known even when the arrival itself falls past the horizon. */
    path?: LatLon[]
    cumulative?: number[]
  } | null
}

/** Per-order lifecycle timestamps, gathered from the record and the event log together. */
export interface OrderTimeline {
  order: OrderRecord
  createdAt: number
  assignedAt: number | null
  /** From the `arrived_at_pickup` event; the order record does not carry it. */
  pickedUpAt: number | null
  deliveredAt: number | null
  tripId: string | null
}

/**
 * Cumulative counters as of one event.
 *
 * Metrics are read by binary-searching this array rather than replaying the log, so moving
 * the scrubber costs the same whether it moves a second or an hour.
 */
export interface Checkpoint {
  time: number
  ordersArrived: number
  ordersAssigned: number
  ordersDelivered: number
  trips: number
  busyDashers: number
  /** Dasher-seconds spent on trips up to `time`; the numerator of utilization. */
  busySeconds: number
  deadheadM: number
  fleetDistanceM: number
  /** How many assignment latencies have been observed, indexing `latenciesByTime`. */
  latencyCount: number
}

export interface Timeline {
  bundle: RunBundle
  horizon: number
  numDashers: number
  trips: Trip[]
  tripsById: Map<string, Trip>
  /** Each dasher's trips in chronological order. */
  tripsByDasher: Map<string, Trip[]>
  ordersById: Map<string, OrderTimeline>
  /** Registration order, which is also the order the engine iterates them in. */
  dashers: DasherRecord[]
  checkpoints: Checkpoint[]
  /** Assignment latencies in the order they were observed, for a percentile at any `t`. */
  latenciesByTime: number[]
  /** Batch windows that closed, for grouping assignments made by one solver call. */
  batchWindows: BatchWindow[]
}

/** One `batch_window_closed` event and the trips dispatched at that instant. */
export interface BatchWindow {
  closedAt: number
  tripIds: string[]
  orderIds: string[]
}

const EARTH_RADIUS_M = 6371000.0

/**
 * Great-circle distance in metres.
 *
 * Mirrors `dispatch_sim.geo.distance.haversine`. The viewer uses it only to *describe*
 * distances the engine already drove, never to decide anything.
 */
export function haversine(a: LatLon, b: LatLon): number {
  const [lat1, lon1] = a
  const [lat2, lon2] = b
  const p1 = (lat1 * Math.PI) / 180
  const p2 = (lat2 * Math.PI) / 180
  const dp = ((lat2 - lat1) * Math.PI) / 180
  const dl = ((lon2 - lon1) * Math.PI) / 180
  const h =
    Math.sin(dp / 2) * Math.sin(dp / 2) +
    Math.cos(p1) * Math.cos(p2) * Math.sin(dl / 2) * Math.sin(dl / 2)
  return 2 * EARTH_RADIUS_M * Math.asin(Math.min(1, Math.sqrt(h)))
}

/** Position a fraction `f` along a leg. Linear in lat/lon, which is the engine's own model. */
export function interpolate(from: LatLon, to: LatLon, f: number): LatLon {
  const clamped = f <= 0 ? 0 : f >= 1 ? 1 : f
  return [from[0] + (to[0] - from[0]) * clamped, from[1] + (to[1] - from[1]) * clamped]
}

/** `true` unless the event explicitly said otherwise — the engine omits `final` when true. */
function isFinal(event: SimEvent): boolean {
  return event.final !== false
}

/**
 * Build the scrubbable timeline for one run.
 *
 * Walks the event log once, in recorded order. That order is the simulation's own
 * `(time, sequence)` ordering, so consequences always follow their causes and a dasher's
 * position is always known before the next event that needs it.
 */
export function buildTimeline(bundle: RunBundle): Timeline {
  const ordersById = new Map<string, OrderTimeline>()
  for (const order of bundle.orders) {
    ordersById.set(order.id, {
      order,
      createdAt: order.created_at,
      assignedAt: order.assigned_at,
      pickedUpAt: null,
      deliveredAt: order.delivered_at,
      tripId: null,
    })
  }

  // Where each dasher currently stands, seeded from the spawn positions. Without
  // initial_state.json this would be unknowable: the dasher records hold final positions.
  const position = new Map<string, LatLon>()
  for (const dasher of bundle.initial_dashers) {
    position.set(dasher.id, dasher.current_location)
  }

  const trips: Trip[] = []
  const tripsById = new Map<string, Trip>()
  const tripsByDasher = new Map<string, Trip[]>()
  const openTrip = new Map<string, Trip>()
  const batchWindows: BatchWindow[] = []

  const checkpoints: Checkpoint[] = []
  const latenciesByTime: number[] = []
  let ordersArrived = 0
  let ordersAssigned = 0
  let ordersDelivered = 0
  let tripCount = 0
  let busyDashers = 0
  let busySeconds = 0
  let deadheadM = 0
  let fleetDistanceM = 0
  let lastTime = 0

  /**
   * Close the interval that ends at `time`, charging it to the count that held *during* it.
   *
   * Must run before the event is applied. Integrating afterwards would bill the interval at
   * the post-event count — crediting a dasher for time before it was dispatched, and
   * refusing it the time before its delivery landed. The two errors are similar in size and
   * mostly cancel, which is exactly why this is worth getting right rather than eyeballing:
   * it leaves utilization plausible but wrong.
   */
  const closeInterval = (time: number): void => {
    busySeconds += busyDashers * (time - lastTime)
    lastTime = time
  }

  const pushCheckpoint = (time: number): void => {
    checkpoints.push({
      time,
      ordersArrived,
      ordersAssigned,
      ordersDelivered,
      trips: tripCount,
      busyDashers,
      busySeconds,
      deadheadM,
      fleetDistanceM,
      latencyCount: latenciesByTime.length,
    })
  }

  const speed = bundle.travel_model?.speed_m_per_s || 10
  // Road geometry, keyed by the arrival that ends each leg. The event log carries the
  // arrival; the bundle's route_legs carry what was driven to get there.
  const routed = new Map<string, RouteLeg>()
  const firstLegFrom = new Map<string, RouteLeg>()
  for (const leg of bundle.route_legs ?? []) {
    routed.set(`${leg.dasher_id}@${leg.order_id}@${leg.kind}@${leg.end_time}`, leg)
    // The deadhead is the leg that starts at the dispatch instant. Kept separately so it
    // can be charged at dispatch, as the engine charges it, rather than on arrival.
    firstLegFrom.set(`${leg.dasher_id}@${leg.start_time}`, leg)
  }

  for (const event of bundle.events) {
    const t = event.time
    closeInterval(t)

    switch (event.kind) {
      case 'order_arrived': {
        ordersArrived += 1
        break
      }

      case 'dasher_dispatched': {
        const dasherId = event.dasher_id
        if (!dasherId || !event.order_id) break
        const orderIds = [event.order_id, ...(event.extra_order_ids ?? [])]
        const origin = position.get(dasherId) ?? [0, 0]
        // The lead order's pickup is necessarily the trip's first stop: `Assignment`
        // rejects any route that does not begin by collecting it. So the deadhead is known
        // here, at the same moment the engine charges it, rather than on arrival.
        const leadPickup = ordersById.get(event.order_id)?.order.pickup_location ?? null
        const roadLeg = firstLegFrom.get(`${dasherId}@${t}`)
        const deadhead =
          leadPickup === null ? 0 : roadLeg ? roadLeg.distance_m : haversine(origin, leadPickup)
        const trip: Trip = {
          id: `${dasherId}@${t}`,
          dasherId,
          orderIds,
          dispatchedAt: t,
          origin,
          stops: [],
          legs: [],
          completedAt: null,
          deadheadM: deadhead,
          distanceM: 0,
          isBatched: orderIds.length > 1,
          plannedFirstStop: null,
        }
        if (leadPickup !== null) {
          const planned: NonNullable<Trip['plannedFirstStop']> = {
            location: leadPickup,
            at: t + deadhead / speed,
          }
          if (roadLeg) {
            const path = decodePolyline(roadLeg.polyline)
            if (path.length >= 2) {
              planned.path = path
              planned.cumulative = cumulativeDistances(path, haversine)
            }
          }
          trip.plannedFirstStop = planned
        }
        deadheadM += deadhead
        trips.push(trip)
        tripsById.set(trip.id, trip)
        const forDasher = tripsByDasher.get(dasherId)
        if (forDasher) forDasher.push(trip)
        else tripsByDasher.set(dasherId, [trip])
        openTrip.set(dasherId, trip)

        for (const orderId of orderIds) {
          const timeline = ordersById.get(orderId)
          if (timeline) {
            timeline.tripId = trip.id
            // The order record's assigned_at is authoritative, but a run cut off mid-flight
            // can leave it set while this event is the only witness to the exact instant.
            if (timeline.assignedAt === null) timeline.assignedAt = t
            latenciesByTime.push(t - timeline.createdAt)
          }
          ordersAssigned += 1
        }
        tripCount += 1
        busyDashers += 1
        break
      }

      case 'arrived_at_pickup':
      case 'delivery_completed': {
        const dasherId = event.dasher_id
        const orderId = event.order_id
        if (!dasherId || !orderId) break
        const timeline = ordersById.get(orderId)
        const isPickup = event.kind === 'arrived_at_pickup'
        const location = isPickup
          ? timeline?.order.pickup_location
          : timeline?.order.dropoff_location
        if (!location) break

        const trip = openTrip.get(dasherId)
        if (trip) {
          const from = position.get(dasherId) ?? trip.origin
          const kind: StopKind = isPickup ? 'pickup' : 'dropoff'
          const road = routed.get(`${dasherId}@${orderId}@${kind}@${t}`)
          // Under a routed model the distance charged is the road distance, and it must be
          // the one the viewer accumulates too, or the metrics shown at the horizon stop
          // agreeing with summary.json.
          const distance = road ? road.distance_m : haversine(from, location)
          const leg: Leg = {
            from,
            to: location,
            startTime: trip.stops.at(-1)?.at ?? trip.dispatchedAt,
            endTime: t,
            distanceM: distance,
          }
          if (road) {
            const path = decodePolyline(road.polyline)
            if (path.length >= 2) {
              leg.path = path
              leg.cumulative = cumulativeDistances(path, haversine)
            }
          }
          trip.legs.push(leg)
          trip.stops.push({
            kind: isPickup ? 'pickup' : 'dropoff',
            orderId,
            location,
            at: t,
            final: isFinal(event),
          })
          trip.distanceM += distance
          // Fleet distance accrues as each leg is actually driven, matching
          // `MetricsCollector.record_leg`. Deadhead is not added here: it was charged at
          // dispatch, as the engine charges it.
          fleetDistanceM += distance
        }
        position.set(dasherId, location)

        if (isPickup) {
          if (timeline && timeline.pickedUpAt === null) timeline.pickedUpAt = t
        } else {
          ordersDelivered += 1
          if (timeline) timeline.deliveredAt = t
          if (isFinal(event)) {
            if (trip) trip.completedAt = t
            openTrip.delete(dasherId)
            busyDashers -= 1
          }
        }
        break
      }

      case 'batch_window_closed': {
        batchWindows.push({ closedAt: t, tripIds: [], orderIds: [] })
        break
      }

      default:
        break
    }

    pushCheckpoint(t)
  }

  // Attribute each trip to the window that produced it. A batch strategy dispatches in the
  // same instant the window closes, so the two share a timestamp exactly.
  if (batchWindows.length > 0) {
    const windowAt = new Map<number, BatchWindow>()
    for (const w of batchWindows) windowAt.set(w.closedAt, w)
    for (const trip of trips) {
      const window = windowAt.get(trip.dispatchedAt)
      if (window) {
        window.tripIds.push(trip.id)
        window.orderIds.push(...trip.orderIds)
      }
    }
  }

  const horizon = bundle.horizon_seconds || bundle.final_time || lastTime

  return {
    bundle,
    horizon,
    numDashers: bundle.initial_dashers.length || bundle.stats.dasher_count,
    trips,
    tripsById,
    tripsByDasher,
    ordersById,
    dashers: bundle.initial_dashers,
    checkpoints,
    latenciesByTime,
    batchWindows,
  }
}

/** Index of the last checkpoint at or before `t`, or -1 when `t` precedes every event. */
export function checkpointIndexAt(checkpoints: Checkpoint[], t: number): number {
  let low = 0
  let high = checkpoints.length - 1
  let found = -1
  while (low <= high) {
    const mid = (low + high) >> 1
    const entry = checkpoints[mid]
    if (entry !== undefined && entry.time <= t) {
      found = mid
      low = mid + 1
    } else {
      high = mid - 1
    }
  }
  return found
}
