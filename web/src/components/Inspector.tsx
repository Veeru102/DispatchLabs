/**
 * Entity inspection.
 *
 * Every field shown here is either recorded by the engine or derived from recorded data by
 * the replay reconstruction. Nothing is invented to fill a row: where the simulation does
 * not track something — a dasher's speed history, an ETA it never computed — there is no
 * row for it, rather than a plausible-looking placeholder.
 */

import type { GeoTrace, RunBundle } from '../api/types'
import type { DasherState, OrderState } from '../replay/state'
import type { Timeline, Trip } from '../replay/timeline'
import { haversine } from '../replay/timeline'
import { STATUS_LABELS, count, decimal, duration, km, millis } from './format'

interface Props {
  timeline: Timeline
  bundle: RunBundle
  order: OrderState | null
  dasher: DasherState | null
  trip: Trip | null
  trace: GeoTrace | null
  onSelectOrder: (id: string) => void
  onSelectDasher: (id: string) => void
  onClear: () => void
}

export function Inspector({
  timeline,
  bundle,
  order,
  dasher,
  trip,
  trace,
  onSelectOrder,
  onSelectDasher,
  onClear,
}: Props): React.JSX.Element | null {
  if (!order && !dasher) return null

  return (
    <div className="panel inspector">
      <h2>
        {order ? 'Order' : 'Dasher'}
        <button type="button" className="chip" onClick={onClear}>
          Close
        </button>
      </h2>
      {order && (
        <OrderDetail
          order={order}
          trip={trip}
          trace={trace}
          bundle={bundle}
          onSelectDasher={onSelectDasher}
        />
      )}
      {dasher && (
        <DasherDetail
          dasher={dasher}
          timeline={timeline}
          onSelectOrder={onSelectOrder}
        />
      )}
    </div>
  )
}

function Row({ label, value, hint }: { label: string; value: React.ReactNode; hint?: string }): React.JSX.Element {
  return (
    <div className="detail-row" title={hint}>
      <span>{label}</span>
      <span className="detail-value">{value}</span>
    </div>
  )
}

function coords(location: [number, number]): string {
  return `${location[0].toFixed(5)}, ${location[1].toFixed(5)}`
}

function OrderDetail({
  order,
  trip,
  trace,
  bundle,
  onSelectDasher,
}: {
  order: OrderState
  trip: Trip | null
  trace: GeoTrace | null
  bundle: RunBundle
  onSelectDasher: (id: string) => void
}): React.JSX.Element {
  const straightLine = haversine(order.pickup, order.dropoff)
  const wait = order.assignedAt !== null ? order.assignedAt - order.createdAt : null
  const total = order.deliveredAt !== null ? order.deliveredAt - order.createdAt : null

  return (
    <>
      <code className="entity-id">{order.id}</code>
      <Row label="Status" value={STATUS_LABELS[order.status] ?? order.status} />
      <Row label="Arrived" value={duration(order.createdAt)} />
      <Row label="Assigned" value={duration(order.assignedAt)} />
      <Row label="Picked up" value={duration(order.pickedUpAt)} />
      <Row label="Delivered" value={duration(order.deliveredAt)} />
      <Row label="Wait to assign" value={duration(wait)} />
      {total !== null && <Row label="Total time" value={duration(total)} />}

      <h3>Locations</h3>
      <Row label="Pickup" value={<code>{coords(order.pickup)}</code>} />
      <Row label="Dropoff" value={<code>{coords(order.dropoff)}</code>} />
      <Row
        label="Pickup → dropoff"
        value={km(straightLine)}
        hint="Straight-line great-circle distance, the model the simulation uses"
      />

      {order.dasherId && (
        <>
          <h3>Trip</h3>
          <Row
            label="Dasher"
            value={
              <button type="button" className="link" onClick={() => onSelectDasher(order.dasherId!)}>
                {order.dasherId}
              </button>
            }
          />
          {trip && (
            <>
              <Row
                label="Deadhead"
                value={km(trip.deadheadM)}
                hint="How far the dasher travelled to reach this pickup — what the strategy minimises"
              />
              <Row
                label="Shared trip"
                value={trip.isBatched ? `Yes — ${trip.orderIds.length} orders` : 'No'}
              />
              {trip.isBatched && <RouteStops trip={trip} highlight={order.id} />}
            </>
          )}
        </>
      )}

      {trace && (
        <>
          <h3>H3 lookup</h3>
          <Row label="Resolution" value={String(trace.resolution)} />
          <Row label="Pickup cell" value={<code className="cell-id">{trace.cell}</code>} />
          <Row
            label="Rings searched"
            value={String(trace.rings_searched)}
            hint="Expanded outward until the nearest dasher was provably found"
          />
          <Row label="Candidates examined" value={count(trace.candidates_examined)} />
          <Row label="Chosen" value={trace.chosen ? <code>{trace.chosen}</code> : '—'} />
          {trace.distance_m !== null && <Row label="Distance" value={km(trace.distance_m)} />}
        </>
      )}

      {!trace && bundle.stats.geo && bundle.geo_traces.length === 0 && (
        <p className="hint">
          Re-run with <em>Record H3 search detail</em> to see how the index found this dasher.
        </p>
      )}
    </>
  )
}

function DasherDetail({
  dasher,
  timeline,
  onSelectOrder,
}: {
  dasher: DasherState
  timeline: Timeline
  onSelectOrder: (id: string) => void
}): React.JSX.Element {
  const allTrips = timeline.tripsByDasher.get(dasher.id) ?? []
  const distanceSoFar = allTrips
    .slice(0, dasher.completedTrips)
    .reduce((total, trip) => total + trip.distanceM, 0)

  return (
    <>
      <code className="entity-id">{dasher.id}</code>
      <Row label="State" value={STATUS_LABELS[dasher.status] ?? dasher.status} />
      <Row label="Position" value={<code>{coords(dasher.location)}</code>} />
      <Row label="Completed trips" value={count(dasher.completedTrips)} />
      <Row
        label="Distance driven"
        value={km(distanceSoFar)}
        hint="Across completed trips only"
      />
      <Row label="Trips this run" value={count(allTrips.length)} />

      {dasher.trip ? (
        <>
          <h3>Current trip</h3>
          <Row label="Dispatched" value={duration(dasher.trip.dispatchedAt)} />
          <Row label="Deadhead" value={km(dasher.trip.deadheadM)} />
          <Row label="Orders aboard" value={count(dasher.orderIds.length)} />
          {dasher.nextStop && (
            <Row
              label="Next stop"
              value={`${dasher.nextStop.kind} of ${dasher.nextStop.orderId} at ${duration(dasher.nextStop.at)}`}
            />
          )}
          <div className="chip-list">
            {dasher.trip.orderIds.map((id) => (
              <button key={id} type="button" className="chip" onClick={() => onSelectOrder(id)}>
                {id}
              </button>
            ))}
          </div>
          {dasher.trip.isBatched && <RouteStops trip={dasher.trip} />}
        </>
      ) : (
        <p className="hint">Idle — waiting for an assignment.</p>
      )}
    </>
  )
}

/** The numbered itinerary that makes a shared trip legible. */
function RouteStops({ trip, highlight }: { trip: Trip; highlight?: string }): React.JSX.Element {
  return (
    <>
      <h3>Route</h3>
      <ol className="route-stops">
        {trip.stops.map((stop, index) => (
          <li
            key={`${stop.kind}-${stop.orderId}-${index}`}
            className={stop.orderId === highlight ? 'route-stop-highlight' : ''}
          >
            <span className={`stop-kind stop-${stop.kind}`}>{stop.kind}</span>
            <code>{stop.orderId}</code>
            <span className="stop-time">{duration(stop.at)}</span>
          </li>
        ))}
      </ol>
      {trip.stops.length === 0 && (
        <p className="hint">Dispatched, but the run ended before its first stop.</p>
      )}
      <Row label="Trip distance" value={km(trip.distanceM)} />
      {trip.isBatched && (
        <Row
          label="Saving vs. two trips"
          value={<SharedSaving trip={trip} />}
          hint="Straight-line comparison against serving these orders on separate trips"
        />
      )}
    </>
  )
}

/**
 * What pairing bought on this specific trip.
 *
 * The baseline is one dasher doing both trips back to back — the same comparison the pairing
 * heuristic makes when it decides. Comparing against *two* dashers would credit batching
 * with a deadhead it never saved.
 */
function SharedSaving({ trip }: { trip: Trip }): React.JSX.Element {
  if (trip.stops.length < trip.orderIds.length * 2) return <span>—</span>
  const pickups = new Map<string, [number, number]>()
  const dropoffs = new Map<string, [number, number]>()
  for (const stop of trip.stops) {
    if (stop.kind === 'pickup') pickups.set(stop.orderId, stop.location)
    else dropoffs.set(stop.orderId, stop.location)
  }
  let solo = 0
  for (const id of trip.orderIds) {
    const pickup = pickups.get(id)
    const dropoff = dropoffs.get(id)
    if (!pickup || !dropoff) return <span>—</span>
    solo += haversine(pickup, dropoff)
  }
  const shared = trip.distanceM - trip.deadheadM
  const saved = solo - shared
  return (
    <span className={saved > 0 ? 'metric-good' : undefined}>
      {saved > 0 ? `${km(saved)} shorter` : `${km(-saved)} longer`}
    </span>
  )
}

/** Solver timing, shown only where it can be labelled for what it is. */
export function SolverTiming({ bundle }: { bundle: RunBundle }): React.JSX.Element | null {
  const solve = bundle.compute.solve_seconds
  if (solve === null || solve === undefined) return null
  return (
    <p className="hint">
      Solver time {millis(solve)} across {count(bundle.stats.batching?.solver_calls ?? 0)} calls.
      <em>
        Wall-clock measurement — machine-dependent, and deliberately not part of the run&apos;s
        deterministic output.
      </em>
    </p>
  )
}

export { decimal }
