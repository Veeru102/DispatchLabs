/**
 * A simulated drive on the real routing services.
 *
 * Two cars leave together: one on the time-aware route, one on the route planned on the
 * traffic in force. The clock is the simulated day, played fast. The current-traffic car does
 * what a live navigator does: at every traffic update (each new epoch, every 10 simulated
 * minutes) it asks the live service for a route from where it is under the new traffic, and
 * takes it if it differs. The time-aware car needs no updates: it planned on them. When a
 * road closes (the scenario's, or one the user closes mid-drive) both are told, and each car
 * whose road ahead is closed asks its own planner for a new route from where it is.
 *
 * Decisions happen at fixed simulated times, and the clock waits for each answer, so a drive
 * is reproducible: the same trip and closures give the same routes and arrivals every time.
 * The timings shown alongside are measured live by the server.
 */

import { useCallback, useEffect, useRef, useState } from 'react'

import { ApiError } from '../api/client'
import type { ClosedRoad, ServiceState, Trip } from './api'
import { playgroundApi } from './api'
import { ahead, arcsAhead, arrival, type Car, niceSpeed, replanPoint, switchTo } from './drive'
import { clockLabel, micros, millis, type Position, signedMinutes, tripLength } from './model'

export type CarId = 'forecast' | 'live'

export const CAR_NAMES: Record<CarId, string> = {
  forecast: 'Time-aware',
  live: 'Current traffic',
}

export interface DriveEvent {
  id: number
  at_s: number
  kind: 'start' | 'update' | 'closure' | 'reroute' | 'arrive' | 'note' | 'summary'
  car?: CarId
  title: string
  detail: string
  /** A server-side measurement, shown as one. */
  measured?: string
  quiet?: boolean
}

export interface Drive {
  t: number
  depart_s: number
  playing: boolean
  speed: number
  busy: boolean
  finished: boolean
  cars: Car[]
  arrived: Partial<Record<CarId, number>>
  events: DriveEvent[]
  ghost: Position[] | null
  scenario: { at_s: number; arcs: number[]; done: boolean } | null
}

interface Options {
  city: string | null
  startHour: number
  epochSeconds: number
  onService: (state: ServiceState) => void
  onClosures: (closures: ClosedRoad[]) => void
}

const SPEEDS = [30, 60, 120, 240, 480]
const FRAME_MS = 33

function sameArcs(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((x, i) => x === b[i])
}

export function useDrive({ city, startHour, epochSeconds, onService, onClosures }: Options) {
  const ref = useRef<Drive | null>(null)
  const plan = useRef<{ trip: Trip; scenario: Drive['scenario'] } | null>(null)
  const nextUpdate = useRef(0)
  const ghostUntil = useRef(0)
  const ids = useRef(0)
  const [, setFrame] = useState(0)
  const [active, setActive] = useState(false)
  const commit = useCallback(() => setFrame((f) => f + 1), [])
  const clock = useCallback((s: number) => clockLabel(s, startHour), [startHour])
  const callbacks = useRef({ onService, onClosures })
  callbacks.current = { onService, onClosures }

  const log = useCallback((d: Drive, event: Omit<DriveEvent, 'id'>) => {
    d.events = [...d.events, { ...event, id: ids.current++ }]
  }, [])

  const replace = (d: Drive, car: Car): void => {
    d.cars = d.cars.map((c) => (c.planner === car.planner ? car : c))
  }

  const trafficUpdate = useCallback(
    async (d: Drive, at: number) => {
      const car = d.cars.find((c) => c.planner === 'live')
      const point = car && d.arrived.live === undefined ? replanPoint(car, at) : null
      if (!car || !point || !city || !plan.current) return
      const r = await playgroundApi.reroute(city, 'live', point.via, point.at_s, plan.current.trip.target)
      callbacks.current.onService(r.service)
      const before = car.predicted_arrive_s
      const eta = `ETA ${clock(r.predicted_arrive_s)} (${signedMinutes(r.predicted_arrive_s - before)})`
      if (sameArcs(r.route.arcs, car.leg.route.arcs.slice(point.k + 1))) {
        replace(d, { ...car, predicted_arrive_s: r.predicted_arrive_s })
        log(d, {
          at_s: at,
          kind: 'update',
          car: 'live',
          title: `Traffic update · v${r.version}`,
          detail: `Current-traffic car keeps its route · ${eta}`,
          measured: micros(r.query_us),
          quiet: true,
        })
        return
      }
      d.ghost = ahead(car, at)
      ghostUntil.current = performance.now() + 3500
      replace(d, switchTo(car, point.k, r.route, point.at_s, r.predicted_arrive_s))
      log(d, {
        at_s: at,
        kind: 'update',
        car: 'live',
        title: `Traffic update · v${r.version}`,
        detail: `Current-traffic car takes a new route · ${eta}`,
        measured: micros(r.query_us),
      })
    },
    [city, clock, log],
  )

  /** Close the first of `candidates` that strands no junction, and reroute around it. */
  const closeRoads = useCallback(
    async (d: Drive, candidates: number[][], what: string) => {
      if (!city || !plan.current) return
      let reply = null
      let refused = ''
      for (const arcs of candidates) {
        try {
          reply = await playgroundApi.closures(city, { close: arcs })
          break
        } catch (caught) {
          refused = caught instanceof ApiError ? caught.message : String(caught)
        }
      }
      if (!reply) {
        log(d, { at_s: d.t, kind: 'note', title: 'Could not close that road', detail: refused })
        return
      }
      callbacks.current.onClosures(reply.closures)
      callbacks.current.onService(reply)
      const live = reply.last.closure
      const forecast = reply.last.forecast
      log(d, {
        at_s: d.t,
        kind: 'closure',
        title: what,
        detail:
          live && forecast
            ? `Partial update to the live router (v${live.version}) in ${millis(live.visible_ms)}; new forecast v${forecast.version} in ${millis(forecast.visible_ms)}`
            : 'Every router updated',
      })
      const closed = new Set(reply.closures.flatMap((c) => c.arcs))
      for (const car of d.cars) {
        if (d.arrived[car.planner] !== undefined) continue
        const name = CAR_NAMES[car.planner]
        if (!arcsAhead(car, d.t).some((a) => closed.has(a))) {
          log(d, { at_s: d.t, kind: 'note', car: car.planner, title: `${name} car`, detail: 'Its route ahead avoids the closure', quiet: true })
          continue
        }
        const point = replanPoint(car, d.t)
        if (!point) continue
        try {
          const r = await playgroundApi.reroute(city, car.planner, point.via, point.at_s, plan.current.trip.target)
          callbacks.current.onService(r.service)
          d.ghost = ahead(car, d.t)
          ghostUntil.current = performance.now() + 3500
          const before = car.predicted_arrive_s
          replace(d, switchTo(car, point.k, r.route, point.at_s, r.predicted_arrive_s))
          log(d, {
            at_s: d.t,
            kind: 'reroute',
            car: car.planner,
            title: `${name} car rerouted`,
            detail: `ETA ${clock(r.predicted_arrive_s)} (${signedMinutes(r.predicted_arrive_s - before)})${
              car.planner === 'forecast' ? ` · forecast v${r.version}` : ` · live v${r.version}`
            }`,
            measured: micros(r.query_us),
          })
        } catch (caught) {
          log(d, {
            at_s: d.t,
            kind: 'note',
            car: car.planner,
            title: `${name} car is stuck`,
            detail: caught instanceof ApiError ? caught.message : String(caught),
          })
        }
      }
    },
    [city, clock, log],
  )

  const begin = useCallback(
    (trip: Trip, scenario: { at_s: number; arcs: number[] } | null) => {
      plan.current = { trip, scenario: scenario ? { ...scenario, done: false } : null }
      const cars: Car[] = (['forecast', 'live'] as const).map((planner) => ({
        planner,
        leg: { route: trip[planner].route, depart_s: trip[planner].depart_s },
        driven: [],
        predicted_arrive_s: trip[planner].predicted_arrive_s,
        promised_s: trip[planner].predicted_arrive_s,
        reroutes: 0,
      }))
      const depart = Math.min(...cars.map((c) => c.leg.depart_s))
      const end = Math.max(...cars.map(arrival))
      nextUpdate.current = (Math.floor(depart / epochSeconds) + 1) * epochSeconds
      const d: Drive = {
        t: depart,
        depart_s: depart,
        playing: true,
        speed: niceSpeed(end - depart),
        busy: false,
        finished: false,
        cars,
        arrived: {},
        events: [],
        ghost: null,
        scenario: plan.current.scenario,
      }
      const together = trip.forecast.depart_s === trip.live.depart_s
      log(d, {
        at_s: depart,
        kind: 'start',
        title: together ? `Both cars leave at ${clock(depart)}` : 'Each car leaves when its planner says',
        detail:
          'The time-aware car plans on the traffic ahead. The current-traffic car plans on the traffic now, and re-plans at every traffic update, as a live navigator does.',
      })
      ref.current = d
      setActive(true)
      commit()
    },
    [clock, commit, epochSeconds, log],
  )

  const finish = useCallback(
    (d: Drive) => {
      d.finished = true
      d.playing = false
      const f = d.arrived.forecast
      const l = d.arrived.live
      if (f === undefined || l === undefined) return
      const live = d.cars.find((c) => c.planner === 'live')
      const changes = live?.reroutes ?? 0
      const gap = l - f
      log(d, {
        at_s: d.t,
        kind: 'summary',
        title:
          Math.abs(gap) < 30
            ? 'Both arrived together'
            : gap > 0
              ? `Time-aware arrived ${tripLength(gap)} sooner`
              : `Current traffic arrived ${tripLength(-gap)} sooner`,
        detail: `Time-aware ${clock(f)}; current traffic ${clock(l)}, after ${changes} change${changes === 1 ? '' : 's'} of route.`,
      })
    },
    [clock, log],
  )

  // The clock: advance, stopping at each decision until it is answered.
  useEffect(() => {
    if (!active) return
    let raf = 0
    let last = performance.now()
    let shown = 0
    const frame = (now: number) => {
      const d = ref.current
      if (!d) return
      const dt = Math.min(0.1, (now - last) / 1000)
      last = now
      if (d.playing && !d.busy && !d.finished) {
        const goal = d.t + dt * d.speed
        const liveOn = d.arrived.live === undefined
        const scenarioAt = d.scenario && !d.scenario.done ? d.scenario.at_s : Infinity
        const updateAt = liveOn ? nextUpdate.current : Infinity
        const due = Math.min(scenarioAt, updateAt)
        if (due <= goal) {
          d.t = Math.max(d.t, due)
          d.busy = true
          let job: Promise<void>
          if (due === scenarioAt && d.scenario) {
            d.scenario.done = true
            job = closeRoads(d, [d.scenario.arcs], 'Road closed ahead')
          } else {
            nextUpdate.current += epochSeconds
            job = trafficUpdate(d, due)
          }
          void job
            .catch((caught: unknown) =>
              log(d, { at_s: d.t, kind: 'note', title: 'Request failed', detail: String(caught) }),
            )
            .finally(() => {
              d.busy = false
              last = performance.now()
            })
        } else {
          d.t = goal
        }
        for (const car of d.cars) {
          const at = arrival(car)
          if (d.arrived[car.planner] === undefined && d.t >= at) {
            d.arrived[car.planner] = at
            log(d, {
              at_s: at,
              kind: 'arrive',
              car: car.planner,
              title: `${CAR_NAMES[car.planner]} car arrived`,
              detail: `${clock(at)}, ${tripLength(at - (plan.current?.trip[car.planner].depart_s ?? d.depart_s))} after leaving`,
            })
          }
        }
        if (d.cars.every((c) => d.arrived[c.planner] !== undefined)) finish(d)
      }
      if (d.ghost && now > ghostUntil.current) d.ghost = null
      if (now - shown >= FRAME_MS) {
        shown = now
        commit()
      }
      raf = requestAnimationFrame(frame)
    }
    raf = requestAnimationFrame(frame)
    return () => cancelAnimationFrame(raf)
  }, [active, closeRoads, commit, epochSeconds, finish, log, trafficUpdate])

  // Leaving the page mid-drive still reopens the scenario's closure: the server's state is
  // shared, and the next visitor should find the roads as the demo found them.
  useEffect(() => {
    if (!active || !city) return
    const leave = () => {
      const d = ref.current
      if (!d?.scenario?.done) return
      const body = JSON.stringify({ close: [], reopen: d.scenario.arcs })
      navigator.sendBeacon(
        `/api/playground/${encodeURIComponent(city)}/closures`,
        new Blob([body], { type: 'application/json' }),
      )
    }
    window.addEventListener('pagehide', leave)
    return () => window.removeEventListener('pagehide', leave)
  }, [active, city])

  /** Leave the drive, reopening the scenario's closure if the drive made it. */
  const stop = useCallback(async () => {
    const d = ref.current
    ref.current = null
    setActive(false)
    commit()
    if (d?.scenario?.done && city) {
      const reply = await playgroundApi.closures(city, { reopen: d.scenario.arcs })
      callbacks.current.onClosures(reply.closures)
      callbacks.current.onService(reply)
    }
  }, [city, commit])

  const restart = useCallback(async () => {
    const saved = plan.current
    await stop()
    if (saved) begin(saved.trip, saved.scenario ? { at_s: saved.scenario.at_s, arcs: saved.scenario.arcs } : null)
  }, [begin, stop])

  const toggle = useCallback(() => {
    const d = ref.current
    if (!d || d.finished) return
    d.playing = !d.playing
    commit()
  }, [commit])

  const faster = useCallback(() => {
    const d = ref.current
    if (!d) return
    d.speed = SPEEDS[(SPEEDS.indexOf(d.speed) + 1) % SPEEDS.length] ?? 120
    commit()
  }, [commit])

  /** Close roads now, mid-drive (the first of `candidates` allowed), and reroute whoever
   * they are in the way of. */
  const close = useCallback(
    async (candidates: number[][], what: string) => {
      const d = ref.current
      if (!d || d.busy || d.finished) return
      d.busy = true
      try {
        await closeRoads(d, candidates, what)
      } finally {
        d.busy = false
        commit()
      }
    },
    [closeRoads, commit],
  )

  return { drive: active ? ref.current : null, begin, stop, restart, toggle, faster, close }
}
