/**
 * The navigation playground: pick two places and a time, and see what planning on the
 * traffic ahead buys over planning on the traffic now, on the real routing engine. Close
 * roads and watch every planner route around them; look under the hood at the versions and
 * timings behind each answer.
 *
 * Requests are paced, not cancelled: at most one trip request is in flight, and while it is,
 * only the latest wish is remembered. Dragging the time slider therefore asks for as many
 * trips as the server can answer, never a queue of stale ones.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { ApiError } from '../api/client'
import type { ClosedRoad, Example, Layer, Overview, Planner, Profile, Snap, Status, Trip, Versions } from './api'
import { playgroundApi } from './api'
import { EnginePanel } from './EnginePanel'
import { NavigateMap, type Pin, type RoadHover, type Tool } from './NavigateMap'
import { TripPanel } from './TripPanel'
import { clockLabel, epochAt, middleArc, pairs, SLOW_LEVELS, signedMinutes, tripLength } from './model'

const BAND_NAMES = ['Local street', 'Collector', 'Arterial', 'Highway']

function message(caught: unknown): string {
  return caught instanceof ApiError ? caught.message : String(caught)
}

/** Run `job`s one at a time, keeping only the latest that arrives while one runs. */
function usePaced(): (job: () => Promise<void>) => void {
  const running = useRef(false)
  const next = useRef<(() => Promise<void>) | null>(null)
  const schedule = useCallback((job: () => Promise<void>): void => {
    if (running.current) {
      next.current = job
      return
    }
    running.current = true
    void job().finally(() => {
      running.current = false
      const queued = next.current
      next.current = null
      if (queued) schedule(queued)
    })
  }, [])
  return schedule
}

function boundsOf(lines: number[][]): [number, number, number, number] {
  let w = Infinity
  let s = Infinity
  let e = -Infinity
  let n = -Infinity
  for (const line of lines) {
    for (const [lon, lat] of pairs(line)) {
      w = Math.min(w, lon)
      e = Math.max(e, lon)
      s = Math.min(s, lat)
      n = Math.max(n, lat)
    }
  }
  return [w, s, e, n]
}

export function NavigateMode(): React.JSX.Element {
  const [overview, setOverview] = useState<Overview | null>(null)
  const [city, setCity] = useState<string | null>(null)
  const [status, setStatus] = useState<Status | null>(null)
  const [layer, setLayer] = useState<Layer | null>(null)
  const [bootError, setBootError] = useState<string | null>(null)
  const [source, setSource] = useState<Snap | null>(null)
  const [target, setTarget] = useState<Snap | null>(null)
  const [kind, setKind] = useState<Trip['kind']>('leave_at')
  const [at, setAt] = useState(9000)
  const [trip, setTrip] = useState<Trip | null>(null)
  const [tripError, setTripError] = useState<string | null>(null)
  const [profile, setProfile] = useState<Profile | null>(null)
  const [closures, setClosures] = useState<ClosedRoad[]>([])
  const [closureGen, setClosureGen] = useState(0)
  const [versions, setVersions] = useState<Versions | null>(null)
  const [last, setLast] = useState<Status['last']>({})
  const [tool, setTool] = useState<Tool>('route')
  const [highlight, setHighlight] = useState<Planner | null>(null)
  const [hover, setHover] = useState<RoadHover | null>(null)
  const [focus, setFocus] = useState<{ key: number; bounds: [number, number, number, number] } | null>(null)
  const [roundTripMs, setRoundTripMs] = useState<number | null>(null)
  const [before, setBefore] = useState<{ trip: Trip; what: string } | null>(null)
  const [reroute, setReroute] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const paceTrip = usePaced()
  const paceProfile = usePaced()
  const pendingFocus = useRef(false)

  const startHour = status?.window.start_hour ?? 15
  const windowSeconds = (status?.window.hours ?? 5) * 3600

  useEffect(() => {
    playgroundApi
      .overview()
      .then((o) => {
        setOverview(o)
        if (!o.native) setBootError('The playground needs the native routing core: uv pip install ./native')
        else if (!o.default) setBootError('No road graph found. Madison ships with the repository in data/.')
        else setCity(o.default)
      })
      .catch((caught: unknown) => setBootError(message(caught)))
  }, [])

  const openExample = useCallback((example: Example) => {
    const [sLat, sLon] = example.source_at
    const [tLat, tLon] = example.target_at
    setSource({ junction: example.source, lat: sLat, lon: sLon })
    setTarget({ junction: example.target, lat: tLat, lon: tLon })
    if (example.arrive_by_s !== undefined) {
      setKind('arrive_by')
      setAt(example.arrive_by_s)
    } else {
      setKind('leave_at')
      setAt(example.depart_s ?? 9000)
    }
    pendingFocus.current = true
  }, [])

  // A city: its services (built on first use, a second or so for the metro graph), its
  // traffic layer, and the first example trip.
  useEffect(() => {
    if (!city) return
    let stale = false
    setStatus(null)
    setLayer(null)
    setTrip(null)
    setProfile(null)
    setSource(null)
    setTarget(null)
    setBefore(null)
    setReroute(null)
    setNotice(null)
    playgroundApi
      .status(city)
      .then((s) => {
        if (stale) return
        setStatus(s)
        setVersions(s.versions)
        setLast(s.last)
        setClosures(s.closures)
        const first = s.examples[0]
        if (first) openExample(first)
        playgroundApi
          .layer(city)
          .then((l) => !stale && setLayer(l))
          .catch((caught: unknown) => !stale && setNotice(`Traffic layer: ${message(caught)}`))
      })
      .catch((caught: unknown) => !stale && setBootError(message(caught)))
    return () => {
      stale = true
    }
  }, [city, openExample])

  // The trip, whenever where, when or the closures change.
  useEffect(() => {
    if (!city || !source || !target || source.junction === target.junction) {
      setTrip(null)
      return
    }
    const query = { source: source.junction, target: target.junction, kind, at }
    paceTrip(async () => {
      const began = performance.now()
      try {
        const t = await playgroundApi.trip(city, query)
        setRoundTripMs(performance.now() - began)
        setTrip(t)
        setTripError(null)
        setVersions(t.service.versions)
        setLast(t.service.last)
        if (pendingFocus.current) {
          pendingFocus.current = false
          setFocus((f) => ({ key: (f?.key ?? 0) + 1, bounds: boundsOf([t.forecast.route.line, t.live.route.line]) }))
        }
      } catch (caught) {
        setTrip(null)
        setTripError(message(caught))
      }
    })
  }, [city, source, target, kind, at, closureGen, paceTrip])

  // Trip time by departure, once the trip for these ends is in: fetched after it, not
  // alongside, so the profile's threads do not inflate the trip's own search times.
  const tripEnds = trip ? `${trip.source}-${trip.target}-${trip.forecast.version}` : null
  useEffect(() => {
    if (!city || !tripEnds) {
      setProfile(null)
      return
    }
    const [s, t] = tripEnds.split('-').map(Number)
    paceProfile(async () => {
      try {
        setProfile(await playgroundApi.profile(city, s!, t!))
      } catch {
        setProfile(null)
      }
    })
  }, [city, tripEnds, paceProfile])

  // After a closure, say what it did to the time-aware route once the new trip is in.
  useEffect(() => {
    if (!before || !trip || trip === before.trip) return
    const delta = trip.forecast.arrive_s - before.trip.forecast.arrive_s
    const same = trip.forecast.route.arcs.join() === before.trip.forecast.route.arcs.join()
    const fc = trip.service.last.forecast
    setReroute(
      `${before.what}: ${same ? 'the route did not change' : `rerouted, ${signedMinutes(delta)}`}.` +
        (fc ? ` New forecast v${fc.version} published in ${fc.visible_ms.toFixed(0)} ms.` : ''),
    )
  }, [trip, before])

  const snapTo = useCallback(
    async (pin: Pin): Promise<Snap | null> => {
      if (!city) return null
      try {
        return await playgroundApi.snap(city, pin.lat, pin.lon)
      } catch (caught) {
        setNotice(message(caught))
        return null
      }
    },
    [city],
  )

  const onMapClick = useCallback(
    async (pin: Pin, button: 'left' | 'right') => {
      const snapped = await snapTo(pin)
      if (!snapped) return
      setBefore(null)
      setReroute(null)
      if (button === 'right' || !source) setSource(snapped)
      else setTarget(snapped)
    },
    [snapTo, source],
  )

  const onPinMoved = useCallback(
    async (which: 'source' | 'target', pin: Pin) => {
      const snapped = await snapTo(pin)
      if (!snapped) return
      setBefore(null)
      setReroute(null)
      if (which === 'source') setSource(snapped)
      else setTarget(snapped)
    },
    [snapTo],
  )

  const changeClosures = useCallback(
    async (change: { close?: number[]; reopen?: number[] }, what: string): Promise<boolean> => {
      if (!city) return false
      setBusy(true)
      setNotice(null)
      try {
        const reply = await playgroundApi.closures(city, change)
        setClosures(reply.closures)
        setVersions(reply.versions)
        setLast(reply.last)
        if (trip) setBefore({ trip, what })
        setClosureGen((g) => g + 1)
        return true
      } catch (caught) {
        setNotice(message(caught))
        return false
      } finally {
        setBusy(false)
      }
    },
    [city, trip],
  )

  const onCloseOnRoute = useCallback(async () => {
    if (!trip) return
    const route = trip.forecast.route
    const middle = middleArc(route)
    if (middle === null) return
    // The middle road, or the nearest one to it whose closure strands no junction.
    const k = route.arcs.indexOf(middle)
    for (const step of [0, 1, -1, 2, -2, 3, -3, 4, -4]) {
      const arc = route.arcs[k + step]
      if (arc !== undefined && (await changeClosures({ close: [arc] }, 'Closed a road on the route'))) return
    }
  }, [trip, changeClosures])

  const onReopenAll = useCallback(async () => {
    if (!city) return
    setBusy(true)
    try {
      const reply = await playgroundApi.reopenAll(city)
      setClosures(reply.closures)
      setVersions(reply.versions)
      setLast(reply.last)
      if (trip) setBefore({ trip, what: 'Reopened every road' })
      setClosureGen((g) => g + 1)
    } catch (caught) {
      setNotice(message(caught))
    } finally {
      setBusy(false)
    }
  }, [city, trip])

  const epoch = useMemo(() => {
    if (!status) return 0
    const shown = kind === 'arrive_by' && trip ? trip.forecast.depart_s : at
    return epochAt(shown, status.window.epoch_s, Math.round((status.window.hours * 3600) / status.window.epoch_s))
  }, [status, kind, trip, at])
  const trafficAt = status ? epoch * status.window.epoch_s : 0

  const routes = useMemo(() => {
    if (!trip) return {}
    const out: Partial<Record<Planner | 'before', Trip['forecast']['route']>> = {
      forecast: trip.forecast.route,
      live: trip.live.route,
    }
    if (highlight === 'free') out.free = trip.free.route
    if (before && before.trip.forecast.route.arcs.join() !== trip.forecast.route.arcs.join()) {
      out.before = before.trip.forecast.route
    }
    return out
  }, [trip, highlight, before])

  if (bootError) {
    return (
      <div className="boot-error">
        <h1>Route planner</h1>
        <p>{bootError}</p>
      </div>
    )
  }

  return (
    <div className="navigate">
      <NavigateMap
        bounds={status?.bounds ?? null}
        layer={layer}
        epoch={epoch}
        closures={closures}
        routes={routes}
        highlight={highlight}
        source={source}
        target={target}
        tool={tool}
        focus={focus}
        onMapClick={onMapClick}
        onPinMoved={onPinMoved}
        onCloseArcs={(arcs) => void changeClosures({ close: arcs }, 'Closed a road')}
        onReopenArcs={(arcs) => void changeClosures({ reopen: arcs }, 'Reopened a road')}
        onHover={setHover}
      />

      <TripPanel
        cities={overview?.cities ?? []}
        city={city}
        onCity={setCity}
        examples={status?.examples ?? []}
        onExample={openExample}
        source={source}
        target={target}
        onSwap={() => {
          setSource(target)
          setTarget(source)
        }}
        kind={kind}
        onKind={setKind}
        at={at}
        onAt={setAt}
        startHour={startHour}
        windowSeconds={windowSeconds}
        trip={trip}
        tripError={tripError}
        profile={profile}
        highlight={highlight}
        onHighlight={setHighlight}
        tool={tool}
        onTool={setTool}
        closures={closures.length}
        onCloseOnRoute={() => void onCloseOnRoute()}
        onReopenAll={() => void onReopenAll()}
        reroute={reroute}
        notice={notice}
        busy={busy}
      />

      {status && versions && (
        <EnginePanel status={status} versions={versions} last={last} trip={trip} roundTripMs={roundTripMs} />
      )}

      <div className="nav-clock">
        <span className="dot-live" />
        Traffic at <strong>{clockLabel(trafficAt, startHour)}</strong>
        <span className="muted"> · simulated</span>
      </div>

      <div className="nav-legend">
        <span className="legend-title">Travel time vs free flow</span>
        {SLOW_LEVELS.map((l) => (
          <span key={l.from}>
            <i style={{ background: l.color }} />
            {l.label}
          </span>
        ))}
        <span>
          <i className="legend-closed" />
          closed
        </span>
      </div>

      {!status && <div className="nav-loading">Building routing services…</div>}

      {hover && status && (
        <div className="nav-tooltip" style={{ left: hover.x + 14, top: hover.y + 14 }}>
          <strong>{BAND_NAMES[hover.band] ?? 'Road'}</strong> · {(hover.slow / 100).toFixed(2)}× free-flow time at{' '}
          {clockLabel(trafficAt, startHour)}
          {tool === 'close' && <div className="muted">Click to close it both ways</div>}
        </div>
      )}
      {trip && kind === 'arrive_by' && (
        <div className="nav-deadline">
          Arrive by {clockLabel(at, startHour)}: leave at{' '}
          <strong>{clockLabel(trip.forecast.depart_s, startHour)}</strong> (
          {tripLength(at - trip.forecast.depart_s)})
        </div>
      )}
    </div>
  )
}
