/**
 * The route planner: pick two places and a time, and see what planning on the traffic ahead
 * buys over planning on the traffic now, on the real routing engine; drive the routes through
 * the simulated evening and watch them re-plan as traffic changes and roads close; look at
 * what each answer cost.
 *
 * Requests are paced, not cancelled: at most one trip request is in flight, and while it is,
 * only the latest wish is remembered. Dragging the time control therefore asks for as many
 * trips as the server can answer, never a queue of stale ones.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { ApiError } from '../api/client'
import type { ClosedRoad, Example, Layer, Overview, Planner, Profile, ServiceState, Snap, Status, Trip } from './api'
import { playgroundApi } from './api'
import { ahead, arcAt, headingAt, positionAt, trail } from './drive'
import { DrivePanel } from './DrivePanel'
import { EnginePanel } from './EnginePanel'
import { type DriveView, type MapMenu, NavigateMap, type Pin, type RoadHover, type RouteLabel } from './NavigateMap'
import { clockLabel, compareTrip, epochAt, labelPoint, pairs, signedMinutes, SLOW_LEVELS, tripLength } from './model'
import { publishedApi, type PublishedRouting } from './published'
import { type DemoId, RoutePanel } from './RoutePanel'
import { useDrive } from './useDrive'
import './navigate.css'

const BAND_NAMES = ['Local street', 'Collector', 'Arterial', 'Highway']
const INSETS = { left: 404, right: 376 }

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

function sameArcs(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((x, i) => x === b[i])
}

export function NavigateMode({ onOpenBenchmarks }: { onOpenBenchmarks: () => void }): React.JSX.Element {
  const [overview, setOverview] = useState<Overview | null>(null)
  const [city, setCity] = useState<string | null>(null)
  const [status, setStatus] = useState<Status | null>(null)
  const [layer, setLayer] = useState<Layer | null>(null)
  const [bootError, setBootError] = useState<string | null>(null)
  const [source, setSource] = useState<Snap | null>(null)
  const [target, setTarget] = useState<Snap | null>(null)
  const [places, setPlaces] = useState<{ source: string | null; target: string | null }>({ source: null, target: null })
  const [kind, setKind] = useState<Trip['kind']>('leave_at')
  const [at, setAt] = useState(9000)
  const [trip, setTrip] = useState<Trip | null>(null)
  const [tripError, setTripError] = useState<string | null>(null)
  const [profile, setProfile] = useState<Profile | null>(null)
  const [closures, setClosures] = useState<ClosedRoad[]>([])
  const [closureGen, setClosureGen] = useState(0)
  const [service, setService] = useState<ServiceState | null>(null)
  const [highlight, setHighlight] = useState<Planner | null>(null)
  const [hover, setHover] = useState<RoadHover | null>(null)
  const [menu, setMenu] = useState<MapMenu | null>(null)
  const [focus, setFocus] = useState<{ key: number; bounds: [number, number, number, number] } | null>(null)
  const [roundTripMs, setRoundTripMs] = useState<number | null>(null)
  const [before, setBefore] = useState<{ trip: Trip; what: string } | null>(null)
  const [reroute, setReroute] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [demo, setDemo] = useState<DemoId | null>(null)
  const [runSignal, setRunSignal] = useState(0)
  const [published, setPublished] = useState<PublishedRouting | null>(null)
  const paceTrip = usePaced()
  const paceProfile = usePaced()
  const pendingFocus = useRef(false)
  const pendingDrive = useRef<Example | null>(null)

  const startHour = status?.window.start_hour ?? 15
  const windowSeconds = (status?.window.hours ?? 5) * 3600
  const epochSeconds = status?.window.epoch_s ?? 600
  const epochs = Math.round(windowSeconds / epochSeconds)

  const driving = useDrive({ city, startHour, epochSeconds, onService: setService, onClosures: setClosures })
  const drive = driving.drive

  useEffect(() => {
    playgroundApi
      .overview()
      .then((o) => {
        setOverview(o)
        if (!o.native) setBootError('The planner needs the native routing core: uv pip install ./native')
        else if (!o.default) setBootError('No road graph found. Madison ships with the repository in data/.')
        else setCity(o.default)
      })
      .catch((caught: unknown) => setBootError(message(caught)))
    publishedApi
      .routing()
      .then(setPublished)
      .catch(() => setPublished(null))
  }, [])

  const openExample = useCallback((example: Example) => {
    const [sLat, sLon] = example.source_at
    const [tLat, tLon] = example.target_at
    setSource({ junction: example.source, lat: sLat, lon: sLon })
    setTarget({ junction: example.target, lat: tLat, lon: tLon })
    setPlaces({ source: null, target: null })
    if (example.arrive_by_s !== undefined) {
      setKind('arrive_by')
      setAt(example.arrive_by_s)
    } else {
      setKind('leave_at')
      setAt(example.depart_s ?? 9000)
    }
    setBefore(null)
    setReroute(null)
    setDemo(example.id)
    pendingFocus.current = true
    pendingDrive.current = example.closure ? example : null
  }, [])

  // A city: its services (built on first use, a second or two for the metro graph), its
  // traffic layer, and the first demo.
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
        setService({ versions: s.versions, last: s.last, history: s.history })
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
        setService(t.service)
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

  // The closure demo drives as soon as its trip is in.
  const begin = driving.begin
  useEffect(() => {
    const example = pendingDrive.current
    if (!example || !trip || trip.source !== example.source || trip.target !== example.target) return
    if (trip.kind !== 'leave_at' || trip.forecast.depart_s !== example.depart_s) return
    pendingDrive.current = null
    begin(trip, example.closure ?? null)
  }, [trip, begin])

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

  // After a closure, say what it did to the recommended route once the new trip is in.
  useEffect(() => {
    if (!before || !trip || trip === before.trip) return
    const delta = trip.forecast.arrive_s - before.trip.forecast.arrive_s
    const same = sameArcs(trip.forecast.route.arcs, before.trip.forecast.route.arcs)
    const fc = trip.service.last.forecast
    setReroute(
      `${before.what}: ${same ? 'the recommended route is unchanged' : `rerouted, ${signedMinutes(delta)}`}.` +
        (fc ? ` New forecast v${fc.version} in force ${Math.round(fc.visible_ms)} ms after the request.` : ''),
    )
  }, [trip, before])

  // Notices go after a while; a new one restarts the wait.
  useEffect(() => {
    if (!notice && !reroute) return
    const timer = setTimeout(() => {
      setNotice(null)
      setReroute(null)
    }, 9000)
    return () => clearTimeout(timer)
  }, [notice, reroute])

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

  const setEnd = useCallback(
    async (which: 'source' | 'target', pin: Pin) => {
      const snapped = await snapTo(pin)
      if (!snapped) return
      setBefore(null)
      setReroute(null)
      setDemo(null)
      setPlaces((p) => ({ ...p, [which]: null }))
      if (which === 'source') setSource(snapped)
      else setTarget(snapped)
    },
    [snapTo],
  )

  const changeClosures = useCallback(
    async (change: { close?: number[]; reopen?: number[] } | 'all', what: string): Promise<boolean> => {
      if (!city) return false
      setBusy(true)
      setNotice(null)
      try {
        const reply = change === 'all' ? await playgroundApi.reopenAll(city) : await playgroundApi.closures(city, change)
        setClosures(reply.closures)
        setService(reply)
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

  const stopDrive = driving.stop
  const exitDrive = useCallback(async () => {
    await stopDrive()
    setClosureGen((g) => g + 1)
  }, [stopDrive])

  const onDemo = useCallback(
    async (id: DemoId) => {
      if (drive) await exitDrive()
      if (id === 'load') {
        setDemo('load')
        setRunSignal((n) => n + 1)
        return
      }
      const example = status?.examples.find((e) => e.id === id)
      if (example) openExample(example)
    },
    [drive, exitDrive, openExample, status],
  )

  const onDrive = useCallback(() => {
    if (trip) begin(trip, null)
  }, [begin, trip])

  // Close a road a little way ahead of the time-aware car: the first, from a few roads on,
  // whose closure strands no junction.
  const closeDuringDrive = driving.close
  const onCloseAhead = useCallback(() => {
    const car = drive?.cars.find((c) => c.planner === 'forecast')
    if (!drive || !car) return
    const arcs = car.leg.route.arcs
    const k = arcAt(car.leg, drive.t)
    const options = [4, 5, 3, 6, 7, 8, 9, 10].map((step) => arcs[k + step]).filter((a): a is number => a !== undefined)
    void closeDuringDrive(
      options.map((a) => [a]),
      'Road closed ahead',
    )
  }, [drive, closeDuringDrive])

  const menuClose = useCallback(
    async (candidates: number[][]) => {
      setMenu(null)
      if (drive) {
        void closeDuringDrive(candidates, 'Road closed')
        return
      }
      if (!city) return
      setBusy(true)
      setNotice(null)
      let refused = ''
      try {
        for (const arcs of candidates) {
          try {
            const reply = await playgroundApi.closures(city, { close: arcs })
            setClosures(reply.closures)
            setService(reply)
            if (trip) setBefore({ trip, what: 'Closed a road' })
            setClosureGen((g) => g + 1)
            return
          } catch (caught) {
            refused = message(caught)
          }
        }
        setNotice(`Not closed: ${refused}`)
      } finally {
        setBusy(false)
      }
    },
    [city, drive, closeDuringDrive, trip],
  )

  const epoch = useMemo(() => {
    if (!status) return 0
    if (drive) return epochAt(drive.t, epochSeconds, epochs)
    const shown = kind === 'arrive_by' && trip ? trip.forecast.depart_s : at
    return epochAt(shown, epochSeconds, epochs)
  }, [status, drive, kind, trip, at, epochSeconds, epochs])
  const clock = drive ? drive.t : epoch * epochSeconds

  const routes = useMemo(() => {
    if (!trip || drive) return {}
    const out: Partial<Record<Planner | 'before', Trip['forecast']['route']>> = {
      forecast: trip.forecast.route,
      live: trip.live.route,
    }
    if (highlight === 'free') out.free = trip.free.route
    if (before && !sameArcs(before.trip.forecast.route.arcs, trip.forecast.route.arcs)) {
      out.before = before.trip.forecast.route
    }
    return out
  }, [trip, drive, highlight, before])

  const labels = useMemo((): RouteLabel[] => {
    if (!trip || drive) return []
    const rows = compareTrip(trip, trip.kind === 'arrive_by' ? at : null)
    const f = rows[0]!
    const out: RouteLabel[] = [
      {
        id: 'forecast',
        at: labelPoint(trip.forecast.route, [trip.live.route]),
        title: trip.kind === 'arrive_by' ? `Leave ${clockLabel(f.depart_s, startHour)}` : tripLength(f.arrive_s - f.depart_s),
        sub: 'Recommended',
        best: true,
      },
    ]
    for (const row of rows.slice(1)) {
      if (row.sameRouteAsForecast || (row.id === 'free' && highlight !== 'free')) continue
      out.push({
        id: row.id,
        at: labelPoint(trip[row.id].route, [trip.forecast.route]),
        title: trip.kind === 'arrive_by' ? `Leave ${clockLabel(row.depart_s, startHour)}` : tripLength(row.arrive_s - row.depart_s),
        sub: trip.kind === 'arrive_by' ? row.name.toLowerCase() : `${row.name.toLowerCase()} · ${signedMinutes(row.vsForecast_s)}`,
        best: false,
      })
    }
    return out
  }, [trip, drive, at, highlight, startHour])

  const t = drive?.t
  const cars = drive?.cars
  const ghost = drive?.ghost
  const arrived = drive?.arrived
  const driveView = useMemo((): DriveView | null => {
    if (t === undefined || !cars || !arrived) return null
    return {
      cars: cars.map((c) => ({ planner: c.planner, at: positionAt(c.leg, t).at, heading: headingAt(c.leg, t) })),
      trails: cars.map((c) => ({ planner: c.planner, line: trail(c, t) })),
      ahead: cars.filter((c) => arrived[c.planner] === undefined).map((c) => ({ planner: c.planner, line: ahead(c, t) })),
      ghost: ghost ?? null,
      routes: cars.map((c) => c.leg.route),
    }
  }, [t, cars, ghost, arrived])

  if (bootError) {
    return (
      <div className="boot-error">
        <h1>Route planner</h1>
        <p>{bootError}</p>
      </div>
    )
  }

  return (
    <div className="navigate" onKeyDown={(e) => e.key === 'Escape' && setMenu(null)}>
      <NavigateMap
        bounds={status?.bounds ?? null}
        layer={layer}
        epoch={epoch}
        closures={closures}
        routes={routes}
        labels={labels}
        highlight={highlight}
        onHighlight={setHighlight}
        drive={driveView}
        source={source}
        target={target}
        focus={focus}
        insets={INSETS}
        onMenu={setMenu}
        onPinMoved={(which, pin) => void setEnd(which, pin)}
        onHover={setHover}
        onPlace={(which, label) => setPlaces((p) => ({ ...p, [which]: label }))}
      />

      {drive ? (
        <DrivePanel
          drive={drive}
          startHour={startHour}
          closures={closures.length}
          onToggle={driving.toggle}
          onFaster={driving.faster}
          onRestart={() => void driving.restart()}
          onExit={() => void exitDrive()}
          onCloseAhead={onCloseAhead}
        />
      ) : (
        <RoutePanel
          cities={overview?.cities ?? []}
          city={city}
          onCity={setCity}
          examples={status?.examples ?? []}
          demo={demo}
          onDemo={(id) => void onDemo(id)}
          source={source}
          target={target}
          places={places}
          onSwap={() => {
            setSource(target)
            setTarget(source)
            setPlaces({ source: places.target, target: places.source })
            setDemo(null)
          }}
          kind={kind}
          onKind={(k) => {
            setKind(k)
            setDemo(null)
          }}
          at={at}
          onAt={(s) => {
            setAt(s)
            setDemo(null)
          }}
          startHour={startHour}
          windowSeconds={windowSeconds}
          trip={trip}
          tripError={tripError}
          profile={profile}
          highlight={highlight}
          onHighlight={setHighlight}
          onDrive={onDrive}
          closures={closures.length}
          onReopenAll={() => void changeClosures('all', 'Reopened every road')}
          busy={busy}
        />
      )}

      {status && service && (
        <EnginePanel
          status={status}
          service={service}
          trip={trip}
          profile={profile}
          roundTripMs={roundTripMs}
          published={published}
          runSignal={runSignal}
          onOpenBenchmarks={onOpenBenchmarks}
        />
      )}

      <div className="nav-clock">
        Traffic at <strong>{clockLabel(clock, startHour)}</strong>
        <span className="tag tag-sim">Simulated</span>
      </div>

      <div className="nav-legend">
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
        <span className="legend-title">travel time against free flow</span>
      </div>

      {!status && <div className="nav-loading">Building routing services…</div>}

      {!drive && (notice || reroute) && (
        <div className={`nav-toast ${notice ? 'bad' : ''}`} role="status">
          <span>{notice ?? reroute}</span>
          <button
            type="button"
            aria-label="Dismiss"
            onClick={() => {
              setNotice(null)
              setReroute(null)
            }}
          >
            ×
          </button>
        </div>
      )}

      {hover && status && !menu && (
        <div className="nav-tooltip" style={{ left: hover.x + 14, top: hover.y + 14 }}>
          <strong>{BAND_NAMES[hover.band] ?? 'Road'}</strong> · {(hover.slow / 100).toFixed(1)}× free-flow time at{' '}
          {clockLabel(clock, startHour)}
        </div>
      )}

      {menu && (
        <div className="nav-menu" style={{ left: menu.x, top: menu.y }} onMouseLeave={() => setMenu(null)}>
          {!drive && (
            <>
              <button
                type="button"
                onClick={() => {
                  setMenu(null)
                  void setEnd('source', menu.at)
                }}
              >
                <span className="np-end-dot np-end-A">A</span> Directions from here
              </button>
              <button
                type="button"
                onClick={() => {
                  setMenu(null)
                  void setEnd('target', menu.at)
                }}
              >
                <span className="np-end-dot np-end-B">B</span> Directions to here
              </button>
            </>
          )}
          {menu.closed && !drive && (
            <button
              type="button"
              onClick={() => {
                setMenu(null)
                void changeClosures({ reopen: menu.closed! }, 'Reopened a road')
              }}
            >
              <span className="menu-icon">↺</span> Reopen this road
            </button>
          )}
          {!menu.closed && menu.road && (
            <button type="button" className="danger" onClick={() => void menuClose(menu.road!.candidates)}>
              <span className="menu-icon">⛔</span>
              <span>
                Close this road
                {menu.road.band !== null && menu.road.slow !== null && (
                  <em>
                    {BAND_NAMES[menu.road.band]} · {(menu.road.slow / 100).toFixed(1)}× free-flow now
                  </em>
                )}
              </span>
            </button>
          )}
          {drive && !menu.road && <p className="menu-note">Click on a road to close it.</p>}
        </div>
      )}
    </div>
  )
}
