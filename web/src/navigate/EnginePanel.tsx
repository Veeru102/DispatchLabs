/**
 * How it works: what the last answer cost, the traffic versions behind it, the lock-against-
 * snapshot experiment run live, and the published figures for context. Every number says
 * where it comes from: measured live on this server, published in a committed report, or
 * part of the simulated traffic.
 */

import { useEffect, useRef, useState } from 'react'

import { ApiError } from '../api/client'
import type { Contention, HistoryEntry, Profile, ServiceState, Status, Trip } from './api'
import { playgroundApi } from './api'
import { ContentionChart } from './ContentionChart'
import { micros, millis } from './model'
import { GRAPH_NAMES, type PublishedRouting, saturated } from './published'

interface Props {
  status: Status
  service: ServiceState
  trip: Trip | null
  profile: Profile | null
  roundTripMs: number | null
  published: PublishedRouting | null
  /** Bumped to start the lock-against-snapshot run from outside (the "Under load" demo). */
  runSignal: number
  onOpenBenchmarks: () => void
}

export function Live(): React.JSX.Element {
  return <span className="tag tag-live">Live</span>
}

export function Published(): React.JSX.Element {
  return <span className="tag tag-pub">Published</span>
}

function Bar({ label, us, max, note }: { label: string; us: number; max: number; note?: string }): React.JSX.Element {
  const width = Math.max(1.5, Math.sqrt(us / max) * 100)
  return (
    <div className="eng-bar">
      <span className="eng-bar-label">{label}</span>
      <span className="eng-bar-track">
        <i style={{ width: `${width}%` }} />
      </span>
      <span className="eng-bar-value">{micros(us)}</span>
      {note && <span className="eng-bar-note">{note}</span>}
    </div>
  )
}

const SERVICE_NAMES: Record<HistoryEntry['service'], string> = {
  live: 'live',
  forecast: 'forecast',
  free: 'free flow',
}

function Write({ entry }: { entry: HistoryEntry }): React.JSX.Element {
  const how = entry.service === 'forecast' ? 'installed' : entry.full ? 'every road re-timed' : 'partial update'
  return (
    <li className={`eng-write eng-write-${entry.service}`}>
      <span className="eng-version">v{entry.version}</span>
      <span className="eng-write-what">
        <strong>{SERVICE_NAMES[entry.service]}</strong> {entry.what}
        <em>{how}</em>
      </span>
      <span className="eng-write-time" title={`applied in ${millis(entry.apply_ms)}, waited ${millis(entry.wait_ms)}`}>
        {millis(entry.visible_ms)}
      </span>
    </li>
  )
}

export function EnginePanel(p: Props): React.JSX.Element {
  const [open, setOpen] = useState(true)
  const [running, setRunning] = useState(false)
  const [result, setResult] = useState<Contention | null>(null)
  const [error, setError] = useState<string | null>(null)
  const section = useRef<HTMLElement | null>(null)
  const trip = p.trip

  const run = async (): Promise<void> => {
    setRunning(true)
    setError(null)
    try {
      setResult(await playgroundApi.contention(p.status.city))
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : String(caught))
    } finally {
      setRunning(false)
    }
  }

  const runRef = useRef(run)
  runRef.current = run
  useEffect(() => {
    if (!p.runSignal) return
    setOpen(true)
    requestAnimationFrame(() => section.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }))
    void runRef.current()
  }, [p.runSignal])

  const published = p.published
  const queryGraph =
    published?.queries.graphs.find((g) => g.graph === p.status.city) ??
    published?.queries.graphs.find((g) => g.graph === 'chicago_metro')
  const ours = queryGraph?.engines.find((e) => e.role === 'ours')
  const updates = published?.updates.graphs[0]
  const closeRoad = updates?.changes[0]
  const epoch = updates?.changes.at(-1)
  const sat = published ? saturated(published) : null
  const history = [...p.service.history].reverse().slice(0, 4)
  const timings = trip ? [trip.forecast.query_us, trip.live.query_us, trip.free.query_us, (p.profile?.wall_ms ?? 0) * 1000] : []
  const max = Math.max(1, ...timings)

  return (
    <aside className={`eng ${open ? '' : 'eng-closed'}`}>
      <button type="button" className="eng-toggle" onClick={() => setOpen(!open)} aria-expanded={open}>
        <span>How it works</span>
        {!open && trip && (
          <span className="eng-peek">
            A* {micros(trip.forecast.query_us)} · live v{p.service.versions.live}
          </span>
        )}
        <span className="eng-chevron">{open ? '–' : '+'}</span>
      </button>
      {open && (
        <div className="eng-body">
          <p className="eng-key">
            <Live /> measured on this server <Published /> committed reports <span className="tag tag-sim">Simulated</span>{' '}
            traffic
          </p>

          {trip && (
            <section>
              <h2>
                This answer <Live />
              </h2>
              <Bar
                label="Time-aware A*"
                us={trip.forecast.query_us}
                max={max}
                note={`${trip.forecast.settled?.toLocaleString()} junctions searched`}
              />
              <Bar label="Current traffic, CCH" us={trip.live.query_us} max={max} />
              <Bar label="No traffic, CCH" us={trip.free.query_us} max={max} />
              {p.profile && (
                <Bar
                  label="Trip time by departure"
                  us={p.profile.wall_ms * 1000}
                  max={max}
                  note={`${p.profile.queries} time-dependent searches on ${p.profile.threads} threads`}
                />
              )}
              {p.roundTripMs !== null && (
                <p className="eng-caption">{millis(p.roundTripMs)} from request to answer in this browser, network and JSON included.</p>
              )}
            </section>
          )}

          <section ref={section} className="eng-lock">
            <h2>
              Lock vs snapshot {result && <Live />}
              <button type="button" className="eng-run" onClick={() => void run()} disabled={running}>
                {running ? 'Running…' : result ? 'Run again' : 'Run it live'}
              </button>
            </h2>
            {!result && !running && (
              <>
                <p className="eng-caption">
                  {p.status.readers} threads answer queries for a second while every road is re-timed each
                  100 ms. A reader-writer lock makes queries wait out each update; snapshots let them carry
                  on with the previous version.
                </p>
                {sat?.lock && sat.snapshot && (
                  <div className="eng-versus">
                    <div>
                      <span>Lock</span>
                      <strong className="bad">{micros(sat.lock.max_us)}</strong>
                      <em>slowest query</em>
                    </div>
                    <div>
                      <span>Snapshot</span>
                      <strong className="good">{micros(sat.snapshot.max_us)}</strong>
                      <em>slowest query</em>
                    </div>
                    <p>
                      <Published /> {published!.concurrency.graph}, updates back to back, 4 readers
                    </p>
                  </div>
                )}
              </>
            )}
            {running && <p className="eng-caption eng-running">Querying both kinds of service while the traffic changes…</p>}
            {error && <div className="np-notice bad">{error}</div>}
            {result && (
              <>
                <div className="eng-versus">
                  <div>
                    <span>Lock</span>
                    <strong className={result.modes.lock.max_us > 1000 ? 'bad' : ''}>{micros(result.modes.lock.max_us)}</strong>
                    <em>
                      slowest · {result.modes.lock.stalled.toLocaleString()} over 1 ms ·{' '}
                      {Math.round(result.modes.lock.qps / 1000)}k/s
                    </em>
                  </div>
                  <div>
                    <span>Snapshot</span>
                    <strong className="good">{micros(result.modes.snapshot.max_us)}</strong>
                    <em>
                      slowest · {result.modes.snapshot.stalled.toLocaleString()} over 1 ms ·{' '}
                      {Math.round(result.modes.snapshot.qps / 1000)}k/s
                    </em>
                  </div>
                </div>
                <ContentionChart result={result} />
                <p className="eng-caption">
                  {(result.modes.lock.checked + result.modes.snapshot.checked).toLocaleString()} answers, every one
                  checked against a single-threaded replay of the updates. Snapshots hold a second copy of the
                  hierarchy: {Math.round(result.modes.snapshot.memory_mb)} MB against{' '}
                  {Math.round(result.modes.lock.memory_mb)} MB.
                </p>
              </>
            )}
          </section>

          <section>
            <h2>
              Traffic versions <Live />
            </h2>
            <div className="eng-inforce">
              <span>
                <b>v{p.service.versions.forecast}</b> forecast
              </span>
              <span>
                <b>v{p.service.versions.live}</b> live
                {p.service.last.live && <> · {p.service.last.live.what.replace('traffic at ', '')}</>}
              </span>
              <span>
                <b>v{p.service.versions.free}</b> free flow
              </span>
            </div>
            <ol className="eng-writes">
              {history.map((h) => (
                <Write key={`${h.service}-${h.version}`} entry={h} />
              ))}
            </ol>
            <p className="eng-caption">
              Recent writes, newest first, and how long until queries could see each. Every answer names
              the version it used;{' '}
              {p.status.mode === 'snapshot'
                ? 'a write builds the next version beside the current one, so queries never wait for it.'
                : 'this server uses a reader-writer lock, so queries wait out each write.'}
            </p>
          </section>

          {published && ours && queryGraph && closeRoad && epoch && updates && (
            <section>
              <h2>
                Benchmarks <Published />
              </h2>
              <dl className="eng-figures">
                <div>
                  <dt>{micros(ours.p50_us)}</dt>
                  <dd>
                    median shortest path, {GRAPH_NAMES[queryGraph.graph] ?? queryGraph.graph}:{' '}
                    {Math.round(queryGraph.speedup).toLocaleString()}× SciPy&apos;s Dijkstra
                  </dd>
                </div>
                <div>
                  <dt>{micros(epoch.ours_us)}</dt>
                  <dd>
                    re-time all {epoch.arcs.toLocaleString()} roads of {updates.graph}, {Math.round(epoch.speedup)}×
                    faster than rebuilding
                  </dd>
                </div>
                <div>
                  <dt>{micros(closeRoad.ours_us)}</dt>
                  <dd>close a road: a partial update of the hierarchy</dd>
                </div>
              </dl>
              <button type="button" className="eng-link" onClick={p.onOpenBenchmarks}>
                All routing benchmarks →
              </button>
            </section>
          )}
        </div>
      )}
    </aside>
  )
}
