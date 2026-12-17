/**
 * Under the hood: the services that answered, the versions they answered from, what each
 * search and write cost, and a live lock-against-snapshot run. Every number is measured by
 * the server (or, for the round trip, the browser) on the request it describes.
 */

import { useState } from 'react'

import { ApiError } from '../api/client'
import type { Contention, Publication, Status, Trip, Versions } from './api'
import { playgroundApi } from './api'
import { ContentionChart } from './ContentionChart'
import { clockLabel, micros, millis } from './model'

interface Props {
  status: Status
  versions: Versions
  last: Status['last']
  trip: Trip | null
  roundTripMs: number | null
}

function Write({ label, p }: { label: string; p: Publication | undefined }): React.JSX.Element | null {
  if (!p) return null
  return (
    <div className="kv">
      <span>{label}</span>
      <span title={`${p.what} · apply ${millis(p.apply_ms)} · publish ${millis(p.publish_ms)} · waited ${millis(p.wait_ms)}`}>
        v{p.version} · {p.full ? 're-customized' : 'partial update'} in {millis(p.apply_ms)} · live in{' '}
        <strong>{millis(p.visible_ms)}</strong>
      </span>
    </div>
  )
}

export function EnginePanel({ status, versions, last, trip, roundTripMs }: Props): React.JSX.Element {
  const [open, setOpen] = useState(true)
  const [running, setRunning] = useState(false)
  const [result, setResult] = useState<Contention | null>(null)
  const [error, setError] = useState<string | null>(null)
  const start = status.window.start_hour

  const run = async (): Promise<void> => {
    setRunning(true)
    setError(null)
    try {
      setResult(await playgroundApi.contention(status.city))
    } catch (caught) {
      setError(caught instanceof ApiError ? caught.message : String(caught))
    } finally {
      setRunning(false)
    }
  }

  return (
    <aside className={`nav-panel nav-engine ${open ? '' : 'nav-engine-closed'}`}>
      <button type="button" className="engine-toggle" onClick={() => setOpen(!open)}>
        <span>Under the hood</span>
        <span className="muted">{open ? '–' : '+'}</span>
      </button>
      {open && (
        <div className="engine-body">
          <section>
            <h2>Routing core</h2>
            <div className="kv">
              <span>Graph</span>
              <span>
                {status.junctions.toLocaleString()} junctions, {status.routing_arcs.toLocaleString()} arcs
              </span>
            </div>
            <div className="kv">
              <span>Turn restrictions</span>
              <span>{status.turn_restrictions.toLocaleString()} from OpenStreetMap</span>
            </div>
            <div className="kv">
              <span>Publication</span>
              <span>
                {status.mode === 'snapshot' ? 'snapshots' : 'reader-writer lock'} · {Math.round(status.memory_mb)} MB
              </span>
            </div>
          </section>

          <section>
            <h2>Versions in force</h2>
            <div className="versions">
              <div>
                <strong>v{versions.forecast}</strong>
                <span>forecast</span>
              </div>
              <div>
                <strong>v{versions.live}</strong>
                <span>
                  live
                  {trip?.live.traffic_at_s != null && ` · ${clockLabel(trip.live.traffic_at_s, start)}`}
                </span>
              </div>
              <div>
                <strong>v{versions.free}</strong>
                <span>free flow</span>
              </div>
            </div>
            <p className="caption">
              Every answer is computed from one published version and says which. Readers never
              see a half-applied update.
            </p>
          </section>

          {trip && (
            <section>
              <h2>This trip</h2>
              <div className="kv">
                <span>Time-dependent A*</span>
                <span>
                  <strong>{micros(trip.forecast.query_us)}</strong> · {trip.forecast.settled?.toLocaleString()} nodes ·
                  v{trip.forecast.version}
                </span>
              </div>
              <div className="kv">
                <span>CCH, live traffic</span>
                <span>
                  <strong>{micros(trip.live.query_us)}</strong> · v{trip.live.version}
                </span>
              </div>
              <div className="kv">
                <span>CCH, no traffic</span>
                <span>
                  <strong>{micros(trip.free.query_us)}</strong> · v{trip.free.version}
                </span>
              </div>
              {roundTripMs !== null && (
                <div className="kv">
                  <span>Browser round trip</span>
                  <span>{millis(roundTripMs)}</span>
                </div>
              )}
            </section>
          )}

          <section>
            <h2>Latest writes</h2>
            <Write label="Traffic feed" p={last.live} />
            <Write label="Closure" p={last.closure} />
            {last.forecast && (
              <div className="kv">
                <span>Forecast</span>
                <span>
                  v{last.forecast.version} · installed in {millis(last.forecast.apply_ms)} · live in{' '}
                  <strong>{millis(last.forecast.visible_ms)}</strong>
                </span>
              </div>
            )}
          </section>

          <section>
            <h2>
              Lock vs snapshot
              <button type="button" className="chip" onClick={run} disabled={running}>
                {running ? 'Running…' : result ? 'Run again' : 'Run live'}
              </button>
            </h2>
            <p className="caption">
              {status.readers} threads query fresh services for one second while the whole
              traffic metric is re-customized every 100 ms. A reader-writer lock makes queries
              wait out each write; snapshots let them carry on with the previous version.
            </p>
            {error && <div className="nav-notice bad">{error}</div>}
            {result && (
              <>
                <ContentionChart result={result} />
                <table className="contention-table">
                  <thead>
                    <tr>
                      <th />
                      <th>queries/s</th>
                      <th>p99.9</th>
                      <th>worst</th>
                      <th>&gt; 1 ms</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(['lock', 'snapshot'] as const).map((mode) => {
                      const r = result.modes[mode]
                      return (
                        <tr key={mode}>
                          <td>{mode}</td>
                          <td>{Math.round(r.qps / 1000)}k</td>
                          <td>{micros(r.p999_us)}</td>
                          <td className={r.max_us > 1000 ? 'bad' : ''}>{micros(r.max_us)}</td>
                          <td>{r.stalled.toLocaleString()}</td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
                <p className="caption">
                  {(result.modes.lock.checked + result.modes.snapshot.checked).toLocaleString()} answers,
                  each checked against a single-threaded replay of the writes. Snapshots hold a
                  second hierarchy: {Math.round(result.modes.snapshot.memory_mb)} MB against{' '}
                  {Math.round(result.modes.lock.memory_mb)} MB.
                </p>
              </>
            )}
          </section>
        </div>
      )}
    </aside>
  )
}
