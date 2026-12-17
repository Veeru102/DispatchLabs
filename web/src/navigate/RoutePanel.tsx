/** The planning view: where, when, the recommended route and what it beats. */

import { PlayIcon, SwapIcon } from '../components/Icons'
import type { Example, Planner, PlaygroundCity, Profile, Snap, Trip } from './api'
import { DepartureChart } from './DepartureChart'
import { benefit, clockLabel, compareTrip, type PlannerRow, signedMinutes, tripLength } from './model'

export type DemoId = Example['id'] | 'load'

interface Props {
  cities: PlaygroundCity[]
  city: string | null
  onCity: (city: string) => void
  examples: Example[]
  demo: DemoId | null
  onDemo: (id: DemoId) => void
  source: Snap | null
  target: Snap | null
  places: { source: string | null; target: string | null }
  onSwap: () => void
  kind: Trip['kind']
  onKind: (kind: Trip['kind']) => void
  at: number
  onAt: (seconds: number) => void
  startHour: number
  windowSeconds: number
  trip: Trip | null
  tripError: string | null
  profile: Profile | null
  highlight: Planner | null
  onHighlight: (planner: Planner | null) => void
  onDrive: () => void
  closures: number
  onReopenAll: () => void
  busy: boolean
}

const DEMO_LABELS: Record<DemoId, string> = {
  rush: 'Rush hour',
  closure: 'Road closure',
  deadline: 'Arrive by 18:30',
  load: 'Under load',
}

const LOAD_DETAIL = 'Queries race a stream of traffic updates: reader-writer lock against snapshots, measured live'

function Place({ end, snap, name }: { end: 'A' | 'B'; snap: Snap | null; name: string | null }): React.JSX.Element {
  return (
    <div className="np-end">
      <span className={`np-end-dot np-end-${end}`}>{end}</span>
      {snap ? (
        <span className="np-end-name" title={`${snap.lat.toFixed(5)}, ${snap.lon.toFixed(5)}`}>
          {name ?? `${snap.lat.toFixed(4)}, ${snap.lon.toFixed(4)}`}
        </span>
      ) : (
        <em>{end === 'A' ? 'Click the map to choose a start' : 'Then a destination'}</em>
      )}
    </div>
  )
}

function Alternative({
  row,
  kind,
  startHour,
  highlight,
  onHighlight,
}: {
  row: PlannerRow
  kind: Trip['kind']
  startHour: number
  highlight: Planner | null
  onHighlight: (planner: Planner | null) => void
}): React.JSX.Element {
  const t = (s: number) => clockLabel(s, startHour)
  const late = row.late_s
  const error = row.etaError_s
  return (
    <div
      className={`np-alt np-alt-${row.id} ${highlight === row.id ? 'on' : ''}`}
      onMouseEnter={() => onHighlight(row.id)}
      onMouseLeave={() => onHighlight(null)}
      title={row.blurb}
    >
      <i className="np-swatch" />
      <div className="np-alt-body">
        <div className="np-alt-main">
          <strong>{row.name}</strong>
          <span className="np-alt-time">{tripLength(row.arrive_s - row.depart_s)}</span>
          {kind === 'leave_at' ? (
            row.sameRouteAsForecast ? (
              <span className="np-delta same">same route</span>
            ) : (
              <span className={`np-delta ${row.vsForecast_s >= 30 ? 'worse' : 'same'}`}>{signedMinutes(row.vsForecast_s)}</span>
            )
          ) : (
            late !== null && (
              <span className={`np-delta ${late > 30 ? 'worse' : 'same'}`}>
                {late > 30 ? `${tripLength(late)} late` : late < -30 ? `${tripLength(-late)} early` : 'on time'}
              </span>
            )
          )}
        </div>
        <div className="np-alt-sub">
          {kind === 'arrive_by' ? `Leaves ${t(row.depart_s)} · ` : ''}
          Promises {t(row.predicted_arrive_s)}
          {Math.abs(error) >= 30 && (
            <span className={error > 0 ? 'bad' : 'muted'}>
              {' '}
              ({tripLength(Math.abs(error))} {error > 0 ? 'too early' : 'too late'})
            </span>
          )}
          , arrives {t(row.arrive_s)} · {row.km.toFixed(1)} km
        </div>
      </div>
    </div>
  )
}

export function RoutePanel(p: Props): React.JSX.Element {
  const rows = p.trip ? compareTrip(p.trip, p.trip.kind === 'arrive_by' ? p.at : null) : []
  const best = rows.find((r) => r.id === 'forecast')
  const why = p.trip ? benefit(rows, p.trip.kind, p.startHour) : null
  const t = (s: number) => clockLabel(s, p.startHour)
  const demos: DemoId[] = [...p.examples.map((e) => e.id), 'load']
  const detail =
    p.demo === 'load' ? LOAD_DETAIL : p.examples.find((e) => e.id === p.demo)?.detail ?? 'Pick a demo, or click the map to plan your own trip.'

  return (
    <aside className="np np-left">
      <header className="np-head">
        <h1>Route planner</h1>
        <select value={p.city ?? ''} onChange={(e) => p.onCity(e.target.value)} aria-label="City">
          {p.cities.map((c) => (
            <option key={c.id} value={c.id}>
              {c.name}
            </option>
          ))}
        </select>
      </header>

      <section className="np-demos">
        <div className="np-demo-row" role="tablist" aria-label="Demos">
          {demos.map((id) => (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={p.demo === id}
              className={p.demo === id ? 'on' : ''}
              onClick={() => p.onDemo(id)}
            >
              {DEMO_LABELS[id]}
            </button>
          ))}
        </div>
        <p className="np-demo-detail">{detail}</p>
      </section>

      <section className="np-ends">
        <Place end="A" snap={p.source} name={p.places.source} />
        <Place end="B" snap={p.target} name={p.places.target} />
        <button type="button" className="np-swap" onClick={p.onSwap} disabled={!p.source || !p.target} title="Swap start and destination" aria-label="Swap start and destination">
          <SwapIcon />
        </button>
      </section>

      <section className="np-when">
        <div className="np-when-head">
          <div className="np-seg" role="tablist" aria-label="Plan by">
            {(['leave_at', 'arrive_by'] as const).map((k) => (
              <button key={k} type="button" role="tab" aria-selected={p.kind === k} className={p.kind === k ? 'on' : ''} onClick={() => p.onKind(k)}>
                {k === 'leave_at' ? 'Leave at' : 'Arrive by'}
              </button>
            ))}
          </div>
          <strong className="np-when-time">{t(p.at)}</strong>
        </div>
        <DepartureChart
          profile={p.profile}
          kind={p.kind}
          at={p.at}
          departure={p.trip?.kind === 'arrive_by' ? p.trip.forecast.depart_s : null}
          startHour={p.startHour}
          windowSeconds={p.windowSeconds}
          onAt={p.onAt}
        />
      </section>

      {p.tripError && <div className="np-notice bad">{p.tripError}</div>}

      {p.trip && best && why && (
        <section
          className={`np-best ${p.highlight === 'forecast' ? 'on' : ''}`}
          onMouseEnter={() => p.onHighlight('forecast')}
          onMouseLeave={() => p.onHighlight(null)}
        >
          <div className="np-best-tag">
            <span>Recommended</span> Plans on the traffic ahead
          </div>
          <div className="np-best-main">
            <div>
              <div className="np-best-time">
                {p.trip.kind === 'arrive_by' ? `Leave ${t(best.depart_s)}` : tripLength(best.arrive_s - best.depart_s)}
              </div>
              <div className="np-best-sub">
                {t(best.depart_s)} → {t(best.arrive_s)} · {tripLength(best.arrive_s - best.depart_s)} · {best.km.toFixed(1)} km
              </div>
            </div>
            <button type="button" className="np-drive" onClick={p.onDrive}>
              <PlayIcon size={14} /> Drive it
            </button>
          </div>
          <div className={`np-benefit ${why.wins ? 'wins' : ''}`}>
            <strong>{why.title}</strong>
            <span>{why.detail}</span>
          </div>
        </section>
      )}

      {rows.length > 0 && (
        <section className="np-alts">
          <h2>Compared with</h2>
          {rows
            .filter((r) => r.id !== 'forecast')
            .map((row) => (
              <Alternative key={row.id} row={row} kind={p.trip!.kind} startHour={p.startHour} highlight={p.highlight} onHighlight={p.onHighlight} />
            ))}
        </section>
      )}

      {p.closures > 0 && (
        <section className="np-closures">
          {p.closures > 0 && (
            <div className="np-closed">
              <span>
                <i className="np-closed-swatch" /> {p.closures} road{p.closures === 1 ? '' : 's'} closed
              </span>
              <button type="button" className="np-link" onClick={p.onReopenAll} disabled={p.busy}>
                Reopen all
              </button>
            </div>
          )}
        </section>
      )}

      <footer className="np-foot">
        Click the map to set a start or destination, or to close a road. Traffic is a simulated
        evening rush hour, known in advance to the time-aware planner.
      </footer>
    </aside>
  )
}
