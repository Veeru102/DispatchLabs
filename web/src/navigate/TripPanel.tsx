/** The trip: where, when, and what each planner makes of it. */

import type { Example, Planner, PlaygroundCity, Profile, Snap, Trip } from './api'
import { ROUTE_COLORS, type Tool } from './NavigateMap'
import { ProfileChart } from './ProfileChart'
import {
  clockLabel,
  compareTrip,
  headline,
  millis,
  profileExtremes,
  signedMinutes,
  tripLength,
} from './model'

interface Props {
  cities: PlaygroundCity[]
  city: string | null
  onCity: (city: string) => void
  examples: Example[]
  onExample: (example: Example) => void
  source: Snap | null
  target: Snap | null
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
  tool: Tool
  onTool: (tool: Tool) => void
  closures: number
  onCloseOnRoute: () => void
  onReopenAll: () => void
  reroute: string | null
  notice: string | null
  busy: boolean
}

function Arrival({ row, kind, startHour }: { row: ReturnType<typeof compareTrip>[number]; kind: Trip['kind']; startHour: number }): React.JSX.Element {
  const t = (s: number) => clockLabel(s, startHour)
  if (row.id === 'forecast') {
    return (
      <div className="row-sub">
        {kind === 'arrive_by' ? 'Latest departure that makes it' : 'Exact: it knows the traffic ahead'} ·{' '}
        {row.km.toFixed(1)} km
      </div>
    )
  }
  const late = row.late_s
  return (
    <div className="row-sub">
      Promises {t(row.predicted_arrive_s)}, arrives {t(row.arrive_s)}
      {late === null && Math.abs(row.etaError_s) >= 30 && (
        <span className={row.etaError_s > 0 ? 'bad' : 'good'}> ({signedMinutes(row.etaError_s)})</span>
      )}
      {late !== null && Math.abs(late) >= 30 && (
        <span className={late > 0 ? 'bad' : 'muted'}>
          {' · '}
          {late > 0 ? `${tripLength(late)} late` : `${tripLength(-late)} early`}
        </span>
      )}
      {' · '}
      {row.km.toFixed(1)} km
    </div>
  )
}

export function TripPanel(p: Props): React.JSX.Element {
  const deadline = p.kind === 'arrive_by' ? p.at : null
  const rows = p.trip ? compareTrip(p.trip, p.trip.kind === 'arrive_by' ? deadline : null) : []
  const extremes = p.profile ? profileExtremes(p.profile) : null
  const shownDepart = p.trip ? p.trip.forecast.depart_s : p.kind === 'leave_at' ? p.at : null
  const hours = Array.from({ length: Math.floor(p.windowSeconds / 3600) + 1 }, (_, i) => i * 3600)

  return (
    <aside className="nav-panel nav-trip">
      <header className="nav-head">
        <div>
          <h1>Route planner</h1>
          <p>Time-dependent routing on OpenStreetMap roads</p>
        </div>
        <select value={p.city ?? ''} onChange={(e) => p.onCity(e.target.value)} aria-label="City">
          {p.cities.map((c) => (
            <option key={c.id} value={c.id}>
              {c.name}
            </option>
          ))}
        </select>
      </header>

      {p.examples.length > 0 && (
        <div className="nav-examples">
          {p.examples.map((e) => (
            <button key={e.label} type="button" className="nav-example" onClick={() => p.onExample(e)}>
              <strong>{e.label}</strong>
              <span>{e.detail}</span>
            </button>
          ))}
        </div>
      )}

      <section className="nav-ends">
        <div className="nav-end">
          <span className="end-dot end-a">A</span>
          {p.source ? `${p.source.lat.toFixed(4)}, ${p.source.lon.toFixed(4)}` : <em>Click the map to set a start</em>}
        </div>
        <div className="nav-end">
          <span className="end-dot end-b">B</span>
          {p.target ? `${p.target.lat.toFixed(4)}, ${p.target.lon.toFixed(4)}` : <em>Then a destination</em>}
        </div>
        <button type="button" className="swap" onClick={p.onSwap} disabled={!p.source || !p.target} title="Swap start and destination">
          ⇅
        </button>
      </section>

      <section className="nav-when">
        <div className="segmented" role="tablist">
          {(['leave_at', 'arrive_by'] as const).map((k) => (
            <button key={k} type="button" className={p.kind === k ? 'on' : ''} onClick={() => p.onKind(k)}>
              {k === 'leave_at' ? 'Leave at' : 'Arrive by'}
            </button>
          ))}
          <span className="when-time">{clockLabel(p.at, p.startHour)}</span>
        </div>
        <input
          type="range"
          min={0}
          max={p.windowSeconds}
          step={300}
          value={p.at}
          onChange={(e) => p.onAt(Number(e.target.value))}
          aria-label={p.kind === 'leave_at' ? 'Departure time' : 'Arrival deadline'}
        />
        <div className="hour-ticks">
          {hours.map((s) => (
            <span key={s}>{clockLabel(s, p.startHour)}</span>
          ))}
        </div>
      </section>

      {p.tripError && <div className="nav-notice bad">{p.tripError}</div>}

      {p.trip && (
        <section className="nav-result">
          <p className="headline">{headline(rows, p.trip.kind)}</p>
          {rows.map((row) => (
            <div
              key={row.id}
              className={`planner ${p.highlight === row.id ? 'planner-on' : ''}`}
              onMouseEnter={() => p.onHighlight(row.id)}
              onMouseLeave={() => p.onHighlight(null)}
              title={row.blurb}
            >
              <span className={`swatch swatch-${row.id}`} style={{ borderColor: ROUTE_COLORS[row.id] }} />
              <div className="planner-body">
                <div className="row-main">
                  <strong>{row.name}</strong>
                  <span>
                    {clockLabel(row.depart_s, p.startHour)} → {clockLabel(row.arrive_s, p.startHour)}
                  </span>
                </div>
                <Arrival row={row} kind={p.trip!.kind} startHour={p.startHour} />
              </div>
              <div className="planner-side">
                <strong className="duration">{tripLength(row.arrive_s - row.depart_s)}</strong>
                {row.id !== 'forecast' &&
                  (row.sameRouteAsForecast ? (
                    <span className="tag">same route</span>
                  ) : p.trip!.kind === 'leave_at' ? (
                    <span className={row.vsForecast_s >= 30 ? 'tag tag-bad' : 'tag'}>{signedMinutes(row.vsForecast_s)}</span>
                  ) : (
                    <span className="tag">other route</span>
                  ))}
              </div>
            </div>
          ))}
        </section>
      )}

      {p.profile && extremes && (
        <section className="nav-profile">
          <h2>Trip time by departure</h2>
          <ProfileChart
            profile={p.profile}
            startHour={p.startHour}
            windowSeconds={p.windowSeconds}
            depart_s={shownDepart}
            onPick={(s) => {
              p.onKind('leave_at')
              p.onAt(s)
            }}
          />
          <p className="caption">
            Fastest at {clockLabel(extremes.best.depart_s, p.startHour)} ({tripLength(extremes.best.duration_s)}), slowest at{' '}
            {clockLabel(extremes.worst.depart_s, p.startHour)} ({tripLength(extremes.worst.duration_s)}). {p.profile.queries}{' '}
            time-dependent searches on {p.profile.threads} threads in {millis(p.profile.wall_ms)}.
          </p>
        </section>
      )}

      <section className="nav-closures">
        <div className="segmented small">
          <button type="button" className={p.tool === 'route' ? 'on' : ''} onClick={() => p.onTool('route')}>
            Set points
          </button>
          <button type="button" className={p.tool === 'close' ? 'on' : ''} onClick={() => p.onTool('close')}>
            Close roads
          </button>
        </div>
        <div className="closure-actions">
          <button type="button" className="chip" onClick={p.onCloseOnRoute} disabled={!p.trip || p.busy}>
            Close a road on this route
          </button>
          <button type="button" className="chip" onClick={p.onReopenAll} disabled={!p.closures || p.busy}>
            Reopen all{p.closures ? ` (${p.closures})` : ''}
          </button>
        </div>
        {p.tool === 'close' && (
          <p className="caption">Click a coloured road or a route to close it both ways; click a closure to reopen it.</p>
        )}
        {p.reroute && <div className="nav-notice">{p.reroute}</div>}
        {p.notice && <div className="nav-notice bad">{p.notice}</div>}
      </section>

      <footer className="nav-foot">
        Traffic is simulated: an evening rush hour with incidents. The time-aware planner is
        given it in advance, so its times are exact; the others plan without it and are then
        driven through it. Routes obey one-way streets and turn restrictions.
      </footer>
    </aside>
  )
}
