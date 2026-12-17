/**
 * The driving view. The clock, both cars and the road-closing control stay pinned at the
 * top; what happened on the way scrolls beneath them. Once both cars are in, the cars give
 * way to the result: who arrived first, by how much, and how good each promise was.
 */

import { BackIcon, PauseIcon, PlayIcon, RestartIcon } from '../components/Icons'
import { arrival, kmLeft } from './drive'
import { clockLabel, tripLength } from './model'
import { CAR_NAMES, type Drive } from './useDrive'

interface Props {
  drive: Drive
  startHour: number
  closures: number
  onToggle: () => void
  onFaster: () => void
  onRestart: () => void
  onExit: () => void
  onCloseAhead: () => void
}

export function DrivePanel({
  drive,
  startHour,
  closures,
  onToggle,
  onFaster,
  onRestart,
  onExit,
  onCloseAhead,
}: Props): React.JSX.Element {
  const t = (s: number) => clockLabel(s, startHour)
  const end = Math.max(...drive.cars.map((c) => drive.arrived[c.planner] ?? c.predicted_arrive_s))
  const progress = Math.max(0, Math.min(1, (drive.t - drive.depart_s) / Math.max(1, end - drive.depart_s)))
  const done = drive.cars.every((c) => drive.arrived[c.planner] !== undefined)
  // The result card says what the summary event would; leave it out of the list.
  const events = [...drive.events].reverse().filter((e) => !(done && e.kind === 'summary'))
  const forecast = drive.cars.find((c) => c.planner === 'forecast')
  const canClose = !drive.finished && forecast !== undefined && drive.arrived.forecast === undefined

  return (
    <aside className="np np-left np-driving">
      <div className="np-pinned">
        <header className="np-head">
          <button type="button" className="np-back" onClick={onExit}>
            <BackIcon /> Routes
          </button>
          <span className="tag tag-sim">Simulated drive</span>
        </header>

        <section className="np-clock">
          <div className="np-clock-time">{t(drive.t)}</div>
          <div className="np-clock-controls">
            <button
              type="button"
              className="np-icon-btn primary"
              onClick={onToggle}
              disabled={drive.finished}
              aria-label={drive.playing ? 'Pause' : 'Play'}
            >
              {drive.playing ? <PauseIcon /> : <PlayIcon />}
            </button>
            <button type="button" className="np-speed" onClick={onFaster} title="Simulated seconds per real second">
              {drive.speed}×
            </button>
            <button type="button" className="np-icon-btn" onClick={onRestart} aria-label="Restart">
              <RestartIcon size={15} />
            </button>
          </div>
          <div
            className="np-progress"
            role="progressbar"
            aria-valuenow={Math.round(progress * 100)}
            aria-valuemin={0}
            aria-valuemax={100}
          >
            <i style={{ width: `${progress * 100}%` }} />
          </div>
        </section>

        {done ? (
          <Result drive={drive} t={t} />
        ) : (
          <section className="np-cars">
            {drive.cars.map((car) => {
              const arrived = drive.arrived[car.planner]
              const really = arrival(car)
              return (
                <div key={car.planner} className={`np-car np-car-${car.planner}`}>
                  <i className="np-swatch" />
                  <div className="np-car-body">
                    <strong>{CAR_NAMES[car.planner]}</strong>
                    <span>
                      {arrived !== undefined
                        ? `Arrived ${t(arrived)}`
                        : drive.t < car.leg.depart_s
                          ? `Leaves ${t(car.leg.depart_s)}`
                          : `${kmLeft(car, drive.t).toFixed(1)} km to go`}
                      {car.reroutes > 0 && ` · ${car.reroutes} new route${car.reroutes === 1 ? '' : 's'}`}
                    </span>
                  </div>
                  <div className="np-car-eta">
                    {arrived !== undefined ? (
                      <strong className="done">{t(arrived)}</strong>
                    ) : (
                      <>
                        <strong>{t(car.predicted_arrive_s)}</strong>
                        {Math.abs(really - car.predicted_arrive_s) >= 60 ? (
                          <span className="late" title="When it will really arrive, as the day happens">
                            really {t(really)}
                          </span>
                        ) : (
                          <span>ETA</span>
                        )}
                      </>
                    )}
                  </div>
                </div>
              )
            })}
            {canClose && (
              <>
                <button type="button" className="np-close-ahead" onClick={onCloseAhead} disabled={drive.busy}>
                  Close a road ahead of the time-aware car
                </button>
                <p className="np-hint">Or click any road on the map.</p>
              </>
            )}
          </section>
        )}
      </div>

      <section className="np-events">
        <h2>On the way</h2>
        <ol className="np-timeline">
          {events.map((e) => (
            <li
              key={e.id}
              className={`np-event np-event-${e.kind} ${e.quiet ? 'quiet' : ''} ${e.car ? `np-event-car-${e.car}` : ''}`}
            >
              <time>{t(e.at_s)}</time>
              <i className="np-event-dot" aria-hidden />
              <div>
                <strong>{e.title}</strong>
                <span>{e.detail}</span>
              </div>
              {e.measured && (
                <span className="np-measured" title="Search time, measured live on the server">
                  {e.measured}
                </span>
              )}
            </li>
          ))}
        </ol>
      </section>

      <footer className="np-foot">
        {closures > 0 && drive.finished
          ? 'Closures made during the drive stay until you reopen them.'
          : 'The current-traffic car re-plans at every traffic update; the time-aware car planned on the whole evening. Green figures are search times, measured live.'}
      </footer>
    </aside>
  )
}

/** Both cars in: the gap, each trip on one scale, and how far off each promise was. */
function Result({ drive, t }: { drive: Drive; t: (s: number) => string }): React.JSX.Element {
  const f = drive.arrived.forecast!
  const l = drive.arrived.live!
  const gap = l - f
  const title =
    Math.abs(gap) < 30
      ? 'Both arrived together'
      : gap > 0
        ? `${tripLength(gap)} sooner on the time-aware route`
        : `${tripLength(-gap)} sooner on current traffic`
  const rows = drive.cars.map((car) => {
    const at = drive.arrived[car.planner]!
    return { car, at, off: at - car.promised_s }
  })
  const longest = Math.max(...rows.map((r) => r.at - drive.depart_s), 1)
  return (
    <section className={`np-result ${gap >= 30 ? 'wins' : ''}`} aria-live="polite">
      <div className="np-result-tag">Both cars arrived</div>
      <div className="np-result-title">{title}</div>
      <div className="np-result-rows">
        {rows.map(({ car, at, off }) => (
          <div key={car.planner} className={`np-result-row np-car-${car.planner}`}>
            <div className="np-result-head">
              <span className="np-result-name">{CAR_NAMES[car.planner]}</span>
              <strong>{tripLength(at - drive.depart_s)}</strong>
            </div>
            <span className="np-result-bar">
              <i style={{ width: `${((at - drive.depart_s) / longest) * 100}%` }} />
            </span>
            <span className="np-result-sub">
              Arrived {t(at)} ·{' '}
              {Math.abs(off) < 60 ? (
                <em className="ok">as promised</em>
              ) : (
                <em className="off">
                  {tripLength(Math.abs(off))} {off > 0 ? 'later' : 'sooner'} than first promised
                </em>
              )}
              {car.reroutes > 0 && ` · ${car.reroutes} new route${car.reroutes === 1 ? '' : 's'}`}
            </span>
          </div>
        ))}
      </div>
    </section>
  )
}
