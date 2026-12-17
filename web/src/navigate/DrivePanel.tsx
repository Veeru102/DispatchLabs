/** The driving view: the simulated clock, both cars, and what happened on the way. */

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

export function DrivePanel({ drive, startHour, closures, onToggle, onFaster, onRestart, onExit, onCloseAhead }: Props): React.JSX.Element {
  const t = (s: number) => clockLabel(s, startHour)
  const end = Math.max(...drive.cars.map((c) => drive.arrived[c.planner] ?? c.predicted_arrive_s))
  const progress = Math.max(0, Math.min(1, (drive.t - drive.depart_s) / Math.max(1, end - drive.depart_s)))
  const events = [...drive.events].reverse()
  const forecast = drive.cars.find((c) => c.planner === 'forecast')
  const canClose = !drive.finished && forecast !== undefined && drive.arrived.forecast === undefined

  return (
    <aside className="np np-left np-driving">
      <header className="np-head">
        <button type="button" className="np-back" onClick={onExit}>
          ← Routes
        </button>
        <span className="tag tag-sim">Simulated drive</span>
      </header>

      <section className="np-clock">
        <div className="np-clock-time">{t(drive.t)}</div>
        <div className="np-clock-controls">
          <button type="button" onClick={onToggle} disabled={drive.finished} aria-label={drive.playing ? 'Pause' : 'Play'}>
            {drive.playing ? '❚❚' : '▶'}
          </button>
          <button type="button" onClick={onFaster} title="Simulated seconds per real second">
            {drive.speed}×
          </button>
          <button type="button" onClick={onRestart} aria-label="Restart">
            ↺
          </button>
        </div>
        <div className="np-progress">
          <i style={{ width: `${progress * 100}%` }} />
        </div>
      </section>

      <section className="np-cars">
        {drive.cars.map((car) => {
          const done = drive.arrived[car.planner]
          return (
            <div key={car.planner} className={`np-car np-car-${car.planner}`}>
              <i className="np-swatch" />
              <div className="np-car-body">
                <strong>{CAR_NAMES[car.planner]}</strong>
                <span>
                  {done !== undefined
                    ? `Arrived ${t(done)}`
                    : drive.t < car.leg.depart_s
                      ? `Leaves ${t(car.leg.depart_s)}`
                      : `${kmLeft(car, drive.t).toFixed(1)} km to go`}
                  {car.reroutes > 0 && ` · ${car.reroutes} new route${car.reroutes === 1 ? '' : 's'}`}
                </span>
              </div>
              <div className="np-car-eta">
                {done !== undefined ? (
                  <strong className="done">✓</strong>
                ) : (
                  <>
                    <strong>{t(car.predicted_arrive_s)}</strong>
                    <span title="Arrives, as the day happens">
                      {Math.abs(arrival(car) - car.predicted_arrive_s) >= 60 ? `really ${t(arrival(car))}` : 'ETA'}
                    </span>
                  </>
                )}
              </div>
            </div>
          )
        })}
        {canClose && (
          <button type="button" className="np-close-ahead" onClick={onCloseAhead} disabled={drive.busy}>
            Close a road ahead of the time-aware car
          </button>
        )}
        {!drive.finished && <p className="np-hint">Or click any road on the map to close it.</p>}
        {closures > 0 && drive.finished && <p className="np-hint">Closures made during the drive stay until you reopen them.</p>}
      </section>

      <section className="np-events">
        <h2>On the way</h2>
        <ol>
          {events.map((e) => (
            <li key={e.id} className={`np-event np-event-${e.kind} ${e.quiet ? 'quiet' : ''} ${e.car ? `np-event-car-${e.car}` : ''}`}>
              <time>{t(e.at_s)}</time>
              <div>
                <strong>{e.title}</strong>
                <span>{e.detail}</span>
              </div>
              {e.measured && (
                <span className="np-measured" title="Measured live on the server">
                  {e.measured}
                </span>
              )}
            </li>
          ))}
        </ol>
      </section>

      <footer className="np-foot">
        The current-traffic car asks the live router again at every traffic update, from where
        it is; the time-aware car planned on the whole evening and only reroutes for closures.
        Times on the right are the server&apos;s search times, measured live.
        {drive.finished && ` Trip took ${tripLength(end - drive.depart_s)} in all.`}
      </footer>
    </aside>
  )
}
