/** Transport controls and the timeline scrubber. */

import type { Playback } from '../replay/usePlayback'
import { SPEED_OPTIONS } from '../replay/usePlayback'
import { clock } from './format'
import { PauseIcon, PlayIcon, RestartIcon } from './Icons'

interface Props {
  playback: Playback
  horizon: number
  /** Right-hand slot, for per-mode extras like the delivered-orders toggle. */
  children?: React.ReactNode
}

export function PlaybackBar({ playback, horizon, children }: Props): React.JSX.Element {
  const { time, playing, speed, toggle, restart, seek, setSpeed } = playback
  const progress = horizon > 0 ? time / horizon : 0

  return (
    <div className="playback">
      <button type="button" className="transport transport-primary" onClick={toggle} aria-label={playing ? 'Pause' : 'Play'}>
        {playing ? <PauseIcon /> : <PlayIcon />}
      </button>
      <button type="button" className="transport" onClick={restart} aria-label="Restart">
        <RestartIcon size={15} />
      </button>

      <span className="clock" aria-label="Simulated time">
        {clock(time)} <span className="clock-total">/ {clock(horizon)}</span>
      </span>

      <input
        className="scrubber"
        type="range"
        min={0}
        max={horizon}
        step={horizon / 2000}
        value={time}
        onChange={(e) => seek(Number(e.target.value))}
        aria-label="Timeline"
        style={{ ['--progress' as string]: `${progress * 100}%` }}
      />

      <label className="speed">
        <span>Speed</span>
        <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>
          {SPEED_OPTIONS.map((option) => (
            <option key={option} value={option}>
              {option}×
            </option>
          ))}
        </select>
      </label>

      {children}
    </div>
  )
}
