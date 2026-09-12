/**
 * Playback clock.
 *
 * The simulation ran in compressed virtual time as fast as the CPU allowed; this paces a
 * *recording* of it for a person to watch. Nothing here feeds back into the simulation — it
 * only decides which logical instant to ask `stateAt` for next.
 *
 * Logical time advances by real elapsed milliseconds times the speed multiplier, read from
 * `requestAnimationFrame`. Deriving it from measured elapsed time rather than counting
 * frames means a dropped frame skips position rather than slowing the clock, so the replay
 * takes the same wall-clock time regardless of how hard the map is working.
 */

import { useCallback, useEffect, useRef, useState } from 'react'

/** Simulated seconds per real second. 60 means a simulated minute takes a second to watch. */
export const SPEED_OPTIONS = [15, 30, 60, 120, 300, 600] as const

export interface Playback {
  time: number
  playing: boolean
  speed: number
  play: () => void
  pause: () => void
  toggle: () => void
  restart: () => void
  seek: (time: number) => void
  setSpeed: (speed: number) => void
}

export function usePlayback(horizon: number, initialSpeed = 60): Playback {
  const [time, setTime] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(initialSpeed)

  const frame = useRef<number | null>(null)
  const lastFrameAt = useRef<number | null>(null)
  // Held in a ref as well as state so the animation loop reads the current value without
  // having to be torn down and rebuilt every time the clock ticks.
  const timeRef = useRef(0)
  const speedRef = useRef(initialSpeed)

  useEffect(() => {
    speedRef.current = speed
  }, [speed])

  // A new run has a different horizon: rewind rather than leaving the clock past the end.
  useEffect(() => {
    timeRef.current = 0
    setTime(0)
    setPlaying(false)
  }, [horizon])

  useEffect(() => {
    if (!playing) {
      lastFrameAt.current = null
      return
    }
    const step = (now: number): void => {
      const previous = lastFrameAt.current
      lastFrameAt.current = now
      if (previous !== null) {
        const next = timeRef.current + ((now - previous) / 1000) * speedRef.current
        if (next >= horizon) {
          timeRef.current = horizon
          setTime(horizon)
          setPlaying(false)
          return
        }
        timeRef.current = next
        setTime(next)
      }
      frame.current = requestAnimationFrame(step)
    }
    frame.current = requestAnimationFrame(step)
    return () => {
      if (frame.current !== null) cancelAnimationFrame(frame.current)
      lastFrameAt.current = null
    }
  }, [playing, horizon])

  const seek = useCallback(
    (next: number) => {
      const clamped = Math.max(0, Math.min(next, horizon))
      timeRef.current = clamped
      setTime(clamped)
    },
    [horizon],
  )

  const play = useCallback(() => {
    // Pressing play at the very end restarts, which is what the button appears to promise.
    if (timeRef.current >= horizon) {
      timeRef.current = 0
      setTime(0)
    }
    setPlaying(true)
  }, [horizon])

  const pause = useCallback(() => setPlaying(false), [])

  const toggle = useCallback(() => {
    if (playing) setPlaying(false)
    else play()
  }, [playing, play])

  const restart = useCallback(() => {
    timeRef.current = 0
    setTime(0)
    setPlaying(true)
  }, [])

  return { time, playing, speed, play, pause, toggle, restart, seek, setSpeed }
}
