import { describe, expect, it } from 'vitest'

import type { RouteGeometry } from './api'
import {
  ahead,
  arcAt,
  arcsAhead,
  arrival,
  bearing,
  type Car,
  kmLeft,
  niceSpeed,
  positionAt,
  replanPoint,
  switchTo,
  trail,
  updatesBetween,
} from './drive'

// Three arcs along the equator: 0→1 (points 0..1), 1→3 (points 1..3, a bend), 3→4.
const route: RouteGeometry = {
  arcs: [10, 11, 12],
  ends: [1, 3, 4],
  line: [0, 0, 1, 0, 2, 0, 3, 0, 4, 0],
  km: 4,
  times: [100, 300, 400],
}
const car = (): Car => ({ planner: 'forecast', leg: { route, depart_s: 0 }, driven: [], predicted_arrive_s: 400, promised_s: 0, reroutes: 0 })

describe('drive', () => {
  it('finds the arc in progress', () => {
    const leg = { route, depart_s: 0 }
    expect(arcAt(leg, 0)).toBe(0)
    expect(arcAt(leg, 99.9)).toBe(0)
    expect(arcAt(leg, 100)).toBe(1)
    expect(arcAt(leg, 399)).toBe(2)
    expect(arcAt(leg, 400)).toBe(-1)
  })

  it('interpolates along each arc by its own time', () => {
    const leg = { route, depart_s: 0 }
    expect(positionAt(leg, 50).at).toEqual([0.5, 0])
    // Arc 1 runs 100..300 over two segments: halfway through it is point 2.
    expect(positionAt(leg, 200).at[0]).toBeCloseTo(2)
    expect(positionAt(leg, 250).at[0]).toBeCloseTo(2.5)
    expect(positionAt(leg, 1000)).toEqual({ at: [4, 0], arc: -1, point: 4 })
    expect(positionAt(leg, -5).at).toEqual([0, 0])
  })

  it('splits the line into driven and ahead', () => {
    expect(trail(car(), 250).at(-1)![0]).toBeCloseTo(2.5)
    expect(ahead(car(), 250)[0]![0]).toBeCloseTo(2.5)
    expect(ahead(car(), 250).at(-1)).toEqual([4, 0])
    expect(ahead(car(), 500)).toEqual([])
    expect(arcsAhead(car(), 150)).toEqual([12])
    expect(kmLeft(car(), 250)).toBeCloseTo(1.5)
    expect(kmLeft(car(), 500)).toBe(0)
  })

  it('plans again from the head of the arc the car is on, when it leaves it', () => {
    expect(replanPoint(car(), 150)).toEqual({ k: 1, via: 11, at_s: 300 })
    expect(replanPoint(car(), 350)).toBeNull() // last arc: nothing left to change
    const detour: RouteGeometry = { arcs: [20], ends: [1], line: [3, 0, 3, 1], km: 1, times: [360] }
    const next = switchTo(car(), 1, detour, 300, 360)
    expect(next.reroutes).toBe(1)
    expect(arrival(next)).toBe(360)
    expect(trail(next, 330).slice(0, 4)).toEqual([[0, 0], [1, 0], [2, 0], [3, 0]])
    expect(trail(next, 330).at(-1)![1]).toBeCloseTo(0.5)
  })

  it('lists the traffic updates on the way and picks a speed', () => {
    expect(updatesBetween(550, 1900, 600)).toEqual([600, 1200, 1800])
    expect(updatesBetween(600, 1200, 600)).toEqual([])
    expect(niceSpeed(3900)).toBe(120)
    expect(niceSpeed(600)).toBe(30)
  })

  it('points the car along its road', () => {
    expect(bearing([0, 0], [0, 1])).toBeCloseTo(0)
    expect(bearing([0, 0], [1, 0])).toBeCloseTo(90)
    expect(bearing([0, 0], [0, -1])).toBeCloseTo(180)
    expect(bearing([0, 0], [-1, 0])).toBeCloseTo(270)
    expect(bearing([1, 1], [1, 1])).toBeNull()
  })
})
