import type { History, N, Series } from './types'

/** Bars and forecasts share one regular time grid, otherwise the time axis would stretch where series interleave.
 * A bar carries its END time, so its last value was observed exactly then (only the newest bar can be incomplete). */
export const toGrid = (us: number, step: number): number => Math.ceil(us / 1e6 / step) * step

export interface Pt { time: number; value: number }
export function linePoints(ts: number[], v: N[], step: number): Pt[] {
  const m = new Map<number, number>()
  ts.forEach((t, i) => { const x = v[i]; if (typeof x === 'number') m.set(toGrid(t, step), x) })
  return [...m].map(([time, value]) => ({ time, value }))
}
export function candles(h: History, step: number) {
  return h.ts.flatMap((t, i) => {
    const [open, high, low, close] = [h.open[i], h.high[i], h.low[i], h.close[i]]
    return typeof open === 'number' && typeof high === 'number' && typeof low === 'number' && typeof close === 'number' ? [{ time: toGrid(t, step), open, high, low, close }] : []
  })
}
/** Forecasts are placed at the time they refer to: issue time plus the horizon. */
export function forecastPoints(s: Series, step: number) {
  const m = new Map<number, { time: number; lower: number; median: number; upper: number; abstain: boolean }>()
  s.ts.forEach((t, i) => {
    const [lower, median, upper] = [s.lower[i], s.median[i], s.upper[i]]
    if (typeof lower !== 'number' || typeof median !== 'number' || typeof upper !== 'number') return
    const time = toGrid(t + s.horizon_s * 1e6, step)
    m.set(time, { time, lower, median, upper, abstain: s.abstain[i] ?? false })
  })
  return [...m.values()]
}
export const outcomePoints = (s: Series, step: number): Pt[] => (s.actual ? linePoints(s.ts.map((t) => t + s.horizon_s * 1e6), s.actual, step) : [])

/** Request window: aligned to the bucket grid so that candles do not re-bucket on every clock tick. */
export function historyRequest(clock: number, windowS: number, sessionStart: number, maxPoints = 900) {
  const step = Math.max(1, Math.ceil(windowS / maxPoints))
  // Buckets of `step` one-second samples must end on grid times, so the first sample is one second after a grid time.
  const first = (us: number, round: (x: number) => number) => round((us / 1e6 - 1) / step) * step * 1e6 + 1e6
  const start = Math.max(first(clock - windowS * 1e6, Math.floor), first(sessionStart, Math.ceil))
  const rows = Math.max(1, Math.floor((clock - start) / 1e6) + 1)
  return { step, start: Math.min(start, clock), end: clock, points: Math.max(10, Math.ceil(rows / step)) }
}
