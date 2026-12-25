import { describe, expect, it } from 'vitest'
import { frontier } from '../workspaces/Performance'
import { clipHistory, clipSeries, clipTrades, notAfter, progressAt, visibleCount } from './causality'
import { toCsv } from './export'
import { bps, bytes, clockTime, micros, modelInline, modelName, num, pct, seconds, sig, signed } from './format'
import { forecastPoints, historyRequest, linePoints, outcomePoints, toGrid } from './grid'
import { abstainText, producer } from './reasons'
import { DEFAULTS, sanitize } from './store'
import type { Decision, Fill, History, Series } from './types'

const S = 1e6

describe('formatting', () => {
  it('keeps three significant digits over the range of costs', () => {
    expect([0.01234, 0.996, 12.345, 1234.5].map((x) => sig(x))).toEqual(['0.0123', '0.996', '12.3', '1,235'])
    expect(sig(1e-12)).toBe('0')
  })
  it('never prints a number for missing or non-finite input', () => {
    for (const f of [num, sig, bps, pct, micros, seconds, bytes, clockTime, signed]) for (const x of [null, undefined, NaN, Infinity]) expect(f(x)).toBe('n/a')
  })
  it('scales units', () => {
    expect(micros(0.5)).toBe('0.500 µs')
    expect(micros(1500)).toBe('1.50 ms')
    expect(seconds(300)).toBe('5.0 min')
    expect(bytes(551_000)).toBe('551 kB')
    expect(pct(0.9)).toBe('90.0%')
  })
  it('signs with a real minus and reads API microseconds as UTC', () => {
    expect(signed(-2.28)).toBe('−2.28')
    expect(signed(2.28)).toBe('+2.28')
    expect(clockTime(Date.UTC(2025, 8, 1, 0, 14, 59) * 1000)).toBe('00:14:59')
    expect(modelName('tcn-s0')).toBe('TCN, seed 0')
    expect(['ema', 'lightgbm', 'seasonal_median'].map(modelInline)).toEqual(['EMA', 'LightGBM', 'seasonal median'])
  })
})

const series: Series = {
  ts: [10 * S, 20 * S, 30 * S], lower: [1, 1, 1], median: [2, 2, 2], upper: [3, 3, 3], cost_now: [2, 2, 2], abstain: [false, true, false],
  reasons: [[], ['stale_data'], []], horizon_s: 30, retrospective: true, actual: [2.1, 2.2, 2.3],
}
const history: History = { step_s: 1, ts: [10 * S, 20 * S, 30 * S], open: [1, 2, 3], high: [1, 2, 3], low: [1, 2, 3], close: [1, 2, 3], spread_bps: [1, 2, 3], imbalance: [1, 2, 3], ofi: [1, 2, 3], rv_bps: [1, 2, 3], cost: { buy_100000: [1, 2, 3] } }

describe('replay causality', () => {
  it('counts rows at or before the clock', () => {
    expect([9, 10, 19, 20, 99].map((t) => visibleCount([10, 20, 30], t))).toEqual([0, 1, 1, 2, 3])
    expect(visibleCount([], 5)).toBe(0)
  })
  it('cuts every history column, so no later value stays in the object', () => {
    const c = clipHistory(history, 25 * S)
    for (const k of ['ts', 'open', 'high', 'low', 'close', 'spread_bps', 'imbalance', 'ofi', 'rv_bps'] as const) expect(c[k]).toHaveLength(2)
    expect(c.cost.buy_100000).toEqual([1, 2])
  })
  it('drops outcomes unless retrospective analysis is on', () => {
    const c = clipSeries(series, 20 * S, false)
    expect(c.ts).toEqual([10 * S, 20 * S])
    expect(c).not.toHaveProperty('actual')
    expect(c.reasons).toHaveLength(2)
    expect(clipSeries(series, 20 * S, true).actual).toEqual([2.1, 2.2])
  })
  it('hides trades and single observations from after the clock', () => {
    const t = [{ ts: 5, side: 'buy', price: 1, qty: 1 }, { ts: 6, side: 'buy', price: 1, qty: 1 }]
    expect(clipTrades(t, 5)).toHaveLength(1)
    expect(notAfter({ ts: 6 }, (x) => x.ts, 5)).toBeNull()
    expect(notAfter({ ts: 5 }, (x) => x.ts, 5)).toEqual({ ts: 5 })
  })
  it('counts simulated fills by execution time and signs costs by side', () => {
    const d = [{ policy: 0, ts: 1 }, { policy: 0, ts: 9 }] as Decision[]
    const f = [{ policy: 0, executed: 2, qty: 1, vwap: 101, mid: 100.5 }, { policy: 0, executed: 9, qty: 1, vwap: 110, mid: 109 }, { policy: 1, executed: 2, qty: 5, vwap: 1, mid: 1 }] as Fill[]
    const p = progressAt(d, f, 0, 0, 2, 100, 5)
    expect(p.decisions).toHaveLength(1)
    expect(p.completion).toBe(0.5)
    expect(p.liquidity).toBeCloseTo(50)
    expect(p.timing).toBeCloseTo(50)
    expect(p.shortfall).toBeCloseTo(100)
    expect(progressAt(d, f, 0, 1, 2, 100, 5).shortfall).toBeCloseTo(-100)
    expect(progressAt(d, f, 0, 0, 2, 100, 0).shortfall).toBeNull()
  })
})

describe('time grid', () => {
  it('labels a bar by its end, never earlier than the observation', () => {
    expect(toGrid(11 * S, 5)).toBe(15)
    expect(toGrid(15 * S, 5)).toBe(15)
    expect(linePoints([11 * S, 14 * S], [1, 2], 5)).toEqual([{ time: 15, value: 2 }])
  })
  it('draws forecasts and outcomes at issue time plus horizon', () => {
    expect(forecastPoints(series, 5).map((p) => p.time)).toEqual([40, 50, 60])
    expect(outcomePoints(series, 5).map((p) => p.time)).toEqual([40, 50, 60])
    expect(outcomePoints(clipSeries(series, 99 * S, false), 5)).toEqual([])
  })
  it('never requests history past the clock', () => {
    for (const w of [300, 900, 86400]) {
      const r = historyRequest(1000 * S, w, 1 * S)
      expect(r.end).toBe(1000 * S)
      expect(r.start).toBeLessThanOrEqual(r.end)
    }
  })
})

describe('preferences, export and helpers', () => {
  it('replaces damaged preferences by defaults', () => {
    for (const x of [null, 5, 'x', [], { mode: 'evil', notional: -1, speed: 7, window: '900', heights: { a: 1e9 }, asset: { live: 3 } }]) expect(sanitize(x)).toEqual(DEFAULTS)
    expect(sanitize({ mode: 'live', side: 'sell', heights: { a: 300 } })).toMatchObject({ mode: 'live', side: 'sell', heights: { a: 300 } })
  })
  it('quotes CSV and neutralises formulas but keeps negative numbers', () => {
    expect(toCsv(['a', 'b'], [['x,"y"', -1.5], ['=1+1', null]])).toBe('a,b\n"x,""y""",-1.5\n\'=1+1,\n')
  })
  it('keeps unknown abstention codes visible', () => {
    expect(abstainText('stale_data')).toMatch(/10 seconds/)
    expect(abstainText('new_rule')).toBe('new rule')
  })
  it('names the step that produces a missing file', () => {
    expect(producer('metrics/hf.json has not been produced yet', 'historical')).toBe('scripts/evaluate.py')
    expect(producer('something else', 'historical')).toBeNull()
  })
  it('keeps only undominated models on the frontier', () => {
    expect(frontier([{ x: 3, y: 1 }, { x: 1, y: 3 }, { x: 2, y: 4 }, { x: 4, y: 1 }])).toEqual([{ x: 1, y: 3 }, { x: 3, y: 1 }])
  })
})
