import type { Decision, Fill, History, N, Series, Trade } from './types'

/** Everything on screen at replay clock t must have been observable at t. The API is asked for data up to t, and these
 * filters are applied again to whatever is rendered, because a previous response may be from a later clock. */

export function visibleCount(ts: readonly number[], t: number): number {
  let lo = 0, hi = ts.length
  while (lo < hi) { const m = (lo + hi) >> 1; if ((ts[m] as number) <= t) lo = m + 1; else hi = m }
  return lo
}

export function clipHistory(h: History, t: number): History {
  const n = visibleCount(h.ts, t)
  if (n === h.ts.length) return h
  const c = (a: N[]) => a.slice(0, n)
  return {
    ...h, ts: h.ts.slice(0, n), open: c(h.open), high: c(h.high), low: c(h.low), close: c(h.close), spread_bps: c(h.spread_bps), imbalance: c(h.imbalance),
    ofi: c(h.ofi), rv_bps: c(h.rv_bps), cost: Object.fromEntries(Object.entries(h.cost).map(([k, v]) => [k, c(v)])),
  }
}

/** Forecasts issued at or before t. Realised outcomes are dropped unless retrospective analysis is on. */
export function clipSeries(s: Series, t: number, retrospective: boolean): Series {
  const n = visibleCount(s.ts, t)
  const out: Series = {
    ts: s.ts.slice(0, n), lower: s.lower.slice(0, n), median: s.median.slice(0, n), upper: s.upper.slice(0, n), cost_now: s.cost_now.slice(0, n),
    abstain: s.abstain.slice(0, n), horizon_s: s.horizon_s, retrospective,
  }
  if (s.reasons) out.reasons = s.reasons.slice(0, n)
  if (retrospective && s.actual) out.actual = s.actual.slice(0, n)
  return out
}

export const clipTrades = (x: Trade[], t: number): Trade[] => x.filter((r) => r.ts <= t)

/** A single observation (snapshot, book, forecast) or null if it is from after the clock. */
export const notAfter = <T,>(x: T | null | undefined, ts: (v: T) => number, t: number): T | null => (x && ts(x) <= t ? x : null)

export interface Progress { decisions: Decision[]; fills: Fill[]; filled: number; completion: number; liquidity: N; timing: N; shortfall: N; vwap: N }

/** State of one policy at time t from fills executed by t. Same formulas as the native simulator's final results. */
export function progressAt(decisions: Decision[], fills: Fill[], policy: number, side: number, qty: number, arrivalMid: number, t: number): Progress {
  const d = decisions.filter((x) => x.policy === policy && x.ts <= t)
  const f = fills.filter((x) => x.policy === policy && x.executed <= t)
  const s = side === 0 ? 1 : -1
  let q = 0, liq = 0, tim = 0, not = 0
  for (const x of f) { q += x.qty; liq += s * (x.vwap - x.mid) * x.qty; tim += s * (x.mid - arrivalMid) * x.qty; not += x.vwap * x.qty }
  const base = arrivalMid * q
  return {
    decisions: d, fills: f, filled: q, completion: qty > 0 ? q / qty : 0,
    liquidity: q ? (1e4 * liq) / base : null, timing: q ? (1e4 * tim) / base : null, shortfall: q ? (1e4 * (liq + tim)) / base : null, vwap: q ? not / q : null,
  }
}
