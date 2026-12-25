const NA = 'n/a'
type V = number | null | undefined
const ok = (x: V): x is number => typeof x === 'number' && Number.isFinite(x)

// toLocaleString builds a formatter per call, which dominates rendering of book and trade tables.
const fixed = Array.from({ length: 9 }, (_, d) => new Intl.NumberFormat('en-US', { minimumFractionDigits: d, maximumFractionDigits: d }))
const short = new Intl.NumberFormat('en-US', { notation: 'compact', maximumSignificantDigits: 3 })
export const num = (x: V, digits = 2): string => (ok(x) ? (fixed[digits]?.format(x) ?? String(x)) : NA)
export const int = (x: V): string => num(x, 0)

/** Three significant digits below 100, whole numbers above. Costs span 0.01 to 1,000+ bps, so fixed decimals do not work. */
export function sig(x: V, digits = 3): string {
  if (!ok(x)) return NA
  if (Math.abs(x) < 1e-9) return '0'
  const d = Math.max(0, Math.min(8, digits - 1 - Math.floor(Math.log10(Math.abs(x)))))
  return num(x, d)
}
export const signed = (x: V, f: (v: number) => string = sig): string => (ok(x) ? (x > 0 ? '+' : x < 0 ? '\u2212' : '') + f(Math.abs(x)) : NA)
export const bps = (x: V): string => (ok(x) ? `${sig(x)} bps` : NA)
export const pct = (x: V, digits = 1): string => (ok(x) ? `${num(100 * x, digits)}%` : NA)
export const price = (x: V): string => (ok(x) ? num(x, x >= 100 ? 2 : 4) : NA)

export function compact(x: V): string {
  return ok(x) ? short.format(x) : NA
}
export const usd = (x: V): string => (ok(x) ? `$${compact(x)}` : NA)
export const usdFull = (x: V): string => (ok(x) ? `$${int(x)}` : NA)

export function micros(x: V): string {
  if (!ok(x)) return NA
  return x >= 1e6 ? `${sig(x / 1e6)} s` : x >= 1e3 ? `${sig(x / 1e3)} ms` : `${sig(x)} µs`
}
export function seconds(x: V): string {
  if (!ok(x)) return NA
  if (x < 1) return micros(x * 1e6)
  if (x < 120) return `${sig(x)} s`
  if (x < 7200) return `${num(x / 60, 1)} min`
  return x < 172800 ? `${num(x / 3600, 1)} h` : `${num(x / 86400, 1)} d`
}
export function bytes(x: V): string {
  if (!ok(x)) return NA
  const u = ['B', 'kB', 'MB', 'GB', 'TB']
  let i = 0
  while (x >= 1000 && i < u.length - 1) { x /= 1000; i++ }
  return `${i ? sig(x) : int(x)} ${u[i]}`
}

/** API market timestamps are integer microseconds in UTC. */
export const clockTime = (us: V): string => (ok(us) ? new Date(us / 1000).toISOString().slice(11, 19) : NA)
export const dateTime = (us: V): string => (ok(us) ? new Date(us / 1000).toISOString().slice(0, 19).replace('T', ' ') + ' UTC' : NA)
export const isoShort = (s: string | null | undefined): string => (s ? s.slice(0, 16).replace('T', ' ') : NA)

const WORDS: Record<string, string> = {
  tcn: 'TCN', lstm: 'LSTM', ema: 'EMA', har: 'HAR', lightgbm: 'LightGBM', transformer: 'Transformer', ridge: 'Ridge', persistence: 'Persistence',
  rolling_mean: 'Rolling mean', decayed_mean: 'Decayed mean', rolling_median: 'Rolling median', seasonal_median: 'Seasonal median',
}
export function modelName(id: string | null | undefined): string {
  if (!id) return NA
  const m = /^(.*?)-s(\d+)$/.exec(id)
  const base = m?.[1] ?? id
  return (WORDS[base] ?? base) + (m ? `, seed ${m[2]}` : '')
}
/** The same name inside a sentence: ordinary words lose their capital, names such as EMA and LightGBM keep theirs. */
export const modelInline = (id: string | null | undefined): string => modelName(id).replace(/^[A-Z][a-z]+(?= |$)/, (w) => (w === 'Transformer' ? w : w.toLowerCase()))
export function targetName(t: string): string {
  const [side, q] = t.split('_')
  return `${side === 'buy' ? 'Buy' : 'Sell'} ${usd(Number(q))}`
}
const SPLITS: Record<string, string> = {
  train: 'Train', val: 'Validation', calib: 'Calibration', test: 'Test', forward: 'Forward', reserved_test: 'Reserved asset, test', reserved_forward: 'Reserved asset, forward',
  adapt: 'Adaptation', reserved_adapt: 'Reserved asset, adaptation',
}
export const splitName = (s: string | null | undefined): string => (s ? (SPLITS[s] ?? s) : 'Unassigned')

const POLICY: Record<string, string> = {
  immediate: 'Immediate', time_sliced: 'Time sliced', tilt_trailing_mean: 'Tilt, trailing mean', tilt_ml: 'Tilt, ML forecast',
  tilt_ml_uncertainty: 'Tilt, ML with uncertainty', tilt_rolling_mean_model: 'Tilt, rolling mean model',
}
export const policyName = (p: string): string => POLICY[p] ?? (p.startsWith('tilt_') ? `Tilt, ${modelName(p.slice(5)).toLowerCase()}` : p)
export const words = (s: string): string => { const t = s.replaceAll('_', ' '); return t.charAt(0).toUpperCase() + t.slice(1) }

/** Recorded sessions are named 2026-12-24T143749Z; plots need 2026-12-24T14:37:49Z. */
export const sessionIso = (d: string): string => d.replace(/T(\d\d)(\d\d)(\d\d)Z$/, 'T$1:$2:$3Z')
export const sessionLabel = (d: string): string => d.replace(/T(\d\d)(\d\d)\d\dZ$/, ' $1:$2 UTC')
