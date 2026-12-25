import { AlertTriangle, CheckCircle2 } from 'lucide-react'
import { bps, clockTime, num, pct, sig, usdFull, words } from '../lib/format'
import { abstainShort, abstainText } from '../lib/reasons'
import { FORECAST, OBSERVED, OUTCOME, SOFT } from '../lib/theme'
import type { N, Prediction, Snapshot } from '../lib/types'
import { KeyValues, Notice, Swatch, Tag } from './ui'

/** Current cost against the forecast interval on one axis. */
export function IntervalBar({ now, lower, median, upper, actual }: { now: N; lower: number; median: number; upper: number; actual?: N | undefined }) {
  const vals = [now, lower, upper, actual].filter((x): x is number => typeof x === 'number')
  const max = Math.max(...vals) * 1.08 || 1
  const x = (v: number) => 4 + (292 * v) / max
  return (
    <svg viewBox="0 0 300 48" className="w-full" role="img" aria-label={`Current cost ${bps(now)}; forecast ${bps(median)}, interval ${sig(lower)} to ${bps(upper)}`}>
      <line x1={4} x2={296} y1={34} y2={34} stroke="#33465b" />
      <rect x={x(lower)} width={Math.max(2, x(upper) - x(lower))} y={12} height={14} rx={3} fill={FORECAST} fillOpacity={0.28} />
      <line x1={x(median)} x2={x(median)} y1={9} y2={29} stroke={FORECAST} strokeWidth={2} strokeDasharray="4 2" />
      {now !== null && <line x1={x(now)} x2={x(now)} y1={5} y2={34} stroke={OBSERVED} strokeWidth={2.5} />}
      {typeof actual === 'number' && <circle cx={x(actual)} cy={19} r={4.5} fill={OUTCOME} stroke="#0f1722" strokeWidth={2} />}
      <text x={4} y={46} fontSize={10} fill={SOFT}>0</text>
      <text x={296} y={46} fontSize={10} fill={SOFT} textAnchor="end">{bps(max)}</text>
    </svg>
  )
}

export function Abstention({ p }: { p: Pick<Prediction, 'abstain' | 'abstain_reasons'> }) {
  if (!p.abstain) return <p className="flex items-center gap-1.5 text-soft" data-testid="abstention"><CheckCircle2 size={14} className="shrink-0 text-good" aria-hidden />Forecast issued. No abstention rule was triggered.</p>
  return (
    <div className="rounded border border-gold/50 px-2.5 py-2" role="status" data-testid="abstention">
      <p className="flex items-center gap-1.5 font-medium text-gold"><AlertTriangle size={14} aria-hidden />Model abstained: treat this forecast as unreliable</p>
      <ul className="mt-1 list-disc pl-5 text-soft">{p.abstain_reasons.map((r) => <li key={r} title={abstainShort(r)}>{abstainText(r)}</li>)}</ul>
    </div>
  )
}

export function ForecastCard({ p, actual, label, live }: { p: Prediction; actual?: N | undefined; label: string; live: boolean }) {
  return (
    <div className="flex flex-col gap-2.5">
      <div className="grid grid-cols-2 gap-3">
        <div><p className="flex items-center gap-1.5 text-xs text-mute"><Swatch color={OBSERVED} />Observed now</p><p className="text-xl font-medium">{bps(p.cost_now_bps)}</p><p className="text-xs text-mute">{clockTime(p.observation_ts)} UTC</p></div>
        <div><p className="flex items-center gap-1.5 text-xs text-mute"><Swatch color={FORECAST} dashed />Forecast, median</p><p className="text-xl font-medium">{bps(p.median_bps)}</p><p className="text-xs text-mute">for {clockTime(p.observation_ts + p.horizon_s * 1e6)} UTC (+{p.horizon_s} s)</p></div>
      </div>
      <IntervalBar now={p.cost_now_bps} lower={p.lower_bps} median={p.median_bps} upper={p.upper_bps} actual={actual} />
      {actual !== undefined && <p className="flex items-center gap-1.5"><span aria-hidden className="size-2 rounded-full" style={{ background: OUTCOME }} />Realised at target time: <span className="font-medium">{bps(actual)}</span><Tag tone="warn">Retrospective</Tag></p>}
      <Abstention p={p} />
      {p.note && <p className="text-soft" data-testid="forecast-note">{p.note}</p>}
      <KeyValues rows={[
        ['Order', `${label}${p.quantity ? `, ${sig(p.quantity, 4)} units` : ''}`],
        ['Interval', `${sig(p.lower_bps)} to ${bps(p.upper_bps)}`],
        ['Target coverage', `${pct(p.nominal_coverage, 0)} of outcomes over many forecasts`],
        ['Calibration', words(p.calibration)],
        ['Model', p.experimental ? <span key="m" className="inline-flex flex-wrap items-center gap-1.5">{p.model_version}<Tag tone="warn">Experimental</Tag></span> : p.model_version],
        [live ? 'Data age' : 'Book age', p.freshness_s === null ? 'n/a' : `${num(p.freshness_s, 2)} s`],
      ]} />
    </div>
  )
}

export function Regime({ snap }: { snap: Snapshot }) {
  const e = Object.entries(snap.regime)
  if (!e.length) return <span className="text-mute">Regime unavailable until calibration exists</span>
  return <span className="flex flex-wrap gap-1.5" title="Terciles of the training data">{e.map(([k, v]) => <Tag key={k}>{words(k)}: {v}</Tag>)}</span>
}

export function CostTable({ snap, active, onPick }: { snap: Snapshot; active: string; onPick: (side: 'buy' | 'sell', q: number) => void }) {
  const sizes = [...new Set(Object.keys(snap.costs).map((k) => Number(k.split('_')[1])))]
  if (!snap.valid) return <Notice kind="empty" title="The book is invalid at this time" />
  return (
    <table className="tbl">
      <thead><tr><th>Order size</th><th className="num">Buy, bps</th><th className="num">Sell, bps</th></tr></thead>
      <tbody>{sizes.map((q) => (
        <tr key={q}><td>{usdFull(q)}</td>{(['buy', 'sell'] as const).map((s) => {
          const v = snap.costs[`${s}_${q}`]
          return <td key={s} className="num"><button className={`rounded px-1.5 ${active === `${s}_${q}` ? 'bg-[#1d4a56]' : 'hover:bg-raised'}`} aria-pressed={active === `${s}_${q}`} onClick={() => onPick(s, q)}>{typeof v === 'number' ? sig(v) : 'not fillable'}</button></td>
        })}</tr>
      ))}</tbody>
    </table>
  )
}
