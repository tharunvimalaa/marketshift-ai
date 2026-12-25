import type { Data, Layout } from 'plotly.js'
import { useMemo, useState } from 'react'
import { Bars, refLine } from '../components/Charts'
import { Plot } from '../components/Plot'
import { Check, ErrorState, Load, Notice, Panel, Select, Stat, Stats, Tag } from '../components/ui'
import { url, useApi } from '../lib/api'
import { clipSeries } from '../lib/causality'
import { bps, clockTime, int, modelName, num, pct, sig, splitName, targetName, words } from '../lib/format'
import { abstainShort, abstainText } from '../lib/reasons'
import { effectiveClock, useBounds, useCtx, type Ctx } from '../lib/session'
import { useStore } from '../lib/store'
import { C, CAT, DOWN, FORECAST, METHODS, OTHER, OUTCOME } from '../lib/theme'
import type { Calib, Evaluation, Mode, Series } from '../lib/types'

export default function Uncertainty() {
  const ctx = useCtx()
  const mode: Mode = ctx.mode === 'live' ? 'historical' : ctx.mode
  const ev = useApi<Evaluation>(url('/evaluation/hf', { mode }), { cache: true })
  const [split, setSplit] = useState('test')
  const [method, setMethod] = useState('aci')
  const splits = Object.keys(ev.data?.calibration ?? {})
  const cur = splits.includes(split) ? split : (splits[0] ?? '')
  const cal = ev.data?.calibration[cur]
  return (
    <div className="flex flex-col gap-3">
      {ctx.mode === 'live' ? <LiveNote /> : <Intervals ctx={ctx} mode={mode} />}
      {!ev.data || !cal ? <Panel title="Calibration" badge={mode}><Load r={ev}>{() => <Notice kind="empty" title="No calibration results" />}</Load></Panel> : (
        <>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
            <Select label="Period" value={cur} onChange={setSplit} options={splits.map((s) => ({ value: s, label: splitName(s) }))} />
            <Select label="Calibration method" value={method} onChange={setMethod} options={Object.keys(cal).map((m) => ({ value: m, label: METHODS[m]?.label ?? m }))} />
            <span className="text-soft">Model: {modelName(ev.data.deployed)}. Target: 90% of outcomes inside the interval.</span>
          </div>
          <Methods cal={cal} method={method} setMethod={setMethod} mode={mode} split={cur} />
          <div className="grid min-w-0 gap-3 xl:grid-cols-2">
            <Rolling c={cal[method]} raw={cal.raw} method={method} mode={mode} />
            <ByGroup c={cal[method]} method={method} mode={mode} />
            <RiskCoverage ev={ev.data} split={cur} mode={mode} />
            <Drift ev={ev.data} split={cur} mode={mode} />
          </div>
          <RegimeLoss ev={ev.data} split={cur} mode={mode} />
        </>
      )}
    </div>
  )
}

const LiveNote = () => <Panel title="Forecast intervals and outcomes"><Notice kind="empty" title="Interval history needs a recorded session">In live mode the current interval, its matured outcomes and the hit rate are in the Market Terminal and System Monitoring. The results below come from recorded data.</Notice></Panel>

function Intervals({ ctx, mode }: { ctx: Ctx; mode: Mode }) {
  const { bounds } = useBounds(ctx)
  const { clock: saved, retrospective, set, side } = useStore()
  const clock = effectiveClock(saved, bounds)
  const end = retrospective ? bounds?.end : clock
  const path = ctx.asset && ctx.date && end ? url('/predictions/series', { mode, asset: ctx.asset.id, date: ctx.date, side, notional: ctx.notional, end, retrospective, points: 1500 }) : null
  const r = useApi<Series>(path, { scope: `u-${mode}-${ctx.asset?.id}-${ctx.date}-${ctx.target}-${retrospective}` })
  const s = useMemo(() => (r.data && end ? clipSeries(r.data, end, retrospective) : null), [r.data, end, retrospective])
  const { data, layout, inside, n } = useMemo(() => {
    if (!s) return { data: [] as Data[], layout: {} as Partial<Layout>, inside: 0, n: 0 }
    const x = s.ts.map((t) => new Date(t / 1000 + s.horizon_s * 1000).toISOString().slice(0, 19))
    const act = s.actual ?? []
    const hit = act.map((a, i) => (typeof a === 'number' ? a >= (s.lower[i] ?? 0) && a <= (s.upper[i] ?? 0) : null))
    const pts = (want: boolean) => ({ x: x.filter((_, i) => hit[i] === want), y: act.filter((_, i) => hit[i] === want) })
    const d: Data[] = [
      { type: 'scatter', mode: 'lines', x, y: s.upper, line: { width: 0 }, showlegend: false, hoverinfo: 'skip' },
      { type: 'scatter', mode: 'lines', name: '90% interval', x, y: s.lower, line: { width: 0 }, fill: 'tonexty', fillcolor: 'rgba(201,146,43,0.24)', hoverinfo: 'skip' },
      { type: 'scatter', mode: 'lines', name: 'Median forecast', x, y: s.median, line: { color: FORECAST, dash: 'dash', width: 2 }, customdata: s.ts.map((t, i) => `Issued ${clockTime(t)}<br>${sig(s.lower[i])} to ${bps(s.upper[i])}${s.abstain[i] ? '<br>Model abstained' : ''}`), hovertemplate: 'For %{x|%H:%M:%S} UTC: %{y:.3g} bps<br>%{customdata}<extra></extra>' },
      ...(s.actual ? [
        { type: 'scatter', mode: 'markers', name: 'Outcome inside', ...pts(true), marker: { size: 5, color: OUTCOME }, hovertemplate: 'Outcome %{y:.3g} bps<extra>inside</extra>' } as Data,
        { type: 'scatter', mode: 'markers', name: 'Outcome outside', ...pts(false), marker: { size: 8, color: DOWN, symbol: 'x' }, hovertemplate: 'Outcome %{y:.3g} bps<extra>outside</extra>' } as Data,
      ] : []),
    ]
    const l: Partial<Layout> = { xaxis: { type: 'date', tickformat: '%H:%M:%S', nticks: 8, title: { text: `Time the forecast refers to (issue time + ${s.horizon_s} s), UTC` } }, yaxis: { title: { text: 'Cost, bps' }, rangemode: 'tozero' } }
    return { data: d, layout: l, inside: hit.filter((h) => h === true).length, n: hit.filter((h) => h !== null).length }
  }, [s])
  const events = useMemo(() => {
    // Consecutive abstentions with the same reasons are one event.
    const out: { from: number; to: number; why: string[]; n: number }[] = []
    s?.ts.forEach((t, i) => {
      const why = s.reasons?.[i] ?? []
      if (!why.length) return
      const l = out.at(-1), prev = s.ts[i - 1]
      if (l && prev === l.to && l.why.join() === why.join()) { l.to = t; l.n++ } else out.push({ from: t, to: t, why, n: 1 })
    })
    return out.reverse()
  }, [s])
  return (
    <div className="grid min-w-0 gap-3 xl:grid-cols-[minmax(0,1fr)_340px]">
      <Panel title="Forecast intervals and outcomes" badge={mode} height={330} note={`${targetName(ctx.target)}, ${retrospective ? 'whole session' : `forecasts issued by the replay clock, ${clockTime(clock)} UTC`}`}
        actions={<Check label="Retrospective: show outcomes" checked={retrospective} onChange={(v) => set({ retrospective: v })} />}>
        {s ? <><Plot data={data} layout={layout} label="Prediction intervals by target time, with realised outcomes in retrospective mode" />
          <p className="text-xs text-mute">{retrospective ? (n ? `${pct(inside / n)} of the ${int(n)} plotted outcomes fall inside their interval.` : 'No outcome could be filled from visible depth.') : 'Outcomes are hidden because some were not known at the replay clock.'}</p></> : <Load r={r}>{() => null}</Load>}
      </Panel>
      <Panel title="Abstention events" badge={mode} height={330} note={s ? `${int(s.abstain.filter(Boolean).length)} of ${int(s.abstain.length)} forecasts shown` : undefined} flush>
        {!s ? (r.error ? <ErrorState error={r.error} /> : <Load r={r}>{() => null}</Load>) : events.length === 0 ? <Notice kind="empty" title="No abstentions among these forecasts" /> : (
          <ul className="divide-y divide-line/60">{events.slice(0, 200).map((e) => <li key={e.from} className="px-3 py-1.5"><p className="flex flex-wrap items-center gap-2"><span>{clockTime(e.from)}{e.to !== e.from && ` to ${clockTime(e.to)}`}</span>{e.why.map((w) => <Tag key={w} tone="warn">{abstainShort(w)}</Tag>)}</p><p className="text-xs text-mute">{e.why.map(abstainText).join(' ')}</p></li>)}</ul>
        )}
      </Panel>
    </div>
  )
}

function Methods({ cal, method, setMethod, mode, split }: { cal: Record<string, Calib>; method: string; setMethod: (m: string) => void; mode: Mode; split: string }) {
  const rows = Object.entries(cal)
  return (
    <Panel title="Static and adaptive calibration" badge={mode} note="Interval coverage: share of outcomes inside the interval" flush table={{ name: `calibration-${split}`, columns: ['method', 'coverage', 'width_bps', 'log_width', 'pinball_bps', 'local_coverage_error', 'outcomes'], rows: rows.map(([m, c]) => [m, c.coverage, c.width_bps, c.log_width, c.pinball, c.local_coverage_mae, c.n]) }}>
      <div className="overflow-auto"><table className="tbl"><thead><tr><th>Method</th><th className="num">Interval coverage</th><th className="num">Distance from 90%</th><th className="num">Mean width, bps</th><th className="num">Mean width ratio, upper / lower</th><th className="num">Coverage error in short blocks</th><th className="num">Pinball, bps</th><th className="num">Outcomes</th></tr></thead>
        <tbody>{rows.map(([m, c]) => <tr key={m} className={m === method ? 'bg-raised' : ''}><td><button className="flex items-center gap-1.5 hover:text-cyan" aria-pressed={m === method} onClick={() => setMethod(m)}><span aria-hidden className="size-2 rounded-full" style={{ background: METHODS[m]?.color ?? OTHER }} />{METHODS[m]?.label ?? m}</button></td><td className="num">{pct(c.coverage)}</td><td className="num">{typeof c.coverage === 'number' ? `${c.coverage >= 0.9 ? '+' : '\u2212'}${num(Math.abs(100 * (c.coverage - 0.9)), 1)} pts` : 'n/a'}</td><td className="num">{sig(c.width_bps)}</td><td className="num">{typeof c.log_width === 'number' ? `${sig(Math.exp(c.log_width))}×` : 'n/a'}</td><td className="num">{typeof c.local_coverage_mae === 'number' ? `${num(100 * c.local_coverage_mae, 1)} pts` : 'n/a'}</td><td className="num">{sig(c.pinball, 4)}</td><td className="num">{int(c.n)}</td></tr>)}</tbody></table></div>
    </Panel>
  )
}

function Rolling({ c, raw, method, mode }: { c: Calib | undefined; raw: Calib | undefined; method: string; mode: Mode }) {
  const { data, layout, n } = useMemo(() => {
    const pts = c?.rolling ?? []
    const keys = [...new Set(pts.map((p) => p.key))]
    const gap = 6 * 3600
    // Test sessions are single days months apart: a categorical block index keeps them readable, with nulls between days.
    const order = [...new Set(pts.map((p) => p.ts))].sort((a, b) => a - b)
    const ix = new Map<number, number>()
    let k = 0
    const ticks: { v: number; t: string }[] = []
    order.forEach((t, i) => { const prev = order[i - 1]; if (prev === undefined || t - prev > gap) { k += i ? 2 : 0; ticks.push({ v: k, t: new Date(t * 1000).toISOString().slice(0, 10) }) } else k += 1; ix.set(t, k) })
    const mk = (src: Calib | undefined, key: string, name: string, color: string, dash: 'solid' | 'dot', width: number): Data => {
      const q = (src?.rolling ?? []).filter((p) => p.key === key)
      const x: (number | null)[] = [], y: (number | null)[] = [], cd: string[] = []
      q.forEach((p, i) => { const prev = q[i - 1]; if (prev && p.ts - prev.ts > gap) { x.push(null); y.push(null); cd.push('') } x.push(ix.get(p.ts) ?? null); y.push(100 * p.coverage); cd.push(new Date(p.ts * 1000).toISOString().slice(0, 16).replace('T', ' ')) })
      return { type: 'scatter', mode: 'lines+markers', name, x, y, customdata: cd, line: { color, width, dash }, marker: { size: width > 1 ? 6 : 3 }, hovertemplate: `${name}<br>%{customdata} UTC: %{y:.1f}%<extra></extra>` }
    }
    const asset = (key: string) => key.split('_').pop() ?? key
    const d = [...(method !== 'raw' ? keys.map((q) => mk(raw, q, `${asset(q)}, uncalibrated`, OTHER, 'dot', 1)) : []), ...keys.map((q, i) => mk(c, q, asset(q), CAT[i] ?? OTHER, 'solid', 2))]
    const step = Math.max(1, Math.ceil(ticks.length / 6))
    const l: Partial<Layout> = { xaxis: { title: { text: 'One-hour blocks, grouped by session' }, tickvals: ticks.filter((_, i) => i % step === 0).map((t) => t.v), ticktext: ticks.filter((_, i) => i % step === 0).map((t) => t.t) }, yaxis: { title: { text: 'Interval coverage, %' } }, ...refLine('y', 90, 'target 90%') }
    return { data: d, layout: l, n: pts.length }
  }, [c, raw, method])
  return <Panel title="Rolling interval coverage" badge={mode} height={320} note={METHODS[method]?.label}>{n ? <Plot data={data} layout={layout} label="Interval coverage in consecutive blocks" /> : <Notice kind="empty" title="No matured outcomes in this period" />}</Panel>
}

function ByGroup({ c, method, mode }: { c: Calib | undefined; method: string; mode: Mode }) {
  const [by, setBy] = useState<'by_regime' | 'by_target' | 'by_asset'>('by_regime')
  const rows = useMemo(() => Object.entries(c?.[by] ?? {}).filter(([, v]) => v.n > 0).map(([k, v]) => ({ k, label: by === 'by_target' ? targetName(k) : by === 'by_regime' ? words(k.replace(':', ' ')) : k, ...v })), [c, by])
  const { data, layout } = useMemo(() => {
    const d: Data[] = [{ type: 'scatter', mode: 'markers', y: rows.map((r) => r.label), x: rows.map((r) => 100 * (r.coverage ?? 0)), marker: { size: 11, color: METHODS[method]?.color ?? C.cyan }, customdata: rows.map((r) => `${pct(r.coverage)} of ${int(r.n)} outcomes<br>mean width ${bps(r.width_bps)}`), hovertemplate: '%{y}<br>%{customdata}<extra></extra>' }]
    const l: Partial<Layout> = { showlegend: false, margin: { l: 10, r: 14, t: 22, b: 40 }, xaxis: { title: { text: 'Interval coverage, %' } }, yaxis: { type: 'category', autorange: 'reversed' }, ...refLine('x', 90, 'target 90%') }
    return { data: d, layout: l }
  }, [rows, method])
  return (
    <Panel title="Coverage by group" badge={mode} height={320} table={{ name: 'coverage-by-group', columns: ['group', 'coverage', 'width_bps', 'outcomes'], rows: rows.map((r) => [r.label, r.coverage, r.width_bps, r.n]) }}
      actions={<Select label="Group" hideLabel value={by} onChange={(v) => setBy(v as typeof by)} options={[{ value: 'by_regime', label: 'Market regime' }, { value: 'by_target', label: 'Order side and size' }, { value: 'by_asset', label: 'Asset' }]} />}>
      {rows.length ? <Plot data={data} layout={layout} label="Interval coverage by group" /> : <Notice kind="empty" title="No matured outcomes" />}
    </Panel>
  )
}

function RiskCoverage({ ev, split, mode }: { ev: Evaluation; split: string; mode: Mode }) {
  const s = ev.selective[split]
  const { data, layout } = useMemo(() => {
    const mk = (k: 'width' | 'drift' | 'random', name: string, color: string, dash: 'solid' | 'dash' | 'dot'): Data => ({ type: 'scatter', mode: 'lines', name, x: (s?.[k] ?? []).map((p) => 100 * p.retained), y: (s?.[k] ?? []).map((p) => p.error), line: { color, dash, width: 2 }, hovertemplate: `${name}<br>%{x:.0f}% retained: error %{y:.3g}<extra></extra>` })
    const l: Partial<Layout> = { xaxis: { title: { text: 'Retained fraction of forecasts, %' }, range: [0, 102] }, yaxis: { title: { text: 'Mean error of retained (abs. log)' } } }
    return { data: [mk('width', 'Ranked by interval width', C.cyan, 'solid'), mk('drift', 'Ranked by market-state distance', C.gold, 'dash'), mk('random', 'Random order', OTHER, 'dot')], layout: l }
  }, [s])
  return (
    <Panel title="Selective prediction" badge={mode} height={380} note="Retained fraction is not interval coverage" table={s ? { name: `risk-coverage-${split}`, columns: ['retained_fraction', 'error_width', 'error_drift', 'error_random'], rows: s.width.map((p, i) => [p.retained, p.error, s.drift[i]?.error, s.random[i]?.error]) } : null}>
      {s ? <>
        <Plot data={data} layout={layout} label="Error against retained fraction of forecasts" />
        <Stats className="mt-2 grid-cols-2 border-t border-line pt-2 sm:grid-cols-4"><Stat label="Abstained" value={pct(s.abstention_rate)} /><Stat label="Wide / unusual state" value={`${pct(s.wide)} / ${pct(s.unusual_state)}`} /><Stat label="Error when issued" value={sig(s.error_kept)} /><Stat label="Error when abstained" value={sig(s.error_abstained)} /></Stats>
        {typeof s.error_kept === 'number' && typeof s.error_abstained === 'number' && s.error_abstained <= s.error_kept && <p className="mt-1 text-gold">In this period abstained forecasts were not less accurate than issued ones, so the abstention rule did not help.</p>}
      </> : <Notice kind="empty" title="No selective-prediction results" />}
    </Panel>
  )
}

function Drift({ ev, split, mode }: { ev: Evaluation; split: string; mode: Mode }) {
  const f = ev.drift.features[split], sc = ev.drift.score?.[split]
  const rows = useMemo(() => Object.entries(f ?? {}).flatMap(([k, v]) => (typeof v === 'number' ? [{ name: words(k), value: v }] : [])).sort((a, b) => b.value - a.value), [f])
  return (
    <Panel title="Distribution drift" badge={mode} height={380} note="Against training data">
      {rows.length ? <>
        <Bars rows={rows} unit="Population stability index (0 = same distribution)" label="Population stability index by feature" color={C.violet} />
        {sc && <Stats className="mt-2 grid-cols-2 border-t border-line pt-2 sm:grid-cols-4"><Stat label="Median state distance" value={sig(sc.p50)} /><Stat label="95th percentile" value={sig(sc.p95)} /><Stat label="Alarm threshold" value={sig(ev.drift.threshold)} /><Stat label="Above threshold" value={pct(sc.above_threshold)} /></Stats>}
      </> : <Notice kind="empty" title="No drift results" />}
    </Panel>
  )
}

function RegimeLoss({ ev, split, mode }: { ev: Evaluation; split: string; mode: Mode }) {
  const r = ev.regimes[split] ?? {}
  const models = [...new Set(Object.values(r).flatMap((v) => Object.keys(v)))].filter((k) => k !== 'share')
  return (
    <Panel title="Pinball loss by market regime" badge={mode} note="bps. Regimes are terciles of the training data." flush>
      {models.length ? <div className="overflow-auto"><table className="tbl"><thead><tr><th>Regime</th><th className="num">Share of time</th>{models.map((m) => <th key={m} className="num">{modelName(m)}{m === ev.deployed ? ' (deployed)' : ''}</th>)}</tr></thead>
        <tbody>{Object.entries(r).map(([k, v]) => { const best = Math.min(...models.map((m) => v[m] ?? Infinity)); return <tr key={k}><td>{words(k.replace(':', ' '))}</td><td className="num">{pct(v.share)}</td>{models.map((m) => <td key={m} className={`num ${v[m] === best ? 'font-semibold' : 'text-soft'}`}>{sig(v[m], 4)}</td>)}</tr> })}</tbody></table><p className="px-3 py-2 text-xs text-mute">Bold marks the lowest loss in each regime.</p></div> : <Notice kind="empty" title="No regime results" />}
    </Panel>
  )
}
