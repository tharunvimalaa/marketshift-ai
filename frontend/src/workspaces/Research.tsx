import type { Data, Layout } from 'plotly.js'
import { useMemo, useState } from 'react'
import { Bars, Intervals, TrainingCurves, type IntervalRow } from '../components/Charts'
import { Plot } from '../components/Plot'
import { KeyValues, Load, Notice, Panel, Segmented, Select, Stat, Stats, Tabs, Tag } from '../components/ui'
import { url, useApi } from '../lib/api'
import { bytes, compact, int, isoShort, micros, modelInline, modelName, num, pct, seconds, sig, signed, splitName, targetName, words } from '../lib/format'
import { useCtx, useModels } from '../lib/session'
import { useStore } from '../lib/store'
import { C, CAT, familyColor, OTHER } from '../lib/theme'
import type { BoardRow, Evaluation, Experiment, ExperimentDetail, Mode, SplitEval } from '../lib/types'

type DS = 'hf' | 'hourly'
type Tab = 'board' | 'errors' | 'model' | 'compare' | 'studies'
const rel = (x: number) => signed(100 * x, (v) => `${num(v, 1)}%`)

export default function Research() {
  const { mode } = useCtx()
  const src: Mode = mode === 'live' ? 'historical' : mode
  const [ds, setDs] = useState<DS>('hf')
  const [tab, setTab] = useState<Tab>('board')
  const ev = useApi<Evaluation>(url(`/evaluation/${ds}`, { mode: src }), { cache: true })
  const [split, setSplit] = useState('test')
  const splits = Object.keys(ev.data?.splits ?? {})
  const cur = splits.includes(split) ? split : (splits[0] ?? '')
  const needsSplit = tab === 'board' || tab === 'errors'
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <Segmented<DS> label="Dataset" value={ds} onChange={setDs} options={[{ value: 'hf', label: 'Order book, 30 s ahead' }, { value: 'hourly', label: 'Multi-venue, 1 h ahead' }]} />
        {needsSplit && splits.length > 0 && <Select label="Period" value={cur} onChange={setSplit} options={splits.map((s) => ({ value: s, label: splitName(s) }))} />}
        <span className="text-mute">The two datasets have separate protocols and their metrics are never pooled.</span>
      </div>
      <Tabs<Tab> label="Research views" value={tab} onChange={setTab} tabs={[{ value: 'board', label: 'Leaderboard' }, { value: 'errors', label: 'Error analysis' }, { value: 'model', label: 'Model detail' }, { value: 'compare', label: 'Compare experiments' }, { value: 'studies', label: 'Transfer and ablations' }]} />
      {tab === 'board' && (ev.data?.splits[cur] ? <Board ev={ev.data} s={ev.data.splits[cur]} split={cur} mode={src} /> : <Panel title="Leaderboard" badge={src}><Load r={ev}>{() => <Notice kind="empty" title="No evaluated periods" />}</Load></Panel>)}
      {tab === 'errors' && (ev.data ? <Errors ev={ev.data} split={cur} mode={src} /> : <Panel title="Actual and predicted cost" badge={src}><Load r={ev}>{() => null}</Load></Panel>)}
      {tab === 'model' && <ModelDetail key={ds} ds={ds} mode={src} />}
      {tab === 'compare' && <Compare key={ds} ds={ds} mode={src} />}
      {tab === 'studies' && <Studies ds={ds} mode={src} ev={ev.data} />}
    </div>
  )
}

const METRICS = [['pinball', 'Pinball, bps'], ['mae', 'MAE, bps'], ['rmse', 'RMSE, bps'], ['corr', 'Correlation'], ['coverage', 'Interval coverage'], ['width', 'Width, bps']] as const
type MetricKey = (typeof METRICS)[number][0]

function Board({ ev, s, split, mode }: { ev: Evaluation; s: SplitEval; split: string; mode: Mode }) {
  const [sort, setSort] = useState<MetricKey>('pinball')
  const rows = useMemo(() => [...s.leaderboard].sort((a, b) => {
    const v = (r: BoardRow) => { const x = r[sort]; return x === null ? Infinity : sort === 'corr' ? -x : sort === 'coverage' ? Math.abs(x - 0.9) : x }
    return v(a) - v(b)
  }), [s, sort])
  const fam = useMemo(() => Object.entries(s.families).sort((a, b) => a[1].mean - b[1].mean), [s])
  const famPlot = useMemo(() => {
    const y = fam.map(([f]) => modelName(f))
    const data: Data[] = [
      { type: 'scatter', mode: 'markers', name: 'Family mean, whisker = 1 sd over seeds', y, x: fam.map(([, v]) => v.mean), marker: { size: 10, color: fam.map(([f]) => familyColor(f)) }, error_x: { type: 'data', array: fam.map(([, v]) => v.sd), color: '#a9b8c6', thickness: 1.5, width: 5 },
        customdata: fam.map(([f, v]) => `${modelName(f)}: ${sig(v.mean, 4)} bps${v.seeds > 1 ? `, sd ${sig(v.sd)} over ${v.seeds} seeds` : ', single run'}`), hovertemplate: '%{customdata}<extra></extra>' },
      { type: 'scatter', mode: 'markers', name: 'Individual seeds', y: s.leaderboard.filter((r) => (s.families[r.family]?.seeds ?? 1) > 1).map((r) => modelName(r.family)), x: s.leaderboard.filter((r) => (s.families[r.family]?.seeds ?? 1) > 1).map((r) => r.pinball), marker: { size: 6, symbol: 'line-ns-open', color: '#a9b8c6' }, hoverinfo: 'skip' },
    ]
    const layout: Partial<Layout> = { showlegend: false, margin: { l: 10, r: 14, t: 8, b: 40 }, xaxis: { title: { text: 'Pinball loss, bps (lower is better)' } }, yaxis: { autorange: 'reversed', type: 'category', tickfont: { color: '#dfe7ee', size: 12 } } }
    return { data, layout }
  }, [fam, s])
  const pairs = useMemo<IntervalRow[]>(() => Object.entries(s.pairs).map(([k, b]) => { const other = k.split(' vs ')[1] ?? k; return { label: modelName(other), mid: 100 * b.rel, lo: 100 * b.rel_lo, hi: 100 * b.rel_hi, color: familyColor(other), note: `${b.blocks} blocks` } }), [s])
  const versus = useMemo<IntervalRow[]>(() => s.leaderboard.flatMap((r) => (r.vs_best_statistical ? [{ label: modelName(r.model), mid: 100 * r.vs_best_statistical.rel, lo: 100 * r.vs_best_statistical.rel_lo, hi: 100 * r.vs_best_statistical.rel_hi, color: familyColor(r.family), note: `${r.vs_best_statistical.blocks} blocks` }] : [])), [s])
  const pc = (x: number) => `${num(x, 1)}%`
  return (
    <div className="grid min-w-0 gap-3 xl:grid-cols-2">
      <Panel title="Experiment leaderboard" badge={mode} className="xl:col-span-2" note={`${int(s.n)} decisions, ${s.days.length} ${s.days[0]?.length === 4 ? 'year' : 'day'}${s.days.length === 1 ? '' : 's'}. Primary metric: pinball loss, equal weight per asset, size and side.`} flush
        actions={<Select label="Sort by" value={sort} onChange={(v) => setSort(v as MetricKey)} options={METRICS.map(([k, l]) => ({ value: k, label: k === 'coverage' ? 'Coverage closest to 90%' : l }))} />}>
        <div className="overflow-x-auto"><table className="tbl"><thead><tr><th>Model</th>{METRICS.map(([k, l]) => <th key={k} className="num" aria-sort={k === sort ? 'ascending' : undefined}>{l}</th>)}<th className="num">Against {modelInline(ev.best_statistical)}, 95% interval</th><th className="num">Against persistence</th></tr></thead>
          <tbody>{rows.map((r) => (
            <tr key={r.model}>
              <td><span className="flex items-center gap-1.5"><span aria-hidden className="size-2 rounded-full" style={{ background: familyColor(r.family) }} />{modelName(r.model)}{r.model === ev.deployed && <Tag tone="info">Deployed</Tag>}{r.model === ev.best_statistical && <Tag>Best statistical</Tag>}</span></td>
              {METRICS.map(([k]) => <td key={k} className={`num ${k === sort ? 'text-ink' : 'text-soft'}`}>{k === 'coverage' ? pct(r[k]) : k === 'corr' ? num(r[k], 3) : sig(r[k], 4)}</td>)}
              <td className="num">{r.vs_best_statistical ? `${rel(r.vs_best_statistical.rel)} [${rel(r.vs_best_statistical.rel_lo)}, ${rel(r.vs_best_statistical.rel_hi)}]` : 'reference'}</td>
              <td className="num">{r.vs_persistence ? rel(r.vs_persistence.rel) : 'reference'}</td>
            </tr>
          ))}</tbody></table></div>
      </Panel>
      <Panel title="Model families" badge={mode} note="Mean over seeds, whisker is 1 sd" table={{ name: `families-${ev.dataset}-${split}`, columns: ['family', 'mean_pinball_bps', 'sd', 'seeds'], rows: fam.map(([f, v]) => [f, v.mean, v.sd, v.seeds]) }}>
        <Plot data={famPlot.data} layout={famPlot.layout} label="Pinball loss by model family" minHeight={Math.max(220, 60 + fam.length * 28)} />
      </Panel>
      <Panel title={`Change against ${modelInline(ev.best_statistical)}`} badge={mode} note="Paired block bootstrap, 95%. Left of zero is better." table={{ name: `vs-statistical-${ev.dataset}-${split}`, columns: ['model', 'change_pct', 'lo', 'hi'], rows: versus.map((r) => [r.label, r.mid, r.lo, r.hi]) }}>
        <Intervals rows={versus} unit="Change in pinball loss, %" zero="no difference" format={pc} label="Relative change against best statistical baseline with intervals" />
      </Panel>
      <Panel title="Deployed model against other candidates" badge={mode} note="Negative favours the deployed model">
        {pairs.length ? <Intervals rows={pairs} unit={`Change in pinball loss of ${modelName(ev.deployed)}, %`} zero="no difference" format={pc} label="Deployed model against candidates" /> : <Notice kind="empty" title="No other candidates" />}
      </Panel>
      <Panel title={s.days[0]?.length === 4 ? 'Primary metric by year' : 'Primary metric by day'} badge={mode} note="Pinball, bps" flush><ByDay s={s} /></Panel>
    </div>
  )
}

function ByDay({ s }: { s: SplitEval }) {
  if (!s.leaderboard.some((r) => r.by_day)) return <Notice kind="empty" title="Daily results are not recorded for this dataset" />
  return (
    <div className="overflow-auto"><table className="tbl"><thead><tr><th>Model</th>{s.days.map((d) => <th key={d} className="num">{d}</th>)}</tr></thead>
      <tbody>{s.leaderboard.map((r) => <tr key={r.model}><td>{modelName(r.model)}</td>{s.days.map((d) => { const best = Math.min(...s.leaderboard.map((x) => x.by_day?.[d] ?? Infinity)); const v = r.by_day?.[d]; return <td key={d} className={`num ${v === best ? 'font-semibold text-ink' : 'text-soft'}`}>{sig(v, 4)}</td> })}</tr>)}</tbody></table>
      <p className="px-3 py-2 text-xs text-mute">Bold marks the lowest loss of each day.</p></div>
  )
}

function Errors({ ev, split, mode }: { ev: Evaluation; split: string; mode: Mode }) {
  const board = ev.splits[split]?.leaderboard ?? []
  const [pick, setPick] = useState('')
  const row = board.find((r) => r.model === pick) ?? board.find((r) => r.model === ev.deployed) ?? board[0]
  const sc = ev.scatter?.[split], rs = ev.residuals?.[split]
  const target = sc?.[0]?.target
  const scatter = useMemo(() => {
    const pts = (sc ?? []).filter((p) => p.y > 0 && p.p > 0)
    const assets = [...new Set(pts.map((p) => p.asset))]
    const data: Data[] = assets.map((a, i) => { const q = pts.filter((p) => p.asset === a); return { type: 'scatter', mode: 'markers', name: a, x: q.map((p) => p.p), y: q.map((p) => p.y), marker: { size: 6, opacity: 0.45, color: CAT[i] ?? OTHER, symbol: (['circle', 'diamond', 'square'] as const)[i % 3] }, hovertemplate: `${a}<br>forecast %{x:.3g} bps<br>actual %{y:.3g} bps<extra></extra>` } as Data })
    const all = pts.flatMap((p) => [p.y, p.p])
    const [lo, hi] = [Math.min(...all), Math.max(...all)]
    const layout: Partial<Layout> = { xaxis: { type: 'log', title: { text: 'Median forecast, bps (log scale)' } }, yaxis: { type: 'log', title: { text: 'Actual cost at t + horizon, bps (log)' } }, shapes: [{ type: 'line', x0: lo, y0: lo, x1: hi, y1: hi, line: { color: '#a9b8c6', dash: 'dash', width: 1.5 } }] }
    return { data, layout, n: pts.length }
  }, [sc])
  const resid = useMemo(() => {
    const e = rs?.edges ?? [], c = rs?.counts ?? []
    const total = c.reduce((a, b) => a + b, 0)
    const data: Data[] = [{ type: 'bar', x: c.map((_, i) => ((e[i] ?? 0) + (e[i + 1] ?? 0)) / 2), y: c.map((v) => (total ? v / total : 0)), customdata: c, width: (e[1] ?? 0) - (e[0] ?? 0), marker: { color: C.cyan, line: { color: '#0f1722', width: 1 } }, hovertemplate: '%{x:.2f}: %{customdata:,} forecasts (%{y:.1%})<extra></extra>' }]
    const layout: Partial<Layout> = { bargap: 0, xaxis: { title: { text: 'log(actual / median forecast)' } }, yaxis: { title: { text: 'Share of forecasts' }, tickformat: '.0%' }, shapes: [{ type: 'line', x0: 0, x1: 0, yref: 'paper', y0: 0, y1: 1, line: { color: '#a9b8c6', dash: 'dash', width: 1.5 } }] }
    return { data, layout, total }
  }, [rs])
  return (
    <div className="grid min-w-0 gap-3 xl:grid-cols-2">
      <Panel title="Actual and predicted cost" badge={mode} height={380} note={`${modelName(ev.deployed)}${target ? `, ${targetName(target)}` : ''}. Dashed line: perfect forecast.`} table={sc ? { name: `scatter-${ev.dataset}-${split}`, columns: ['asset', 'target', 'forecast_bps', 'actual_bps'], rows: sc.map((p) => [p.asset, p.target, p.p, p.y]) } : null}>
        {scatter.n ? <Plot data={scatter.data} layout={scatter.layout} label="Scatter of actual against predicted cost" /> : <Notice kind="empty" title="No fillable outcomes to plot">The order size used for this plot could not be filled from visible depth in this period.</Notice>}
      </Panel>
      <Panel title="Residual distribution" badge={mode} height={380} note={`${modelName(ev.deployed)}, all sizes and sides`} table={rs ? { name: `residuals-${ev.dataset}-${split}`, columns: ['from', 'to', 'count'], rows: rs.counts.map((c, i) => [rs.edges[i], rs.edges[i + 1], c]) } : null}>
        {resid.total ? <Plot data={resid.data} layout={resid.layout} label="Histogram of log residuals" /> : <Notice kind="empty" title="No residuals fall in the plotted range" />}
      </Panel>
      <Panel title="Results by asset, side and size" badge={mode} className="xl:col-span-2" flush actions={<Select label="Model" value={row?.model ?? ''} onChange={setPick} options={board.map((r) => ({ value: r.model, label: modelName(r.model) }))} />}>
        {row ? <div className="overflow-auto"><table className="tbl"><thead><tr><th>Asset</th><th>Order</th><th className="num">Outcomes</th>{METRICS.map(([k, l]) => <th key={k} className="num">{l}</th>)}<th className="num">Bias, bps</th><th className="num">Not fillable</th></tr></thead>
          <tbody>{Object.entries(row.cells).map(([k, c]) => { const [a, t] = k.split('|') as [string, string]; return <tr key={k}><td>{a}</td><td>{targetName(t)}</td><td className="num">{int(c.n)}</td>{METRICS.map(([m]) => <td key={m} className="num">{m === 'coverage' ? pct(c[m]) : m === 'corr' ? num(c[m], 3) : sig(c[m])}</td>)}<td className="num">{signed(c.bias)}</td><td className="num">{pct(ev.splits[split]?.unfillable[t])}</td></tr> })}</tbody></table>
          <p className="px-3 py-2 text-xs text-mute">Not fillable is the share of outcomes, over all assets, where visible depth could not fill the order. Those outcomes are excluded from the metrics.</p></div> : <Notice kind="empty" title="No results" />}
      </Panel>
    </div>
  )
}

const useExperiments = (mode: Mode) => useApi<{ experiments: Experiment[] }>(url('/experiments', { mode }), { cache: true })

function ModelDetail({ ds, mode }: { ds: DS; mode: Mode }) {
  const models = useModels(mode)
  const chosen = useStore((s) => s.model[mode])
  const setModel = useStore((s) => s.setModel)
  const ex = useExperiments(mode)
  const [local, setLocal] = useState('')
  const list = (ex.data?.experiments ?? []).filter((e) => e.dataset === ds && e.model && (e.kind === 'baseline' || e.kind === 'neural'))
  const released = models.data?.models ?? []
  const wanted = local || (ds === 'hf' ? (released.some((m) => m.name === chosen) ? chosen : models.data?.deployed) : '')
  const cur = list.find((e) => e.model === wanted) ?? [...list].sort((a, b) => (a.val?.pinball ?? 9e9) - (b.val?.pinball ?? 9e9))[0]
  const det = useApi<ExperimentDetail>(cur ? url(`/experiments/${cur.id}`, { mode }) : null, { cache: true })
  const m = ds === 'hf' ? released.find((x) => x.name === cur?.model) : undefined
  const pick = (v: string) => { if (ds === 'hf' && released.some((x) => x.name === v)) { setLocal(''); setModel(v) } else setLocal(v) }
  if (!ex.data) return <Panel title="Model detail" badge={mode}><Load r={ex}>{() => null}</Load></Panel>
  if (!cur) return <Panel title="Model detail" badge={mode}><Notice kind="empty" title="No trained models are registered for this dataset">{ds === 'hourly' && mode === 'synthetic' ? 'The synthetic pipeline covers only the order-book dataset.' : <>Run <code className="font-mono text-ink">scripts/train_baselines.py</code> and <code className="font-mono text-ink">scripts/train_models.py</code>.</>}</Notice></Panel>
  return (
    <div className="grid min-w-0 gap-3 xl:grid-cols-2">
      <Panel title="Model summary" badge={mode} className="xl:col-span-2" actions={<Select label="Registered model" value={cur.model ?? ''} onChange={pick} options={list.map((e) => ({ value: e.model ?? '', label: modelName(e.model) + (ds === 'hf' && e.model === models.data?.deployed ? ' (deployed)' : '') }))} />}>
        <Load r={det}>{(d) => (
          <div className="grid gap-4 lg:grid-cols-[1.2fr_1fr_1fr]">
            <Stats className="grid-cols-2 content-start sm:grid-cols-3">
              <Stat label="Validation pinball" value={`${sig(d.val?.pinball, 4)} bps`} /><Stat label="Validation MAE" value={`${sig(d.val?.mae, 4)} bps`} /><Stat label="Validation coverage" value={pct(d.val?.coverage)} />
              <Stat label={d.model === 'lightgbm' ? 'Trees' : 'Parameters'} value={d.params === null || d.params === undefined ? 'n/a' : int(d.params)} /><Stat label="Training time" value={seconds(d.train_seconds)} /><Stat label="Training decisions" value={int(d.n_train)} />
              {m && <><Stat label="Native p50" value={micros(m.p50_us)} sub="at model selection" /><Stat label="ONNX size" value={bytes(m.size_bytes)} /><Stat label="Parity, max rel. error" value={m.parity ? m.parity.max_rel_err_cpp.toExponential(1) : 'n/a'} sub={m.parity ? (m.parity.passed ? `passed, limit ${m.parity.tolerance_rel}` : 'failed') : undefined} /></>}
            </Stats>
            <KeyValues rows={[['Architecture', d.arch ? `${modelName(d.arch)}, ${d.hp && Object.keys(d.hp).length ? Object.entries(d.hp).map(([k, v]) => `${k} ${typeof v === 'number' ? sig(v) : String(v)}`).join(', ') : 'default size'}` : modelName(d.model)],
              ['Input', d.context ? `${d.context} time steps` : null], ['Horizon', d.horizon ? (ds === 'hf' ? `${d.horizon} s` : `${d.horizon} h`) : null], ['Output', 'Quantiles 5%, 50%, 95% per side and size'], ['Checkpoint', d.checkpoint ? <code className="font-mono text-xs">{d.checkpoint}</code> : 'n/a'], ['Device', d.device ?? 'CPU']]} />
            <KeyValues rows={[['Created', isoShort(d.created)], ['Code', d.code], ['Config hash', d.config_hash], ['Data hash', d.data_manifest_hash], ['Hardware', d.hardware], ['Libraries', d.versions ? Object.entries(d.versions).map(([k, v]) => `${k} ${v}`).join(', ') : null]]} />
          </div>
        )}</Load>
        {ds === 'hf' && models.data && <p className="mt-3 border-t border-line pt-2 text-xs text-mute">Deployment rule: {models.data.rule}. Frozen {isoShort(models.data.frozen_at)} UTC. Stored forecasts exist only for the deployed model.</p>}
        {ds === 'hf' && models.error && <p className="mt-3 border-t border-line pt-2 text-gold">No model has been released yet: {models.error.message}</p>}
      </Panel>
      <Panel title="Training and validation curves" badge={mode} height={300}><Load r={det}>{(d) => (d.history?.length ? <TrainingCurves runs={[{ name: d.model ?? d.id, history: d.history }]} /> : <Notice kind="empty" title="No epochs">{modelName(d.model)} is not trained by gradient descent over epochs, so there is no curve.</Notice>)}</Load></Panel>
      <Panel title="Hyperparameter search" badge={mode} height={300}><Load r={det}>{(d) => <Tuning d={d} />}</Load></Panel>
      <Panel title="Feature importance" badge={mode} className="xl:col-span-2"><Load r={det}>{(d) => (d.importance?.length ? <Importance rows={d.importance} /> : <Notice kind="empty" title="Not recorded for this model">Gain-based importance exists for LightGBM only.</Notice>)}</Load></Panel>
    </div>
  )
}

function Importance({ rows }: { rows: { feature: string; gain: number }[] }) {
  const r = useMemo(() => rows.slice(0, 15).map((x) => ({ name: x.feature, value: 100 * x.gain })), [rows])
  return <Bars rows={r} unit="Share of total split gain, %" label="Feature importance by split gain" />
}

function Tuning({ d }: { d: ExperimentDetail }) {
  const trials = useMemo(() => {
    const t = d.tuning
    if (!t) return []
    return Array.isArray(t) ? t.map((x) => ({ n: x.number + 1, value: x.value, params: x.params })) : Object.entries(t).map(([k, v], i) => ({ n: i + 1, value: v, params: { value: Number(k) } as Record<string, unknown> }))
  }, [d])
  if (!trials.length) return <Notice kind="empty" title="No search was run for this model">It uses the default configuration.</Notice>
  const best = Math.min(...trials.map((t) => t.value))
  const keys = Object.keys(trials[0]?.params ?? {})
  return (
    <div className="overflow-auto"><table className="tbl"><thead><tr><th>Trial</th><th className="num">Validation pinball, bps</th>{keys.map((k) => <th key={k} className="num">{words(k)}</th>)}</tr></thead>
      <tbody>{[...trials].sort((a, b) => a.value - b.value).map((t) => <tr key={t.n}><td>{t.n}{t.value === best && <span className="ml-2"><Tag tone="info">Chosen</Tag></span>}</td><td className="num">{sig(t.value, 5)}</td>{keys.map((k) => { const v = t.params[k]; return <td key={k} className="num">{typeof v === 'number' ? sig(v) : String(v)}</td> })}</tr>)}</tbody></table></div>
  )
}

function Compare({ ds, mode }: { ds: DS; mode: Mode }) {
  const ex = useExperiments(mode)
  const list = useMemo(() => (ex.data?.experiments ?? []).filter((e) => e.dataset === ds && e.val), [ex.data, ds])
  const [sel, setSel] = useState<string[] | null>(null)
  // Start with the two best runs and the best neural run, so that the curves panel has something to show.
  const ranked = [...list].sort((a, b) => (a.val?.pinball ?? 9e9) - (b.val?.pinball ?? 9e9))
  const picked = sel ?? [...new Set([...ranked.slice(0, 2), ...ranked.filter((e) => e.kind === 'neural').slice(0, 1)].map((e) => e.id))]
  const rows = list.filter((e) => picked.includes(e.id))
  const bars = useMemo(() => rows.map((e) => ({ name: modelName(e.model), value: e.val?.pinball ?? 0 })), [rows])
  return (
    <Load r={ex} empty={() => list.length === 0 && 'No experiments with validation results for this dataset'}>{() => (
      <div className="grid min-w-0 gap-3 lg:grid-cols-[260px_minmax(0,1fr)]">
        <Panel title="Experiments" note={`${rows.length} selected`} flush>
          <ul className="max-h-[560px] overflow-auto p-2" aria-label="Experiments to compare">{list.map((e) => (
            <li key={e.id}><label className="flex cursor-pointer items-center gap-2 rounded px-1.5 py-1 hover:bg-raised"><input type="checkbox" className="accent-[#0ea5b7]" checked={picked.includes(e.id)} disabled={!picked.includes(e.id) && picked.length >= 6} onChange={(x) => setSel(x.target.checked ? [...picked, e.id] : picked.filter((i) => i !== e.id))} /><span className="min-w-0 flex-1 truncate">{modelName(e.model)}</span><span className="text-xs text-mute">{sig(e.val?.pinball)}</span></label></li>
          ))}</ul>
          <p className="border-t border-line px-3 py-2 text-xs text-mute">Validation pinball, bps. Up to 6 at a time.</p>
        </Panel>
        {rows.length === 0 ? <Notice kind="empty" title="Select at least one experiment" /> : (
          <div className="flex min-w-0 flex-col gap-3">
            <Panel title="Validation results" badge={mode} flush><div className="overflow-auto"><table className="tbl"><thead><tr><th>Metric</th>{rows.map((e) => <th key={e.id} className="num">{modelName(e.model)}</th>)}</tr></thead>
              <tbody>
                {METRICS.map(([k, l]) => <tr key={k}><td className="text-soft">{l}</td>{rows.map((e) => <td key={e.id} className="num">{k === 'coverage' ? pct(e.val?.[k]) : k === 'corr' ? num(e.val?.[k], 3) : sig(e.val?.[k], 4)}</td>)}</tr>)}
                <tr><td className="text-soft">Training time</td>{rows.map((e) => <td key={e.id} className="num">{seconds(e.train_seconds)}</td>)}</tr>
                <tr><td className="text-soft">Parameters or trees</td>{rows.map((e) => <td key={e.id} className="num">{e.params === null ? 'n/a' : compact(e.params)}</td>)}</tr>
                <tr><td className="text-soft">Seed</td>{rows.map((e) => <td key={e.id} className="num">{e.seed ?? 'n/a'}</td>)}</tr>
                <tr><td className="text-soft">Code version</td>{rows.map((e) => <td key={e.id} className="num">{e.code}</td>)}</tr>
              </tbody></table></div></Panel>
            <Panel title="Validation pinball" badge={mode}><Bars rows={bars} unit="Pinball loss, bps (lower is better)" label="Validation pinball of selected experiments" /></Panel>
            <Panel title="Training curves of selected experiments" badge={mode}><Curves ids={rows.map((r) => r.id)} mode={mode} /></Panel>
          </div>
        )}
      </div>
    )}</Load>
  )
}

/** One request per selected experiment; hooks need a fixed count, so six slots are always declared. */
function Curves({ ids, mode }: { ids: string[]; mode: Mode }) {
  const p = (i: number) => (ids[i] ? url(`/experiments/${ids[i]}`, { mode }) : null)
  const o = { cache: true }
  const r = [useApi<ExperimentDetail>(p(0), o), useApi<ExperimentDetail>(p(1), o), useApi<ExperimentDetail>(p(2), o), useApi<ExperimentDetail>(p(3), o), useApi<ExperimentDetail>(p(4), o), useApi<ExperimentDetail>(p(5), o)]
  const runs = r.flatMap((x) => (x.data?.history?.length ? [{ name: x.data.model ?? x.data.id, history: x.data.history }] : []))
  return runs.length ? <TrainingCurves runs={runs} /> : <Notice kind="empty" title="None of the selected experiments has epochs">Select a TCN, Transformer or LSTM run to see curves.</Notice>
}

interface FewRow { variant: string; hours: number; pinball: number; mae: number; coverage: number; sd: number }

function Studies({ ds, mode, ev }: { ds: DS; mode: Mode; ev: Evaluation | null }) {
  const ex = useExperiments(mode)
  const all = ex.data?.experiments ?? []
  const pre = all.find((e) => e.kind === 'pretraining' && e.dataset === ds)
  const ab = all.filter((e) => e.kind === 'ablation' && e.dataset === ds)
  const base = all.filter((e) => e.kind === 'neural' && e.dataset === ds)
  const res = ev?.splits.reserved_test, tst = ev?.splits.test
  const det = useApi<ExperimentDetail>(pre ? url(`/experiments/${pre.id}`, { mode }) : null, { cache: true })
  const fs = all.find((e) => e.kind === 'transfer' && e.dataset === ds)
  const few = useApi<ExperimentDetail>(fs ? url(`/experiments/${fs.id}`, { mode }) : null, { cache: true })
  return (
    <div className="grid min-w-0 gap-3 xl:grid-cols-2">
      <Panel title="Cross-asset generalisation" badge={mode} className="xl:col-span-2" note="The reserved asset was never used for training, tuning, scaling or thresholds" flush>
        {res && tst ? <div className="overflow-auto"><table className="tbl"><thead><tr><th>Model</th><th className="num">Test pinball, bps</th><th className="num">Reserved asset pinball, bps</th><th className="num">Reserved, against {modelInline(ev.best_statistical)}</th><th className="num">Test coverage</th><th className="num">Reserved coverage</th></tr></thead>
          <tbody>{res.leaderboard.map((r) => { const t = tst.leaderboard.find((x) => x.model === r.model); return <tr key={r.model}><td>{modelName(r.model)}{r.model === ev.deployed && <span className="ml-2"><Tag tone="info">Deployed</Tag></span>}</td><td className="num">{sig(t?.pinball, 4)}</td><td className="num">{sig(r.pinball, 4)}</td><td className="num">{r.vs_best_statistical ? `${rel(r.vs_best_statistical.rel)} [${rel(r.vs_best_statistical.rel_lo)}, ${rel(r.vs_best_statistical.rel_hi)}]` : 'reference'}</td><td className="num">{pct(t?.coverage)}</td><td className="num">{pct(r.coverage)}</td></tr> })}</tbody></table>
          <p className="px-3 py-2 text-xs text-mute">Loss levels differ between assets because their liquidity differs. Compare models within a column. {int(res.n)} reserved decisions, {res.days.join(', ')}.</p></div>
          : <Notice kind="missing" title="No reserved-asset evaluation yet">Produced by <code className="font-mono text-ink">scripts/evaluate.py</code> for this dataset.</Notice>}
      </Panel>
      {fs && <Panel title="Few-shot adaptation to the reserved asset" badge={mode} className="xl:col-span-2" note="Labels from the first hours of 2026-01-01; tested on the rest of that day" flush>
        <Load r={few}>{(d) => <div className="overflow-auto"><table className="tbl"><thead><tr><th>Variant</th><th className="num">Labelled hours</th><th className="num">Pinball, bps</th><th className="num">sd over seeds</th><th className="num">MAE, bps</th><th className="num">Coverage</th></tr></thead>
          <tbody>{((d.rows ?? []) as unknown as FewRow[]).map((r) => <tr key={`${r.variant}${r.hours}`}><td>{r.variant}</td><td className="num">{r.hours}</td><td className="num">{sig(r.pinball, 4)}</td><td className="num">{r.hours ? sig(r.sd) : 'n/a'}</td><td className="num">{sig(r.mae, 4)}</td><td className="num">{pct(r.coverage)}</td></tr>)}</tbody></table></div>}</Load>
      </Panel>}
      <Panel title="Self-supervised pretraining and low-data learning" badge={mode} {...(pre ? { height: 380 } : {})} note="Validation data" table={det.data?.rows ? { name: 'pretraining', columns: ['objective', 'mode', 'fraction', 'labels', 'seed', 'val_pinball_bps', 'val_mae_bps'], rows: det.data.rows.map((r) => [r.objective, r.mode, r.fraction, r.n_labels, r.seed, r.val_pinball, r.val_mae]) } : null}>
        {!pre ? <Load r={ex}>{() => <Notice kind="missing" title="No pretraining study recorded">Produced by <code className="font-mono text-ink">scripts/pretrain.py</code>.</Notice>}</Load> : <Load r={det} empty={(d) => !d.rows?.length && 'The study has no rows'}>{(d) => <LowData rows={d.rows ?? []} />}</Load>}
      </Panel>
      <Panel title="Feature ablations" badge={mode} note="Validation pinball, bps">
        <Load r={ex}>{() => (ab.length ? <Ablations ab={ab} base={base} /> : <Notice kind="missing" title="No ablation runs recorded">Produced by <code className="font-mono text-ink">scripts/train_models.py --drop-group … --tag …</code></Notice>)}</Load>
      </Panel>
    </div>
  )
}

const OBJ: Record<string, { label: string; color: string }> = { none: { label: 'Random initialisation', color: OTHER }, mask: { label: 'Masked reconstruction', color: C.cyan }, activity: { label: 'Activity prediction', color: C.gold }, joint: { label: 'Joint objective', color: C.violet } }
function LowData({ rows }: { rows: NonNullable<ExperimentDetail['rows']> }) {
  const { data, layout } = useMemo(() => {
    const keys = [...new Set(rows.map((r) => `${r.objective}|${r.mode}`))]
    const d: Data[] = keys.map((k) => {
      const [o, m] = k.split('|') as [string, string]
      const sub = rows.filter((r) => r.objective === o && r.mode === m)
      const fr = [...new Set(sub.map((r) => r.fraction))].sort((a, b) => a - b)
      const st = fr.map((f) => { const v = sub.filter((r) => r.fraction === f).map((r) => r.val_pinball); const mean = v.reduce((a, b) => a + b, 0) / v.length; return { mean, sd: v.length > 1 ? Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / (v.length - 1)) : 0, n: v.length } })
      const name = `${OBJ[o]?.label ?? o}${m === 'frozen' ? ', frozen encoder' : ''}`
      return { type: 'scatter', mode: 'lines+markers', name, x: fr.map((f) => 100 * f), y: st.map((s) => s.mean), error_y: { type: 'data', array: st.map((s) => s.sd), thickness: 1, width: 3, color: '#75879a' }, line: { width: 2, color: OBJ[o]?.color ?? OTHER, dash: m === 'frozen' ? 'dot' : 'solid' }, marker: { size: 7 }, hovertemplate: `${name}<br>%{x:.3g}% of labels: %{y:.4g} bps<extra></extra>` }
    })
    const l: Partial<Layout> = { xaxis: { type: 'log', title: { text: 'Labelled training data used, % (log scale)' }, tickvals: [1, 5, 10, 25, 50, 100] }, yaxis: { title: { text: 'Validation pinball, bps (mean, 1 sd)' } } }
    return { data: d, layout: l }
  }, [rows])
  return <Plot data={data} layout={layout} label="Validation loss by fraction of labelled data and pretraining objective" />
}

function Ablations({ ab, base }: { ab: Experiment[]; base: Experiment[] }) {
  const groups = [...new Set(ab.map((e) => e.family ?? e.model ?? e.id))]
  const stat = (xs: Experiment[]) => { const v = xs.flatMap((e) => (typeof e.val?.pinball === 'number' ? [e.val.pinball] : [])); const m = v.reduce((a, b) => a + b, 0) / v.length; return { m, sd: v.length > 1 ? Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / (v.length - 1)) : null, n: v.length } }
  return (
    <div className="overflow-auto"><table className="tbl"><thead><tr><th>Variant</th><th className="num">Mean</th><th className="num">sd</th><th className="num">Seeds</th><th className="num">Change against all features</th></tr></thead>
      <tbody>{groups.map((g) => {
        const s = stat(ab.filter((e) => (e.family ?? e.model ?? e.id) === g))
        const ref = [...new Set(base.map((e) => e.family ?? ''))].filter((f) => f && g.startsWith(f)).sort((a, b) => b.length - a.length)[0]
        // Prefer the control run trained with the same seeds and epochs as the ablations.
        const ctl = ab.filter((e) => e.family === `${ref}-abl_control`)
        const b = ctl.length ? stat(ctl) : ref ? stat(base.filter((e) => e.family === ref)) : null
        const isCtl = g === `${ref}-abl_control`
        return <tr key={g}><td>{g.includes('-abl_') ? `${modelName(ref ?? '')}, ${isCtl ? 'all features (control)' : `without ${g.split('-abl_')[1]?.replaceAll('_', ' ')}`}` : modelName(g)}</td><td className="num">{sig(s.m, 4)}</td><td className="num">{s.sd === null ? 'n/a' : sig(s.sd)}</td><td className="num">{s.n}</td><td className="num">{isCtl ? 'reference' : b?.n ? rel(s.m / b.m - 1) : 'n/a'}</td></tr>
      })}</tbody></table></div>
  )
}
