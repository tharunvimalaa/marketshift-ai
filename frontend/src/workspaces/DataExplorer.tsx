import type { Data, Layout } from 'plotly.js'
import { useMemo, useState } from 'react'
import { Regime } from '../components/Cost'
import { Plot } from '../components/Plot'
import { ExportButtons, KeyValues, Load, Notice, Panel, Select, Stat, Stats, Tabs, Tag } from '../components/ui'
import { url, useApi } from '../lib/api'
import type { Cell } from '../lib/export'
import { bps, bytes, clockTime, dateTime, int, isoShort, num, pct, price, sig, signed, splitName, targetName, words, sessionIso, sessionLabel } from '../lib/format'
import { effectiveClock, useBounds, useCtx, type Ctx } from '../lib/session'
import { useStore } from '../lib/store'
import { useThrottled } from '../lib/stream'
import { C, INK } from '../lib/theme'
import type { Assets, Book, Columns, Dist, Manifest, Mode, Quality, QualityRow, Snapshot, Trade } from '../lib/types'

type Tab = 'sessions' | 'quality' | 'dist' | 'events' | 'files'
export default function DataExplorer() {
  const ctx = useCtx()
  const [tab, setTab] = useState<Tab>('sessions')
  const mode: Mode = ctx.mode === 'live' ? 'historical' : ctx.mode
  return (
    <div className="flex flex-col gap-3">
      <Tabs<Tab> label="Data views" value={tab} onChange={setTab} tabs={[{ value: 'sessions', label: 'Sessions and splits' }, { value: 'quality', label: 'Quality report' }, { value: 'dist', label: 'Distributions' }, { value: 'events', label: 'Event inspection' }, { value: 'files', label: 'Source files' }]} />
      {tab === 'sessions' && <Sessions mode={mode} />}
      {tab === 'quality' && <QualityView mode={mode} />}
      {tab === 'dist' && (ctx.mode === 'live' ? <NeedSession /> : <Distributions ctx={ctx} mode={mode} />)}
      {tab === 'events' && (ctx.mode === 'live' ? <NeedSession /> : <Events ctx={ctx} mode={mode} />)}
      {tab === 'files' && <Files />}
    </div>
  )
}
const NeedSession = () => <Panel title="Recorded sessions"><Notice kind="empty" title="Choose Replay or Synthetic mode">This view reads a recorded session. Live data is shown in the Market Terminal.</Notice></Panel>

const SPLIT_COLOR: Record<string, string> = { train: C.blue, val: C.gold, calib: C.violet, test: C.cyan, forward: C.green, adapt: C.pink }
const SYMBOL: Record<string, string> = { train: 'square', val: 'diamond', calib: 'cross', test: 'circle', forward: 'star', adapt: 'triangle-up' }

function Sessions({ mode }: { mode: Mode }) {
  const a = useApi<Assets>(url('/assets', { mode }), { cache: true })
  const q = useApi<Quality>(url('/data-quality', { mode }), { cache: true })
  const { data, layout } = useMemo(() => {
    const rows = (a.data?.assets ?? []).flatMap((x) => x.sessions.map((s) => ({ asset: `${x.id}${x.reserved ? ' (reserved)' : ''}`, date: s.date, split: (s.split ?? 'unassigned').replace('reserved_', '') })))
    const splits = [...new Set(rows.map((r) => r.split))]
    const d: Data[] = splits.map((s) => { const v = rows.filter((r) => r.split === s); return { type: 'scatter', mode: 'markers', name: splitName(s === 'unassigned' ? null : s), x: v.map((r) => sessionIso(r.date)), y: v.map((r) => r.asset), marker: { size: 13, color: SPLIT_COLOR[s] ?? '#75879a', symbol: SYMBOL[s] ?? 'circle-open' }, hovertemplate: `%{y}<br>%{x|%Y-%m-%d}<br>${splitName(s === 'unassigned' ? null : s)}<extra></extra>` } as Data })
    const l: Partial<Layout> = { margin: { l: 10, r: 14, t: 8, b: 40 }, xaxis: { type: 'date', title: { text: 'Session date (UTC days)' }, tickformat: '%b %Y' }, yaxis: { type: 'category', autorange: 'reversed', tickfont: { color: INK, size: 12 } } }
    return { data: d, layout: l }
  }, [a.data])
  const split = q.data?.splits.hourly
  return (
    <div className="flex min-w-0 flex-col gap-3">
      <Panel title="Chronological splits" badge={mode} height={280} note="Training precedes validation, calibration and test"><Load r={a} empty={(d) => !d.assets.some((x) => x.sessions.length) && 'No prepared sessions'}>{() => <Plot data={data} layout={layout} label="Sessions by instrument, date and split" />}</Load></Panel>
      <Panel title="Available sessions" badge={mode} flush table={a.data ? { name: `sessions-${mode}`, columns: ['instrument', 'venue', 'date', 'split', 'has_forecast'], rows: a.data.assets.flatMap((x) => x.sessions.map((s): Cell[] => [x.id, x.exchange, s.date, s.split, s.has_forecast])) } : null}>
        <Load r={a}>{(d) => <div className="overflow-auto"><table className="tbl"><thead><tr><th>Instrument</th><th>Venue</th><th className="num">Sessions</th><th>First</th><th>Last</th><th>Role</th><th className="num">With stored forecasts</th></tr></thead>
          <tbody>{d.assets.map((x) => <tr key={x.id}><td>{x.id}</td><td>{words(x.exchange)}</td><td className="num">{x.sessions.length}</td><td>{sessionLabel(x.sessions[0]?.date ?? 'n/a')}</td><td>{sessionLabel(x.sessions.at(-1)?.date ?? 'n/a')}</td><td>{x.reserved ? 'Reserved: transfer test only' : 'Training and evaluation'}</td><td className="num">{x.sessions.filter((s) => s.has_forecast).length}</td></tr>)}</tbody></table></div>}</Load>
      </Panel>
      {split && Object.keys(split).length > 0 && <Panel title="Hourly dataset periods" badge={mode}><KeyValues rows={Object.entries(split).map(([k, v]) => [splitName(k), v.join(' to ')])} /></Panel>}
    </div>
  )
}

const ENGINE = ['events', 'trades', 'dropped', 'crossed_events', 'timestamp_regressions', 'invalid_samples', 'stale_samples', 'window_resets'] as const
function QualityView({ mode }: { mode: Mode }) {
  const q = useApi<Quality>(url('/data-quality', { mode }), { cache: true })
  const [ds, setDs] = useState('hf')
  const [find, setFind] = useState('')
  const reports = q.data?.reports ?? {}
  const cur = reports[ds] ? ds : (Object.keys(reports)[0] ?? '')
  const rows = (reports[cur] ?? []).filter((r) => `${r.session} ${r.split ?? ''}`.toLowerCase().includes(find.toLowerCase()))
  const all: QualityRow[] = reports[cur] ?? []
  const sum = (f: (r: QualityRow) => number) => all.reduce((a, r) => a + f(r), 0)
  const unfill = (r: QualityRow) => { const v = Object.entries(r).filter(([k]) => /^unfillable_frac_h(30|1)_/.test(k)).map(([, x]) => Number(x)); return v.length ? Math.max(...v) : null }
  const missing = (r: QualityRow) => { const v = r.label_state_missing_frac_h30 ?? r.label_state_missing_frac_h1; return typeof v === 'number' ? v : null }
  const spec = { name: `quality-${cur}-${mode}`, columns: ['session', 'split', 'samples', 'valid', 'rejected_lines', ...ENGINE, 'missing_label_share', 'max_unfillable_share'], rows: rows.map((r): Cell[] => [r.session, r.split, r.samples, r.valid, r.rejected_lines, ...ENGINE.map((k) => r.engine?.[k]), missing(r), unfill(r)]) }
  if (!q.data) return <Panel title="Data quality" badge={mode}><Load r={q}>{() => null}</Load></Panel>
  return (
    <div className="flex min-w-0 flex-col gap-3">
      <Panel title="Order book validation" badge={mode} actions={<Select label="Dataset" value={cur} onChange={setDs} options={Object.keys(reports).map((k) => ({ value: k, label: k === 'hf' ? 'Order book, 1 s samples' : 'Multi-venue, hourly' }))} />}>
        <Stats className="grid-cols-2 sm:grid-cols-4 lg:grid-cols-6"><Stat label="Sessions" value={int(all.filter((r) => !r.missing).length)} sub={all.some((r) => r.missing) ? `${all.filter((r) => r.missing).length} more not on disk` : undefined} /><Stat label="Events processed" value={int(sum((r) => r.engine?.events ?? 0))} /><Stat label="Samples" value={int(sum((r) => r.samples ?? 0))} /><Stat label="Valid samples" value={pct(sum((r) => r.valid ?? 0) / (sum((r) => r.samples ?? 0) || 1), 3)} /><Stat label="Dropped events" value={int(sum((r) => r.engine?.dropped ?? 0))} /><Stat label="Rejected lines" value={int(sum((r) => r.rejected_lines ?? 0))} /></Stats>
      </Panel>
      <Panel title="Report by session" badge={mode} height={520} flush actions={<><input className="field w-44" type="search" placeholder="Filter sessions" aria-label="Filter sessions" value={find} onChange={(e) => setFind(e.target.value)} /><ExportButtons spec={spec} /></>}>
        {rows.length ? <table className="tbl"><thead><tr><th>Session</th><th>Split</th><th className="num">Samples</th><th className="num">Valid</th><th className="num">Missing labels</th><th className="num">Not fillable, worst size</th>{ENGINE.map((k) => <th key={k} className="num">{words(k)}</th>)}</tr></thead>
          <tbody>{rows.map((r) => <tr key={`${r.session}-${r.split}`}><td>{r.session.replace('_', ', ').replace('/', ', ')}</td><td>{r.split === 'chronological' ? 'By time' : splitName(r.split)}</td><td className="num">{r.missing ? <Tag tone="warn">Not on disk</Tag> : int(r.samples)}</td><td className="num">{pct(r.samples ? (r.valid ?? 0) / r.samples : null, 2)}</td><td className="num">{pct(missing(r), 2)}</td><td className="num">{pct(unfill(r))}</td>{ENGINE.map((k) => <td key={k} className="num">{int(r.engine?.[k])}</td>)}</tr>)}</tbody></table> : <Notice kind="empty" title="No session matches the filter" />}
      </Panel>
    </div>
  )
}

function Distributions({ ctx, mode }: { ctx: Ctx; mode: Mode }) {
  const base = { mode, asset: ctx.asset?.id, date: ctx.date }
  const ok = !!ctx.asset && !!ctx.date
  const cols = useApi<Columns>(ok ? url('/features/columns', base) : null, { cache: true })
  const [col, setCol] = useState('f_log_spread_bps')
  const [bins, setBins] = useState(60)
  const known = cols.data ? [...cols.data.labels, ...cols.data.costs, ...cols.data.features] : []
  const cur = known.includes(col) ? col : (known[0] ?? '')
  const d = useApi<Dist>(ok && cur ? url('/features/distribution', { ...base, column: cur, bins }) : null, { cache: true })
  const label = (c: string) => (c.startsWith('f_') ? c.slice(2) : c.startsWith('cost_') ? `Current cost, ${targetName(c.slice(5))}` : `Future cost in ${/^y(\d+)/.exec(c)?.[1] ?? '?'} s, ${targetName(c.replace(/^y\d+_/, ''))}`)
  const { data, layout } = useMemo(() => {
    const e = d.data?.edges ?? [], c = d.data?.counts ?? []
    const tr: Data[] = [{ type: 'bar', x: c.map((_, i) => ((e[i] ?? 0) + (e[i + 1] ?? 0)) / 2), y: c, width: (e[1] ?? 0) - (e[0] ?? 0), marker: { color: C.cyan, line: { color: '#0f1722', width: 1 } }, hovertemplate: 'around %{x:.4g}: %{y:,} samples<extra></extra>' }]
    const l: Partial<Layout> = { bargap: 0, xaxis: { title: { text: `${label(cur)}${cur.startsWith('f_') ? '' : ', bps'}` } }, yaxis: { title: { text: 'Samples' } } }
    return { data: tr, layout: l }
  }, [d.data, cur])
  return (
    <Panel title="Feature and target distributions" badge={mode} height={460} note={`${ctx.asset?.id ?? ''} on ${ctx.date ?? ''}, 0.1st to 99.9th percentile`} table={d.data ? { name: `distribution-${cur}`, columns: ['from', 'to', 'samples'], rows: d.data.counts.map((c, i) => [d.data?.edges[i], d.data?.edges[i + 1], c]) } : null}
      actions={<><label className="flex min-w-0 items-center gap-1.5"><span className="text-xs text-mute">Column</span><select className="field max-w-64 min-w-0" aria-label="Column" value={cur} onChange={(e) => setCol(e.target.value)}>
        <optgroup label="Targets">{cols.data?.labels.map((c) => <option key={c} value={c}>{label(c)}</option>)}</optgroup><optgroup label="Current costs">{cols.data?.costs.map((c) => <option key={c} value={c}>{label(c)}</option>)}</optgroup><optgroup label="Features">{cols.data?.features.map((c) => <option key={c} value={c}>{label(c)}</option>)}</optgroup></select></label>
        <Select label="Bins" value={String(bins)} onChange={(v) => setBins(Number(v))} options={[30, 60, 120].map((b) => ({ value: String(b), label: String(b) }))} /></>}>
      <Load r={cols.data ? d : { ...cols, data: null }}>{(x) => <><Plot data={data} layout={layout} label={`Histogram of ${label(cur)}`} /><Stats className="mt-2 grid-cols-3 border-t border-line pt-2 sm:grid-cols-6"><Stat label="Samples" value={int(x.n)} /><Stat label="Mean" value={sig(x.mean)} /><Stat label="sd" value={sig(x.sd)} /><Stat label="5th pct." value={sig(x.p5)} /><Stat label="Median" value={sig(x.p50)} /><Stat label="95th pct." value={sig(x.p95)} /></Stats></>}</Load>
    </Panel>
  )
}

function Events({ ctx, mode }: { ctx: Ctx; mode: Mode }) {
  const b = useBounds(ctx)
  const { clock: saved, set } = useStore()
  const clock = effectiveClock(saved, b.bounds)
  const t = useThrottled(clock, 100)
  const base = { mode, asset: ctx.asset?.id, date: ctx.date, ts: t }
  const sc = `${mode}-${ctx.asset?.id}-${ctx.date}`
  const snap = useApi<Snapshot>(t !== null ? url('/market/snapshot', base) : null, { scope: `es-${sc}` })
  const book = useApi<Book>(t !== null ? url('/orderbook', { ...base, levels: 25 }) : null, { scope: `eb-${sc}` })
  const trades = useApi<{ trades: Trade[] }>(t !== null ? url('/market/trades', { ...base, limit: 200 }) : null, { scope: `et-${sc}` })
  const [side, setSide] = useState('all')
  if (!b.bounds || clock === null) return <Panel title="Event inspection" badge={mode}><Load r={b}>{() => <Notice kind="empty" title="This session has no samples" />}</Load></Panel>
  const { start, end } = b.bounds
  const jump = (v: number) => set({ clock: Math.min(end, Math.max(start, v)) })
  return (
    <div className="flex min-w-0 flex-col gap-3">
      <div className="flex flex-wrap items-center gap-3 rounded-md border border-line bg-panel px-3 py-2">
        <label className="flex min-w-48 flex-1 items-center gap-2"><span className="text-xs text-mute">Inspect at</span><input type="range" className="min-w-0 flex-1 accent-[#45c4d4]" min={start / 1e6} max={end / 1e6} value={clock / 1e6} aria-valuetext={clockTime(clock)} onChange={(e) => jump(Number(e.target.value) * 1e6)} /></label>
        <TimeField key={Math.floor(clock / 1e6)} clock={clock} onSet={jump} />
        <span className="text-soft">Shows the last state at or before this time.</span>
      </div>
      <div className="grid min-w-0 gap-3 lg:grid-cols-2 xl:grid-cols-3">
        <Panel title="Sample" badge={mode}><Load r={snap}>{(s) => <div className="flex flex-col gap-3"><KeyValues rows={[['Sample time', dateTime(s.observation_ts)], ['Book valid', <Tag key="v" tone={s.valid ? 'good' : 'bad'}>{s.valid ? 'Valid' : 'Invalid'}</Tag>], ['Midpoint', `${price(s.mid)} USD`], ['Spread', bps(s.spread_bps)], ['Order flow, 10 s', signed(s.ofi)], ['Book imbalance', signed(s.imbalance)], ['Realised volatility, 60 s', bps(s.rv_bps)], ['Last event', s.freshness_s === null ? 'n/a' : `${num(s.freshness_s, 3)} s before the sample`], ...Object.entries(s.costs).map(([k, v]): [string, string] => [`Cost, ${targetName(k)}`, typeof v === 'number' ? bps(v) : 'not fillable'])]} /><Regime snap={s} /></div>}</Load></Panel>
        <Panel title="Recorded book" badge={mode} height={440} flush><Load r={book}>{(d) => <table className="tbl"><thead><tr><th>Level</th><th className="num">Bid size</th><th className="num">Bid, USD</th><th className="num">Ask, USD</th><th className="num">Ask size</th></tr></thead><tbody>{Array.from({ length: Math.max(d.bids.length, d.asks.length) }, (_, i) => <tr key={i}><td>{i + 1}</td><td className="num">{sig(d.bids[i]?.[1])}</td><td className="num text-good">{price(d.bids[i]?.[0])}</td><td className="num text-bad">{price(d.asks[i]?.[0])}</td><td className="num">{sig(d.asks[i]?.[1])}</td></tr>)}</tbody></table>}</Load></Panel>
        <Panel title="Preceding trades" badge={mode} height={440} flush actions={<Select label="Side" hideLabel value={side} onChange={setSide} options={[{ value: 'all', label: 'Both sides' }, { value: 'buy', label: 'Buyer initiated' }, { value: 'sell', label: 'Seller initiated' }]} />}><Load r={trades}>{(d) => <table className="tbl"><thead><tr><th>Time, UTC</th><th>Side</th><th className="num">Price, USD</th><th className="num">Size</th></tr></thead><tbody>{d.trades.filter((x) => side === 'all' || x.side === side).map((x, i) => <tr key={i}><td>{new Date(x.ts / 1000).toISOString().slice(11, 23)}</td><td className={x.side === 'buy' ? 'text-good' : 'text-bad'}>{words(x.side)}</td><td className="num">{price(x.price)}</td><td className="num">{sig(x.qty)}</td></tr>)}</tbody></table>}</Load></Panel>
      </div>
      <p className="text-xs text-mute">Raw trades and books come from the data provider and cannot be exported here. Derived tables in the other views can.</p>
    </div>
  )
}

/** A plain text field: the native time input follows the system locale, and these times are 24-hour UTC. */
function TimeField({ clock, onSet }: { clock: number; onSet: (us: number) => void }) {
  const [v, setV] = useState(clockTime(clock))
  const ok = /^([01]?\d|2[0-3]):[0-5]\d(:[0-5]\d)?$/.test(v)
  const go = () => { if (ok && v !== clockTime(clock)) onSet(Date.parse(`${new Date(clock / 1000).toISOString().slice(0, 10)}T${v.padStart(v.split(':').length === 3 ? 8 : 5, '0')}Z`) * 1000) }
  return <label className="flex items-center gap-1.5"><span className="text-xs text-mute">UTC time</span><input className={`field w-24 ${ok ? '' : 'border-bad'}`} inputMode="numeric" aria-invalid={!ok} title="HH:MM:SS, press Enter" value={v} onChange={(e) => setV(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter') go() }} onBlur={go} /></label>
}

function Files() {
  const m = useApi<{ manifests: Manifest[] }>(url('/manifests'), { cache: true })
  const [find, setFind] = useState('')
  const [ds, setDs] = useState('all')
  const all = m.data?.manifests ?? []
  const rows = all.filter((x) => (ds === 'all' || x.dataset === ds) && JSON.stringify([x.file, x.venue, x.instrument, x.kind, x.date, x.partition]).toLowerCase().includes(find.toLowerCase()))
  const spec = { name: 'manifests', columns: ['file', 'dataset', 'venue', 'instrument', 'kind', 'date', 'partition', 'bytes', 'sha256', 'source_url', 'license'], rows: rows.map((x): Cell[] => [x.file, x.dataset, x.venue, x.instrument, x.kind, x.date, x.partition, x.bytes, x.sha256, x.source_url, x.license]) }
  return (
    <Panel title="Downloaded source files" height={620} flush note={m.data ? `${int(rows.length)} files, ${bytes(rows.reduce((a, x) => a + x.bytes, 0))}. Real downloads, independent of the data mode.` : undefined}
      actions={<><Select label="Source" value={ds} onChange={setDs} options={[{ value: 'all', label: 'All' }, ...[...new Set(all.map((x) => x.dataset))].map((v) => ({ value: v, label: words(v) }))]} /><input className="field w-40" type="search" placeholder="Filter files" aria-label="Filter files" value={find} onChange={(e) => setFind(e.target.value)} /><ExportButtons spec={spec} /></>}>
      <Load r={m} empty={() => all.length === 0 ? 'No files have been downloaded' : rows.length === 0 && 'No file matches the filter'}>{() => <table className="tbl"><thead><tr><th>Instrument</th><th>Venue</th><th>Content</th><th>Date</th><th>Partition</th><th className="num">Size</th><th>Downloaded</th><th>SHA-256</th><th>Source</th><th>Terms</th></tr></thead>
        <tbody>{rows.map((x) => <tr key={x.file}><td>{x.instrument ?? 'n/a'}</td><td>{words(x.venue ?? 'n/a')}</td><td title={x.file}>{words(x.kind ?? x.file.split('/').pop() ?? '')}</td><td>{x.date ?? 'n/a'}</td><td>{x.partition ? splitName(x.partition) : 'n/a'}</td><td className="num">{bytes(x.bytes)}</td><td>{isoShort(x.downloaded_at)}</td><td title={x.sha256}><code className="font-mono text-xs">{x.sha256.slice(0, 12)}</code></td><td>{/^https?:/.test(x.source_url) ? <a className="text-cyan underline" href={x.docs ?? x.source_url} target="_blank" rel="noreferrer">{new URL(x.source_url).hostname}</a> : x.source_url}</td><td className="max-w-72 whitespace-normal text-soft">{x.license ?? 'n/a'}</td></tr>)}</tbody></table>}</Load>
    </Panel>
  )
}
