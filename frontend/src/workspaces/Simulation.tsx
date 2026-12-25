import type { Data, Layout } from 'plotly.js'
import { useCallback, useEffect, useMemo, useState } from 'react'
import { Intervals, type IntervalRow } from '../components/Charts'
import { Plot } from '../components/Plot'
import { Transport } from '../components/Transport'
import { Check, KeyValues, Load, Loading, Notice, Panel, Select, Swatch, Tabs, Tag } from '../components/ui'
import { url, useApi } from '../lib/api'
import { clipHistory, progressAt } from '../lib/causality'
import { bps, clockTime, int, num, pct, policyName, price, seconds, sig, signed, splitName, usdFull } from '../lib/format'
import { decisionInfo } from '../lib/reasons'
import { useCtx } from '../lib/session'
import { useStore } from '../lib/store'
import { useThrottled } from '../lib/stream'
import { C, INK, policyColor } from '../lib/theme'
import type { History, Mode, Parent, PolicyStats, SimSummary, Simulation as Sim } from '../lib/types'

export default function Simulation() {
  const ctx = useCtx()
  const mode: Mode = ctx.mode === 'live' ? 'historical' : ctx.mode
  const [tab, setTab] = useState<'replay' | 'summary'>('replay')
  const sum = useApi<SimSummary>(url('/simulations', { mode }), { cache: true })
  if (!sum.data) return <Panel title="Execution simulations" badge={mode}><Load r={sum}>{() => null}</Load></Panel>
  return (
    <div className="flex flex-col gap-3">
      <Tabs label="Simulation views" value={tab} onChange={setTab} tabs={[{ value: 'replay', label: 'Order replay' }, { value: 'summary', label: 'All orders' }]} />
      {tab === 'replay' ? <Replay s={sum.data} mode={mode} ctx={ctx} /> : <Summary s={sum.data} mode={mode} />}
      <p className="text-xs text-mute">Hypothetical executions on recorded books. {sum.data.limitations} No order is ever sent to a venue.</p>
    </div>
  )
}

function Replay({ s, mode, ctx }: { s: SimSummary; mode: Mode; ctx: ReturnType<typeof useCtx> }) {
  const asset = ctx.asset?.id, date = ctx.date
  const parents = useApi<{ parents: Parent[] }>(asset && date ? url('/simulations/parents', { mode, asset, date }) : null, { cache: true })
  const [pick, setPick] = useState<number | null>(null)
  if (ctx.mode === 'live') return <Panel title="Order replay" badge={mode}><Notice kind="empty" title="Choose Replay or Synthetic mode to step through an order">Simulated orders exist only for recorded sessions. Results over all orders are in the other tab.</Notice></Panel>
  if (!asset || !date) return <Panel title="Order replay" badge={mode}><Notice kind="empty" title="No session selected" /></Panel>
  if (!parents.data) return <Panel title="Order replay" badge={mode}><Load r={parents}>{() => null}</Load></Panel>
  const list = parents.data.parents
  const p = list.find((x) => x.parent === pick) ?? list.find((x) => x.started) ?? list[0]
  if (!p) return <Panel title="Order replay" badge={mode}><Notice kind="empty" title="No simulated orders in this session" /></Panel>
  const chooser = (
    <Select label="Parent order" value={String(p.parent)} onChange={(v) => setPick(Number(v))}
      options={list.map((x) => ({ value: String(x.parent), label: `${clockTime(x.arrival)} ${x.side === 0 ? 'buy' : 'sell'}${x.started ? '' : ' (not started)'}` }))} />
  )
  return <Order key={`${mode}-${asset}-${date}-${p.parent}`} s={s} mode={mode} id={`${asset}_${date}_${p.parent}`} p={p} asset={asset} date={date} chooser={chooser} />
}

function Order({ s, mode, id, p, asset, date, chooser }: { s: SimSummary; mode: Mode; id: string; p: Parent; asset: string; date: string; chooser: React.ReactNode }) {
  const sim = useApi<Sim>(url(`/simulations/${id}`, { mode }), { cache: true })
  const { speed, retrospective, set } = useStore()
  const main = s.config.latency_ms[0] ?? 0
  const [latency, setLatency] = useState(main)
  const [fee, setFee] = useState(0)
  const [on, setOn] = useState<number[]>(() => s.policies.map((_, i) => i).filter((i) => i < 2 || s.policies[i]?.startsWith('tilt_ml')))
  const t0 = p.arrival, t1 = p.arrival + s.config.duration * 1e6
  const [clock, setClock] = useState(t0 + (t1 - t0) / 2)
  const [playing, setPlaying] = useState(false)
  useEffect(() => {
    if (!playing) return
    let last = performance.now()
    const iv = setInterval(() => { const now = performance.now(); const d = (now - last) * 1000 * speed; last = now; setClock((c) => Math.min(t1, c + d)) }, 100)
    return () => clearInterval(iv)
  }, [playing, speed, t1])
  const running = playing && clock < t1
  const toggle = useCallback(() => { if (running) setPlaying(false); else { setClock((c) => (c >= t1 ? t0 : c)); setPlaying(true) } }, [running, t0, t1])
  const jump = useCallback((t: number) => setClock(Math.min(t1, Math.max(t0, t))), [t0, t1])
  const [focus, setFocus] = useState(() => Math.max(0, s.policies.indexOf('tilt_ml_uncertainty')))
  const seen = retrospective ? Number.POSITIVE_INFINITY : clock
  const detail = latency === main
  const mid = p.arrival_mid ?? 0, qty = p.qty ?? 0

  const q = useThrottled(Math.floor((retrospective ? t1 : clock) / 1e6) * 1e6, playing ? 500 : 60)
  const hist = useApi<History>(url('/market/history', { mode, asset, date, start: t0, end: Math.max(t0, q), points: 1000 }), { scope: `sim-${id}` })
  const h = useMemo(() => (hist.data ? clipHistory(hist.data, seen) : null), [hist.data, seen])
  const prog = useMemo(() => (sim.data && detail ? s.policies.map((_, i) => progressAt(sim.data?.decisions ?? [], sim.data?.fills ?? [], i, p.side, qty, mid, seen)) : []), [sim.data, detail, s.policies, p.side, qty, mid, seen])
  const fees = (v: number | null) => (v === null || !mid ? 0 : (fee * v) / mid)

  const charts = useMemo(() => {
    const x = (t: number) => (t - t0) / 1e6
    const upto = Math.min(seen, t1)
    const line = (i: number) => ({ color: policyColor(i), width: 2, shape: 'hv' as const, dash: (['solid', 'solid', 'dash', 'dashdot', 'solid', 'dot'] as const)[i] ?? 'solid' })
    const xaxis = { title: { text: 'Seconds since arrival' }, range: [-s.config.duration * 0.015, s.config.duration * 1.015] }
    const shapes: Layout['shapes'] = [{ type: 'line', x0: x(clock), x1: x(clock), yref: 'paper', y0: 0, y1: 1, line: { color: INK, width: 1 }, opacity: 0.5 } as Layout['shapes'][number]]
    const lanes: Data[] = on.map((i) => {
      const d = prog[i]?.decisions ?? []
      return { type: 'scatter', mode: 'markers', name: policyName(s.policies[i] ?? ''), x: d.map((r) => x(r.ts)), y: d.map(() => policyName(s.policies[i] ?? '')), marker: { size: 10, color: policyColor(i), symbol: d.map((r) => decisionInfo(r.reason).symbol), line: { width: 1.5, color: policyColor(i) } },
        customdata: d.map((r) => `${decisionInfo(r.reason).label}<br>Submitted ${sig(r.qty)} of ${sig(r.remaining)} remaining<br>Cost now ${bps(r.cost_now)}, forecast ${bps(r.forecast)}`), hovertemplate: '%{x:.0f} s<br>%{customdata}<extra></extra>' }
    })
    const curve = (i: number, f: (k: number) => number, y0: number | null): Data => {
      const fl = prog[i]?.fills ?? []
      const xs = fl.map((r) => x(r.executed)), ys = fl.map((_, k) => f(k))
      if (y0 !== null) { xs.unshift(0); ys.unshift(y0) }
      if (ys.length) { xs.push(x(upto)); ys.push(ys.at(-1) ?? 0) }
      return { type: 'scatter', mode: 'lines', name: policyName(s.policies[i] ?? ''), x: xs, y: ys, line: line(i), hovertemplate: `${policyName(s.policies[i] ?? '')}<br>%{x:.0f} s: %{y:.3g}<extra></extra>` }
    }
    const remaining = on.map((i) => { let c = 0; const cum = (prog[i]?.fills ?? []).map((f) => (c += f.qty)); return curve(i, (k) => 100 * (1 - (cum[k] ?? 0) / (qty || 1)), 100) })
    const sg = p.side === 0 ? 1 : -1
    const short = on.map((i) => { let a = 0, b = 0; const cum = (prog[i]?.fills ?? []).map((f) => { a += sg * (f.vwap - mid) * f.qty; b += f.qty; return (1e4 * a) / (mid * b) }); return curve(i, (k) => cum[k] ?? 0, null) })
    const px: Data[] = [{ type: 'scatter', mode: 'lines', x: (h?.ts ?? []).map(x), y: (h?.close ?? []).map((v) => (v === null ? null : 1e4 * (v / mid - 1))), line: { color: C.cyan, width: 2 }, hovertemplate: '%{x:.0f} s: %{y:.3g} bps<extra></extra>' }]
    const base = (t: string, extra: Partial<Layout['yaxis']> = {}): Partial<Layout> => ({ xaxis, yaxis: { title: { text: t }, ...extra }, shapes, showlegend: false })
    return {
      lanes: { d: lanes, l: { ...base('', { type: 'category', categoryarray: [...on].reverse().map((i) => policyName(s.policies[i] ?? '')), categoryorder: 'array', range: [-0.6, on.length - 0.4], tickfont: { color: INK, size: 11.5 }, title: { text: '' } }), margin: { l: 10, r: 14, t: 6, b: 40 } } },
      remaining: { d: remaining, l: base('Quantity remaining, %', { range: [-3, 104] }) }, short: { d: short, l: base('Shortfall of filled part, bps') }, px: { d: px, l: base('Midpoint since arrival, bps') },
    }
  }, [prog, on, s, seen, clock, t0, t1, p.side, qty, mid, h])

  if (!p.started) return <Panel title="Order replay" badge={mode} actions={chooser}><Notice kind="empty" title="This order never started">The recorded book was unusable at its arrival time. It is counted as not started for every policy.</Notice></Panel>
  const foc = prog[focus]
  const reasons = [...new Set(on.flatMap((i) => prog[i]?.decisions.map((d) => d.reason) ?? []))]
  return (
    <>
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 rounded-md border border-line bg-panel px-3 py-2">
        {chooser}
        <Select label="Latency (hypothetical)" value={String(latency)} onChange={(v) => setLatency(Number(v))} options={s.config.latency_ms.map((v) => ({ value: String(v), label: `${v} ms${v === main ? '' : ' (totals only)'}` }))} />
        <Select label="Taker fee (hypothetical)" value={String(fee)} onChange={(v) => setFee(Number(v))} options={s.fee_scenarios_bps.values.map((v) => ({ value: String(v), label: `${v} bps` }))} />
        <span className="text-soft">{p.side === 0 ? 'Buy' : 'Sell'} {usdFull(s.config.notional)} ({sig(qty, 4)} units) over {seconds(s.config.duration)} in {s.config.slots} slots, arrival mid {price(mid)} USD</span>
      </div>
      <Transport clock={clock} start={t0} end={t1} playing={running} onToggle={toggle} onJump={jump} stepS={10} startLabel="Arrival" retrospective={retrospective} onRetrospective={(v) => set({ retrospective: v })}>
        <span className="text-soft">{num((clock - t0) / 1e6, 0)} of {s.config.duration} s</span>
      </Transport>
      {retrospective && <p className="rounded border border-gold/50 px-3 py-1.5 text-gold" role="status">Retrospective mode: all decisions, fills and final results of this order are shown, including those after the replay clock.</p>}
      <fieldset className="flex flex-wrap items-center gap-x-4 gap-y-1.5 px-1"><legend className="sr-only">Policies</legend>
        {s.policies.map((n, i) => <Check key={n} checked={on.includes(i)} onChange={(v) => setOn(v ? [...on, i].sort() : on.filter((k) => k !== i))} label={<span className="flex items-center gap-1.5"><Swatch color={policyColor(i)} />{policyName(n)}</span>} />)}
      </fieldset>
      {!detail && <Notice kind="empty" title={`Decisions and fills are recorded for ${main} ms only`}>At {latency} ms only final totals exist, and those are outcomes. {retrospective ? 'They are in the table below.' : 'Turn on Retrospective to see them.'}</Notice>}
      {detail && (sim.data ? (on.length === 0 ? <Notice kind="empty" title="Select at least one policy" /> : (
        <div className="grid min-w-0 gap-3 xl:grid-cols-2">
          <Panel title="Decision timeline" badge={mode} className="xl:col-span-2">
            <Plot data={charts.lanes.d} layout={charts.lanes.l} label="Decisions of each policy over time with the reason for each" minHeight={70 + on.length * 34} />
            <p className="mt-1 flex flex-wrap gap-x-4 gap-y-0.5 text-xs text-soft">{reasons.map((r) => <span key={r}><Glyph s={decisionInfo(r).symbol} /> {decisionInfo(r).label}</span>)}{reasons.length === 0 && 'No decision has been made yet.'}</p>
          </Panel>
          <Panel title="State at the replay clock" badge={mode} className="xl:col-span-2" note={retrospective ? 'Final state' : `As of ${clockTime(clock)} UTC`} flush>
            <div className="overflow-auto"><table className="tbl"><thead><tr><th>Policy</th><th className="num">Completed</th><th className="num">Remaining, units</th><th className="num">Fills</th><th className="num">Visible liquidity cost, bps</th><th className="num">Price move, bps</th><th className="num">Shortfall, bps</th><th className="num">Fee, bps</th><th className="num">Total, bps</th><th className="num">Shortfall against time sliced</th></tr></thead>
              <tbody>{on.map((i) => { const g = prog[i]; if (!g) return null; const b = prog[1]; const f = g.vwap === null ? null : fees(g.vwap); return (
                <tr key={i}><td><span className="flex items-center gap-1.5"><Swatch color={policyColor(i)} />{policyName(s.policies[i] ?? '')}</span></td><td className="num">{pct(g.completion)}</td><td className="num">{sig(Math.max(0, qty - g.filled) < qty * 1e-9 ? 0 : qty - g.filled)}</td><td className="num">{g.fills.length}</td><td className="num">{sig(g.liquidity)}</td><td className="num">{signed(g.timing)}</td><td className="num">{signed(g.shortfall)}</td><td className="num">{sig(f)}</td><td className="num">{g.shortfall === null ? 'n/a' : signed(g.shortfall + (f ?? 0))}</td><td className="num">{i === 1 ? 'reference' : g.shortfall === null || !b || b.shortfall === null ? 'n/a' : signed(g.shortfall - b.shortfall)}</td></tr>) })}</tbody></table></div>
            <p className="px-3 py-2 text-xs text-mute">Costs cover the filled part only. With different completion, differences between policies are not like for like.</p>
          </Panel>
          <Panel title="Remaining quantity" badge={mode} height={250}><Plot data={charts.remaining.d} layout={charts.remaining.l} label="Remaining quantity by policy" /></Panel>
          <Panel title="Cumulative implementation shortfall" badge={mode} height={250} note="Against arrival mid, before fees"><Plot data={charts.short.d} layout={charts.short.l} label="Cumulative shortfall by policy" /></Panel>
          <Panel title="Observed midpoint" badge={mode} height={280}>{h ? <Plot data={charts.px.d} layout={charts.px.l} label="Midpoint relative to arrival" /> : <Load r={hist}>{() => null}</Load>}</Panel>
          <Panel title="Decision log" badge={mode} height={280} flush actions={<Select label="Policy" hideLabel value={String(focus)} onChange={(v) => setFocus(Number(v))} options={s.policies.map((n, i) => ({ value: String(i), label: policyName(n) }))} />}>
            {foc?.decisions.length ? <ol className="divide-y divide-line/60">{[...foc.decisions].reverse().slice(0, 200).map((d, k) => (
              <li key={k} className="px-3 py-1.5"><div className="flex flex-wrap items-center gap-2"><span>{clockTime(d.ts)}</span><Tag tone={d.reason === 'abstained' ? 'warn' : 'plain'}>{decisionInfo(d.reason).label}</Tag><span className="text-soft">{sig(d.qty)} of {sig(d.remaining)} units</span>{d.cost_now !== null && <span className="text-soft">now {bps(d.cost_now)}{d.forecast !== null && `, forecast ${bps(d.forecast)}`}</span>}</div><p className="text-xs text-mute">{decisionInfo(d.reason).text}</p></li>
            ))}</ol> : <Notice kind="empty" title="No decision has been made yet" />}
          </Panel>
        </div>
      )) : <Panel title="Decision timeline" badge={mode}><Load r={sim}>{() => <Loading />}</Load></Panel>)}
      {retrospective && sim.data && <Panel title="Final results of this order" badge={mode} note="Retrospective" flush>
        <div className="overflow-auto"><table className="tbl"><thead><tr><th>Policy</th><th className="num">Completed</th><th className="num">Unfilled, units</th><th className="num">Average price, USD</th><th className="num">Liquidity cost, bps</th><th className="num">Price move, bps</th><th className="num">Shortfall, bps</th><th className="num">With fee, bps</th><th className="num">Worst child, bps</th><th className="num">Mean delay</th></tr></thead>
          <tbody>{sim.data.results.filter((r) => r.latency_ms === latency).map((r) => <tr key={r.policy}><td>{policyName(s.policies[r.policy] ?? '')}</td><td className="num">{pct(r.completion)}</td><td className="num">{r.qty === null || r.filled === null ? 'n/a' : sig(r.qty - r.filled)}</td><td className="num">{price(r.vwap)}</td><td className="num">{sig(r.liquidity_bps)}</td><td className="num">{signed(r.timing_bps)}</td><td className="num">{signed(r.shortfall_bps)}</td><td className="num">{r.shortfall_bps === null ? 'n/a' : signed(r.shortfall_bps + fees(r.vwap))}</td><td className="num">{sig(r.worst_child_bps)}</td><td className="num">{seconds(r.mean_delay_s)}</td></tr>)}</tbody></table></div>
      </Panel>}
    </>
  )
}

const GLYPHS: Record<string, string> = { circle: '●', 'circle-open': '○', 'triangle-up': '▲', 'triangle-down': '▼', x: '✖', square: '■', diamond: '◆', cross: '✚' }
const Glyph = ({ s }: { s: string }) => <span aria-hidden className="text-ink">{GLYPHS[s] ?? '●'}</span>

function Summary({ s, mode }: { s: SimSummary; mode: Mode }) {
  const keys = Object.keys(s.scenarios).map((k) => k.split('|') as [string, string, string])
  const uniq = (i: 0 | 1 | 2) => [...new Set(keys.map((k) => k[i]))]
  const [split, setSplit] = useState(uniq(0)[0] ?? '')
  const [lat, setLat] = useState(uniq(1)[0] ?? '')
  const [asset, setAsset] = useState('ALL')
  const [fee, setFee] = useState(0)
  const assets = keys.filter((k) => k[0] === split && k[1] === lat).map((k) => k[2])
  const tab: Record<string, PolicyStats> | undefined = s.scenarios[`${split}|${lat}|${assets.includes(asset) ? asset : 'ALL'}`]
  const rows = useMemo(() => {
    const mk = (f: 'liquidity_vs_time_sliced' | 'shortfall_vs_time_sliced'): IntervalRow[] => s.policies.flatMap((n, i) => { const v = tab?.[n]?.[f]; return v && v.mean !== null && v.lo !== null && v.hi !== null ? [{ label: policyName(n), mid: v.mean, lo: v.lo, hi: v.hi, color: policyColor(i), note: `${v.parents} order pairs completed by both, ${v.blocks} blocks` }] : [] })
    return { liq: mk('liquidity_vs_time_sliced'), sf: mk('shortfall_vs_time_sliced') }
  }, [s, tab])
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <Select label="Period" value={split} onChange={setSplit} options={uniq(0).map((v) => ({ value: v, label: splitName(v) }))} />
        <Select label="Asset" value={assets.includes(asset) ? asset : 'ALL'} onChange={setAsset} options={assets.map((v) => ({ value: v, label: v === 'ALL' ? 'All assets' : v }))} />
        <Select label="Latency (hypothetical)" value={lat} onChange={setLat} options={uniq(1).map((v) => ({ value: v, label: `${v} ms` }))} />
        <Select label="Taker fee (hypothetical)" value={String(fee)} onChange={(v) => setFee(Number(v))} options={s.fee_scenarios_bps.values.map((v) => ({ value: String(v), label: `${v} bps` }))} />
        <Tag tone="warn">Retrospective results</Tag>
      </div>
      {tab ? <>
        <Panel title="Policy comparison on identical parent orders" badge={mode} flush table={{ name: `simulation-${split}-${lat}ms`, columns: ['policy', 'orders', 'not_started', 'incomplete', 'completion_mean', 'liquidity_mean_bps', 'shortfall_mean_bps', 'shortfall_sd_bps', 'cvar95_shortfall_bps'], rows: Object.entries(tab).map(([n, v]) => [n, v.parents, v.not_started, v.incomplete, v.completion_mean, v.liquidity_mean, v.shortfall_mean, v.shortfall_sd, v.cvar95_shortfall]) }}>
          <div className="overflow-auto"><table className="tbl"><thead><tr><th>Policy</th><th className="num">Orders</th><th className="num">Not started</th><th className="num">Incomplete</th><th className="num">Mean completion</th><th className="num">Liquidity cost, bps</th><th className="num">95th pct.</th><th className="num">Shortfall, bps</th><th className="num">sd</th><th className="num">Mean of worst 5%</th><th className="num">Shortfall + fee, bps</th><th className="num">Mean delay</th></tr></thead>
            <tbody>{s.policies.map((n, i) => { const v = tab[n]; return v && <tr key={n}><td><span className="flex items-center gap-1.5"><Swatch color={policyColor(i)} />{policyName(n)}</span></td><td className="num">{int(v.parents)}</td><td className="num">{int(v.not_started)}</td><td className="num">{int(v.incomplete)}</td><td className="num">{pct(v.completion_mean)}</td><td className="num">{sig(v.liquidity_mean, 4)}</td><td className="num">{sig(v.liquidity_p95)}</td><td className="num">{signed(v.shortfall_mean)}</td><td className="num">{sig(v.shortfall_sd)}</td><td className="num">{signed(v.cvar95_shortfall)}</td><td className="num">{v.shortfall_mean === null ? 'n/a' : signed(v.shortfall_mean + fee)}</td><td className="num">{seconds(v.mean_delay_s)}</td></tr> })}</tbody></table></div>
        </Panel>
        <div className="grid min-w-0 gap-3 xl:grid-cols-2">
          <Panel title="Liquidity cost against time slicing" badge={mode} note="Paired, 95% block bootstrap">{rows.liq.length ? <Intervals rows={rows.liq} unit="Difference, bps (negative is cheaper)" zero="time sliced" label="Liquidity cost difference to time slicing" /> : <Notice kind="empty" title="No order was completed by both policies" />}</Panel>
          <Panel title="Shortfall against time slicing" badge={mode} note="Paired, 95% block bootstrap">{rows.sf.length ? <Intervals rows={rows.sf} unit="Difference, bps (negative is cheaper)" zero="time sliced" label="Shortfall difference to time slicing" /> : <Notice kind="empty" title="No order was completed by both policies" />}</Panel>
        </div>
      </> : <Notice kind="empty" title="No results for this combination" />}
      <Panel title="Study design"><KeyValues rows={[['Parent order', `${usdFull(s.config.notional)}, both sides`], ['Schedule', `${s.config.slots} slots over ${seconds(s.config.duration)}, base slice ${usdFull(s.slice_notional)}`], ['Forecast used', `Cost of ${usdFull(s.forecast_notional)} at t + horizon`], ['ML model', s.deployed], ['Statistical model', s.best_statistical], ['Comparison', 'Only orders that both policies completed enter the paired difference. Incomplete orders are counted in the table.']]} /></Panel>
    </div>
  )
}
