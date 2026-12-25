import type { Data, Layout } from 'plotly.js'
import { useMemo, useState } from 'react'
import { Bars } from '../components/Charts'
import { Plot } from '../components/Plot'
import { KeyValues, Load, Notice, Panel, Segmented, Stat, Stats, Tabs, Tag } from '../components/ui'
import { url, useApi } from '../lib/api'
import { bytes, compact, int, isoShort, micros, modelName, num, pct, seconds, sig, words } from '../lib/format'
import { useCtx, useModels } from '../lib/session'
import { useStore } from '../lib/store'
import { C, familyColor, INK, OTHER } from '../lib/theme'
import type { Benchmarks, BenchMeta, Engine, InferRow, Mode } from '../lib/types'

const RUNTIME: Record<string, { label: string; color: string }> = {
  cpp: { label: 'C++ ONNX Runtime', color: C.cyan }, python_ort: { label: 'Python ONNX Runtime', color: C.gold }, pytorch: { label: 'PyTorch', color: C.violet }, lightgbm: { label: 'LightGBM (Python)', color: C.green },
}
const rt = (r: string) => RUNTIME[r] ?? { label: r, color: OTHER }

export default function Performance() {
  const { mode } = useCtx()
  const [tab, setTab] = useState<'engine' | 'inference' | 'pareto'>('engine')
  const r = useApi<Benchmarks>(url('/benchmarks'), { cache: true })
  return (
    <div className="flex flex-col gap-3">
      <Tabs label="Performance views" value={tab} onChange={setTab} tabs={[{ value: 'engine', label: 'Market engine' }, { value: 'inference', label: 'Inference' }, { value: 'pareto', label: 'Accuracy and latency' }]} />
      {mode === 'synthetic' && tab === 'engine' && <p className="text-soft">Engine timings are real measurements of this machine on the dataset named below. They do not depend on the data mode.</p>}
      {tab === 'engine' && (r.data?.engine ? <EngineView e={r.data.engine} /> : <Panel title="Engine benchmarks"><Load r={r}>{() => <Notice kind="missing" title="No engine benchmark yet">Produced by <code className="font-mono text-ink">scripts/benchmark.py</code>.</Notice>}</Load></Panel>)}
      {tab === 'inference' && <Inference b={r} mode={mode === 'live' ? 'historical' : mode} />}
      {tab === 'pareto' && <Pareto b={r.data} mode={mode === 'live' ? 'historical' : mode} />}
    </div>
  )
}

export function Meta({ m, title = 'How this was measured' }: { m: BenchMeta; title?: string }) {
  const s = (k: string) => (m[k] === undefined || m[k] === null ? null : String(m[k]))
  const load = (k: string) => (Array.isArray(m[k]) ? (m[k] as number[]).map((x) => num(x, 1)).join(' / ') : null)
  return (
    <Panel title={title}>
      <div className="grid gap-x-8 gap-y-1 md:grid-cols-2">
        <KeyValues rows={[['Processor', `${s('cpu') ?? 'n/a'}, ${s('cores') ?? 'n/a'} cores`], ['Memory', `${s('memory_gb') ?? 'n/a'} GB`], ['System', s('os')], ['Compiler', s('compiler')], ['Build', `${s('build_type') ?? 'n/a'}, ${s('flags') ?? 'n/a'}`]]} />
        <KeyValues rows={[['Dataset', s('dataset')], ['Repetitions', s('repetitions')], ['Python', s('python')], ['Measured', `${isoShort(s('date'))} UTC`], ['Load average before', `${load('load_average_before') ?? 'n/a'} (1 / 5 / 15 min)`], ['Load average after', `${load('load_average_after') ?? 'n/a'}`]]} />
      </div>
      {Array.isArray(m.load_average_before) && Number((m.load_average_before as number[])[0]) > Number(m.cores ?? Infinity) / 4 && <p className="mt-2 text-gold">Other processes were using this machine during the run, so timings may be slower and noisier than on an idle machine.</p>}
    </Panel>
  )
}

function EngineView({ e }: { e: Engine }) {
  const [log, setLog] = useState<'log' | 'linear'>('log')
  const versus = useMemo(() => {
    const y = e.python_vs_native.map((_, i) => `Task ${i + 1}`)
    const mk = (name: string, k: 'python_s' | 'native_s', color: string): Data => ({ type: 'bar', orientation: 'h', name, y, x: e.python_vs_native.map((v) => (v[k] / v.events) * 1e6), marker: { color }, width: 0.32, text: e.python_vs_native.map((v) => micros((v[k] / v.events) * 1e6)), textposition: 'outside', cliponaxis: false, textfont: { color: INK, size: 11 }, hovertemplate: `${name}: %{text} per event<extra></extra>` })
    const layout: Partial<Layout> = { barmode: 'group', margin: { l: 10, r: 70, t: 8, b: 40 }, xaxis: { type: log, ...(log === 'log' ? { dtick: 1 } : {}), title: { text: `Time per event, µs (${log} scale)` } }, yaxis: { autorange: 'reversed', tickfont: { color: INK, size: 12 } } }
    return { data: [mk('Python', 'python_s', C.gold), mk('C++', 'native_s', C.cyan)], layout }
  }, [e, log])
  const cont = useMemo(() => e.containers.map((c) => ({ name: words(c.container), value: c.events_per_s / 1e6 })), [e])
  const one = e.replay.find((r) => r.threads === 1) ?? e.replay[0]
  const micro = e.micro.map((m) => { const g = /^BM_(\w+?)(?:<(\w+)>)?((?:\/\d+)*)$/.exec(m.name); return { ...m, op: g?.[1] ?? m.name, box: g?.[2] ?? '', arg: (g?.[3] ?? '').replace(/^\//, '').replaceAll('/', ', ') } })
  return (
    <div className="grid min-w-0 gap-3 xl:grid-cols-2">
      <Panel title="C++ and Python on the same events" className="xl:col-span-2" actions={<Segmented label="Scale" value={log} onChange={setLog} options={[{ value: 'log', label: 'Log' }, { value: 'linear', label: 'Linear' }]} />}>
        <div className="grid gap-4 lg:grid-cols-2">
          <Plot data={versus.data} layout={versus.layout} label="Time per event in Python and C++" minHeight={190} />
          <ol className="flex flex-col gap-3">{e.python_vs_native.map((v, i) => <li key={v.task}><p className="font-medium">Task {i + 1}: {v.task}</p><p className="text-soft">Python {seconds(v.python_s)}, C++ {seconds(v.native_s)} for {int(v.events)} events: {sig(v.speedup)}× faster.</p><p className="text-gold">Note: {v.note}</p></li>)}</ol>
        </div>
      </Panel>
      <Panel title="Full-session replay" note="Reading, order book, features and labels" flush>
        <div className="overflow-auto"><table className="tbl"><thead><tr><th>Threads</th><th className="num">Events</th><th className="num">Events/s</th><th className="num">Median time</th><th className="num">Range</th><th className="num">Runs</th><th className="num">Peak memory</th></tr></thead>
          <tbody>{e.replay.map((r) => <tr key={r.threads}><td>{r.threads}</td><td className="num">{int(r.events)}</td><td className="num">{compact(r.events_per_s)}</td><td className="num">{seconds(r.seconds)}</td><td className="num">{seconds(r.min_s)} to {seconds(r.max_s)}</td><td className="num">{r.reps}</td><td className="num">{num(r.peak_rss_mb, 0)} MB</td></tr>)}</tbody></table></div>
        <div className="p-3"><Stats className="grid-cols-2 sm:grid-cols-3">
          <Stat label="Feature engine, decoded events" value={`${compact(e.features.events_per_s)} events/s`} sub={`${int(e.features.events)} events, ${e.features.reps} runs`} />
          <Stat label="Feature processing" value={`${sig(1e6 / e.features.events_per_s)} µs per event`} sub={`${micros((1e6 * e.features.median_s) / e.features.rows)} per 1 s sample`} />
          <Stat label="Peak memory" value={`${num(one?.peak_rss_mb, 0)} MB`} sub="replay, single thread" />
          <Stat label="Python call, one event" value={`${sig(e.binding.single_event_call_us)} µs`} sub="through the binding" />
          <Stat label="Python call, batched" value={`${sig(e.binding.batched_per_event_us)} µs per event`} sub="through the binding" />
        </Stats></div>
      </Panel>
      <Panel title="Order book containers" note="Book updates only, identical final books">
        <Bars rows={cont} unit="Throughput, million events/s" label="Throughput by container" format={(x) => num(x, 1)} />
        <p className="mt-1 text-xs text-mute">{int(e.containers[0]?.events)} decoded events, median of {e.containers[0]?.reps} runs.</p>
      </Panel>
      <Panel title="Before and after optimisation" className="xl:col-span-2" flush>
        {e.optimizations.length ? <div className="overflow-auto"><table className="tbl"><thead><tr><th>Change</th><th>Metric</th><th className="num">Before</th><th className="num">After</th><th className="num">Change</th><th>Correctness evidence</th><th>Kept</th></tr></thead>
          <tbody>{e.optimizations.map((o, i) => <tr key={i}><td>{o.name}</td><td>{o.metric}</td><td className="num">{compact(o.before)} {o.unit}</td><td className="num">{compact(o.after)} {o.unit}</td><td className="num">{num(o.after / o.before, 2)}×</td><td className="max-w-96 whitespace-normal text-soft">{o.correctness}</td><td>{o.kept ? 'Yes' : 'No, reverted'}</td></tr>)}</tbody></table></div> : <Notice kind="empty" title="No optimisation records" />}
      </Panel>
      <Panel title="Micro-benchmarks" className="xl:col-span-2" height={320} flush note="Google Benchmark, median of 5 repetitions" table={{ name: 'micro-benchmarks', columns: ['benchmark', 'median', 'unit', 'items_per_second', 'cv'], rows: e.micro.map((m) => [m.name, m.median, m.unit, m.items_per_second ?? null, m.cv ?? null]) }}>
        <div><table className="tbl"><thead><tr><th>Operation</th><th>Container</th><th>Arguments</th><th className="num">Median time</th><th className="num">Items/s</th><th className="num">Variation</th></tr></thead>
          <tbody>{micro.map((m) => <tr key={m.name}><td>{m.op.replace(/([a-z])([A-Z])/g, '$1 $2')}</td><td className="text-soft">{m.box || 'n/a'}</td><td className="text-soft">{m.arg || 'n/a'}</td><td className="num">{m.unit === 'ns' ? (m.median < 1000 ? `${sig(m.median)} ns` : micros(m.median / 1000)) : `${sig(m.median)} ${m.unit}`}</td><td className="num">{m.items_per_second ? compact(m.items_per_second) : 'n/a'}</td><td className="num">{pct(m.cv)}</td></tr>)}</tbody></table></div>
      </Panel>
      <div className="xl:col-span-2"><Meta m={e.meta} /></div>
    </div>
  )
}

function Inference({ b, mode }: { b: ReturnType<typeof useApi<Benchmarks>>; mode: Mode }) {
  const models = useModels(mode)
  const chosen = useStore((s) => s.model[mode]) ?? models.data?.deployed
  const inf = b.data?.inference
  return (
    <div className="grid min-w-0 gap-3 xl:grid-cols-2">
      {inf ? <InferenceRows rows={inf.rows} chosen={chosen} /> : (
        <Panel title="Inference latency by runtime" className="xl:col-span-2"><Load r={b}>{() => <Notice kind="missing" title="The runtime comparison has not been measured yet">Produced by <code className="font-mono text-ink">scripts/benchmark.py</code> after a model is released. The table below shows the C++ timings recorded when models were selected.</Notice>}</Load></Panel>
      )}
      <Panel title="C++ inference at model selection" badge={mode} className="xl:col-span-2" flush note="Single row, one thread">
        <Load r={models}>{(m) => <div className="overflow-auto"><table className="tbl"><thead><tr><th>Model</th><th className="num">p50</th><th className="num">p95</th><th className="num">p99</th><th className="num">First call</th><th className="num">Load</th><th className="num">Batched rows/s</th><th className="num">Peak memory</th><th className="num">Size</th><th className="num">Iterations</th></tr></thead>
          <tbody>{m.models.map((x) => <tr key={x.name} className={x.name === chosen ? 'bg-raised' : ''}><td>{modelName(x.name)}{x.name === m.deployed && <span className="ml-2"><Tag tone="info">Deployed</Tag></span>}</td><td className="num">{micros(x.p50_us)}</td><td className="num">{micros(x.p95_us)}</td><td className="num">{micros(x.p99_us)}</td><td className="num">{micros(x.first_us)}</td><td className="num">{num(x.load_ms, 1)} ms</td><td className="num">{compact(x.batched_rows_per_s)}</td><td className="num">{num(x.peak_rss_mb, 0)} MB</td><td className="num">{bytes(x.size_bytes)}</td><td className="num">{int(x.iters)}</td></tr>)}</tbody></table></div>}</Load>
      </Panel>
      <Panel title="Numerical parity with the training framework" badge={mode} className="xl:col-span-2" flush>
        <Load r={models}>{(m) => <div className="overflow-auto"><table className="tbl"><thead><tr><th>Model</th><th className="num">Rows compared</th><th className="num">Max relative error, Python ONNX</th><th className="num">Max relative error, C++ ONNX</th><th className="num">Max absolute error, C++</th><th className="num">Limit</th><th>Result</th></tr></thead>
          <tbody>{m.models.map((x) => <tr key={x.name}><td>{modelName(x.name)}</td>{x.parity ? <><td className="num">{int(x.parity.rows)}</td><td className="num">{x.parity.max_rel_err_python_ort.toExponential(2)}</td><td className="num">{x.parity.max_rel_err_cpp.toExponential(2)}</td><td className="num">{x.parity.max_abs_err_cpp_bps.toExponential(2)} bps</td><td className="num">{x.parity.tolerance_rel}</td><td><Tag tone={x.parity.passed ? 'good' : 'bad'}>{x.parity.passed ? 'Passed' : 'Failed'}</Tag></td></> : <td colSpan={6} className="text-mute">Not checked</td>}</tr>)}</tbody></table></div>}</Load>
      </Panel>
      {inf && <div className="xl:col-span-2"><Meta m={inf.meta} /></div>}
    </div>
  )
}

function InferenceRows({ rows, chosen }: { rows: InferRow[]; chosen: string | undefined }) {
  const { data, layout, n } = useMemo(() => {
    const names = [...new Set(rows.map((r) => r.name))]
    const kinds = [...new Set(rows.map((r) => `${r.runtime}|${r.threads}`))]
    const d: Data[] = kinds.map((k, i) => {
      const [r0, th] = k.split('|') as [string, string]
      const sub = rows.filter((r) => r.runtime === r0 && String(r.threads) === th)
      const off = (i - (kinds.length - 1) / 2) * (0.7 / Math.max(1, kinds.length))
      const nm = `${rt(r0).label}, ${th} thread${th === '1' ? '' : 's'}`
      return { type: 'scatter', mode: 'markers', name: nm, x: sub.map((r) => r.p50_us), y: sub.map((r) => names.indexOf(r.name) + off), marker: { size: 9, color: rt(r0).color, symbol: th === '1' ? 'circle' : 'diamond-open' },
        error_x: { type: 'data', symmetric: false, array: sub.map((r) => r.p99_us - r.p50_us), arrayminus: sub.map(() => 0), color: rt(r0).color, thickness: 1.5, width: 4 },
        customdata: sub.map((r) => `${modelName(r.name)}, ${nm}<br>p50 ${micros(r.p50_us)}, p95 ${micros(r.p95_us)}, p99 ${micros(r.p99_us)}`), hovertemplate: '%{customdata}<extra></extra>' }
    })
    const l: Partial<Layout> = { margin: { l: 10, r: 14, t: 8, b: 40 }, xaxis: { type: 'log', title: { text: 'Latency per call, µs (log scale)' } }, yaxis: { tickvals: names.map((_, i) => i), ticktext: names.map(modelName), range: [names.length - 0.5, -0.5], tickfont: { color: INK, size: 12 } } }
    return { data: d, layout: l, n: names.length }
  }, [rows])
  return (
    <>
      <Panel title="Inference latency by runtime" className="xl:col-span-2" note="Marker is p50, whisker reaches p99"><Plot data={data} layout={layout} label="Inference latency by model and runtime" minHeight={120 + n * 60} /></Panel>
      <Panel title="Inference measurements" className="xl:col-span-2" flush>
        <div className="overflow-auto"><table className="tbl"><thead><tr><th>Model</th><th>Runtime</th><th className="num">Threads</th><th className="num">p50</th><th className="num">p95</th><th className="num">p99</th><th className="num">First call</th><th className="num">Load</th><th className="num">Batched rows/s</th><th className="num">Peak memory</th><th className="num">Size</th><th className="num">Max rel. error</th></tr></thead>
          <tbody>{rows.map((r, i) => <tr key={i} className={r.name === chosen ? 'bg-raised' : ''}><td>{modelName(r.name)}{r.deployed && <span className="ml-2"><Tag tone="info">Deployed</Tag></span>}</td><td>{rt(r.runtime).label}</td><td className="num">{r.threads}</td><td className="num">{micros(r.p50_us)}</td><td className="num">{micros(r.p95_us)}</td><td className="num">{micros(r.p99_us)}</td><td className="num">{micros(r.first_us)}</td><td className="num">{r.load_ms === undefined ? 'n/a' : `${num(r.load_ms, 1)} ms`}</td><td className="num">{compact(r.batched_rows_per_s)}</td><td className="num">{r.peak_rss_mb === undefined ? 'n/a' : `${num(r.peak_rss_mb, 0)} MB`}</td><td className="num">{bytes(r.size_bytes)}</td><td className="num">{r.max_rel_err.toExponential(1)}</td></tr>)}</tbody></table></div>
      </Panel>
    </>
  )
}

interface P { name: string; x: number; y: number; size: number }
export function frontier<T extends { x: number; y: number }>(pts: T[]): T[] {
  let best = Infinity
  return [...pts].sort((a, b) => a.x - b.x || a.y - b.y).filter((p) => p.y < best && ((best = p.y), true))
}

function Pareto({ b, mode }: { b: Benchmarks | null; mode: Mode }) {
  const models = useModels(mode)
  const measured = mode !== 'synthetic' ? b?.inference?.rows.filter((r) => r.runtime === 'cpp' && r.threads === 1) : undefined
  const pts = useMemo<P[]>(() => (measured?.length ? measured : (models.data?.models ?? [])).map((m) => ({ name: m.name, x: m.p50_us, y: m.val_pinball, size: m.size_bytes })), [measured, models.data])
  const deployed = models.data?.deployed
  const { data, layout, front } = useMemo(() => {
    const f = frontier(pts)
    const d: Data[] = [
      { type: 'scatter', mode: 'lines', name: 'Pareto frontier', x: f.map((p) => p.x), y: f.map((p) => p.y), line: { shape: 'hv', color: '#a9b8c6', dash: 'dash', width: 1.5 }, hoverinfo: 'skip' },
      { type: 'scatter', mode: 'text+markers', name: 'Models', x: pts.map((p) => p.x), y: pts.map((p) => p.y), text: pts.map((p) => modelName(p.name) + (p.name === deployed ? ' (deployed)' : '')), textposition: 'top center', textfont: { color: INK, size: 12 }, cliponaxis: false,
        marker: { size: 13, color: pts.map((p) => familyColor(p.name)), symbol: pts.map((p) => (p.name === deployed ? 'star' : 'circle')), line: { color: '#0f1722', width: 2 } }, customdata: pts.map((p) => `${micros(p.x)}, ${sig(p.y, 4)} bps, ${bytes(p.size)}`), hovertemplate: '%{text}<br>%{customdata}<extra></extra>' },
    ]
    const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y), pad = (Math.max(...ys) - Math.min(...ys)) * 0.25 || 0.01
    const l: Partial<Layout> = { showlegend: false, margin: { l: 60, r: 20, t: 12, b: 44 }, xaxis: { type: 'log', range: [Math.log10(Math.min(...xs)) - 0.35, Math.log10(Math.max(...xs)) + 0.35], title: { text: 'Native C++ p50 latency, µs (log scale)' } }, yaxis: { range: [Math.min(...ys) - pad, Math.max(...ys) + pad], title: { text: 'Validation pinball loss, bps (lower is better)' } } }
    return { data: d, layout: l, front: f }
  }, [pts, deployed])
  return (
    <Panel title="Accuracy against inference latency" badge={mode} height={460} note={measured?.length ? 'Benchmark suite, one thread' : 'Timings recorded at model selection, one thread'} table={{ name: 'pareto', columns: ['model', 'p50_us', 'val_pinball_bps', 'size_bytes', 'on_frontier'], rows: pts.map((p) => [p.name, p.x, p.y, p.size, front.includes(p)]) }}>
      <Load r={models} empty={() => pts.length === 0 && 'No candidate models'}>{(m) => <><Plot data={data} layout={layout} label="Validation loss against native latency with the Pareto frontier" /><p className="text-xs text-mute">Lower left is better. The dashed line joins models that no other candidate beats on both axes. Star: deployed. Rule: {m.rule}.</p></>}</Load>
    </Panel>
  )
}
