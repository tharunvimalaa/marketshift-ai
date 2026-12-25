import type { Data, Layout } from 'plotly.js'
import { useEffect, useMemo, useState } from 'react'
import { Plot } from '../components/Plot'
import { Load, Notice, Panel, Select, Stat, Stats, Tag } from '../components/ui'
import { api, ApiError, url, useApi, useConnection } from '../lib/api'
import { int, micros, num, pct, seconds, words } from '../lib/format'
import { useModels } from '../lib/session'
import { useStore } from '../lib/store'
import { C } from '../lib/theme'
import type { Ready, SystemMetrics } from '../lib/types'

interface Pt { t: number; cpu: number; mem: number; msgs: number }
const CHECKS: Record<string, string> = { features: 'Prepared sessions', selection: 'Model selection', metrics: 'Evaluation results', simulations: 'Simulations', model: 'Model loads for inference' }

export default function System() {
  const sys = useApi<SystemMetrics>(url('/system/metrics'), { poll: 2000, scope: 'sys' })
  const [hist, setHist] = useState<Pt[]>([])
  const d = sys.data
  useEffect(() => {
    if (!d) return
    const id = setTimeout(() => setHist((h) => [...h, { t: Date.now(), cpu: d.host.cpu_percent, mem: d.process.rss_mb, msgs: d.live.messages }].slice(-150)), 0)
    return () => clearTimeout(id)
  }, [d])
  const state = useConnection((s) => s.state)
  if (!d) return <Panel title="System status"><Load r={sys}>{() => null}</Load></Panel>
  return (
    <div className="grid min-w-0 gap-3 xl:grid-cols-2">
      <Panel title="API">
        <div className="mb-3 flex flex-wrap gap-2"><Tag tone={state === 'up' && !sys.stale ? 'good' : 'bad'}>{state === 'up' && !sys.stale ? 'Healthy' : 'Not responding'}</Tag><Tag>{`Up ${seconds(d.api.uptime_s)}`}</Tag></div>
        <Stats><Stat label="Response time, p50" value={`${num(d.api.latency_ms.p50, 1)} ms`} /><Stat label="p95" value={`${num(d.api.latency_ms.p95, 1)} ms`} /><Stat label="p99" value={`${num(d.api.latency_ms.p99, 1)} ms`} /><Stat label="Server errors" value={int(d.api.requests['5xx'] ?? 0)} sub={`of ${int(Object.values(d.api.requests).reduce((a, b) => a + b, 0))} requests`} /><Stat label="API memory" value={`${num(d.process.rss_mb, 0)} MB`} /><Stat label="API CPU" value={`${num(d.process.cpu_percent, 0)}%`} sub={`${d.process.threads} threads`} /><Stat label="Machine CPU" value={`${num(d.host.cpu_percent, 0)}%`} /><Stat label="Machine memory" value={`${num(d.host.memory_percent, 0)}%`} sub={`${num(d.host.disk_free_gb, 0)} GB disk free`} /></Stats>
        <p className="mt-2 text-xs text-mute">Not-ready answers (503) for missing results are not counted as errors.</p>
      </Panel>
      <Readiness />
      <Feed d={d} reload={sys.reload} />
      <History hist={hist} />
      <Engines d={d} />
      <Reconnects d={d} />
      <Logs d={d} />
    </div>
  )
}

function Readiness() {
  // /ready answers 503 with a full body when nothing is complete, so it is read directly.
  const [r, setR] = useState<Ready | null>(null)
  const epoch = useConnection((s) => s.epoch)
  useEffect(() => {
    let stop = false
    const go = () => { void fetch('/ready').then((x) => x.json() as Promise<Ready>).then((x) => { if (!stop) setR(x) }).catch(() => undefined) }
    go()
    const id = setInterval(go, 15_000)
    return () => { stop = true; clearInterval(id) }
  }, [epoch])
  const mode = useStore((s) => s.mode) ?? 'synthetic'
  const m = useModels(mode)
  const modes = Object.entries(r?.modes ?? {})
  return (
    <Panel title="Inference readiness" flush>
      {modes.length ? <div className="overflow-auto"><table className="tbl"><thead><tr><th>Component</th>{modes.map(([k]) => <th key={k}>{k === 'historical' ? 'Real data' : words(k)}</th>)}</tr></thead>
        <tbody>{Object.entries(CHECKS).map(([k, label]) => <tr key={k}><td>{label}</td>{modes.map(([n, v]) => <td key={n}><Tag tone={v[k] ? 'good' : 'warn'}>{v[k] ? 'Ready' : 'Missing'}</Tag></td>)}</tr>)}</tbody></table></div> : <Notice kind="empty" title="Readiness unknown" />}
      <p className="px-3 py-2 text-soft">{mode === 'live' ? 'Study model (live models are listed per instrument)' : 'Deployed model in this mode'}: {m.data ? `hf-${m.data.deployed}, frozen ${m.data.frozen_at.slice(0, 16).replace('T', ' ')} UTC` : m.error ? 'none yet' : 'loading'}</p>
    </Panel>
  )
}

function Feed({ d, reload }: { d: SystemMetrics; reload: () => void }) {
  const l = d.live
  const [problem, setProblem] = useState<string | null>(null)
  const act = async (a: 'start' | 'stop') => { setProblem(null); try { await api(url(`/live/${a}`), { method: 'POST' }) } catch (e) { setProblem(e instanceof ApiError ? e.message : String(e)) } reload() }
  const stale = l.running && l.connected && (l.last_message_age_s ?? 0) > 10
  return (
    <Panel title="Live feed" note="Public Coinbase market data" actions={<button className="btn" onClick={() => void act(l.running ? 'stop' : 'start')}>{l.running ? 'Disconnect feed' : 'Connect feed'}</button>}>
      <div className="mb-3 flex flex-wrap gap-2"><Tag tone={!l.running ? 'plain' : !l.connected ? 'bad' : stale ? 'warn' : 'good'}>{!l.running ? 'Idle' : !l.connected ? 'Disconnected' : stale ? 'Stale' : 'Connected'}</Tag>{l.model_error && <Tag tone="warn">No live forecasts</Tag>}</div>
      <Stats><Stat label="Last message" value={l.last_message_age_s === null ? 'none yet' : `${num(l.last_message_age_s, 1)} s ago`} /><Stat label="Messages" value={int(l.messages)} /><Stat label="Book updates" value={int(l.events.update ?? 0)} /><Stat label="Trades" value={int(l.events.trades ?? 0)} /><Stat label="Reconnections" value={int(l.reconnects)} /><Stat label="Sequence gaps" value={int(l.sequence_gaps)} /><Stat label="Dropped for slow readers" value={int(l.dropped_messages)} /></Stats>
      {!l.running && <p className="mt-2 text-xs text-mute">The feed starts when Live mode is opened and stops after 5 minutes without readers.</p>}
      {l.last_error && <p className="mt-2 text-gold">Last error: {l.last_error}</p>}
      {l.model_error && <p className="mt-2 text-gold">Model: {l.model_error}</p>}
      {l.model_note && <p className="mt-2 text-gold">Model: {l.model_note}.</p>}
      {problem && <p className="mt-2 text-bad" role="alert">{problem}</p>}
    </Panel>
  )
}

function History({ hist }: { hist: Pt[] }) {
  const mk = useMemo(() => {
    const x = hist.map((p) => new Date(p.t).toISOString().slice(0, 23))
    const f = (y: (number | null)[], unit: string, color: string): { data: Data[]; layout: Partial<Layout> } => ({ data: [{ type: 'scatter', mode: 'lines', x, y, line: { color, width: 2 }, hovertemplate: `%{x|%H:%M:%S} UTC: %{y:.3g} ${unit}<extra></extra>` }], layout: { margin: { l: 48, r: 10, t: 6, b: 30 }, xaxis: { type: 'date', tickformat: '%H:%M:%S', nticks: 4 }, yaxis: { title: { text: unit }, rangemode: 'tozero' } } })
    return { cpu: f(hist.map((p) => p.cpu), 'Machine CPU, %', C.cyan), thr: f(hist.map((p, i) => { const q = hist[i - 1]; return q && p.t > q.t && p.msgs >= q.msgs ? (1000 * (p.msgs - q.msgs)) / (p.t - q.t) : null }), 'Feed messages/s', C.gold) }
  }, [hist])
  return <Panel title="Load since this page opened">{hist.length > 1 ? <div className="grid min-h-0 flex-1 gap-2 sm:grid-cols-2"><Plot {...mk.cpu} label="Machine CPU over time" minHeight={190} /><Plot {...mk.thr} label="Feed messages per second over time" minHeight={190} /></div> : <Notice kind="empty" title="Collecting samples" />}</Panel>
}

function Engines({ d }: { d: SystemMetrics }) {
  const e = Object.entries(d.live.instruments)
  const keys = ['events', 'book_events', 'trades', 'samples', 'dropped', 'crossed_events', 'timestamp_regressions', 'invalid_samples', 'stale_samples', 'window_resets']
  return (
    <Panel title="Native C++ engine" note="One streaming engine per instrument" flush>
      {e.length ? <div className="overflow-auto"><table className="tbl"><thead><tr><th>Counter</th>{e.map(([k]) => <th key={k} className="num">{k}</th>)}</tr></thead><tbody>
        <tr><td>Order book</td>{e.map(([k, v]) => <td key={k} className="num"><Tag tone={v.book_valid ? 'good' : 'warn'}>{v.book_valid ? 'Valid' : 'Not synchronised'}</Tag></td>)}</tr>
        <tr><td>Forecast model</td>{e.map(([k, v]) => <td key={k} className="num">{v.model ?? 'none'}</td>)}</tr>
        <tr><td>Last event</td>{e.map(([k, v]) => <td key={k} className="num">{v.last_event_age_s === null ? 'none yet' : `${micros(1e6 * Math.max(0, v.last_event_age_s))} ago`}</td>)}</tr>
        <tr><td>Matured forecasts</td>{e.map(([k, v]) => <td key={k} className="num">{int(v.matured)}</td>)}</tr>
        <tr><td>Interval hit rate this session</td>{e.map(([k, v]) => <td key={k} className="num">{pct(v.interval_hit_rate)}</td>)}</tr>
        {keys.map((c) => <tr key={c}><td>{words(c)}</td>{e.map(([k, v]) => <td key={k} className="num">{int(v.engine[c])}</td>)}</tr>)}
      </tbody></table></div> : <Notice kind="empty" title="No streaming engine is running">Counters appear once the live feed is connected.</Notice>}
    </Panel>
  )
}

function Reconnects({ d }: { d: SystemMetrics }) {
  return (
    <Panel title="Connection history" {...(d.live.history.length ? { height: 330 } : {})} flush>
      {d.live.history.length ? <table className="tbl"><thead><tr><th>Time, UTC</th><th>Event</th><th>Detail</th></tr></thead><tbody>{[...d.live.history].reverse().map((h, i) => <tr key={i}><td>{new Date(h.ts * 1000).toISOString().slice(0, 19).replace('T', ' ')}</td><td><Tag tone={h.event === 'connected' ? 'good' : 'warn'}>{words(h.event)}</Tag></td><td className="whitespace-normal text-soft">{h.detail}</td></tr>)}</tbody></table> : <Notice kind="empty" title="No connections in this API session" />}
    </Panel>
  )
}

function Logs({ d }: { d: SystemMetrics }) {
  const [level, setLevel] = useState('all')
  const rows = d.logs.filter((l) => level === 'all' || (level === 'problems' ? l.level !== 'INFO' && l.level !== 'DEBUG' : l.level === level))
  return (
    <Panel title="Application log" className="xl:col-span-2" height={300} flush actions={<Select label="Level" value={level} onChange={setLevel} options={[{ value: 'all', label: 'All' }, { value: 'problems', label: 'Warnings and errors' }, { value: 'INFO', label: 'Information' }]} />}>
      {rows.length ? <table className="tbl"><thead><tr><th>Time, UTC</th><th>Level</th><th>Source</th><th>Message</th></tr></thead><tbody>{[...rows].reverse().map((l, i) => <tr key={i}><td>{new Date(l.ts * 1000).toISOString().slice(0, 19).replace('T', ' ')}</td><td><Tag tone={l.level === 'ERROR' || l.level === 'CRITICAL' ? 'bad' : l.level === 'WARNING' ? 'warn' : 'plain'}>{words(l.level.toLowerCase())}</Tag></td><td className="text-soft">{l.logger}</td><td className="whitespace-normal">{l.message}</td></tr>)}</tbody></table> : <Notice kind="empty" title="No log entries at this level" />}
    </Panel>
  )
}
