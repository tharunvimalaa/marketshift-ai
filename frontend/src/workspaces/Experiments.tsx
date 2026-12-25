import { Play, Square } from 'lucide-react'
import { useState } from 'react'
import { KeyValues, Load, Notice, Panel, Select, Stat, Stats, Tag } from '../components/ui'
import { api, ApiError, url, useApi } from '../lib/api'
import { bytes, compact, int, isoShort, modelName, num, pct, seconds, sig, words } from '../lib/format'
import { useCtx } from '../lib/session'
import type { Experiment, ExperimentDetail, Job, Jobs, Mode, SystemMetrics } from '../lib/types'

export default function Experiments() {
  const ctx = useCtx()
  const mode: Mode = ctx.mode === 'live' ? 'historical' : ctx.mode
  return <div className="flex min-w-0 flex-col gap-3"><Tasks /><Registry mode={mode} /></div>
}

const TONE = { running: 'info', succeeded: 'good', failed: 'bad', cancelled: 'warn' } as const

function Tasks() {
  const [fast, setFast] = useState(false)
  const jobs = useApi<Jobs>(url('/jobs'), { poll: fast ? 1500 : 10_000, scope: 'jobs' })
  const sys = useApi<SystemMetrics>(url('/system/metrics'), { poll: 3000, scope: 'sys-exp' })
  const [confirm, setConfirm] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [problem, setProblem] = useState<string | null>(null)
  const list = jobs.data?.jobs ?? []
  const running = list.find((j) => j.status === 'running')
  const act = async (path: string, init: RequestInit) => {
    setBusy(true); setProblem(null)
    try { await api<Job>(path, init); setFast(true) } catch (e) { setProblem(e instanceof ApiError ? e.message : String(e)) }
    setBusy(false); setConfirm(null); jobs.reload()
  }
  return (
    <div className="grid min-w-0 gap-3 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.3fr)]">
      <Panel title="Start a local task" note="Fixed templates only. Nothing starts by itself.">
        <Load r={jobs}>{(d) => (
          <ul className="flex flex-col gap-2">{d.templates.map((t) => (
            <li key={t.id} className="flex flex-wrap items-center gap-2 border-b border-line/50 pb-2">
              <div className="min-w-0 flex-1 basis-48"><p>{t.title}</p><p className="text-xs text-mute">Expected duration {t.minutes} min</p></div>
              {confirm === t.id ? <>
                <span className="text-gold">Uses this machine's CPU for about {t.minutes} min.</span>
                <button className="btn border-cyan" disabled={busy} onClick={() => void act(url('/jobs'), { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ template: t.id }) })}>Start now</button>
                <button className="btn" onClick={() => setConfirm(null)}>Do not start</button>
              </> : <button className="btn" disabled={!!running || busy} aria-label={`Start ${t.title}`} onClick={() => setConfirm(t.id)}><Play size={13} aria-hidden />Start</button>}
            </li>
          ))}</ul>
        )}</Load>
        {running && <p className="mt-2 text-soft">One task runs at a time.</p>}
        {problem && <p className="mt-2 text-bad" role="alert">{problem}</p>}
        <div className="mt-3 border-t border-line pt-3"><Load r={sys}>{(s) => <Stats className="grid-cols-2 sm:grid-cols-4"><Stat label="Machine CPU" value={`${num(s.host.cpu_percent, 0)}%`} /><Stat label="Machine memory" value={`${num(s.host.memory_percent, 0)}%`} sub={`of ${num(s.host.memory_total_gb, 0)} GB`} /><Stat label="API memory" value={`${num(s.process.rss_mb, 0)} MB`} /><Stat label="Free disk" value={`${num(s.host.disk_free_gb, 0)} GB`} /></Stats>}</Load></div>
      </Panel>
      <Panel title="Tasks of this API session">
        {list.length === 0 ? <Load r={jobs}>{() => <Notice kind="empty" title="No tasks have been started">Runs started on the command line are not listed here. Their results appear in the registry below.</Notice>}</Load> : (
          <ul className="flex flex-col gap-3">{list.map((j) => (
            <li key={j.id} className="rounded border border-line p-2.5"><div className="flex flex-wrap items-center gap-2"><Tag tone={TONE[j.status as keyof typeof TONE] ?? 'plain'}>{words(j.status)}</Tag><span className="font-medium">{jobs.data?.templates.find((t) => t.id === j.template)?.title ?? j.template}</span><span className="text-mute">{isoShort(new Date(j.started * 1000).toISOString())} UTC{j.finished !== null && `, ${seconds(j.finished - j.started)}`}{j.returncode !== null && `, exit code ${j.returncode}`}</span>
              {j.status === 'running' && <button className="btn ml-auto" disabled={busy} onClick={() => void act(url(`/jobs/${j.id}`), { method: 'DELETE' })}><Square size={12} aria-hidden />Cancel task</button>}</div>
              <pre className="mt-2 max-h-48 overflow-auto rounded bg-page p-2 font-mono text-xs text-soft" tabIndex={0} aria-label="Last log lines">{j.log_tail.join('\n') || 'No output yet'}</pre></li>
          ))}</ul>
        )}
      </Panel>
    </div>
  )
}

function Registry({ mode }: { mode: Mode }) {
  const ex = useApi<{ experiments: Experiment[] }>(url('/experiments', { mode }), { cache: true })
  const [kind, setKind] = useState('all')
  const [find, setFind] = useState('')
  const [open, setOpen] = useState<string | null>(null)
  const all = ex.data?.experiments ?? []
  const rows = all.filter((e) => (kind === 'all' || e.kind === kind) && `${e.id} ${e.model ?? ''} ${e.dataset ?? ''}`.toLowerCase().includes(find.toLowerCase())).sort((a, b) => b.created.localeCompare(a.created))
  const cur = rows.find((e) => e.id === open) ?? rows[0]
  return (
    <div className="grid min-w-0 gap-3 xl:grid-cols-[minmax(0,1.6fr)_minmax(0,1fr)]">
      <Panel title="Completed experiments" badge={mode} height={520} flush note={ex.data ? `${rows.length} of ${all.length}` : undefined} table={{ name: `experiments-${mode}`, columns: ['id', 'kind', 'dataset', 'created', 'code', 'config_hash', 'train_seconds', 'params', 'val_pinball_bps', 'checkpoint'], rows: rows.map((e) => [e.id, e.kind, e.dataset, e.created, e.code, e.config_hash, e.train_seconds, e.params, e.val?.pinball, e.checkpoint]) }}
        actions={<><Select label="Type" value={kind} onChange={setKind} options={[{ value: 'all', label: 'All' }, ...[...new Set(all.map((e) => e.kind))].map((k) => ({ value: k, label: words(k) }))]} /><input className="field w-36" type="search" aria-label="Filter experiments" placeholder="Filter" value={find} onChange={(e) => setFind(e.target.value)} /></>}>
        <Load r={ex} empty={() => all.length === 0 ? 'No experiments are registered yet' : rows.length === 0 && 'No experiment matches the filter'}>{() => <table className="tbl"><thead><tr><th>Experiment</th><th>Type</th><th>Created, UTC</th><th className="num">Validation pinball, bps</th><th className="num">Coverage</th><th className="num">Training time</th><th className="num">Parameters</th><th>Code</th></tr></thead>
          <tbody>{rows.map((e) => <tr key={e.id} className={e.id === cur?.id ? 'bg-raised' : ''}><td><button className="hover:text-cyan" aria-pressed={e.id === cur?.id} onClick={() => setOpen(e.id)}>{e.id}</button></td><td>{words(e.kind)}</td><td>{isoShort(e.created)}</td><td className="num">{sig(e.val?.pinball, 4)}</td><td className="num">{pct(e.val?.coverage)}</td><td className="num">{seconds(e.train_seconds)}</td><td className="num">{e.params === null ? 'n/a' : compact(e.params)}</td><td>{e.code}</td></tr>)}</tbody></table>}</Load>
      </Panel>
      <Panel title="Configuration" badge={mode} height={520} note={cur?.id}>{cur ? <Detail id={cur.id} mode={mode} /> : <Notice kind="empty" title="Select an experiment" />}</Panel>
    </div>
  )
}

function Detail({ id, mode }: { id: string; mode: Mode }) {
  const d = useApi<ExperimentDetail>(url(`/experiments/${id}`, { mode }), { cache: true })
  return <Load r={d}>{(e) => (
    <div className="flex flex-col gap-3">
      <KeyValues rows={[['Status', <Tag key="s" tone="good">Completed</Tag>], ['Model version', e.model ? modelName(e.model) : 'n/a'], ['Checkpoint', e.checkpoint ? <code className="font-mono text-xs">{e.checkpoint}</code> : 'n/a'], ['Training time', seconds(e.train_seconds)], ['Decisions', e.n_train ? `${int(e.n_train)} training, ${int(e.n_val)} validation` : 'n/a'], ['Device', e.device ?? 'CPU'], ['Hardware', e.hardware], ['Config hash', e.config_hash], ['Data hash', e.data_manifest_hash]]} />
      <pre className="overflow-auto rounded bg-page p-2 font-mono text-xs text-soft" tabIndex={0} aria-label="Configuration">{JSON.stringify(e.config, null, 2)}</pre>
      <p className="text-xs text-mute">{bytes(JSON.stringify(e.config).length)} of configuration, stored with the run.</p>
    </div>
  )}</Load>
}
