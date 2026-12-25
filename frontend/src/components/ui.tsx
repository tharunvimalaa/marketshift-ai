import { AlertTriangle, CircleDashed, Clock, Download, FlaskConical, History as HistoryIcon, Maximize2, Minimize2, PlugZap, Radio, RefreshCw, Table2 } from 'lucide-react'
import { useEffect, useId, useRef, useState, type KeyboardEvent, type PointerEvent, type ReactNode } from 'react'
import type { ApiError, Result } from '../lib/api'
import { download, toCsv, type Cell } from '../lib/export'
import { producer } from '../lib/reasons'
import { useStore } from '../lib/store'
import type { Mode } from '../lib/types'

export const MODE_INFO: Record<Mode, { label: string; long: string; Icon: typeof Radio; cls: string }> = {
  live: { label: 'Live', long: 'Live public feed', Icon: Radio, cls: 'text-good border-good/60' },
  historical: { label: 'Replay', long: 'Recorded market data', Icon: HistoryIcon, cls: 'text-cyan border-cyan/60' },
  synthetic: { label: 'Synthetic', long: 'Generated data', Icon: FlaskConical, cls: 'text-gold border-gold/70 hatch' },
}

export function ModeBadge({ mode }: { mode: Mode }) {
  const { label, Icon, cls } = MODE_INFO[mode]
  return <span className={`inline-flex shrink-0 items-center gap-1 rounded border px-1.5 text-2xs leading-[18px] ${cls}`} data-testid={`badge-${mode}`}><Icon size={11} aria-hidden />{label}</span>
}

type Tone = 'good' | 'bad' | 'warn' | 'info' | 'plain'
const TONES: Record<Tone, string> = {
  good: 'text-good border-good/50', bad: 'text-bad border-bad/50', warn: 'text-gold border-gold/50', info: 'text-cyan border-cyan/50', plain: 'text-soft border-edge/60',
}
export const Tag = ({ tone = 'plain', children, title }: { tone?: Tone; children: ReactNode; title?: string }) => (
  <span title={title} className={`inline-flex shrink-0 items-center gap-1 rounded border px-1.5 text-2xs leading-[18px] ${TONES[tone]}`}>{children}</span>
)

// ---- states -------------------------------------------------------------------------------------------------
export function Notice({ kind, title, children, action }: { kind: 'empty' | 'error' | 'missing' | 'offline' | 'stale'; title: string; children?: ReactNode; action?: ReactNode }) {
  const Icon = { empty: CircleDashed, error: AlertTriangle, missing: Clock, offline: PlugZap, stale: Clock }[kind]
  const tone = kind === 'error' || kind === 'offline' ? 'text-bad' : kind === 'empty' ? 'text-mute' : 'text-gold'
  return (
    <div className="flex min-h-28 flex-1 flex-col items-center justify-center gap-1.5 p-4 text-center" role={kind === 'error' || kind === 'offline' ? 'alert' : 'status'} data-state={kind}>
      <Icon size={18} className={tone} aria-hidden />
      <p className="font-medium">{title}</p>
      {children && <div className="max-w-[56ch] text-soft">{children}</div>}
      {action}
    </div>
  )
}

export function ErrorState({ error, reload }: { error: ApiError; reload?: () => void }) {
  const mode = useStore((s) => s.mode) ?? 'synthetic'
  const retry = reload && <button className="btn mt-1" onClick={reload}><RefreshCw size={13} aria-hidden />Retry</button>
  if (error.kind === 'offline') return <Notice kind="offline" title="API unreachable" action={retry}>No response from the local MarketShift API. This panel reloads when it is back.</Notice>
  if (error.kind === 'not_ready') {
    const cmd = producer(error.message, mode)
    return <Notice kind="missing" title="Not available yet" action={retry}><p className="break-words">{error.message}</p>{cmd && <p className="mt-1">Produced by <code className="font-mono text-ink">{cmd}</code></p>}</Notice>
  }
  if (error.kind === 'not_found') return <Notice kind="empty" title="No data"><p>{error.message}</p></Notice>
  return <Notice kind="error" title="Request rejected" action={retry}><p>{error.message}</p></Notice>
}

export const Loading = ({ label = 'Loading' }: { label?: string }) => (
  <div className="flex min-h-28 flex-1 items-center justify-center gap-2 text-mute" role="status" data-state="loading">
    <span className="size-3.5 animate-spin rounded-full border-2 border-edge border-t-cyan" aria-hidden />{label}
  </div>
)

/** Renders loading, error, missing, stale and empty states, and otherwise the data. */
export function Load<T>({ r, children, empty, label }: { r: Result<T>; children: (d: T) => ReactNode; empty?: (d: T) => string | false; label?: string }) {
  if (r.data === null) return r.error ? <ErrorState error={r.error} reload={r.reload} /> : r.loading ? <Loading label={label} /> : <Notice kind="empty" title="Nothing selected" />
  const e = empty?.(r.data)
  return (
    <>
      {r.stale && <p className="flex items-center gap-1.5 border-b border-gold/40 px-3 py-1 text-gold" role="status" data-state="stale"><Clock size={12} aria-hidden />Stale: the API stopped responding, so these are the last values received.</p>}
      {e ? <Notice kind="empty" title={e} /> : children(r.data)}
    </>
  )
}

// ---- panel --------------------------------------------------------------------------------------------------
export interface TableSpec { columns: string[]; rows: Cell[][]; name: string }

interface PanelProps {
  title: string; children: ReactNode; note?: ReactNode; actions?: ReactNode; className?: string
  /** Panels that show model output or metrics carry the data-mode badge. */
  badge?: Mode | undefined
  /** Initial body height in pixels; the panel becomes resizable and the height is remembered. */
  height?: number; table?: TableSpec | null | undefined; exportable?: boolean; flush?: boolean
}

export function Panel({ title, children, note, actions, className = '', badge, height, table, exportable = true, flush }: PanelProps) {
  const id = useId()
  const [full, setFull] = useState(false)
  const [asTable, setAsTable] = useState(false)
  const saved = useStore((s) => s.heights[title])
  const h = height ? (saved ?? height) : undefined
  const ref = useRef<HTMLElement>(null)
  useEffect(() => {
    if (!full) return
    const f = (e: globalThis.KeyboardEvent) => { if (e.key === 'Escape') setFull(false) }
    window.addEventListener('keydown', f)
    document.body.style.overflow = 'hidden'
    return () => { window.removeEventListener('keydown', f); document.body.style.overflow = '' }
  }, [full])
  return (
    <section ref={ref} aria-labelledby={id} className={`flex min-w-0 flex-col border border-line bg-panel ${full ? 'fixed inset-0 z-50' : `relative rounded-md ${className}`}`}>
      <header className="flex min-h-9 flex-wrap items-center gap-x-2 gap-y-1 border-b border-line px-3 py-1">
        <h2 id={id} className="font-semibold">{title}</h2>
        {badge && <ModeBadge mode={badge} />}
        {note && <div className="hidden min-w-0 flex-1 basis-0 truncate text-xs text-mute sm:block" title={typeof note === 'string' ? note : undefined}>{note}</div>}
        <div className="ml-auto flex flex-wrap items-center gap-1">
          {actions}
          {table && <button className="btn-icon" aria-pressed={asTable} aria-label={`${asTable ? 'Show chart' : 'Show table'}: ${title}`} title={asTable ? 'Show chart' : 'Show table'} onClick={() => setAsTable(!asTable)}><Table2 size={14} aria-hidden /></button>}
          {table && exportable && asTable && <ExportButtons spec={table} />}
          <button className="btn-icon" aria-label={`${full ? 'Exit full screen' : 'Full screen'}: ${title}`} title={full ? 'Exit full screen (Esc)' : 'Full screen'} onClick={() => setFull(!full)}>
            {full ? <Minimize2 size={14} aria-hidden /> : <Maximize2 size={14} aria-hidden />}
          </button>
        </div>
      </header>
      <div className={`flex min-h-0 min-w-0 flex-col ${flush ? '' : 'p-3'} ${full ? 'flex-1 overflow-auto' : h ? 'overflow-auto' : 'flex-1'}`} style={h && !full ? { height: h } : undefined}>
        {asTable && table ? <DataTable spec={table} /> : children}
      </div>
      {h && !full && <ResizeHandle title={title} height={h} />}
    </section>
  )
}

function ResizeHandle({ title, height }: { title: string; height: number }) {
  const set = useStore((s) => s.set)
  const from = useRef<{ y: number; h: number } | null>(null)
  const apply = (h: number) => set({ heights: { ...useStore.getState().heights, [title]: Math.round(Math.min(1600, Math.max(120, h))) } })
  const key = (e: KeyboardEvent) => {
    const d = e.key === 'ArrowDown' ? 24 : e.key === 'ArrowUp' ? -24 : 0
    if (d) { e.preventDefault(); apply(height + d) }
  }
  const down = (e: PointerEvent<HTMLDivElement>) => { from.current = { y: e.clientY, h: height }; e.currentTarget.setPointerCapture(e.pointerId) }
  return (
    <div role="separator" tabIndex={0} aria-orientation="horizontal" aria-label={`Resize ${title}`} aria-valuenow={height} aria-valuemin={120} aria-valuemax={1600}
      className="group absolute inset-x-0 -bottom-1 z-10 flex h-2 cursor-row-resize touch-none justify-center" onKeyDown={key} onPointerDown={down}
      onPointerMove={(e) => { if (from.current) apply(from.current.h + e.clientY - from.current.y) }} onPointerUp={() => { from.current = null }}>
      <span className="h-0.5 w-10 self-center rounded bg-edge/60 group-hover:bg-cyan" />
    </div>
  )
}

export function DataTable({ spec }: { spec: TableSpec }) {
  const shown = spec.rows.slice(0, 1000)
  return (
    <div className="min-h-0 flex-1 overflow-auto">
      <table className="tbl"><thead><tr>{spec.columns.map((c) => <th key={c}>{c}</th>)}</tr></thead>
        <tbody>{shown.map((r, i) => <tr key={i}>{r.map((v, j) => <td key={j} className={typeof v === 'number' ? 'num' : ''}>{v === null || v === undefined ? 'n/a' : typeof v === 'number' ? v.toLocaleString('en-US', { maximumSignificantDigits: 7, useGrouping: Math.abs(v) < 1e12 }) : String(v)}</td>)}</tr>)}</tbody>
      </table>
      {shown.length < spec.rows.length && <p className="p-2 text-mute">First {shown.length} of {spec.rows.length} rows. Exports contain all rows.</p>}
    </div>
  )
}

export function ExportButtons({ spec }: { spec: TableSpec }) {
  return (
    <>
      <button className="btn" onClick={() => download(`${spec.name}.csv`, toCsv(spec.columns, spec.rows), 'text/csv')}><Download size={13} aria-hidden />CSV</button>
      <button className="btn" onClick={() => download(`${spec.name}.json`, JSON.stringify(spec.rows.map((r) => Object.fromEntries(spec.columns.map((c, i) => [c, r[i] ?? null]))), null, 1), 'application/json')}><Download size={13} aria-hidden />JSON</button>
    </>
  )
}

// ---- controls -----------------------------------------------------------------------------------------------
export interface Option { value: string; label: string; disabled?: boolean }
export function Select({ label, value, options, onChange, disabled, hideLabel, className = '' }: { label: string; value: string; options: Option[]; onChange: (v: string) => void; disabled?: boolean; hideLabel?: boolean; className?: string }) {
  return (
    <label className={`flex min-w-0 items-center gap-1.5 ${className}`}>
      {!hideLabel && <span className="text-xs text-mute">{label}</span>}
      <select className="field min-w-0" aria-label={label} value={value} disabled={disabled} onChange={(e) => onChange(e.target.value)}>
        {options.map((o) => <option key={o.value} value={o.value} disabled={o.disabled}>{o.label}</option>)}
      </select>
    </label>
  )
}

export function Segmented<T extends string>({ label, value, options, onChange }: { label: string; value: T; options: { value: T; label: ReactNode; title?: string }[]; onChange: (v: T) => void }) {
  return (
    <div role="group" aria-label={label} className="inline-flex shrink-0 rounded border border-edge/60 bg-raised">
      {options.map((o) => (
        <button key={o.value} aria-pressed={o.value === value} title={o.title} onClick={() => onChange(o.value)}
          className={`inline-flex h-[26px] items-center gap-1 px-2 transition-colors first:rounded-l last:rounded-r ${o.value === value ? 'bg-[#1d4a56] text-ink' : 'text-soft hover:text-ink'}`}>{o.label}</button>
      ))}
    </div>
  )
}

export function Tabs<T extends string>({ label, value, tabs, onChange }: { label: string; value: T; tabs: { value: T; label: string }[]; onChange: (v: T) => void }) {
  const move = (e: KeyboardEvent) => {
    const d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0
    if (!d) return
    const i = tabs.findIndex((t) => t.value === value)
    const next = tabs[(i + d + tabs.length) % tabs.length]
    if (next) { onChange(next.value); (e.currentTarget.querySelector(`[data-tab="${next.value}"]`) as HTMLElement | null)?.focus() }
  }
  return (
    <div role="tablist" aria-label={label} className="flex max-w-full gap-1 overflow-x-auto border-b border-line" onKeyDown={move}>
      {tabs.map((t) => (
        <button key={t.value} role="tab" data-tab={t.value} aria-selected={t.value === value} tabIndex={t.value === value ? 0 : -1} onClick={() => onChange(t.value)}
          className={`-mb-px h-8 shrink-0 border-b-2 px-3 whitespace-nowrap transition-colors ${t.value === value ? 'border-cyan text-ink' : 'border-transparent text-soft hover:text-ink'}`}>{t.label}</button>
      ))}
    </div>
  )
}

export function Check({ label, checked, onChange, disabled }: { label: ReactNode; checked: boolean; onChange: (v: boolean) => void; disabled?: boolean }) {
  return <label className="inline-flex cursor-pointer items-center gap-1.5"><input type="checkbox" className="size-3.5 accent-[#0ea5b7]" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />{label}</label>
}

// ---- values -------------------------------------------------------------------------------------------------
export function Stat({ label, value, sub, tone }: { label: string; value: ReactNode; sub?: ReactNode; tone?: 'good' | 'bad' | 'gold' }) {
  return (
    <div className="min-w-0">
      <dt className="text-xs text-mute">{label}</dt>
      <dd className={`break-words text-[15px] font-medium ${tone === 'good' ? 'text-good' : tone === 'bad' ? 'text-bad' : tone === 'gold' ? 'text-gold' : ''}`}>{value}</dd>
      {sub && <dd className="text-xs text-mute">{sub}</dd>}
    </div>
  )
}
export const Stats = ({ children, className = 'grid-cols-2 sm:grid-cols-4' }: { children: ReactNode; className?: string }) => <dl className={`grid gap-x-4 gap-y-2.5 ${className}`}>{children}</dl>

export function KeyValues({ rows }: { rows: [string, ReactNode][] }) {
  return (
    <dl className="grid grid-cols-[minmax(7rem,auto)_1fr] gap-x-4 gap-y-1">
      {rows.map(([k, v]) => <div key={k} className="contents"><dt className="text-mute">{k}</dt><dd className="min-w-0 break-words">{v ?? 'n/a'}</dd></div>)}
    </dl>
  )
}
export const Swatch = ({ color, dashed }: { color: string; dashed?: boolean }) => (
  <span aria-hidden className="inline-block w-4 shrink-0 border-t-2 align-middle" style={{ borderColor: color, borderStyle: dashed ? 'dashed' : 'solid' }} />
)
