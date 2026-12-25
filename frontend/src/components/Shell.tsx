import { Activity, BarChart3, Database, FlaskConical, Gauge, Keyboard, LineChart, Menu, PanelLeftClose, PanelLeftOpen, PlaySquare, Radar, SlidersHorizontal, X } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { useConnection, useApi, url } from '../lib/api'
import { clockTime, modelName, num, splitName, usdFull, sessionLabel } from '../lib/format'
import { effectiveClock, useBounds, useCtx, useModels, type Ctx } from '../lib/session'
import { useStore } from '../lib/store'
import type { Mode, SystemMetrics } from '../lib/types'
import { MODE_INFO, Segmented, Select, Tag } from './ui'

export const WORKSPACES = [
  { id: 'market', label: 'Market Terminal', Icon: LineChart, uses: ['asset', 'date', 'side', 'notional', 'horizon'] },
  { id: 'research', label: 'AI Research Laboratory', Icon: FlaskConical, uses: ['model'] },
  { id: 'simulation', label: 'Simulation Studio', Icon: PlaySquare, uses: ['asset', 'date'] },
  { id: 'performance', label: 'Performance Laboratory', Icon: Gauge, uses: ['model'] },
  { id: 'uncertainty', label: 'Uncertainty Intelligence', Icon: Radar, uses: ['asset', 'date', 'side', 'notional', 'horizon'] },
  { id: 'data', label: 'Market Data Explorer', Icon: Database, uses: ['asset', 'date'] },
  { id: 'experiments', label: 'Experiment Manager', Icon: BarChart3, uses: [] },
  { id: 'system', label: 'System Monitoring', Icon: Activity, uses: [] },
] as const
export type WorkspaceId = (typeof WORKSPACES)[number]['id']
type Control = 'asset' | 'date' | 'side' | 'notional' | 'horizon' | 'model'

function Nav({ current, collapsed, onPick }: { current: WorkspaceId; collapsed: boolean; onPick?: () => void }) {
  return (
    <nav aria-label="Workspaces">
      <ul className="flex flex-col gap-0.5 p-2">
        {WORKSPACES.map(({ id, label, Icon }, i) => (
          <li key={id}>
            <a href={`#/${id}`} onClick={onPick} aria-current={id === current ? 'page' : undefined} aria-label={label} title={collapsed ? `${label} (${i + 1})` : undefined}
              className={`flex h-9 items-center gap-2.5 rounded px-2.5 transition-colors ${id === current ? 'bg-raised text-ink shadow-[inset_2px_0_0_var(--color-cyan)]' : 'text-soft hover:bg-raised/60 hover:text-ink'}`}>
              <Icon size={16} className="shrink-0" aria-hidden />
              {!collapsed && <><span className="min-w-0 flex-1 truncate">{label}</span><kbd className="font-sans text-xs text-mute" aria-hidden>{i + 1}</kbd></>}
            </a>
          </li>
        ))}
      </ul>
    </nav>
  )
}

function Connection({ ctx, showClock }: { ctx: Ctx; showClock: boolean }) {
  const state = useConnection((s) => s.state)
  const live = ctx.mode === 'live'
  const sys = useApi<SystemMetrics>(live && state === 'up' ? url('/system/metrics') : null, { poll: 2000, scope: 'conn' })
  const l = sys.data?.live
  const saved = useStore((s) => s.clock)
  const { bounds } = useBounds(ctx)
  const clock = effectiveClock(saved, bounds)
  const age = l?.instruments[ctx.asset?.id ?? '']?.last_event_age_s ?? l?.last_message_age_s
  return (
    <div className="flex items-center gap-1.5" role="status" aria-label="Connection and freshness" data-testid="connection">
      <Tag tone={state === 'up' ? 'good' : state === 'down' ? 'bad' : 'warn'}>{state === 'up' ? 'API connected' : state === 'down' ? 'API disconnected' : 'Connecting'}</Tag>
      {state === 'up' && live && l && (
        <Tag tone={!l.running ? 'plain' : !l.connected ? 'bad' : typeof age === 'number' && age > 10 ? 'warn' : 'good'}>
          {!l.running ? 'Feed idle' : !l.connected ? 'Feed connecting' : typeof age === 'number' ? (age > 10 ? `Stale, ${num(age, 0)} s` : `Fresh, ${num(age, 1)} s`) : 'Awaiting data'}
        </Tag>
      )}
      {showClock && state === 'up' && !live && clock !== null && <Tag title="Data shown is as of the replay clock">As of {clockTime(clock)} UTC</Tag>}
    </div>
  )
}

function Controls({ ctx, uses }: { ctx: Ctx; uses: readonly Control[] }) {
  const { side, set, setAsset, setDate, setModel, model } = useStore()
  const models = useModels(ctx.mode)
  const d = ctx.assets.data
  const has = (c: Control) => uses.includes(c)
  const venue = ctx.asset?.exchange
  const chosen = model[ctx.mode]
  const list = models.data?.models ?? []
  const current = list.some((m) => m.name === chosen) ? chosen : models.data?.deployed
  return (
    <>
      {has('asset') && <Select label="Instrument" value={ctx.asset?.id ?? ''} disabled={!d?.assets.length} onChange={setAsset}
        options={d?.assets.map((a) => ({ value: a.id, label: `${a.id}, ${a.exchange === 'coinbase' ? 'Coinbase' : a.exchange}${a.reserved ? ' (reserved)' : ''}` })) ?? [{ value: '', label: 'n/a' }]} />}
      {has('date') && ctx.mode !== 'live' && <Select label="Session" value={ctx.date ?? ''} disabled={!ctx.asset?.sessions.length} onChange={setDate}
        options={ctx.asset?.sessions.map((s) => ({ value: s.date, label: `${sessionLabel(s.date)}, ${splitName(s.split).toLowerCase()}` })) ?? [{ value: '', label: 'n/a' }]} />}
      {has('side') && <Segmented label="Order side" value={side} options={[{ value: 'buy', label: 'Buy' }, { value: 'sell', label: 'Sell' }]} onChange={(v) => set({ side: v })} />}
      {has('notional') && <Select label="Order size" value={String(ctx.notional)} disabled={!d} onChange={(v) => set({ notional: Number(v) })} options={(d?.notionals ?? [ctx.notional]).map((n) => ({ value: String(n), label: usdFull(n) }))} />}
      {has('horizon') && <Select label="Horizon" className="[&_select]:w-20" value={String(ctx.horizon ?? '')} disabled={!d} onChange={() => undefined}
        options={d?.horizons_s.map((h) => ({ value: String(h), label: h === d.horizon_s ? `${h} s` : `${h} s (no forecast served)`, disabled: h !== d.horizon_s })) ?? [{ value: '', label: 'n/a' }]} />}
      {has('model') && <Select label="Model" value={current ?? ''} disabled={!list.length} onChange={setModel}
        options={list.length ? list.map((m) => ({ value: m.name, label: `${modelName(m.name)}${m.name === models.data?.deployed ? ' (deployed)' : ''}` })) : [{ value: '', label: models.loading ? 'Loading' : 'No model released yet' }]} />}
      {venue && has('asset') && <span className="sr-only">Venue: {venue}</span>}
    </>
  )
}

export function Shell({ current, children }: { current: WorkspaceId; children: React.ReactNode }) {
  const ctx = useCtx()
  const { navCollapsed, set, setMode } = useStore()
  const [drawer, setDrawer] = useState(false)
  const [filters, setFilters] = useState(false)
  const [keys, setKeys] = useState(false)
  const down = useConnection((s) => s.state === 'down')
  const main = useRef<HTMLElement>(null)
  const ws = WORKSPACES.find((w) => w.id === current) ?? WORKSPACES[0]

  useEffect(() => {
    const f = (e: KeyboardEvent) => {
      const t = e.target
      if (e.ctrlKey || e.metaKey || e.altKey || (t instanceof HTMLElement && t.closest('input:not([type=range]):not([type=checkbox]), select, textarea'))) return
      const w = /^[1-8]$/.test(e.key) ? WORKSPACES[Number(e.key) - 1] : undefined
      if (w) location.hash = `#/${w.id}`
      else if (e.key === '?') setKeys((v) => !v)
      else if (e.key === 'Escape') { setKeys(false); setDrawer(false) }
    }
    window.addEventListener('keydown', f)
    return () => window.removeEventListener('keydown', f)
  }, [])
  useEffect(() => { document.title = `${ws.label} | MarketShift Terminal`; main.current?.scrollTo(0, 0) }, [ws.label])

  const stripe = { live: 'border-t-good', historical: 'border-t-cyan', synthetic: 'border-t-gold' }[ctx.mode]
  return (
    <div className={`flex min-h-dvh border-t-2 ${stripe}`} data-mode={ctx.mode}>
      <a href="#main" onClick={(e) => { e.preventDefault(); main.current?.focus() }} className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:bg-raised focus:p-2">Skip to workspace</a>
      <aside className={`sticky top-0 hidden h-dvh shrink-0 flex-col border-r border-line bg-panel md:flex ${navCollapsed ? 'w-[52px]' : 'w-[232px]'}`}>
        <div className="flex h-12 items-center border-b border-line px-3 font-semibold">{navCollapsed ? <span aria-label="MarketShift">MS</span> : 'MarketShift Terminal'}</div>
        <div className="min-h-0 flex-1 overflow-y-auto"><Nav current={current} collapsed={navCollapsed} /></div>
        <div className={`flex border-t border-line p-2 ${navCollapsed ? 'flex-col' : 'justify-between'}`}>
          <button className="btn-icon" aria-label="Keyboard shortcuts" title="Keyboard shortcuts (?)" aria-expanded={keys} onClick={() => setKeys(!keys)}><Keyboard size={16} aria-hidden /></button>
          <button className="btn-icon" aria-label={navCollapsed ? 'Expand navigation' : 'Collapse navigation'} aria-expanded={!navCollapsed} onClick={() => set({ navCollapsed: !navCollapsed })}>{navCollapsed ? <PanelLeftOpen size={16} aria-hidden /> : <PanelLeftClose size={16} aria-hidden />}</button>
        </div>
      </aside>
      {drawer && (
        <div className="fixed inset-0 z-40 md:hidden" role="dialog" aria-modal="true" aria-label="Workspaces">
          <button className="absolute inset-0 bg-black/60" aria-label="Close navigation" onClick={() => setDrawer(false)} />
          <div className="relative h-full w-64 border-r border-line bg-panel"><div className="flex h-12 items-center justify-between border-b border-line px-3 font-semibold">MarketShift Terminal<button className="btn-icon" autoFocus aria-label="Close" onClick={() => setDrawer(false)}><X size={16} aria-hidden /></button></div><Nav current={current} collapsed={false} onPick={() => setDrawer(false)} /></div>
        </div>
      )}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 border-b border-line bg-panel">
          <div className="flex min-h-12 flex-wrap items-center gap-x-3 gap-y-1.5 px-3 py-1.5">
            <button className="btn-icon md:hidden" aria-label="Open navigation" onClick={() => setDrawer(true)}><Menu size={18} aria-hidden /></button>
            <h1 className="text-[15px] font-semibold">{ws.label}</h1>
            <Segmented<Mode> label="Data mode" value={ctx.mode} onChange={setMode} options={(['live', 'historical', 'synthetic'] as const).map((m) => { const { Icon, label, long } = MODE_INFO[m]; return { value: m, title: long, label: <><Icon size={12} aria-hidden />{label}</> } })} />
            {ws.uses.length > 0 && <button className="btn lg:hidden" aria-expanded={filters} onClick={() => setFilters(!filters)}><SlidersHorizontal size={13} aria-hidden />Settings</button>}
            <div className={`${filters ? 'flex' : 'hidden'} order-last w-full flex-wrap items-center gap-x-3 gap-y-1.5 ${ws.uses.length ? 'lg:flex' : ''}`} data-testid="controls"><Controls ctx={ctx} uses={ws.uses} /></div>
            <div className="ml-auto"><Connection ctx={ctx} showClock={['market', 'uncertainty', 'data'].includes(current)} /></div>
          </div>
          {ctx.mode === 'synthetic' && <p className="hatch border-t border-gold/50 px-3 py-1 text-gold" role="note" data-testid="synthetic-banner"><strong className="font-semibold">Synthetic demonstration data.</strong> Order books, forecasts and metrics in this mode come from a random generator, not from a market.</p>}
          {ctx.mode === 'live' && !['market', 'system'].includes(current) && <p className="border-t border-line px-3 py-1 text-soft" role="note">Live mode affects the Market Terminal. This workspace shows research results from recorded market data.</p>}
          {down && <p className="border-t border-bad/50 px-3 py-1 text-bad" role="alert">The local API is not responding. Retrying every few seconds; values on screen may be out of date.</p>}
        </header>
        <main ref={main} id="main" tabIndex={-1} className="min-w-0 flex-1 p-3 outline-none">{children}</main>
      </div>
      {keys && (
        <div className="fixed bottom-4 left-4 z-50 w-72 rounded-md border border-edge bg-raised p-3 shadow-xl" role="dialog" aria-label="Keyboard shortcuts">
          <div className="mb-2 flex items-center justify-between font-semibold">Keyboard shortcuts<button className="btn-icon" autoFocus aria-label="Close shortcuts" onClick={() => setKeys(false)}><X size={14} aria-hidden /></button></div>
          <dl className="grid grid-cols-[4rem_1fr] gap-y-1 text-soft"><dt className="text-ink">1 to 8</dt><dd>Switch workspace</dd><dt className="text-ink">Space</dt><dd>Play or pause a replay</dd><dt className="text-ink">Esc</dt><dd>Leave full screen, close dialogs</dd><dt className="text-ink">↑ ↓</dt><dd>Resize a panel from its lower edge</dd><dt className="text-ink">?</dt><dd>Show or hide this list</dd></dl>
        </div>
      )}
    </div>
  )
}
