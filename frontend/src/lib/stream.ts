import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { url, useApi, useConnection, type Result } from './api'
import { effectiveClock, type Bounds, type Ctx } from './session'
import { useStore } from './store'
import type { History, N, StreamRow } from './types'

const wsUrl = (params: Record<string, string | number | null | undefined>) => `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}${url('/stream', params)}`

/** Value that changes at most every `ms` milliseconds, always ending on the latest one. */
export function useThrottled<T>(value: T, ms: number): T {
  const [out, setOut] = useState(value)
  const last = useRef(0)
  const latest = useRef(value)
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  useEffect(() => {
    latest.current = value
    // A pending timer is kept, so a fast stream of values cannot postpone the update forever.
    timer.current ??= setTimeout(() => { timer.current = undefined; last.current = Date.now(); setOut(latest.current) }, Math.max(0, last.current + ms - Date.now()))
  }, [value, ms])
  useEffect(() => () => { clearTimeout(timer.current); timer.current = undefined }, [])
  return out
}

/** Replay is paced by the server, which only sends rows up to the replay clock. The clock follows those rows. */
export function useReplay(ctx: Ctx, bounds: Bounds | null) {
  const { playing, speed, clock: saved, set } = useStore()
  const clock = effectiveClock(saved, bounds)
  const [seek, setSeek] = useState(0)
  const [problem, setProblem] = useState<string | null>(null)
  const from = useRef(clock)
  useEffect(() => { from.current = clock }, [clock])
  const { mode, asset, date } = ctx
  const id = asset?.id

  useEffect(() => {
    if (!playing || !id || !date || mode === 'live') return
    const ws = new WebSocket(wsUrl({ mode, asset: id, date, start: from.current, speed }))
    let done = false
    ws.onopen = () => setProblem(null)
    ws.onmessage = (e: MessageEvent<string>) => { if (!done) set({ clock: (JSON.parse(e.data) as StreamRow).ts }) }
    ws.onclose = (e) => {
      if (done) return
      set({ playing: false })
      if (e.code !== 1000) setProblem(e.reason || 'The replay stream was interrupted. Press play to continue from here.')
    }
    return () => { done = true; ws.close() }
  }, [playing, speed, id, date, mode, seek, set])

  const jump = useCallback((t: number) => { if (bounds) { set({ clock: Math.min(bounds.end, Math.max(bounds.start, t)) }); setSeek((n) => n + 1) } }, [bounds, set])
  const toggle = useCallback(() => {
    if (!useStore.getState().playing && bounds && clock !== null && clock >= bounds.end) set({ clock: bounds.start })
    set({ playing: !useStore.getState().playing })
  }, [bounds, clock, set])
  return { clock, jump, toggle, problem }
}

const EMPTY: StreamRow[] = []
/** Live rows: a history snapshot on every (re)connect, then one row per second from the stream. */
export function useLive(ctx: Ctx, windowS: number): { history: Result<History>; status: 'connecting' | 'open' | 'closed'; last: StreamRow | null } {
  const id = ctx.mode === 'live' ? ctx.asset?.id : undefined
  const [conn, setConn] = useState(0)
  const [st, setSt] = useState<{ id?: string; status: 'connecting' | 'open' | 'closed'; rows: StreamRow[] }>({ status: 'connecting', rows: EMPTY })
  const epoch = useConnection((s) => s.epoch)
  useEffect(() => {
    if (!id) return
    let done = false, retry: ReturnType<typeof setTimeout> | undefined
    const ws = new WebSocket(wsUrl({ mode: 'live', asset: id }))
    ws.onopen = () => setSt((s) => ({ id, status: 'open', rows: s.id === id ? s.rows : EMPTY }))
    ws.onmessage = (e: MessageEvent<string>) => { const r = JSON.parse(e.data) as StreamRow; setSt((s) => ({ id, status: 'open', rows: [...(s.id === id ? s.rows : EMPTY), r].slice(-3600) })) }
    ws.onclose = () => { if (!done) { setSt((s) => ({ ...s, id, status: 'closed' })); retry = setTimeout(() => setConn((n) => n + 1), 3000) } }
    return () => { done = true; clearTimeout(retry); ws.close() }
  }, [id, conn, epoch])

  const base = useApi<History>(id ? url('/market/history', { mode: 'live', asset: id, points: 3600 }) + `&_=${conn}` : null, { scope: `live-${id}` })
  const rows = st.id === id ? st.rows : EMPTY
  const data = useMemo(() => {
    if (!base.data) return null
    const end = base.data.ts.at(-1) ?? 0
    const add = rows.filter((r) => r.ts > end)
    const latest = add.at(-1)?.ts ?? end
    const names = Object.keys(base.data.cost)
    const cat = (a: N[], f: (r: StreamRow) => N | undefined): N[] => [...a, ...add.map((r) => f(r) ?? null)]
    const mid = (r: StreamRow) => r.mid
    const b = base.data
    const all: History = {
      step_s: 1, ts: [...b.ts, ...add.map((r) => r.ts)], open: cat(b.open, mid), high: cat(b.high, mid), low: cat(b.low, mid), close: cat(b.close, mid),
      spread_bps: cat(b.spread_bps, (r) => r.spread_bps), imbalance: cat(b.imbalance, (r) => r.imbalance), ofi: cat(b.ofi, (r) => r.ofi), rv_bps: cat(b.rv_bps, (r) => r.rv_bps),
      cost: Object.fromEntries(names.map((n, j) => [n, cat(b.cost[n] ?? [], (r) => r.cost?.[j])])),
    }
    const k = Math.max(0, all.ts.findIndex((t) => t >= latest - windowS * 1e6))
    const c = (a: N[]) => a.slice(k)
    return { ...all, ts: all.ts.slice(k), open: c(all.open), high: c(all.high), low: c(all.low), close: c(all.close), spread_bps: c(all.spread_bps), imbalance: c(all.imbalance), ofi: c(all.ofi), rv_bps: c(all.rv_bps), cost: Object.fromEntries(Object.entries(all.cost).map(([n, v]) => [n, c(v)])) }
  }, [base.data, rows, windowS])
  return { history: { ...base, data }, status: st.status, last: rows.at(-1) ?? null }
}
