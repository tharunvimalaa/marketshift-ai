import { useMemo } from 'react'
import { url, useApi, type Result } from './api'
import { useStore } from './store'
import type { Asset, Assets, History, Mode, Models, Session } from './types'

export interface Ctx {
  mode: Mode; assets: Result<Assets>; asset: Asset | null; session: Session | null; date: string | null
  notional: number; target: string; horizon: number | null
}

/** Resolves saved preferences against what the API actually offers in the current mode. */
export function useCtx(): Ctx {
  const mode = useStore((s) => s.mode) ?? 'synthetic'
  const savedAsset = useStore((s) => s.asset[mode]), savedDate = useStore((s) => s.date[mode])
  const side = useStore((s) => s.side), savedN = useStore((s) => s.notional)
  const assets = useApi<Assets>(url('/assets', { mode }), { cache: true })
  return useMemo(() => {
    const d = assets.data
    const asset = d?.assets.find((a) => a.id === savedAsset) ?? d?.assets[0] ?? null
    const ss = asset?.sessions ?? []
    const session = ss.find((x) => x.date === savedDate) ?? ss.find((x) => x.has_forecast && x.split?.endsWith('test')) ?? ss.find((x) => x.split?.endsWith('test')) ?? ss[0] ?? null
    const ns = d?.notionals ?? []
    const notional = ns.includes(savedN) ? savedN : (ns[1] ?? ns[0] ?? savedN)
    return { mode, assets, asset, session, date: mode === 'live' ? null : (session?.date ?? null), notional, target: `${side}_${notional}`, horizon: d?.horizon_s ?? null }
  }, [mode, assets, savedAsset, savedDate, savedN, side])
}

export const useModels = (mode: Mode): Result<Models> => useApi<Models>(url('/models', { mode }), { cache: true })

export interface Bounds { start: number; end: number }
/** First and last sample time of a recorded session. Only timestamps are read from this response. */
export function useBounds(ctx: Ctx): Result<History> & { bounds: Bounds | null } {
  const ready = ctx.mode !== 'live' && ctx.asset && ctx.date
  const r = useApi<History>(ready ? url('/market/history', { mode: ctx.mode, asset: ctx.asset?.id, date: ctx.date, points: 10 }) : null, { cache: true })
  const bounds = useMemo(() => {
    const t = r.data?.ts
    if (!t?.length) return null
    return { start: (t[0] as number) - ((r.data?.step_s ?? 1) - 1) * 1e6, end: t[t.length - 1] as number }
  }, [r.data])
  return { ...r, bounds }
}

/** Replay opens part-way through the session so there is history behind the clock and room to play. */
export const defaultClock = (b: Bounds): number => Math.floor((b.start + 0.6 * (b.end - b.start)) / 1e6) * 1e6
export function effectiveClock(clock: number | null, b: Bounds | null): number | null {
  return b ? Math.min(b.end, Math.max(b.start, clock ?? defaultClock(b))) : null
}
