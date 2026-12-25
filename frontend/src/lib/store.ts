import { create } from 'zustand'
import { persist } from 'zustand/middleware'
import type { Mode, Side } from './types'

export const WINDOWS = [300, 900, 3600, 21600, 86400] as const
export const SPEEDS = [1, 5, 20, 60, 200] as const
const MODES: Mode[] = ['live', 'historical', 'synthetic']

export interface Prefs {
  mode: Mode | null
  asset: Partial<Record<Mode, string>>
  date: Partial<Record<Mode, string>>
  model: Partial<Record<Mode, string>>
  side: Side
  notional: number
  navCollapsed: boolean
  window: number
  speed: number
  priceStyle: 'candles' | 'line'
  heights: Record<string, number>
}
interface State extends Prefs {
  /** Replay clock in microseconds. null means the default starting point of the session. */
  clock: number | null
  playing: boolean
  retrospective: boolean
  set: (p: Partial<Prefs & { clock: number | null; playing: boolean; retrospective: boolean }>) => void
  setMode: (m: Mode) => void
  setAsset: (a: string) => void
  setDate: (d: string) => void
  setModel: (m: string) => void
}

export const DEFAULTS: Prefs = {
  mode: null, asset: {}, date: {}, model: {}, side: 'buy', notional: 100_000, navCollapsed: false, window: 900, speed: 20, priceStyle: 'candles', heights: {},
}

const strings = (x: unknown): Partial<Record<Mode, string>> =>
  Object.fromEntries(Object.entries((x && typeof x === 'object' ? x : {}) as Record<string, unknown>).filter(([k, v]) => MODES.includes(k as Mode) && typeof v === 'string'))

/** localStorage is user-editable and survives releases, so every field is checked before use. */
export function sanitize(x: unknown): Prefs {
  const p = (x && typeof x === 'object' ? x : {}) as Record<string, unknown>
  const heights = (p.heights && typeof p.heights === 'object' ? p.heights : {}) as Record<string, unknown>
  return {
    mode: MODES.includes(p.mode as Mode) ? (p.mode as Mode) : null,
    asset: strings(p.asset), date: strings(p.date), model: strings(p.model),
    side: p.side === 'sell' ? 'sell' : 'buy',
    notional: typeof p.notional === 'number' && p.notional > 0 && Number.isFinite(p.notional) ? p.notional : DEFAULTS.notional,
    navCollapsed: p.navCollapsed === true,
    window: (WINDOWS as readonly unknown[]).includes(p.window) ? (p.window as number) : DEFAULTS.window,
    speed: (SPEEDS as readonly unknown[]).includes(p.speed) ? (p.speed as number) : DEFAULTS.speed,
    priceStyle: p.priceStyle === 'line' ? 'line' : 'candles',
    heights: Object.fromEntries(Object.entries(heights).filter(([, v]) => typeof v === 'number' && v >= 120 && v <= 1600)) as Record<string, number>,
  }
}

const reset = { clock: null, playing: false, retrospective: false }

export const useStore = create<State>()(
  persist(
    (set) => ({
      ...DEFAULTS, ...reset,
      set: (p) => set(p),
      setMode: (mode) => set({ mode, ...reset }),
      setAsset: (a) => set((s) => ({ asset: { ...s.asset, [s.mode ?? 'synthetic']: a }, ...reset })),
      setDate: (d) => set((s) => ({ date: { ...s.date, [s.mode ?? 'synthetic']: d }, ...reset })),
      setModel: (m) => set((s) => ({ model: { ...s.model, [s.mode ?? 'synthetic']: m } })),
    }),
    {
      name: 'marketshift-ui',
      partialize: (s): Prefs => ({
        mode: s.mode, asset: s.asset, date: s.date, model: s.model, side: s.side, notional: s.notional, navCollapsed: s.navCollapsed,
        window: s.window, speed: s.speed, priceStyle: s.priceStyle, heights: s.heights,
      }),
      merge: (saved, cur) => ({ ...cur, ...sanitize(saved) }),
    },
  ),
)
