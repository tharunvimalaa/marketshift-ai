import { create } from 'zustand'

/** Crosshair time (seconds) and visible range shared by the Market Terminal charts. */
export const useHover = create<{ time: number | null; from: 'chart' | 'heatmap' | null; range: [number, number] | null }>(() => ({ time: null, from: null, range: null }))
