/** Categorical order validated for colour-vision deficiency on the panel surface; assign in order, never cycle. */
export const C = { cyan: '#0ea5b7', gold: '#c9922b', violet: '#8b7cf0', green: '#4f9d3a', pink: '#e0679b', blue: '#4b86d9', rust: '#d5673a' } as const
export const CAT = [C.cyan, C.gold, C.violet, C.green, C.pink, C.blue, C.rust] as const
export const OTHER = '#75879a'
export const UP = '#3f9f68', DOWN = '#dc6360'
export const INK = '#dfe7ee', SOFT = '#a9b8c6', GRID = '#1b2838', LINE = '#33465b', PANEL = '#0f1722'

/** Observed values are cyan and solid, forecasts gold and dashed, realised outcomes violet markers: everywhere. */
export const OBSERVED = C.cyan, FORECAST = C.gold, OUTCOME = '#a99df5'

/** Colour follows the entity, so a model family keeps its colour whatever else is on the chart. */
const FAMILY: Record<string, string> = {
  lightgbm: C.gold, transformer: C.violet, tcn: C.cyan, lstm: C.pink, ridge: C.green, har: C.blue, persistence: OTHER,
}
export const familyColor = (f: string): string => FAMILY[f.replace(/-s\d+$/, '')] ?? OTHER
export const policyColor = (i: number): string => CAT[i] ?? OTHER
export const METHODS: Record<string, { label: string; color: string }> = {
  raw: { label: 'Uncalibrated', color: OTHER }, static_cqr: { label: 'Static CQR', color: C.gold }, rolling: { label: 'Rolling window', color: C.violet },
  aci: { label: 'Adaptive (ACI)', color: C.cyan }, dtaci: { label: 'Adaptive (DtACI)', color: C.pink },
}
/** Single-hue ramp for resting depth. */
export const DEPTH_SCALE: [number, string][] = [[0, '#0f1722'], [0.2, '#123241'], [0.45, '#146072'], [0.7, '#1f99aa'], [1, '#a5eef5']]
