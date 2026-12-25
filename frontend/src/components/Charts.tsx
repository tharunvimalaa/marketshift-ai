import type { Data, Layout } from 'plotly.js'
import { useMemo } from 'react'
import { modelName, sig } from '../lib/format'
import { C, familyColor, INK, SOFT } from '../lib/theme'
import type { EpochRow } from '../lib/types'
import { Plot } from './Plot'

const REF = { color: SOFT, width: 1.5, dash: 'dash' as const }
export const refLine = (axis: 'x' | 'y', v: number, text?: string): Partial<Layout> => ({
  shapes: [axis === 'x' ? { type: 'line', x0: v, x1: v, yref: 'paper', y0: 0, y1: 1, line: REF } : { type: 'line', y0: v, y1: v, xref: 'paper', x0: 0, x1: 1, line: REF }],
  ...(text ? { annotations: [axis === 'x' ? { x: v, yref: 'paper', y: 1, yanchor: 'bottom', text, showarrow: false, font: { size: 11, color: SOFT } } : { xref: 'paper', x: 1, xanchor: 'right', y: v, yanchor: 'bottom', text, showarrow: false, font: { size: 11, color: SOFT } }] } : {}),
})

export interface IntervalRow { label: string; mid: number; lo: number; hi: number; color?: string; note?: string }
/** Horizontal estimates with intervals. `zero` marks "no difference". */
export function Intervals({ rows, unit, zero, format = sig, label }: { rows: IntervalRow[]; unit: string; zero?: string; format?: (x: number) => string; label: string }) {
  const { data, layout } = useMemo(() => {
    const d: Data[] = [{
      type: 'scatter', mode: 'markers', y: rows.map((r) => r.label), x: rows.map((r) => r.mid), marker: { size: 9, color: rows.map((r) => r.color ?? C.cyan) },
      error_x: { type: 'data', symmetric: false, array: rows.map((r) => r.hi - r.mid), arrayminus: rows.map((r) => r.mid - r.lo), color: SOFT, thickness: 1.5, width: 5 },
      customdata: rows.map((r) => `${r.label}: ${format(r.mid)} [${format(r.lo)} to ${format(r.hi)}]${r.note ? `<br>${r.note}` : ''}`), hovertemplate: '%{customdata}<extra></extra>',
    }]
    const l: Partial<Layout> = { showlegend: false, margin: { l: 10, r: 16, t: zero ? 20 : 8, b: 40 }, xaxis: { title: { text: unit } }, yaxis: { autorange: 'reversed', type: 'category', tickfont: { color: INK, size: 12 } }, ...(zero ? refLine('x', 0, zero) : {}) }
    return { data: d, layout: l }
  }, [rows, unit, zero, format])
  return <Plot data={data} layout={layout} label={label} minHeight={Math.max(150, 60 + rows.length * 28)} />
}

/** Training loss and validation pinball have different definitions, so they get separate plots. */
export function TrainingCurves({ runs }: { runs: { name: string; history: EpochRow[] }[] }) {
  const mk = (key: 'train_loss' | 'val_pinball') => runs.map((r, i): Data => ({
    type: 'scatter', mode: 'lines+markers', name: modelName(r.name), x: r.history.map((h) => h.epoch + 1), y: r.history.map((h) => h[key]),
    line: { width: 2, color: familyColor(r.name), dash: (['solid', 'dash', 'dot', 'dashdot'] as const)[i % 4] ?? 'solid' }, marker: { size: 6 }, hovertemplate: `${modelName(r.name)}<br>Epoch %{x}: %{y:.5g}<extra></extra>`,
  }))
  const lay = (t: string): Partial<Layout> => ({ xaxis: { title: { text: 'Epoch' }, dtick: Math.max(1, Math.ceil(Math.max(...runs.map((r) => r.history.length)) / 8)) }, yaxis: { title: { text: t } }, showlegend: runs.length > 1 })
  return (
    <div className="grid min-h-0 flex-1 gap-3 md:grid-cols-2">
      <PlotMemo k={JSON.stringify(runs.map((r) => r.name))} data={mk('train_loss')} layout={lay('Training loss (training objective)')} label="Training loss by epoch" />
      <PlotMemo k={JSON.stringify(runs.map((r) => r.name))} data={mk('val_pinball')} layout={lay('Validation pinball, bps')} label="Validation pinball loss by epoch" />
    </div>
  )
}
function PlotMemo({ k, data, layout, label }: { k: string; data: Data[]; layout: Partial<Layout>; label: string }) {
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const m = useMemo(() => ({ data, layout }), [k])
  return <Plot data={m.data} layout={m.layout} label={label} minHeight={230} />
}

export function Bars({ rows, unit, label, color = C.cyan, format = sig, left }: { rows: { name: string; value: number }[]; unit: string; label: string; color?: string; format?: (x: number) => string; left?: number }) {
  const { data, layout } = useMemo(() => {
    const max = Math.max(...rows.map((r) => r.value), 0)
    const d: Data[] = [{ type: 'bar', orientation: 'h', y: rows.map((r) => r.name), x: rows.map((r) => r.value), marker: { color }, width: 0.6, text: rows.map((r) => format(r.value)), textposition: 'outside', cliponaxis: false, textfont: { color: INK, size: 11 }, hovertemplate: '%{y}: %{text}<extra></extra>' }]
    const l: Partial<Layout> = { showlegend: false, margin: { l: left ?? 10, r: 30, t: 6, b: 40 }, xaxis: { title: { text: unit }, range: [0, max * 1.18 || 1] }, yaxis: { autorange: 'reversed', type: 'category', tickfont: { color: INK, size: 11.5 } } }
    return { data: d, layout: l }
  }, [rows, unit, color, format, left])
  return <Plot data={data} layout={layout} label={label} minHeight={Math.max(130, 55 + rows.length * 24)} />
}
