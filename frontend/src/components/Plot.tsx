import type { Config, Data, Layout, PlotlyHTMLElement } from 'plotly.js'
import { useEffect, useRef, useState } from 'react'
import { GRID, INK, LINE, SOFT } from '../lib/theme'
import { Loading, Notice } from './ui'

type P = typeof import('plotly.js')
let lib: Promise<P> | null = null
const load = () => (lib ??= import('plotly.js-cartesian-dist-min').then((m) => m.default as P).catch((e: unknown) => { lib = null; throw e }))

const axis = { gridcolor: GRID, linecolor: LINE, zerolinecolor: LINE, tickfont: { color: SOFT, size: 11 }, title: { font: { color: SOFT, size: 11 }, standoff: 8 }, automargin: true, ticks: '' as const }
type AxisIn = Partial<Layout['xaxis']>
const mergeAxis = (a: AxisIn | undefined): AxisIn => ({ ...axis, ...a, title: { ...axis.title, ...(typeof a?.title === 'object' ? a.title : {}) } }) as AxisIn

export interface PlotProps {
  data: Data[]; layout?: Partial<Layout>; label: string; className?: string; minHeight?: number
  onHoverX?: (x: unknown) => void; onClickPoint?: (customdata: unknown) => void
}

export function Plot({ data, layout, label, className = '', minHeight = 180, onHoverX, onClickPoint }: PlotProps) {
  const el = useRef<HTMLDivElement>(null)
  const [state, setState] = useState<'loading' | 'ok' | 'error'>('loading')
  const cb = useRef({ onHoverX, onClickPoint })
  useEffect(() => { cb.current = { onHoverX, onClickPoint } })

  useEffect(() => {
    const node = el.current
    let gone = false
    void load().then(async (Plotly) => {
      if (gone || !node) return
      const xaxes = Object.fromEntries(Object.entries(layout ?? {}).filter(([k]) => /^[xy]axis\d*$/.test(k)).map(([k, v]) => [k, mergeAxis(v as AxisIn)]))
      const full: Partial<Layout> = {
        autosize: true, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', font: { color: SOFT, size: 11, family: "'IBM Plex Sans', system-ui, sans-serif" },
        margin: { l: 52, r: 14, t: 8, b: 40 }, hovermode: 'closest', bargap: 0.35, dragmode: false,
        hoverlabel: { bgcolor: '#172334', bordercolor: LINE, font: { color: INK, size: 12 }, align: 'left' },
        ...layout, legend: { orientation: 'h', x: 0, y: 1.02, yanchor: 'bottom', font: { color: SOFT, size: 11 }, ...layout?.legend },
        xaxis: mergeAxis(layout?.xaxis), yaxis: mergeAxis(layout?.yaxis as AxisIn), ...xaxes,
      }
      const config: Partial<Config> = { displayModeBar: false, responsive: false, doubleClick: 'reset' }
      const first = !node.classList.contains('js-plotly-plot')
      await Plotly.react(node, data, full, config)
      if (gone) return
      if (first) {
        const g = node as unknown as PlotlyHTMLElement
        g.on('plotly_hover', (e) => cb.current.onHoverX?.(e.points[0]?.x))
        g.on('plotly_unhover', () => cb.current.onHoverX?.(null))
        g.on('plotly_click', (e) => cb.current.onClickPoint?.(e.points[0]?.customdata))
      }
      setState('ok')
    }).catch(() => { if (!gone) setState('error') })
    return () => { gone = true }
  }, [data, layout])

  useEffect(() => {
    const node = el.current
    if (!node) return
    const ro = new ResizeObserver(() => { if (lib && node.classList.contains('js-plotly-plot') && node.clientWidth > 0) void lib.then((p) => { if (node.isConnected) void p.Plots.resize(node) }) })
    ro.observe(node)
    return () => { ro.disconnect(); if (lib) void lib.then((p) => { if (!node.isConnected) p.purge(node) }) }
  }, [])

  return (
    <div className={`relative flex min-h-0 min-w-0 flex-1 flex-col ${className}`} style={{ minHeight }}>
      <div ref={el} role="img" aria-label={label} className="absolute inset-0" />
      {state === 'loading' && <Loading label="Loading chart" />}
      {state === 'error' && <Notice kind="error" title="The chart library failed to load">Reload the page to try again.</Notice>}
    </div>
  )
}
