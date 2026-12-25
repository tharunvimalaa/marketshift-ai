import { CandlestickSeries, ColorType, createChart, CrosshairMode, HistogramSeries, LineSeries, LineStyle, type IChartApi, type ISeriesApi, type Time, type UTCTimestamp } from 'lightweight-charts'
import { useEffect, useMemo, useRef, useState } from 'react'
import { price, sig, signed } from '../lib/format'
import { candles, forecastPoints, linePoints, outcomePoints, toGrid } from '../lib/grid'
import { useHover } from '../lib/hover'
import { C, DOWN, FORECAST, GRID, LINE, OBSERVED, OUTCOME, PANEL, SOFT, UP } from '../lib/theme'
import type { History, N, Series } from '../lib/types'
import { BandView } from './band'
import { Swatch } from './ui'

export type Indicator = 'spread' | 'ofi' | 'vol' | 'imbalance'
export const INDICATORS: { id: Indicator; label: string; unit: string; key: 'spread_bps' | 'ofi' | 'rv_bps' | 'imbalance' }[] = [
  { id: 'spread', label: 'Spread', unit: 'bps', key: 'spread_bps' },
  { id: 'ofi', label: 'Order flow imbalance', unit: '10 s, signed log', key: 'ofi' },
  { id: 'vol', label: 'Realised volatility', unit: '60 s, bps', key: 'rv_bps' },
  { id: 'imbalance', label: 'Book imbalance', unit: '10 levels, \u22121 to 1', key: 'imbalance' },
]

interface Props {
  history: History; series: Series | null; step: number; target: string; targetLabel: string; clock: number | null
  candle: boolean; show: Indicator[]; fitKey: string
}
interface Handles { chart: IChartApi; s: Record<string, ISeriesApi<'Line' | 'Candlestick' | 'Histogram' | 'Custom'>> }

export function MarketChart(p: Props) {
  // The pane layout is fixed per configuration, so a new configuration gets a new chart.
  return <Chart key={`${p.candle}|${p.show.join()}`} {...p} />
}

function Chart({ history, series, step, target, targetLabel, clock, candle, show, fitKey }: Props) {
  const el = useRef<HTMLDivElement>(null)
  const h = useRef<Handles | null>(null)
  const fitted = useRef('')
  const count = useRef(0)
  const [tops, setTops] = useState<number[]>([])
  const [nowX, setNowX] = useState<number | null>(null)
  const time = useHover((s) => s.time)

  const pts = useMemo(() => ({
    price: candle ? candles(history, step) : linePoints(history.ts, history.close, step),
    cost: linePoints(history.ts, history.cost[target] ?? [], step),
    ind: Object.fromEntries(INDICATORS.map((i) => [i.id, linePoints(history.ts, history[i.key], step)])),
    fc: series ? forecastPoints(series, step) : [], out: series ? outcomePoints(series, step) : [],
  }), [history, series, step, target, candle])

  useEffect(() => {
    const node = el.current
    if (!node) return
    const chart = createChart(node, {
      autoSize: true,
      layout: { background: { type: ColorType.Solid, color: PANEL }, textColor: SOFT, fontSize: 11, fontFamily: "'IBM Plex Sans', system-ui, sans-serif", attributionLogo: true, panes: { separatorColor: LINE, separatorHoverColor: 'rgba(69,196,212,0.2)' } },
      grid: { vertLines: { color: GRID }, horzLines: { color: GRID } }, crosshair: { mode: CrosshairMode.Normal },
      rightPriceScale: { borderColor: LINE, minimumWidth: 68 }, timeScale: { borderColor: LINE, timeVisible: true, secondsVisible: true, rightOffset: 2 },
    })
    const s: Handles['s'] = {}
    const f = (fn: (x: number) => string) => ({ priceFormat: { type: 'custom' as const, formatter: fn, minMove: 1e-6 } })
    s.price = candle
      ? chart.addSeries(CandlestickSeries, { upColor: UP, borderUpColor: UP, wickUpColor: UP, downColor: DOWN, borderDownColor: DOWN, wickDownColor: DOWN, ...f((x) => price(x)) })
      : chart.addSeries(LineSeries, { color: OBSERVED, lineWidth: 2, ...f((x) => price(x)) })
    s.band = chart.addCustomSeries(new BandView(), { priceLineVisible: false, lastValueVisible: false, ...f((x) => sig(x)) }, 1) as unknown as Handles['s'][string]
    s.cost = chart.addSeries(LineSeries, { color: OBSERVED, lineWidth: 2, priceLineVisible: false, ...f((x) => sig(x)) }, 1)
    s.out = chart.addSeries(LineSeries, { color: OUTCOME, lineVisible: false, pointMarkersVisible: true, pointMarkersRadius: 2, priceLineVisible: false, lastValueVisible: false, ...f((x) => sig(x)) }, 1)
    show.forEach((id, i) => {
      s[id] = id === 'ofi'
        ? chart.addSeries(HistogramSeries, { color: C.blue, priceLineVisible: false, lastValueVisible: false, ...f((x) => sig(x)) }, 2 + i)
        : chart.addSeries(LineSeries, { color: C.blue, lineWidth: 1, lineStyle: LineStyle.Solid, priceLineVisible: false, lastValueVisible: false, ...f((x) => sig(x)) }, 2 + i)
    })
    for (const id of show) s[id]?.priceScale().applyOptions({ scaleMargins: { top: 0.34, bottom: 0.14 } })
    s.cost.priceScale().applyOptions({ scaleMargins: { top: 0.16, bottom: 0.06 } })
    s.price.priceScale().applyOptions({ scaleMargins: { top: 0.14, bottom: 0.08 } })
    chart.panes().forEach((pane, i) => pane.setStretchFactor(i === 0 ? 3 : i === 1 ? 2.6 : 1))
    h.current = { chart, s }
    fitted.current = ''
    const layout = () => { let y = 0; setTops(chart.panes().map((pane) => { const t = y; y += pane.getHeight() + 1; return t })) }
    const ro = new ResizeObserver(() => requestAnimationFrame(layout))
    ro.observe(node)
    node.addEventListener('pointerup', layout)
    chart.subscribeCrosshairMove((e) => { if (e.sourceEvent || !e.time) useHover.setState({ time: (e.time as number | undefined) ?? null, from: 'chart' }) })
    const range = () => {
      const r = chart.timeScale().getVisibleRange()
      if (r) useHover.setState({ range: [r.from as number, r.to as number] })
    }
    chart.timeScale().subscribeVisibleTimeRangeChange(range)
    const unsub = useHover.subscribe((v) => {
      if (v.from !== 'heatmap') return
      if (v.time === null) chart.clearCrosshairPosition()
      else if (s.price) chart.setCrosshairPosition(Number.NaN, v.time as Time, s.price)
    })
    return () => { unsub(); ro.disconnect(); h.current = null; chart.remove(); useHover.setState({ time: null, range: null, from: null }) }
  }, [candle, show])

  useEffect(() => {
    const x = h.current
    if (!x) return
    const as = (v: { time: number }[]) => v as unknown as { time: UTCTimestamp; value: number }[]
    // Keep a chart that shows everything showing everything as rows arrive; leave a zoomed or panned view alone.
    const view = x.chart.timeScale().getVisibleLogicalRange()
    const whole = !view || (view.from <= 1 && view.to >= count.current - 2)
    count.current = pts.price.length
    x.s.price?.setData(as(pts.price as { time: number }[]) as never)
    x.s.cost?.setData(as(pts.cost))
    x.s.band?.setData(as(pts.fc) as never)
    x.s.out?.setData(as(pts.out))
    for (const id of show) x.s[id]?.setData(as(pts.ind[id] ?? []))
    if ((fitted.current !== fitKey || whole) && pts.price.length) { x.chart.timeScale().fitContent(); fitted.current = fitKey }
    const place = () => setNowX(clock === null ? null : x.chart.timeScale().timeToCoordinate(toGrid(clock, step) as UTCTimestamp))
    place()
    x.chart.timeScale().subscribeVisibleLogicalRangeChange(place)
    return () => { if (h.current === x) x.chart.timeScale().unsubscribeVisibleLogicalRangeChange(place) }
  }, [pts, show, fitKey, clock, step])

  // Legend values follow the crosshair and otherwise show the latest visible value.
  const at = <T extends { time: number }>(a: T[]): T | undefined => (time === null ? a.at(-1) : a.findLast((q) => q.time <= time && time - q.time <= 10 * step))
  const pr = at<{ time: number }>(pts.price) as { close?: number; value?: number } | undefined
  const fc = time === null ? pts.fc.at(-1) : at(pts.fc)
  const legend = (i: number, body: React.ReactNode) => tops[i] !== undefined && (
    <div key={i} className="pointer-events-none absolute left-2 z-10 flex max-w-[calc(100%-90px)] flex-wrap items-center gap-x-3 rounded bg-panel/80 px-1 text-xs text-soft" style={{ top: tops[i] + 3 }}>{body}</div>
  )
  const val = (v: N | undefined) => <span className="text-ink">{sig(v)}</span>
  return (
    <div className="relative min-h-0 flex-1">
      <div ref={el} className="absolute inset-0" role="img" aria-label={`Synchronised charts of midpoint, liquidity cost for ${targetLabel} and indicators. Values are listed in the panels beside the chart.`} />
      {nowX !== null && (
        <div className="pointer-events-none absolute top-0 bottom-6 z-10 border-l border-ink/50" style={{ left: nowX }} aria-hidden>
          <span className="absolute right-0 bottom-0 bg-panel/90 px-1 text-2xs text-soft">now</span>
        </div>
      )}
      {legend(0, <span>Midpoint, USD <span className="text-ink">{price(pr?.close ?? pr?.value)}</span></span>)}
      {legend(1, <>
        <span>Cost, {targetLabel}, bps</span>
        <span className="flex items-center gap-1"><Swatch color={OBSERVED} />observed {val(at(pts.cost)?.value)}</span>
        {pts.fc.length > 0 && <span className="flex items-center gap-1"><Swatch color={FORECAST} dashed />forecast<span className="hidden xl:inline"> for this time</span> {fc ? <span className="text-ink">{sig(fc.median)} [{sig(fc.lower)} to {sig(fc.upper)}]{fc.abstain ? ', abstained' : ''}</span> : 'n/a'}</span>}
        {pts.out.length > 0 && <span className="flex items-center gap-1"><span aria-hidden className="size-1.5 rounded-full" style={{ background: OUTCOME }} />realised {val(at(pts.out)?.value)}</span>}
      </>)}
      {show.map((id, i) => { const d = INDICATORS.find((q) => q.id === id); return d && legend(2 + i, <span>{d.label}, {d.unit} {id === 'ofi' || id === 'imbalance' ? <span className="text-ink">{signed(at(pts.ind[id] ?? [])?.value)}</span> : val(at(pts.ind[id] ?? [])?.value)}</span>) })}
    </div>
  )
}
