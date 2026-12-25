import type { CustomData, CustomSeriesOptions, CustomSeriesPricePlotValues, CustomSeriesWhitespaceData, ICustomSeriesPaneRenderer, ICustomSeriesPaneView, PaneRendererCustomData, UTCTimestamp } from 'lightweight-charts'
import { customSeriesDefaultOptions } from 'lightweight-charts'
import { FORECAST } from '../lib/theme'

export interface BandPoint extends CustomData<UTCTimestamp> { lower: number; median: number; upper: number; abstain: boolean }

/** Forecast interval: shaded range, dashed median, hollow squares where the model abstained. */
export class BandView implements ICustomSeriesPaneView<UTCTimestamp, BandPoint, CustomSeriesOptions> {
  private d: PaneRendererCustomData<UTCTimestamp, BandPoint> | null = null
  update(d: PaneRendererCustomData<UTCTimestamp, BandPoint>): void { this.d = d }
  defaultOptions(): CustomSeriesOptions { return { ...customSeriesDefaultOptions, color: FORECAST } }
  priceValueBuilder(p: BandPoint): CustomSeriesPricePlotValues { return [p.lower, p.upper, p.median] }
  isWhitespace(p: BandPoint | CustomSeriesWhitespaceData<UTCTimestamp>): p is CustomSeriesWhitespaceData<UTCTimestamp> { return (p as Partial<BandPoint>).median === undefined }
  renderer(): ICustomSeriesPaneRenderer {
    return {
      draw: (target, toY) => {
        const d = this.d
        if (!d?.visibleRange) return
        const pts = d.bars.slice(Math.max(0, d.visibleRange.from - 1), d.visibleRange.to + 1).flatMap((b) => {
          const o = b.originalData
          const [l, m, u] = [toY(o.lower), toY(o.median), toY(o.upper)]
          return l === null || m === null || u === null ? [] : [{ x: b.x, l, m, u, a: o.abstain }]
        })
        if (!pts.length) return
        target.useBitmapCoordinateSpace(({ context: c, horizontalPixelRatio: h, verticalPixelRatio: v }) => {
          c.save()
          c.beginPath()
          pts.forEach((p, i) => (i ? c.lineTo(p.x * h, p.u * v) : c.moveTo(p.x * h, p.u * v)))
          for (const p of [...pts].reverse()) c.lineTo(p.x * h, p.l * v)
          c.closePath()
          c.fillStyle = 'rgba(201,146,43,0.20)'
          c.fill()
          c.beginPath()
          pts.forEach((p, i) => (i ? c.lineTo(p.x * h, p.m * v) : c.moveTo(p.x * h, p.m * v)))
          c.strokeStyle = FORECAST
          c.lineWidth = 1.75 * v
          c.setLineDash([5 * h, 3 * h])
          c.stroke()
          c.setLineDash([])
          c.lineWidth = v
          let last = -99
          for (const p of pts) if (p.a && p.x - last > 7) { c.strokeRect((p.x - 2.5) * h, (p.m - 2.5) * v, 5 * h, 5 * v); last = p.x }
          c.restore()
        })
      },
    }
  }
}
