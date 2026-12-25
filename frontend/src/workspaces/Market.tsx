import type { Data, Layout } from 'plotly.js'
import { memo, useEffect, useMemo, useState } from 'react'
import { CostTable, ForecastCard, Regime } from '../components/Cost'
import { ModelSwitch } from '../components/ModelSwitch'
import { INDICATORS, MarketChart, type Indicator } from '../components/MarketChart'
import { Plot } from '../components/Plot'
import { Transport } from '../components/Transport'
import { Check, ErrorState, Load, Loading, Notice, Panel, Segmented, Select, Stat, Stats, Tag } from '../components/ui'
import { url, useApi } from '../lib/api'
import { clipHistory, clipSeries, clipTrades, notAfter } from '../lib/causality'
import { bps, clockTime, compact, num, price, sig, signed, targetName, usd } from '../lib/format'
import { historyRequest } from '../lib/grid'
import { useHover } from '../lib/hover'
import { useBounds, useCtx, type Ctx } from '../lib/session'
import { useStore, WINDOWS } from '../lib/store'
import { useLive, useReplay, useThrottled } from '../lib/stream'
import { DEPTH_SCALE, DOWN, UP } from '../lib/theme'
import type { Book, Heatmap, History, Prediction, Series, Snapshot, Trade } from '../lib/types'

const WINDOW_LABEL: Record<number, string> = { 300: '5 min', 900: '15 min', 3600: '1 h', 21600: '6 h', 86400: '24 h' }

export default function Market() {
  const ctx = useCtx()
  if (!ctx.assets.data) return <Panel title="Market data"><Load r={ctx.assets}>{() => null}</Load></Panel>
  if (!ctx.asset || (ctx.mode !== 'live' && !ctx.date)) return <Panel title="Market data"><Notice kind="empty" title="No prepared sessions in this mode">Run <code className="font-mono">{ctx.mode === 'synthetic' ? 'scripts/smoke.py' : 'scripts/download_data.py, then scripts/prepare_data.py'}</code> to create them.</Notice></Panel>
  return ctx.mode === 'live' ? <Live ctx={ctx} /> : <Recorded ctx={ctx} />
}

function Live({ ctx }: { ctx: Ctx }) {
  const window = useStore((s) => s.window)
  const { history, status, last } = useLive(ctx, Math.min(window, 3600))
  const now = useNow()
  const age = last ? now / 1000 - last.ts / 1e6 : null
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 rounded-md border border-line bg-panel px-3 py-2" role="status">
        <Tag tone={status === 'open' ? 'good' : status === 'closed' ? 'bad' : 'warn'}>{status === 'open' ? 'Stream connected' : status === 'closed' ? 'Disconnected, retrying' : 'Connecting'}</Tag>
        {age !== null && age > 10 && <Tag tone="warn">Stale: last row {num(age, 0)} s ago</Tag>}
        <span className="text-soft">Public Coinbase feed, one sample per second. Up to the last hour is kept.</span>
      </div>
      <View ctx={ctx} clock={null} history={history} step={1} fitKey={`live-${ctx.asset?.id}-${window}`} retrospective={false} />
    </div>
  )
}

function useNow() {
  const [t, setT] = useState(() => Date.now())
  useEffect(() => { const id = setInterval(() => setT(Date.now()), 1000); return () => clearInterval(id) }, [])
  return t
}

function Recorded({ ctx }: { ctx: Ctx }) {
  const b = useBounds(ctx)
  const { playing, retrospective, window, priceStyle, set } = useStore()
  const { clock, jump, toggle, problem } = useReplay(ctx, b.bounds)
  const t = useThrottled(clock, playing ? 1000 : 60)
  const req = t !== null && b.bounds ? historyRequest(t, window, b.bounds.start, priceStyle === 'candles' ? 180 : 900) : null
  const base = { mode: ctx.mode, asset: ctx.asset?.id, date: ctx.date }
  const history = useApi<History>(req ? url('/market/history', { ...base, start: req.start, end: req.end, points: req.points }) : null, { scope: `h-${ctx.mode}-${ctx.asset?.id}-${ctx.date}` })
  if (!b.bounds || clock === null) return <Panel title="Market data"><Load r={b}>{() => <Notice kind="empty" title="This session has no samples" />}</Load></Panel>
  return (
    <div className="flex flex-col gap-3">
      <Transport clock={clock} start={b.bounds.start} end={b.bounds.end} playing={playing} onToggle={toggle} onJump={jump} stepS={30} startLabel="Start of session"
        retrospective={retrospective} onRetrospective={(v) => set({ retrospective: v })} />
      {problem && <p className="text-bad" role="alert">{problem}</p>}
      {retrospective && <p className="rounded border border-gold/50 px-3 py-1.5 text-gold" role="status">Retrospective mode: realised outcomes of forecasts already issued are shown, including those that mature up to {ctx.horizon} s after the replay clock.</p>}
      <View ctx={ctx} clock={Math.min(clock, t ?? clock)} playing={playing} history={history} step={req?.step ?? 1} reqStart={req?.start} fitKey={`${ctx.mode}-${ctx.asset?.id}-${ctx.date}-${window}-${priceStyle}`} retrospective={retrospective} />
    </div>
  )
}

interface ViewProps { ctx: Ctx; clock: number | null; playing?: boolean; history: ReturnType<typeof useApi<History>>; step: number; reqStart?: number | undefined; fitKey: string; retrospective: boolean }

/** `clock` advances about once per second during playback; the transport above shows every tick. */
const View = memo(function View({ ctx, clock, playing = false, history, step, reqStart, fitKey, retrospective }: ViewProps) {
  const { side, priceStyle, window, set } = useStore()
  const [show, setShow] = useState<Indicator[]>(['spread', 'ofi', 'vol'])
  const [levels, setLevels] = useState(10)
  const live = ctx.mode === 'live'
  const base = { mode: ctx.mode, asset: ctx.asset?.id, date: ctx.date }
  const at = { ...base, ts: live ? undefined : clock }
  const go = live || clock !== null
  const scope = `${ctx.mode}-${ctx.asset?.id}-${ctx.date}`
  const poll = live ? { poll: 1000 } : {}
  const snapR = useApi<Snapshot>(go ? url('/market/snapshot', at) : null, { scope: `s-${scope}`, ...poll })
  const bookR = useApi<Book>(go ? url('/orderbook', { ...at, levels: 25 }) : null, { scope: `b-${scope}`, ...poll })
  const tradesR = useApi<{ trades: Trade[] }>(go ? url('/market/trades', { ...at, limit: 60 }) : null, { scope: `t-${scope}`, ...poll })
  const fcKey = `${scope}-${side}-${ctx.notional}`
  const predR = useApi<Prediction>(go ? url('/predictions/latest', { ...at, side, notional: ctx.notional }) : null, { scope: `p-${fcKey}`, ...(live ? { poll: 2000 } : {}) })
  const seriesR = useApi<Series>(go ? url('/predictions/series', { ...base, side, notional: ctx.notional, start: reqStart, end: live ? undefined : clock, retrospective: !live && retrospective, points: 1000 }) : null,
    { scope: `f-${fcKey}`, ...(live ? { poll: 2000 } : {}) })

  const t = clock ?? Number.POSITIVE_INFINITY
  const h = useMemo(() => (history.data ? clipHistory(history.data, t) : null), [history.data, t])
  const series = useMemo(() => (seriesR.data ? clipSeries(seriesR.data, t, retrospective) : null), [seriesR.data, t, retrospective])
  const snap = notAfter(snapR.data, (x) => x.observation_ts, t)
  const book = notAfter(bookR.data, (x) => x.ts, t)
  const pred = notAfter(predR.data, (x) => x.observation_ts, t)
  const label = targetName(ctx.target).replace(/^./, (c) => c.toLowerCase())
  const actual = retrospective && pred && series?.actual ? (series.actual[series.ts.indexOf(pred.observation_ts)] ?? null) : undefined
  const toggle = (id: Indicator, on: boolean) => setShow(INDICATORS.map((x) => x.id).filter((x) => (x === id ? on : show.includes(x))))

  return (
    <div className="grid min-w-0 gap-3 lg:grid-cols-[minmax(0,1fr)_330px]">
      <div className="flex min-w-0 flex-col gap-3">
        <Panel title="Price and liquidity cost" badge={ctx.mode} height={540} flush actions={<>
          <Select label="Window" hideLabel value={String(window)} options={WINDOWS.filter((w) => !live || w <= 3600).map((w) => ({ value: String(w), label: WINDOW_LABEL[w] ?? '' }))} onChange={(v) => set({ window: Number(v) })} />
          {!live && <Segmented label="Price style" value={priceStyle} options={[{ value: 'candles', label: 'Candles' }, { value: 'line', label: 'Line' }]} onChange={(v) => set({ priceStyle: v })} />}
        </>}>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 border-b border-line px-3 py-1.5 text-xs text-soft">
            {INDICATORS.map((i) => <Check key={i.id} label={i.label} checked={show.includes(i.id)} onChange={(v) => toggle(i.id, v)} />)}
            <span className="ml-auto text-mute">{step > 1 ? `${step} s bars, labelled by end time` : '1 s samples'}, UTC. Forecasts are drawn at the time they refer to.</span>
          </div>
          {seriesR.error && <p className="border-b border-line px-3 py-1 text-xs text-gold" role="status">No forecasts on this chart: {seriesR.error.message}</p>}
          <Load r={{ ...history, data: h }} empty={(d) => d.ts.length === 0 && 'No samples yet'}>
            {(d) => <MarketChart history={d} series={series} step={step} target={ctx.target} targetLabel={label} clock={clock === null ? (d.ts.at(-1) ?? null) : t} candle={priceStyle === 'candles' && !live} show={show} fitKey={fitKey} />}
          </Load>
        </Panel>
        <HeatmapPanel ctx={ctx} clock={clock} playing={playing} />
      </div>
      <div className="grid min-w-0 content-start gap-3 sm:grid-cols-2 lg:grid-cols-1">
        <Panel title="Liquidity-cost forecast" badge={ctx.mode}>
          {predR.error && !pred ? <ErrorState error={predR.error} reload={predR.reload} /> : pred ? <ForecastCard p={pred} actual={actual} label={targetName(ctx.target)} live={live} /> : <Loading />}
          {live && ctx.asset && <div className="mt-2.5"><ModelSwitch asset={ctx.asset.id} onChange={() => { predR.reload(); seriesR.reload() }} /></div>}
        </Panel>
        <Panel title="Market state" note={snap ? `${clockTime(snap.observation_ts)} UTC` : undefined}>
          <Load r={{ ...snapR, data: snap }}>{(s) => (
            <div className="flex flex-col gap-3">
              <Stats className="grid-cols-3">
                <Stat label="Mid, USD" value={price(s.mid)} />
                <Stat label="Spread" value={bps(s.spread_bps)} />
                <Stat label="Volatility, 60 s" value={bps(s.rv_bps)} />
                <Stat label="Flow, 10 s" value={signed(s.ofi)} />
                <Stat label="Book imbalance" value={signed(s.imbalance)} />
                <Stat label="Last event" value={s.freshness_s === null ? 'n/a' : `${num(s.freshness_s, 2)} s ago`} />
              </Stats>
              <Regime snap={s} />
              <CostTable snap={s} active={ctx.target} onPick={(sd, q) => set({ side: sd, notional: q })} />
            </div>
          )}</Load>
        </Panel>
      </div>
      <div className="grid min-w-0 gap-3 md:grid-cols-2 lg:col-span-2 xl:grid-cols-3">
        <Panel title="Order book" height={420} actions={<Select label="Levels" hideLabel value={String(levels)} options={[5, 10, 25].map((v) => ({ value: String(v), label: `${v} levels` }))} onChange={(v) => setLevels(Number(v))} />} flush>
          <Load r={{ ...bookR, data: book }}>{(b) => <Ladder book={b} n={levels} />}</Load>
        </Panel>
        <Panel title="Depth" note="Cumulative resting size by distance from mid" height={420}><Load r={{ ...bookR, data: book }}>{(b) => <DepthChart book={b} />}</Load></Panel>
        <Panel title="Trades" note="Aggressor side" height={420} flush>
          <Load r={tradesR} empty={(d) => clipTrades(d.trades, t).length === 0 && 'No trades yet'}>{(d) => (
            <table className="tbl"><thead><tr><th>Time, UTC</th><th>Side</th><th className="num">Price, USD</th><th className="num">Size</th></tr></thead>
              <tbody>{clipTrades(d.trades, t).map((x, i) => <tr key={`${x.ts}-${i}`}><td>{clockTime(x.ts)}</td><td className={x.side === 'buy' ? 'text-good' : 'text-bad'}>{x.side === 'buy' ? 'Buy' : 'Sell'}</td><td className="num">{price(x.price)}</td><td className="num">{sig(x.qty)}</td></tr>)}</tbody>
            </table>
          )}</Load>
        </Panel>
      </div>
    </div>
  )
})

export const Ladder = memo(function Ladder({ book, n }: { book: Book; n: number }) {
  const asks = book.asks.slice(0, n), bids = book.bids.slice(0, n)
  const max = Math.max(...asks.map((l) => l[1] * l[0]), ...bids.map((l) => l[1] * l[0]), 1)
  const [b0, a0] = [bids[0]?.[0], asks[0]?.[0]]
  const row = ([p, q]: [number, number], side: 'bid' | 'ask', i: number) => (
    <tr key={`${side}${i}`}>
      <td className={side === 'bid' ? 'text-good' : 'text-bad'}>{side === 'bid' ? 'Bid' : 'Ask'}</td>
      <td className="num">{price(p)}</td>
      <td className="num">{sig(q)}</td>
      <td className="num relative"><span aria-hidden className="absolute inset-y-0.5 right-0 rounded-l opacity-25" style={{ width: `${(100 * p * q) / max}%`, background: side === 'bid' ? UP : DOWN }} /><span className="relative">{usd(p * q)}</span></td>
    </tr>
  )
  return (
    <div>
      <table className="tbl [&_td]:py-0.5"><thead><tr><th>Side</th><th className="num">Price, USD</th><th className="num">Size</th><th className="num">Value</th></tr></thead>
        <tbody>
          {asks.map((l, i) => row(l, 'ask', i)).reverse()}
          <tr className="bg-raised"><td colSpan={4} className="text-center text-soft">Spread {b0 && a0 ? `${sig(a0 - b0)} USD, ${bps((2e4 * (a0 - b0)) / (a0 + b0))}` : 'n/a'}</td></tr>
          {bids.map((l, i) => row(l, 'bid', i))}
        </tbody>
      </table>
    </div>
  )
})

function DepthChart({ book }: { book: Book }) {
  const { data, layout } = useMemo(() => {
    const mid = ((book.bids[0]?.[0] ?? 0) + (book.asks[0]?.[0] ?? 0)) / 2
    const cum = (l: [number, number][]) => { let s = 0; return { x: l.map((v) => 1e4 * (v[0] / mid - 1)), y: l.map((v) => (s += v[0] * v[1])) } }
    const tr = (name: string, l: [number, number][], color: string, fill: string): Data => ({ ...cum(l), name, type: 'scatter', mode: 'lines', line: { shape: 'hv', color, width: 2 }, fill: 'tozeroy', fillcolor: fill, hovertemplate: `${name}: $%{y:,.0f} within %{x:.3f} bps<extra></extra>` })
    const d: Data[] = [tr('Bids', book.bids, UP, 'rgba(63,159,104,0.12)'), tr('Asks', book.asks, DOWN, 'rgba(220,99,96,0.12)')]
    const l: Partial<Layout> = { xaxis: { title: { text: 'Distance from mid, bps' } }, yaxis: { title: { text: 'Cumulative size, USD' }, rangemode: 'tozero', tickformat: '~s' }, hovermode: 'x' }
    return { data: d, layout: l }
  }, [book])
  return <Plot data={data} layout={layout} label="Cumulative bid and ask depth by distance from mid" />
}

const HM = { l: 52, r: 12, t: 6, b: 36 }
function HeatmapPanel({ ctx, clock, playing }: { ctx: Ctx; clock: number | null; playing: boolean }) {
  const range = useHover((s) => s.range)
  const r = useThrottled(range, playing ? 2000 : 250)
  const live = ctx.mode === 'live'
  const end = r && clock !== null ? Math.min(clock, r[1] * 1e6 + 1e6) : null
  const path = !live && r && end !== null && end > r[0] * 1e6 ? url('/market/heatmap', { mode: ctx.mode, asset: ctx.asset?.id, date: ctx.date, start: Math.round(r[0] * 1e6), end: Math.round(end), columns: 200, bins: 40 }) : null
  const res = useApi<Heatmap>(path, { scope: `hm-${ctx.mode}-${ctx.asset?.id}-${ctx.date}` })
  const hm = clock !== null && res.data && (res.data.ts.at(-1) ?? 0) > clock ? null : res.data
  return (
    <Panel title="Resting depth over time" note={hm ? `${hm.levels_per_side} recorded levels per side` : undefined} height={270}>
      {live ? <Notice kind="empty" title="Available for recorded sessions">Past book levels are not kept in live mode. The current book is shown below.</Notice> : path ? <Load r={{ ...res, data: hm, loading: res.loading || (!hm && !!res.data) }}>{(d) => <HeatPlot d={d} />}</Load> : <Loading />}
    </Panel>
  )
}

function HeatPlot({ d }: { d: Heatmap }) {
  const time = useHover((s) => (s.from === 'chart' ? s.time : null))
  const [t0, t1] = [(d.ts[0] ?? 0) / 1e6, (d.ts.at(-1) ?? 0) / 1e6]
  const { data, layout } = useMemo(() => {
    const z = d.usd.map((row) => row.map((v) => (v > 0 ? Math.log10(v) : null)))
    const top = Math.ceil(Math.max(...z.flat().map((v) => v ?? 0)))
    const ticks = [top - 3, top - 2, top - 1, top]
    const tr = { type: 'heatmap', x: d.ts.map((t) => new Date(t / 1000).toISOString().slice(0, 23)), y: d.bps, z, customdata: d.usd, colorscale: DEPTH_SCALE, zmin: top - 3, zmax: top, hoverongaps: false,
      hovertemplate: '%{x|%H:%M:%S} UTC<br>%{y:.3f} bps from mid<br>$%{customdata:,.0f}<extra></extra>', colorbar: { thickness: 8, len: 1, outlinewidth: 0, tickvals: ticks, ticktext: ticks.map((v) => `$${compact(10 ** v)}`), tickfont: { color: '#a9b8c6', size: 10 } } } as unknown as Data
    const l: Partial<Layout> = { margin: { ...HM, r: 58 }, xaxis: { type: 'date', tickformat: '%H:%M:%S', nticks: 6, title: { text: 'Time, UTC' }, automargin: false }, yaxis: { title: { text: 'Distance from mid, bps' }, automargin: false } }
    return { data: [tr], layout: l }
  }, [d])
  const x = time !== null && time >= t0 && time <= t1 && t1 > t0 ? (time - t0) / (t1 - t0) : null
  return (
    <div className="relative flex min-h-0 flex-1 flex-col">
      <Plot data={data} layout={layout} label="Resting notional by time and distance from mid" onHoverX={(v) => useHover.setState({ from: 'heatmap', time: typeof v === 'string' ? Math.floor(Date.parse(`${v.replace(' ', 'T')}Z`) / 1000) : null })} />
      {x !== null && <div aria-hidden className="pointer-events-none absolute border-l border-dashed border-ink/60" style={{ left: `calc(${HM.l}px + ${x} * (100% - ${HM.l + 58}px))`, top: HM.t, bottom: HM.b }} />}
    </div>
  )
}
