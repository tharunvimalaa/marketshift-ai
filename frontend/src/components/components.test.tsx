import { act, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { api, ApiError, useApi, type Result } from '../lib/api'
import { Abstention, IntervalBar } from './Cost'
import { Transport } from './Transport'
import { ErrorState, Load, ModeBadge } from './ui'

const result = <T,>(r: Partial<Result<T>>): Result<T> => ({ data: null, error: null, loading: false, stale: false, reload: () => undefined, ...r })
const respond = (status: number, body: string) => vi.stubGlobal('fetch', vi.fn(() => Promise.resolve(new Response(body, { status }))))
afterEach(() => { vi.unstubAllGlobals(); vi.useRealTimers() })

describe('abstention', () => {
  it('explains every reason in words', () => {
    render(<Abstention p={{ abstain: true, abstain_reasons: ['interval_too_wide', 'stale_data'] }} />)
    expect(screen.getByTestId('abstention')).toHaveTextContent('Model abstained')
    expect(screen.getAllByRole('listitem')).toHaveLength(2)
    expect(screen.queryByText(/interval_too_wide/)).toBeNull()
  })
  it('makes no certainty claim when it did not abstain', () => {
    render(<Abstention p={{ abstain: false, abstain_reasons: [] }} />)
    expect(screen.getByTestId('abstention')).toHaveTextContent('No abstention rule was triggered')
    expect(screen.getByTestId('abstention').textContent).not.toMatch(/confiden|certain|safe/i)
  })
  it('describes the interval in text', () => {
    render(<IntervalBar now={1} lower={0.5} median={1.2} upper={2} />)
    expect(screen.getByRole('img')).toHaveAccessibleName('Current cost 1.00 bps; forecast 1.20 bps, interval 0.500 to 2.00 bps')
  })
})

describe('states', () => {
  it('shows loading, empty, stale and data', () => {
    const { rerender } = render(<Load r={result<number>({ loading: true })}>{(d) => <b>{d}</b>}</Load>)
    expect(screen.getByText('Loading')).toBeInTheDocument()
    rerender(<Load r={result({ data: 0 })} empty={() => 'No rows'}>{(d) => <b>{d}</b>}</Load>)
    expect(screen.getByText('No rows')).toBeInTheDocument()
    rerender(<Load r={result({ data: 7, stale: true, error: new ApiError('offline', 'gone') })}>{(d) => <b>{d}</b>}</Load>)
    expect(screen.getByText('7')).toBeInTheDocument()
    expect(document.querySelector('[data-state=stale]')).not.toBeNull()
  })
  it('separates a missing artifact from a failure and offers a retry', async () => {
    const reload = vi.fn()
    const { container, rerender } = render(<ErrorState error={new ApiError('not_ready', 'metrics/hf.json has not been produced yet', 503)} reload={reload} />)
    expect(container.querySelector('[data-state=missing]')).not.toBeNull()
    await userEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(reload).toHaveBeenCalledOnce()
    rerender(<ErrorState error={new ApiError('offline', 'The API did not respond.')} />)
    expect(container.querySelector('[data-state=offline]')).not.toBeNull()
  })
  it('names the mode in text, not only by colour', () => {
    render(<><ModeBadge mode="live" /><ModeBadge mode="historical" /><ModeBadge mode="synthetic" /></>)
    expect(screen.getByTestId('badge-live')).toHaveTextContent('Live')
    expect(screen.getByTestId('badge-historical')).toHaveTextContent('Replay')
    expect(screen.getByTestId('badge-synthetic')).toHaveTextContent('Synthetic')
  })
})

describe('api client', () => {
  it('classifies answers', async () => {
    respond(503, '{"detail":"not yet"}')
    await expect(api('/x')).rejects.toMatchObject({ kind: 'not_ready', message: 'not yet' })
    respond(500, '')
    await expect(api('/x')).rejects.toMatchObject({ kind: 'offline' })
    respond(422, '{"detail":[{"msg":"bad side"}]}')
    await expect(api('/x')).rejects.toMatchObject({ kind: 'request', message: 'bad side' })
    respond(200, '{"a":1}')
    await expect(api('/x')).resolves.toEqual({ a: 1 })
  })
  it('does not show an answer that belongs to another path', async () => {
    const waiting: Record<string, (r: Response) => void> = {}
    vi.stubGlobal('fetch', vi.fn((p: string) => new Promise<Response>((ok) => { waiting[p] = ok })))
    const View = ({ p }: { p: string }) => <Load r={useApi<{ v: string }>(p)}>{(d) => <b>{d.v}</b>}</Load>
    const { rerender } = render(<View p="/a" />)
    rerender(<View p="/b" />)
    await act(async () => { waiting['/a']?.(new Response('{"v":"old"}')); await Promise.resolve() })
    await act(async () => { waiting['/b']?.(new Response('{"v":"new"}')); await Promise.resolve() })
    await waitFor(() => { expect(screen.getByText('new')).toBeInTheDocument() })
    expect(screen.queryByText('old')).toBeNull()
  })
})

describe('replay controls', () => {
  it('plays with Space, steps, and marks retrospective analysis', async () => {
    const toggle = vi.fn(), jump = vi.fn(), retro = vi.fn()
    render(<Transport clock={60e6} start={0} end={120e6} playing={false} onToggle={toggle} onJump={jump} stepS={10} retrospective={false} onRetrospective={retro} />)
    expect(screen.getByTestId('replay-clock')).toHaveTextContent('00:01:00 UTC')
    await userEvent.keyboard(' ')
    expect(toggle).toHaveBeenCalledOnce()
    await userEvent.click(screen.getByRole('button', { name: 'Forward 10 seconds' }))
    expect(jump).toHaveBeenCalledWith(70e6)
    await userEvent.click(screen.getByRole('checkbox', { name: 'Retrospective' }))
    expect(retro).toHaveBeenCalledWith(true)
  })
})
