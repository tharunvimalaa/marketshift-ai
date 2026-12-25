import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { ModelSwitch } from './ModelSwitch'

const state = { experimental: false, available: true }
const posts: string[] = []
beforeEach(() => {
  Object.assign(state, { experimental: false, available: true }); posts.length = 0
  vi.stubGlobal('fetch', vi.fn((path: string, init?: RequestInit) => {
    if (init?.method === 'POST') { posts.push(path); state.experimental = path.endsWith('experimental') }
    return Promise.resolve(new Response(JSON.stringify({ experimental: state.experimental, note: null, candidate: { version: 'x', assets: ['BTC-USD'], available: state.available, caution: 'It warns often.' } })))
  }))
})
afterEach(() => vi.unstubAllGlobals())

describe('ModelSwitch', () => {
  it('starts off, shows the caution before it is used, and switches both ways', async () => {
    const changed = vi.fn()
    render(<ModelSwitch asset="BTC-USD" onChange={changed} />)
    const s = await screen.findByRole('switch')
    expect(s).toHaveAttribute('aria-checked', 'false')
    expect(screen.getByText(/It warns often/)).toBeInTheDocument()
    fireEvent.click(s)
    await waitFor(() => expect(s).toHaveAttribute('aria-checked', 'true'))
    fireEvent.click(s)
    await waitFor(() => expect(s).toHaveAttribute('aria-checked', 'false'))
    expect(posts).toEqual(['/api/v1/live/model/experimental', '/api/v1/live/model/served'])
    expect(changed).toHaveBeenCalledTimes(2)
  })
  it('is hidden for other assets and disabled without the model file', async () => {
    const { container, unmount } = render(<ModelSwitch asset="SOL-USD" onChange={() => undefined} />)
    await waitFor(() => expect(fetch).toHaveBeenCalled())
    expect(container).toBeEmptyDOMElement()
    unmount()
    state.available = false
    render(<ModelSwitch asset="BTC-USD" onChange={() => undefined} />)
    expect(await screen.findByRole('switch')).toBeDisabled()
  })
})
