import { Component, lazy, Suspense, useEffect, useState, type ComponentType, type LazyExoticComponent, type ReactNode } from 'react'
import { Shell, WORKSPACES, type WorkspaceId } from './components/Shell'
import { Loading, Notice } from './components/ui'
import { api, useConnection } from './lib/api'
import { useStore } from './lib/store'
import type { Ready } from './lib/types'

const PAGES: Record<WorkspaceId, LazyExoticComponent<ComponentType>> = {
  market: lazy(() => import('./workspaces/Market')), research: lazy(() => import('./workspaces/Research')), simulation: lazy(() => import('./workspaces/Simulation')),
  performance: lazy(() => import('./workspaces/Performance')), uncertainty: lazy(() => import('./workspaces/Uncertainty')), data: lazy(() => import('./workspaces/DataExplorer')),
  experiments: lazy(() => import('./workspaces/Experiments')), system: lazy(() => import('./workspaces/System')),
}
const route = (): WorkspaceId => WORKSPACES.find((w) => location.hash === `#/${w.id}`)?.id ?? 'market'

class Boundary extends Component<{ children: ReactNode }, { failed: string | null }> {
  override state = { failed: null as string | null }
  static getDerivedStateFromError(e: unknown) { return { failed: e instanceof Error ? e.message : String(e) } }
  override render() {
    return this.state.failed === null ? this.props.children
      : <Notice kind="error" title="This workspace stopped working" action={<button className="btn mt-1" onClick={() => this.setState({ failed: null })}>Reload workspace</button>}>{this.state.failed}</Notice>
  }
}

/** Polls /health. On the first visit it opens recorded data if results exist, and the synthetic demonstration otherwise. */
function useBoot() {
  const mode = useStore((s) => s.mode)
  useEffect(() => {
    let stop = false, id: ReturnType<typeof setTimeout>
    const check = async () => {
      let up = true
      try { await api('/health') } catch { up = false }
      if (stop) return
      useConnection.getState().set(up)
      if (up && useStore.getState().mode === null) {
        // /ready answers 503 with the same body when no mode is complete.
        const r = await fetch('/ready').then((x) => x.json() as Promise<Ready>).catch(() => null)
        if (!stop && useStore.getState().mode === null) useStore.getState().setMode(r?.modes.historical?.ready ? 'historical' : 'synthetic')
      }
      id = setTimeout(() => void check(), up ? 10_000 : 3_000)
    }
    void check()
    return () => { stop = true; clearTimeout(id) }
  }, [])
  return mode
}

export function App() {
  const [ws, setWs] = useState(route)
  const mode = useBoot()
  const state = useConnection((s) => s.state)
  useEffect(() => {
    const f = () => { useStore.getState().set({ playing: false }); setWs(route()) }
    window.addEventListener('hashchange', f)
    return () => window.removeEventListener('hashchange', f)
  }, [])
  if (mode === null) return <div className="flex min-h-dvh">{state === 'down' ? <Notice kind="offline" title="Waiting for the local API"><p>Start it with <code className="font-mono text-ink">python -m uvicorn marketshift.api.app:app --app-dir src</code>. This page connects by itself.</p></Notice> : <Loading label="Connecting to the local API" />}</div>
  const Page = PAGES[ws]
  return (
    <Shell current={ws}>
      <Boundary key={`${ws}-${mode}`}><Suspense fallback={<Loading label="Opening workspace" />}><Page /></Suspense></Boundary>
    </Shell>
  )
}
