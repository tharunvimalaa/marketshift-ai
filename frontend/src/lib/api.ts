import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { create } from 'zustand'

export type ErrorKind = 'offline' | 'not_ready' | 'not_found' | 'request'
export class ApiError extends Error {
  constructor(readonly kind: ErrorKind, message: string, readonly status = 0) { super(message) }
}

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  let r: Response
  try {
    r = await fetch(path, init)
  } catch (e) {
    if (e instanceof DOMException && e.name === 'AbortError') throw e
    throw new ApiError('offline', 'The API did not respond.')
  }
  let body: unknown
  try { body = await r.json() } catch { body = undefined }
  if (r.ok && body !== undefined) return body as T
  // A proxy in front of a stopped API answers 5xx without a JSON body.
  if (body === undefined) throw new ApiError(r.status >= 500 || r.ok ? 'offline' : 'request', r.status >= 500 || r.ok ? 'The API did not respond.' : `Request failed with status ${r.status}.`, r.status)
  const raw = (body as { detail?: unknown }).detail
  const detail = typeof raw === 'string' ? raw : Array.isArray(raw) ? raw.map((x: { msg?: string }) => x.msg ?? '').join('; ') : `Request failed with status ${r.status}.`
  throw new ApiError(r.status === 503 ? 'not_ready' : r.status === 404 ? 'not_found' : 'request', detail, r.status)
}

export function url(path: string, params: Record<string, string | number | boolean | null | undefined> = {}): string {
  const q = new URLSearchParams()
  for (const [k, v] of Object.entries(params)) if (v !== null && v !== undefined) q.set(k, String(v))
  const s = q.toString()
  return `/api/v1${path}${s ? `?${s}` : ''}`
}

/** Connection state shared by all panels. `epoch` changes when the API comes back so failed panels reload. */
export const useConnection = create<{ state: 'connecting' | 'up' | 'down'; epoch: number; set: (up: boolean) => void }>((set) => ({
  state: 'connecting', epoch: 0,
  set: (up) => set((s) => ({ state: up ? 'up' : 'down', epoch: up && s.state === 'down' ? s.epoch + 1 : s.epoch })),
}))

export interface Result<T> { data: T | null; error: ApiError | null; loading: boolean; stale: boolean; reload: () => void }
interface Opts { poll?: number; /** Data is kept while the path changes inside one scope. */ scope?: string; cache?: boolean }

/** A polled resource that failed, for example a model that does not exist yet, is asked for less often. */
const RETRY_MS = 10_000
const cache = new Map<string, unknown>()

export function useApi<T>(path: string | null, { poll, scope, cache: useCache = false }: Opts = {}): Result<T> {
  const key = scope ?? path ?? ''
  const epoch = useConnection((s) => s.epoch)
  const [tick, setTick] = useState(0)
  const [st, setSt] = useState<{ key: string; data: T | null; error: ApiError | null; done: boolean }>({ key: '', data: null, error: null, done: false })
  const want = useRef<string | null>(null)
  const busy = useRef<string | null>(null)
  const alive = useRef(true)
  const failed = useRef(0)
  const keyRef = useRef(key)
  useEffect(() => { keyRef.current = key }, [key])
  useEffect(() => { alive.current = true; return () => { alive.current = false } }, [])

  useEffect(() => {
    want.current = path
    if (!path) return
    let live = true
    const run = async (p: string) => {
      busy.current = key
      let next: { data: T | null; error: ApiError | null }
      try {
        const data = await api<T>(p)
        if (useCache) cache.set(p, data)
        next = { data, error: null }
      } catch (e) {
        failed.current = Date.now()
        next = { data: null, error: e instanceof ApiError ? e : new ApiError('request', String(e)) }
      }
      if (busy.current === key) busy.current = null
      // Within a scope a slightly older answer is still published: during playback the next one is already wanted.
      if (alive.current && keyRef.current === key) setSt((s) => ({ key, error: next.error, done: true, data: next.data ?? (next.error?.kind === 'offline' && s.key === key ? s.data : null) }))
      if (alive.current && keyRef.current === key && want.current && want.current !== p) void run(want.current)
    }
    if (busy.current !== key) void run(path)
    const id = poll ? setInterval(() => { if (live && busy.current !== key && !document.hidden && Date.now() - failed.current > RETRY_MS) void run(path) }, poll) : undefined
    return () => { live = false; clearInterval(id) }
  }, [path, key, poll, tick, epoch, useCache])

  const reload = useCallback(() => setTick((n) => n + 1), [])
  return useMemo(() => {
    if (!path) return { data: null, error: null, loading: false, stale: false, reload }
    const cur = st.key === key ? st : null
    const data = cur?.data ?? (!cur?.done && useCache ? ((cache.get(path) as T | undefined) ?? null) : null)
    return { data, error: cur?.error ?? null, loading: !cur?.done && !data, stale: !!(cur?.error && data), reload }
  }, [path, key, st, useCache, reload])
}
