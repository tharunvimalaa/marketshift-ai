import { FlaskConical } from 'lucide-react'
import { useState } from 'react'
import { api, ApiError, url, useApi } from '../lib/api'
import type { LiveModel } from '../lib/types'
import { Tag } from './ui'

/** Live mode only: tries the unreleased candidate model. The server keeps the choice, and forgets it when it restarts. */
export function ModelSwitch({ asset, onChange }: { asset: string; onChange: () => void }) {
  const r = useApi<LiveModel>(url('/live/model'), { poll: 5000 })
  const [busy, setBusy] = useState(false)
  const [problem, setProblem] = useState<string | null>(null)
  const c = r.data?.candidate
  if (!r.data || !c?.assets.includes(asset)) return null
  const on = r.data.experimental
  const flip = async () => {
    setBusy(true); setProblem(null)
    try { await api(url(`/live/model/${on ? 'served' : 'experimental'}`), { method: 'POST' }); r.reload(); onChange() }
    catch (e) { setProblem(e instanceof ApiError ? e.message : 'The model could not be changed.') }
    finally { setBusy(false) }
  }
  return (
    <div className={`rounded border px-2.5 py-2 ${on ? 'border-gold/50' : 'border-line'}`} data-testid="model-switch">
      <button type="button" role="switch" aria-checked={on} disabled={busy || (!on && !c.available)} onClick={() => void flip()} className="flex w-full items-center gap-2 text-left disabled:opacity-60">
        <span aria-hidden className={`relative h-4 w-7 shrink-0 rounded-full border transition-colors ${on ? 'border-gold bg-gold/40' : 'border-edge bg-raised'}`}>
          <span className={`absolute top-0.5 size-2.5 rounded-full transition-all ${on ? 'left-3.5 bg-gold' : 'left-0.5 bg-soft'}`} />
        </span>
        <FlaskConical size={14} className="shrink-0" aria-hidden />
        <span className="flex-1">Experimental model</span>
        <Tag tone={on ? 'warn' : 'info'}>{on ? 'On' : 'Off'}</Tag>
      </button>
      <p className={`mt-1.5 text-xs ${on ? 'text-gold' : 'text-mute'}`} role="status">Not released. {c.caution} Calibration restarts after each switch.</p>
      {!c.available && <p className="mt-1.5 text-xs text-mute">The model file is not on this machine.</p>}
      {(problem ?? r.data.note) && <p className="mt-1.5 text-xs text-bad" role="alert">{problem ?? r.data.note}</p>}
    </div>
  )
}
