import { ChevronLeft, ChevronRight, Pause, Play, RotateCcw } from 'lucide-react'
import { useEffect } from 'react'
import { clockTime } from '../lib/format'
import { SPEEDS, useStore } from '../lib/store'
import { Check, Select } from './ui'

interface Props {
  clock: number; start: number; end: number; playing: boolean; onToggle: () => void; onJump: (t: number) => void
  stepS: number; retrospective: boolean; onRetrospective: (v: boolean) => void; startLabel?: string; children?: React.ReactNode
}

const typing = (t: EventTarget | null) => t instanceof HTMLElement && !!t.closest('input:not([type=range]):not([type=checkbox]), select, textarea, button, [role=tab], a')

export function Transport({ clock, start, end, playing, onToggle, onJump, stepS, retrospective, onRetrospective, startLabel = 'Start', children }: Props) {
  const { speed, set } = useStore()
  useEffect(() => {
    const f = (e: KeyboardEvent) => { if (e.code === 'Space' && !typing(e.target) && !e.repeat) { e.preventDefault(); onToggle() } }
    window.addEventListener('keydown', f)
    return () => window.removeEventListener('keydown', f)
  }, [onToggle])
  return (
    <div className={`flex flex-wrap items-center gap-x-3 gap-y-2 rounded-md border bg-panel px-3 py-2 ${retrospective ? 'border-gold/60' : 'border-line'}`} role="group" aria-label="Replay controls">
      <div className="flex items-center gap-1">
        <button className="btn-icon" aria-label={`Back to ${startLabel.toLowerCase()}`} title={startLabel} onClick={() => onJump(start)}><RotateCcw size={14} aria-hidden /></button>
        <button className="btn-icon" aria-label={`Back ${stepS} seconds`} title={`Back ${stepS} s`} onClick={() => onJump(clock - stepS * 1e6)}><ChevronLeft size={16} aria-hidden /></button>
        <button className="btn w-20" aria-keyshortcuts="Space" onClick={onToggle}>{playing ? <Pause size={14} aria-hidden /> : <Play size={14} aria-hidden />}{playing ? 'Pause' : 'Play'}</button>
        <button className="btn-icon" aria-label={`Forward ${stepS} seconds`} title={`Forward ${stepS} s`} onClick={() => onJump(clock + stepS * 1e6)}><ChevronRight size={16} aria-hidden /></button>
      </div>
      <Select label="Speed" value={String(speed)} options={SPEEDS.map((s) => ({ value: String(s), label: `${s}×` }))} onChange={(v) => set({ speed: Number(v) })} />
      <label className="flex min-w-40 flex-1 basis-52 items-center gap-2">
        <span className="sr-only">Replay clock</span>
        <span className="text-xs text-mute">{clockTime(start)}</span>
        <input type="range" className="min-w-0 flex-1 accent-[#45c4d4]" min={Math.round(start / 1e6)} max={Math.round(end / 1e6)} step={1} value={Math.round(clock / 1e6)} aria-valuetext={`${clockTime(clock)} UTC`} onChange={(e) => onJump(Number(e.target.value) * 1e6)} />
        <span className="text-xs text-mute">{clockTime(end)}</span>
      </label>
      <output className="font-medium" data-testid="replay-clock">{clockTime(clock)} UTC</output>
      {children}
      <Check label="Retrospective" checked={retrospective} onChange={onRetrospective} />
    </div>
  )
}
