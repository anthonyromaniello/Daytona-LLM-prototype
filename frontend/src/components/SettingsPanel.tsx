import clsx from 'clsx'
import { Dices, RotateCcw, X } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import type { GenerationConfig, PromptMode } from '../api/types'
import type { GenerationSettings } from '../settings/settings'

interface Props {
  settings: GenerationSettings
  gen: GenerationConfig
  /** The selected model's own prompt mode, shown for "Auto". */
  modelMode: PromptMode | undefined
  onChange: (patch: Partial<GenerationSettings>) => void
  onReset: () => void
  onClose: () => void
}

function Field({ label, hint, value, children }: { label: string; hint: string; value?: ReactNode; children: ReactNode }) {
  return (
    <div className="border-b border-white/5 px-5 py-4">
      <div className="flex items-baseline justify-between">
        <span className="text-sm font-medium text-zinc-200">{label}</span>
        {value !== undefined && <span className="font-mono text-xs text-zinc-400 tabular-nums">{value}</span>}
      </div>
      <div className="mt-2.5">{children}</div>
      <p className="mt-2 text-[11px] leading-relaxed text-zinc-500">{hint}</p>
    </div>
  )
}

function Segmented<T extends string>({ options, value, onChange }: { options: { value: T; label: string }[]; value: T; onChange: (v: T) => void }) {
  return (
    <div className="grid auto-cols-fr grid-flow-col gap-1 rounded-lg bg-black/30 p-1 ring-1 ring-white/5">
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          onClick={() => onChange(o.value)}
          aria-pressed={value === o.value}
          className={clsx(
            'rounded-md px-2 py-1 text-xs transition',
            value === o.value ? 'bg-zinc-700/80 text-zinc-50 shadow' : 'text-zinc-400 hover:text-zinc-200',
          )}
        >
          {o.label}
        </button>
      ))}
    </div>
  )
}

/** Number input that only commits valid values (on blur/Enter), so typing
 *  an intermediate value like "0." doesn't get clamped mid-edit. */
function NumberInput({ value, onCommit, step, min, max, label }: { value: number; onCommit: (n: number) => void; step?: number; min: number; max: number; label: string }) {
  const [draft, setDraft] = useState(String(value))
  // Follow outside changes (slider, reset) -- adjusting state during render
  // is React's recommended alternative to syncing it in an effect.
  const [shown, setShown] = useState(value)
  if (value !== shown) {
    setShown(value)
    setDraft(String(value))
  }
  const commit = () => {
    const n = Number(draft)
    if (draft.trim() !== '' && Number.isFinite(n)) onCommit(n)
    else setDraft(String(value))
  }
  return (
    <input
      type="number"
      aria-label={label}
      value={draft}
      step={step}
      min={min}
      max={max}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => e.key === 'Enter' && commit()}
      className="w-20 rounded-md bg-black/30 px-2 py-1 text-right font-mono text-xs text-zinc-100 ring-1 ring-white/10 focus:ring-violet-400/50 focus:outline-none"
    />
  )
}

function Slider({ value, min, max, step, onChange, label, disabled }: { value: number; min: number; max: number; step: number; onChange: (n: number) => void; label: string; disabled?: boolean }) {
  return (
    <input
      type="range"
      aria-label={label}
      value={Math.min(value, max)}
      min={min}
      max={max}
      step={step}
      disabled={disabled}
      onChange={(e) => onChange(Number(e.target.value))}
      className="h-1.5 flex-1 cursor-pointer appearance-auto accent-violet-400 disabled:cursor-not-allowed disabled:opacity-30"
    />
  )
}

export function SettingsPanel({ settings: s, gen, modelMode, onChange, onReset, onClose }: Props) {
  const { limits } = gen
  return (
    <aside className="flex w-80 shrink-0 flex-col border-l border-white/5 bg-zinc-900/40" aria-label="Generation settings">
      <div className="flex h-14 shrink-0 items-center justify-between border-b border-white/5 px-5">
        <span className="text-sm font-semibold">Generation settings</span>
        <div className="flex items-center gap-1">
          <button type="button" onClick={onReset} title="Reset to defaults" className="rounded-md p-1.5 text-zinc-500 transition hover:bg-white/5 hover:text-zinc-200">
            <RotateCcw className="size-3.5" />
          </button>
          <button type="button" onClick={onClose} aria-label="Close settings" className="rounded-md p-1.5 text-zinc-500 transition hover:bg-white/5 hover:text-zinc-200">
            <X className="size-4" />
          </button>
        </div>
      </div>

      <div className="flex-1 overflow-y-auto">
        <Field
          label="Prompt mode"
          hint="Instruct wraps your message in the Alpaca instruction template that fine-tuned models were trained on; raw sends it as-is for base models to continue."
        >
          <Segmented
            value={s.mode}
            onChange={(mode) => onChange({ mode })}
            options={[
              { value: 'auto', label: modelMode ? `Auto (${modelMode})` : 'Auto' },
              { value: 'instruct', label: 'Instruct' },
              { value: 'raw', label: 'Raw' },
            ]}
          />
        </Field>

        <Field
          label="Temperature"
          value={s.temperature.toFixed(2)}
          hint="Randomness of sampling. Lower is more predictable and repetitive; higher is more varied and more likely to ramble."
        >
          <div className="flex items-center gap-3">
            <Slider label="Temperature" value={s.temperature} min={0.05} max={2} step={0.05} onChange={(temperature) => onChange({ temperature })} />
            <NumberInput label="Temperature value" value={s.temperature} min={0.01} max={limits.temperature} step={0.05} onCommit={(temperature) => onChange({ temperature })} />
          </div>
        </Field>

        <Field
          label="Top-k"
          value={s.topK === null ? 'off' : s.topK}
          hint="Only the k most likely next tokens can be picked. Off samples from the whole vocabulary."
        >
          <div className="flex items-center gap-3">
            <input
              type="checkbox"
              aria-label="Enable top-k"
              checked={s.topK !== null}
              onChange={(e) => onChange({ topK: e.target.checked ? (gen.defaults.top_k ?? 40) : null })}
              className="size-4 accent-violet-400"
            />
            <Slider label="Top-k" disabled={s.topK === null} value={s.topK ?? 40} min={1} max={200} step={1} onChange={(topK) => onChange({ topK })} />
            {s.topK !== null && <NumberInput label="Top-k value" value={s.topK} min={1} max={limits.top_k} onCommit={(topK) => onChange({ topK })} />}
          </div>
        </Field>

        <Field
          label="Max new tokens"
          value={s.maxNewTokens}
          hint="Upper bound on the reply length. Generation also stops earlier if the model emits its end-of-text token."
        >
          <div className="flex items-center gap-3">
            <Slider label="Max new tokens" value={s.maxNewTokens} min={1} max={1024} step={1} onChange={(maxNewTokens) => onChange({ maxNewTokens })} />
            <NumberInput label="Max new tokens value" value={s.maxNewTokens} min={1} max={limits.max_new_tokens} onCommit={(maxNewTokens) => onChange({ maxNewTokens })} />
          </div>
        </Field>

        <Field
          label="Seed"
          hint="Every request is sent with a seed and replies remember theirs, so any reply can be reproduced exactly. Fix the seed to get the same output for the same prompt and settings."
        >
          <Segmented
            value={s.seedMode}
            onChange={(seedMode) => onChange({ seedMode })}
            options={[
              { value: 'random', label: 'Random each time' },
              { value: 'fixed', label: 'Fixed' },
            ]}
          />
          {s.seedMode === 'fixed' && (
            <div className="mt-2.5 flex items-center justify-end gap-2">
              <button
                type="button"
                title="Pick a random seed"
                onClick={() => onChange({ seed: Math.floor(Math.random() * 100000) })}
                className="rounded-md p-1.5 text-zinc-500 transition hover:bg-white/5 hover:text-zinc-200"
              >
                <Dices className="size-4" />
              </button>
              <NumberInput label="Seed value" value={s.seed} min={0} max={limits.seed} onCommit={(seed) => onChange({ seed })} />
            </div>
          )}
        </Field>
      </div>
    </aside>
  )
}
