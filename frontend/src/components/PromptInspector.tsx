import clsx from 'clsx'
import { AlertTriangle, Loader2, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import { previewPrompt } from '../api/prompt'
import type { PreviewResponse, PromptMode } from '../api/types'

const DEBOUNCE_MS = 250

interface Props {
  draft: string
  modelId: string
  /** Explicit mode from settings; undefined uses the model's own. */
  mode: PromptMode | undefined
  maxNewTokens: number
  onClose: () => void
}

/** Live view of exactly what the model will receive for the current draft:
 *  the formatted prompt and how much of the context window it uses. */
export function PromptInspector({ draft, modelId, mode, maxNewTokens, onClose }: Props) {
  const [preview, setPreview] = useState<PreviewResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [pending, setPending] = useState(false)

  useEffect(() => {
    const ctrl = new AbortController()
    const id = setTimeout(async () => {
      setPending(true)
      try {
        setPreview(await previewPrompt({ prompt: draft, model: modelId, ...(mode && { mode }) }, ctrl.signal))
        setError(null)
      } catch (e) {
        if (!ctrl.signal.aborted) setError(e instanceof Error ? e.message : String(e))
      } finally {
        if (!ctrl.signal.aborted) setPending(false)
      }
    }, DEBOUNCE_MS)
    return () => {
      clearTimeout(id)
      ctrl.abort()
    }
  }, [draft, modelId, mode])

  const block = preview?.block_size ?? null
  const used = preview && block ? Math.min(1, preview.tokens / block) : 0

  return (
    <div className="mb-2 overflow-hidden rounded-2xl border border-white/10 bg-zinc-900/95 shadow-2xl shadow-black/50" aria-label="Prompt inspector">
      <div className="flex items-center gap-3 border-b border-white/5 px-4 py-2.5 text-xs">
        <span className="font-semibold text-zinc-200">What the model receives</span>
        {preview && (
          <span className="text-zinc-500">
            <span className="font-mono text-zinc-300">{preview.model}</span> · {preview.mode}
          </span>
        )}
        {pending && <Loader2 className="size-3.5 animate-spin text-zinc-500" />}
        <button type="button" onClick={onClose} aria-label="Close inspector" className="ml-auto rounded-md p-1 text-zinc-500 transition hover:bg-white/5 hover:text-zinc-200">
          <X className="size-3.5" />
        </button>
      </div>

      {error ? (
        <p className="px-4 py-3 text-xs text-red-300">{error}</p>
      ) : preview ? (
        <div className="space-y-3 px-4 py-3">
          <div>
            <div className="mb-1.5 flex justify-between text-[11px] text-zinc-400">
              <span>
                <span className="font-mono text-zinc-100 tabular-nums">{preview.tokens}</span> prompt tokens
                {block && <> of a {block}-token context</>}
              </span>
              <span>
                + up to <span className="font-mono text-zinc-300">{maxNewTokens}</span> new
              </span>
            </div>
            {block && (
              <div className="h-1.5 overflow-hidden rounded-full bg-white/5">
                <div
                  className={clsx('h-full rounded-full transition-all', preview.dropped_tokens > 0 ? 'bg-amber-400' : 'bg-gradient-to-r from-violet-500 to-cyan-400')}
                  style={{ width: `${used * 100}%` }}
                />
              </div>
            )}
            {preview.dropped_tokens > 0 && (
              <p className="mt-1.5 flex items-center gap-1.5 text-[11px] text-amber-300">
                <AlertTriangle className="size-3" /> Too long: the first {preview.dropped_tokens} tokens won't be seen by the model.
              </p>
            )}
          </div>
          <pre className="max-h-48 overflow-auto rounded-lg bg-black/40 p-3 font-mono text-xs leading-relaxed whitespace-pre-wrap text-zinc-300">
            {preview.text || <span className="text-zinc-600 italic">(empty)</span>}
          </pre>
        </div>
      ) : (
        <p className="px-4 py-3 text-xs text-zinc-500">Preparing preview…</p>
      )}
    </div>
  )
}
