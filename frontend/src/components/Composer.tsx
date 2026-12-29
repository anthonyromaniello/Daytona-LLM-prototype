import clsx from 'clsx'
import { ArrowUp, ScanText, Square } from 'lucide-react'
import { useEffect, useImperativeHandle, useRef, useState, type Ref } from 'react'
import type { PromptMode } from '../api/types'
import { PromptInspector } from './PromptInspector'

export interface ComposerHandle {
  focus: () => void
}

interface Props {
  modelId: string | null
  /** Why sending is impossible right now (shown as the placeholder), or null. */
  disabledReason: string | null
  streaming: boolean
  onSend: (text: string) => void
  onStop: () => void
  /** For the prompt inspector: explicit mode (undefined = model's own) and reply length. */
  mode: PromptMode | undefined
  maxNewTokens: number
  ref?: Ref<ComposerHandle>
}

const MAX_HEIGHT_PX = 240

export function Composer({ modelId, disabledReason, streaming, onSend, onStop, mode, maxNewTokens, ref }: Props) {
  const [text, setText] = useState('')
  const [inspecting, setInspecting] = useState(false)
  const textarea = useRef<HTMLTextAreaElement>(null)
  const disabled = disabledReason !== null
  const canSend = !disabled && !streaming && text.trim().length > 0

  useImperativeHandle(ref, () => ({ focus: () => textarea.current?.focus() }), [])

  // Focus whenever the composer becomes usable (autoFocus doesn't apply to a
  // textarea that starts out disabled, e.g. while the model list loads).
  useEffect(() => {
    if (!disabled) textarea.current?.focus()
  }, [disabled])

  // Grow with the content up to MAX_HEIGHT_PX, then scroll.
  useEffect(() => {
    const el = textarea.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${Math.min(el.scrollHeight, MAX_HEIGHT_PX)}px`
  }, [text])

  const submit = () => {
    if (!canSend) return
    onSend(text.trim())
    setText('')
  }

  return (
    <div className="shrink-0 px-6 pt-2 pb-5">
      <div className="mx-auto max-w-3xl">
        {inspecting && modelId && !disabled && (
          <PromptInspector draft={text} modelId={modelId} mode={mode} maxNewTokens={maxNewTokens} onClose={() => setInspecting(false)} />
        )}
        <form
          onSubmit={(e) => {
            e.preventDefault()
            submit()
          }}
          className="flex items-end gap-3 rounded-2xl border border-white/10 bg-zinc-900/80 p-2.5 shadow-2xl shadow-black/40 transition focus-within:border-violet-400/40 focus-within:ring-4 focus-within:ring-violet-500/10"
        >
          <textarea
            ref={textarea}
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              // Enter sends, Shift+Enter inserts a newline. Ignore Enter while an
              // IME composition is active (e.g. confirming Japanese input).
              if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
                e.preventDefault()
                submit()
              }
            }}
            disabled={disabled}
            rows={1}
            placeholder={disabledReason ?? (modelId ? `Message ${modelId}…` : 'Message…')}
            className="min-h-10 flex-1 resize-none bg-transparent px-2.5 py-2 text-[15px] leading-6 text-zinc-100 placeholder:text-zinc-500 focus:outline-none disabled:cursor-not-allowed"
          />
          <button
            type="button"
            onClick={() => setInspecting((v) => !v)}
            disabled={disabled}
            title="Inspect the exact prompt the model receives"
            aria-label="Inspect prompt"
            aria-pressed={inspecting}
            className={clsx(
              'grid size-10 shrink-0 place-items-center rounded-xl transition hover:bg-white/5 disabled:opacity-30',
              inspecting ? 'text-violet-300' : 'text-zinc-500 hover:text-zinc-200',
            )}
          >
            <ScanText className="size-5" />
          </button>
          {streaming ? (
            <button
              type="button"
              onClick={onStop}
              title="Stop generating"
              aria-label="Stop generating"
              className="grid size-10 shrink-0 place-items-center rounded-xl bg-zinc-100 text-zinc-900 transition hover:bg-white"
            >
              <Square className="size-3.5 fill-current" />
            </button>
          ) : (
            <button
              type="submit"
              disabled={!canSend}
              title="Send (Enter)"
              aria-label="Send"
              className="grid size-10 shrink-0 place-items-center rounded-xl bg-gradient-to-br from-violet-500 to-cyan-500 text-white shadow-lg shadow-violet-500/20 transition hover:brightness-110 disabled:opacity-30 disabled:shadow-none"
            >
              <ArrowUp className="size-5" />
            </button>
          )}
        </form>
        <p className="mt-2 text-center text-[11px] text-zinc-600">
          <kbd className="font-sans">Enter</kbd> to send · <kbd className="font-sans">Shift+Enter</kbd> for a new line ·
          each message is independent — the model doesn't see earlier turns
        </p>
      </div>
    </div>
  )
}
