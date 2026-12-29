import { CheckCircle2, Hourglass, Loader2, X, XCircle } from 'lucide-react'
import { useEffect, useState } from 'react'
import type { LoadInfo } from '../api/types'

/** Server-side model activity, from a chat stream or a preload. */
export type Notice =
  | { kind: 'queued'; model: string }
  | { kind: 'loading'; model: string; since: number; afterCurrent?: boolean }
  | { kind: 'loaded'; info: LoadInfo }
  | { kind: 'error'; message: string }

function Elapsed({ since }: { since: number }) {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), 100)
    return () => clearInterval(id)
  }, [])
  return <span className="font-mono text-zinc-500 tabular-nums">{((now - since) / 1000).toFixed(1)}s</span>
}

const Model = ({ id }: { id: string }) => <span className="font-mono text-zinc-100">{id}</span>

export function ActivityBanner({ notice, onDismiss }: { notice: Notice | null; onDismiss: () => void }) {
  if (!notice) return null

  let tone = 'border-white/10 bg-zinc-900/90 text-zinc-300'
  let body
  switch (notice.kind) {
    case 'queued':
      body = (
        <>
          <Hourglass className="size-4 text-amber-300" />
          <span>Waiting for another request to finish before using <Model id={notice.model} />…</span>
        </>
      )
      break
    case 'loading':
      body = (
        <>
          <Loader2 className="size-4 animate-spin text-violet-300" />
          <span>
            Loading <Model id={notice.model} />
            {notice.afterCurrent ? ' after the current response' : ''}…
          </span>
          <Elapsed since={notice.since} />
        </>
      )
      break
    case 'loaded': {
      const { model, load_seconds, vram_mb } = notice.info
      tone = 'border-emerald-500/20 bg-emerald-950/70 text-emerald-100/90'
      body = (
        <>
          <CheckCircle2 className="size-4 text-emerald-300" />
          <span>
            Loaded <Model id={model} /> in {load_seconds.toFixed(2)}s
            {vram_mb != null && <span className="text-emerald-200/60"> · {vram_mb.toLocaleString()} MB VRAM</span>}
          </span>
        </>
      )
      break
    }
    case 'error':
      tone = 'border-red-500/25 bg-red-950/70 text-red-100'
      body = (
        <>
          <XCircle className="size-4 shrink-0 text-red-300" />
          <span className="min-w-0 break-words">{notice.message}</span>
        </>
      )
  }

  return (
    <div className="pointer-events-none absolute inset-x-0 top-3 z-10 flex justify-center px-6">
      <div
        role="status"
        className={`pointer-events-auto flex max-w-2xl items-center gap-2.5 rounded-full border px-4 py-2 text-sm shadow-xl shadow-black/40 backdrop-blur ${tone}`}
      >
        {body}
        {(notice.kind === 'error' || notice.kind === 'loaded') && (
          <button
            type="button"
            onClick={onDismiss}
            aria-label="Dismiss"
            className="-mr-1.5 ml-1 rounded-full p-1 opacity-60 transition hover:bg-white/10 hover:opacity-100"
          >
            <X className="size-3.5" />
          </button>
        )}
      </div>
    </div>
  )
}
