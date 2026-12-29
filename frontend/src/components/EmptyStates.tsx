import { FolderOpen, PlugZap, RefreshCw } from 'lucide-react'
import type { ReactNode } from 'react'

function Shell({ icon, title, children }: { icon: ReactNode; title: string; children: ReactNode }) {
  return (
    <div className="grid h-full place-items-center px-8">
      <div className="w-full max-w-md text-center">
        <div className="mx-auto grid size-14 place-items-center rounded-2xl bg-zinc-900 ring-1 ring-white/10">{icon}</div>
        <h2 className="mt-5 text-lg font-semibold">{title}</h2>
        <div className="mt-2 text-sm text-zinc-400">{children}</div>
      </div>
    </div>
  )
}

function Command({ children }: { children: string }) {
  return (
    <code className="mt-3 block rounded-lg border border-white/5 bg-black/40 px-3 py-2 text-left font-mono text-xs text-zinc-300">
      <span className="text-zinc-600 select-none">$ </span>
      {children}
    </code>
  )
}

function ActionButton({ onClick, children }: { onClick: () => void; children: ReactNode }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className="mt-5 inline-flex items-center gap-2 rounded-lg bg-white/5 px-3 py-1.5 text-sm text-zinc-200 ring-1 ring-white/10 transition hover:bg-white/10"
    >
      {children}
    </button>
  )
}

export function BackendOffline({ error, onRetry }: { error: string; onRetry: () => void }) {
  return (
    <Shell icon={<PlugZap className="size-6 text-red-300" />} title="Can't reach the API">
      <p>Start the FastAPI server from the project root:</p>
      <Command>uvicorn app:app --reload</Command>
      <p className="mt-3 font-mono text-xs text-zinc-600">{error}</p>
      <ActionButton onClick={onRetry}>
        <RefreshCw className="size-3.5" /> Retry
      </ActionButton>
    </Shell>
  )
}

export function NoModels({ onRescan }: { onRescan: () => void }) {
  return (
    <Shell icon={<FolderOpen className="size-6 text-zinc-400" />} title="No checkpoints in models/">
      <p>Train a model, move existing checkpoints into <code className="font-mono">models/</code>, or create dummy models for UI work:</p>
      <Command>python scripts/make_dummy_models.py</Command>
      <ActionButton onClick={onRescan}>
        <RefreshCw className="size-3.5" /> Rescan
      </ActionButton>
    </Shell>
  )
}
