import clsx from 'clsx'
import { Cpu, RefreshCw, Zap } from 'lucide-react'
import type { ModelInfo, ModelsResponse } from '../api/types'
import { formatRelative } from '../lib/format'
import { Logo } from './Logo'
import { ModelBadges } from './ModelBadges'
import { StatusDot, type DotState } from './StatusDot'

interface Props {
  data: ModelsResponse | null
  connected: boolean
  selectedId: string | null
  onSelect: (id: string) => void
  onRescan: () => void
  rescanning: boolean
}

function dotState(model: ModelInfo, data: ModelsResponse): DotState {
  if (model.error) return 'error'
  if (data.loading === model.id) return 'loading'
  return model.loaded ? 'loaded' : 'idle'
}

export function Sidebar({ data, connected, selectedId, onSelect, onRescan, rescanning }: Props) {
  const models = data?.models ?? []
  return (
    <aside className="flex w-80 shrink-0 flex-col border-r border-white/5 bg-zinc-900/40">
      <div className="flex items-center gap-3 px-5 pt-5 pb-6">
        <Logo size={34} />
        <div className="leading-tight">
          <div className="text-[15px] font-semibold tracking-tight">Daytona</div>
          <div className="text-xs text-zinc-500">LLM Workbench</div>
        </div>
      </div>

      <div className="flex items-center justify-between px-5 pb-2">
        <span className="text-[11px] font-semibold tracking-wider text-zinc-500 uppercase">
          Models {data && <span className="ml-1 text-zinc-600">{models.length}</span>}
        </span>
        <button
          type="button"
          onClick={onRescan}
          disabled={!connected || rescanning}
          title="Rescan models/ for new checkpoints"
          className="rounded-md p-1.5 text-zinc-500 transition hover:bg-white/5 hover:text-zinc-200 disabled:pointer-events-none disabled:opacity-40"
        >
          <RefreshCw className={clsx('size-3.5', rescanning && 'animate-spin')} />
        </button>
      </div>

      <nav className="flex-1 space-y-1 overflow-y-auto px-3 pb-4">
        {!data &&
          connected &&
          [0, 1, 2].map((i) => <div key={i} className="h-[62px] animate-pulse rounded-xl bg-white/[0.03]" />)}
        {data &&
          models.map((model) => (
            <button
              key={model.id}
              type="button"
              onClick={() => onSelect(model.id)}
              className={clsx(
                'group w-full rounded-xl px-3 py-2.5 text-left transition',
                selectedId === model.id
                  ? 'bg-white/[0.06] ring-1 ring-white/10'
                  : 'hover:bg-white/[0.03]',
              )}
            >
              <div className="flex items-center gap-2.5">
                <StatusDot state={dotState(model, data)} />
                <span
                  className={clsx(
                    'truncate font-mono text-[13px]',
                    selectedId === model.id ? 'text-zinc-50' : 'text-zinc-300 group-hover:text-zinc-100',
                  )}
                >
                  {model.id}
                </span>
                {data.default === model.id && (
                  <span title="Used when a chat doesn't name a model" className="ml-auto text-violet-300">
                    <Zap className="size-3" />
                  </span>
                )}
              </div>
              <div className="mt-1.5 flex items-center gap-1.5 pl-[18px]">
                <ModelBadges model={model} />
                <span className="ml-auto shrink-0 text-[11px] text-zinc-600">
                  {formatRelative(model.meta?.created_at)}
                </span>
              </div>
            </button>
          ))}
      </nav>

      <footer className="flex items-center gap-2 border-t border-white/5 px-5 py-3 text-xs text-zinc-500">
        <Cpu className="size-3.5" />
        <span className="font-mono uppercase">{data?.device ?? '—'}</span>
        <span className="ml-auto flex items-center gap-1.5">
          <StatusDot state={connected ? 'loaded' : 'error'} className="scale-75" />
          {connected ? 'API connected' : 'API offline'}
        </span>
      </footer>
    </aside>
  )
}
