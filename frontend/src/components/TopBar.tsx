import clsx from 'clsx'
import { Columns3, Info, Loader2, MessageSquare, Power, SlidersHorizontal, SquarePen } from 'lucide-react'
import type { ReactNode } from 'react'
import type { ModelInfo, ModelsResponse } from '../api/types'
import { ModelBadges } from './ModelBadges'
import { StatusDot } from './StatusDot'

export type View = 'chat' | 'compare'

interface Props {
  view: View
  onViewChange: (view: View) => void
  settingsOpen: boolean
  onToggleSettings: () => void
  data: ModelsResponse | null
  selected: ModelInfo | null
  hasChat: boolean
  streaming: boolean
  unloading: boolean
  onShowDetails: () => void
  onUnload: () => void
  onNewChat: () => void
}

function ToolbarButton({ onClick, disabled, title, children }: { onClick: () => void; disabled?: boolean; title: string; children: ReactNode }) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      title={title}
      className="flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs whitespace-nowrap text-zinc-400 transition hover:bg-white/5 hover:text-zinc-100 disabled:pointer-events-none disabled:opacity-40"
    >
      {children}
    </button>
  )
}

/** Selected model on the left; server state (what's in memory) on the right. */
export function TopBar({ view, onViewChange, settingsOpen, onToggleSettings, data, selected, hasChat, streaming, unloading, onShowDetails, onUnload, onNewChat }: Props) {
  let pill: ReactNode = null
  if (data?.loading) {
    pill = (
      <>
        <Loader2 className="size-3.5 animate-spin text-violet-300" />
        Loading <span className="max-w-48 truncate font-mono text-zinc-100">{data.loading}</span>…
      </>
    )
  } else if (data?.loaded) {
    pill = (
      <>
        <StatusDot state="loaded" />
        <span className="max-w-48 truncate font-mono text-zinc-100">{data.loaded}</span> in memory
        {data.last_load?.vram_mb != null && <span className="text-zinc-500">· {data.last_load.vram_mb.toLocaleString()} MB</span>}
      </>
    )
  } else if (data) {
    pill = (
      <>
        <StatusDot state="idle" />
        No model in memory
      </>
    )
  }

  return (
    <header className="flex h-14 shrink-0 items-center gap-3 border-b border-white/5 px-4">
      <nav className="flex shrink-0 gap-0.5 rounded-lg bg-black/30 p-0.5 ring-1 ring-white/5" aria-label="View">
        {(
          [
            ['chat', 'Chat', MessageSquare],
            ['compare', 'Compare', Columns3],
          ] as const
        ).map(([value, label, Icon]) => (
          <button
            key={value}
            type="button"
            onClick={() => onViewChange(value)}
            aria-current={view === value ? 'page' : undefined}
            className={clsx(
              'flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs transition',
              view === value ? 'bg-zinc-700/80 text-zinc-50 shadow' : 'text-zinc-400 hover:text-zinc-200',
            )}
          >
            <Icon className="size-3.5" /> {label}
          </button>
        ))}
      </nav>
      {view === 'chat' && selected && (
        <button
          type="button"
          onClick={onShowDetails}
          title="Model details"
          aria-label={`${selected.id}: model details`}
          className="flex min-w-0 items-center gap-2 rounded-lg px-2 py-1.5 transition hover:bg-white/5"
        >
          <span className="truncate font-mono text-sm text-zinc-100">{selected.id}</span>
          <span className="hidden items-center gap-1 md:flex">
            <ModelBadges model={selected} />
          </span>
          <Info className="size-3.5 shrink-0 text-zinc-500" />
        </button>
      )}

      <div className="ml-auto flex min-w-0 items-center gap-1">
        {pill && (
          <div className="mr-1 flex min-w-0 items-center gap-2 rounded-full border border-white/5 bg-zinc-900/60 px-3 py-1 text-xs whitespace-nowrap text-zinc-400">
            {pill}
          </div>
        )}
        {data?.loaded && (
          <ToolbarButton onClick={onUnload} disabled={streaming || unloading} title="Free the model's memory">
            <Power className="size-3.5" /> {unloading ? 'Unloading…' : 'Unload'}
          </ToolbarButton>
        )}
        {view === 'chat' && (
          <ToolbarButton onClick={onNewChat} disabled={!hasChat} title="Clear the conversation">
            <SquarePen className="size-3.5" /> New chat
          </ToolbarButton>
        )}
        <button
          type="button"
          onClick={onToggleSettings}
          aria-pressed={settingsOpen}
          title="Generation settings"
          aria-label="Generation settings"
          className={clsx(
            'ml-1 rounded-lg p-2 transition hover:bg-white/5',
            settingsOpen ? 'bg-white/5 text-violet-300' : 'text-zinc-400 hover:text-zinc-100',
          )}
        >
          <SlidersHorizontal className="size-4" />
        </button>
      </div>
    </header>
  )
}
