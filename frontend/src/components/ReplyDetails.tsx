import clsx from 'clsx'
import { useState, type ReactNode } from 'react'
import type { Reply } from '../chat/reply'

const FINISH: Record<string, string> = {
  eos: 'end-of-text token',
  length: 'max token limit',
  aborted: 'stopped',
}

function Item({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="min-w-0">
      <dt className="text-[10px] font-medium tracking-wide text-zinc-500 uppercase">{label}</dt>
      <dd className="mt-0.5 truncate font-mono text-xs text-zinc-200 tabular-nums">{children ?? '—'}</dd>
    </div>
  )
}

/** Everything needed to understand or reproduce a reply. */
export function ReplyDetails({ reply }: { reply: Reply }) {
  const [tab, setTab] = useState<'stats' | 'prompt'>('stats')
  const { request: req, stats, load } = reply

  return (
    <div className="mt-3 overflow-hidden rounded-xl border border-white/5 bg-zinc-900/60">
      <div className="flex gap-1 border-b border-white/5 px-2 pt-2">
        {(['stats', 'prompt'] as const).map((t) => (
          <button
            key={t}
            type="button"
            onClick={() => setTab(t)}
            className={clsx(
              '-mb-px rounded-t-md border-b-2 px-3 py-1.5 text-xs capitalize transition',
              tab === t ? 'border-violet-400 text-zinc-100' : 'border-transparent text-zinc-500 hover:text-zinc-300',
            )}
          >
            {t === 'prompt' ? 'Exact prompt' : 'Stats'}
          </button>
        ))}
      </div>

      {tab === 'stats' ? (
        <dl className="grid grid-cols-2 gap-x-6 gap-y-3 p-4 sm:grid-cols-4">
          <Item label="Model">{reply.model}</Item>
          <Item label="Mode">{reply.mode ?? req.mode ?? 'auto'}</Item>
          <Item label="Temperature">{req.temperature}</Item>
          <Item label="Top-k">{req.top_k === null ? 'off' : req.top_k}</Item>
          <Item label="Max new tokens">{req.max_new_tokens}</Item>
          <Item label="Seed">{req.seed}</Item>
          <Item label="Prompt tokens">
            {reply.promptTokens != null && (
              <span className={clsx(reply.truncated && 'text-amber-300')}>
                {reply.promptTokens} / {reply.blockSize}
              </span>
            )}
          </Item>
          <Item label="Finish">{stats && FINISH[stats.finishReason]}</Item>
          <Item label="Tokens">{stats?.tokens}</Item>
          <Item label="Speed">{stats?.tokensPerSec != null && `${stats.tokensPerSec} tok/s`}</Item>
          <Item label="First token">{stats?.ttftMs != null && `${Math.round(stats.ttftMs)} ms`}</Item>
          <Item label="Total time">{stats && `${stats.seconds.toFixed(2)} s`}</Item>
          {load && (
            <Item label="Model load">
              {load.load_seconds.toFixed(2)} s{load.vram_mb != null && ` · ${load.vram_mb} MB`}
            </Item>
          )}
        </dl>
      ) : (
        <div className="p-4">
          {reply.promptText !== undefined ? (
            <pre className="max-h-72 overflow-auto rounded-lg bg-black/40 p-3 font-mono text-xs leading-relaxed whitespace-pre-wrap text-zinc-300">
              {reply.promptText}
            </pre>
          ) : (
            <p className="text-xs text-zinc-500">Not available — the request didn't reach generation.</p>
          )}
          {reply.truncated && (
            <p className="mt-2 text-[11px] text-amber-300/90">
              Longer than the model's {reply.blockSize}-token context: only the last {reply.blockSize} tokens were used.
            </p>
          )}
        </div>
      )}
    </div>
  )
}
