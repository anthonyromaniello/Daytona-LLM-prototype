import clsx from 'clsx'
import { AlertTriangle, ArrowLeftRight, Braces, Check, ChartNoAxesColumn, Copy, Repeat2, RotateCcw, Scissors, Square } from 'lucide-react'
import { Fragment, useLayoutEffect, useState, type ReactNode } from 'react'
import { isActive, type Reply, type Turn } from '../chat/reply'
import { useStickToBottom } from '../hooks/useStickToBottom'
import { ReplyDetails } from './ReplyDetails'

interface Props {
  turns: Turn[]
  streaming: boolean
  /** Re-run the prompt with the current model and settings (new seed). */
  onRegenerate: (turn: Turn) => void
  /** Re-send the reply's exact request as a new turn. */
  onReproduce: (turn: Turn) => void
  /** Re-pins scrolling to the bottom when a new turn starts. */
  pinKey: number
}

export function ChatView({ turns, streaming, onRegenerate, onReproduce, pinKey }: Props) {
  const last = turns.at(-1)
  const { ref, onScroll, pin } = useStickToBottom<HTMLDivElement>(
    `${turns.length}:${last?.reply.text.length}:${last?.reply.status}`,
  )
  useLayoutEffect(pin, [pinKey, pin])

  return (
    <div ref={ref} onScroll={onScroll} className="h-full overflow-y-auto">
      <div className="mx-auto max-w-3xl space-y-6 px-6 pt-16 pb-8">
        {turns.map((turn, i) => (
          <Fragment key={turn.id}>
            {i > 0 && turn.reply.model !== turns[i - 1].reply.model && <SwitchDivider model={turn.reply.model} />}
            <UserMessage text={turn.prompt} />
            <ReplyMessage
              reply={turn.reply}
              canRegenerate={turn === last && !streaming}
              canReproduce={!streaming}
              onRegenerate={() => onRegenerate(turn)}
              onReproduce={() => onReproduce(turn)}
            />
          </Fragment>
        ))}
      </div>
    </div>
  )
}

function SwitchDivider({ model }: { model: string }) {
  return (
    <div className="flex items-center gap-3 py-1 text-[11px] text-zinc-500">
      <div className="h-px flex-1 bg-gradient-to-r from-transparent to-white/10" />
      <span className="flex items-center gap-1.5">
        <ArrowLeftRight className="size-3" /> switched to <span className="font-mono text-zinc-300">{model}</span>
      </span>
      <div className="h-px flex-1 bg-gradient-to-l from-transparent to-white/10" />
    </div>
  )
}

function UserMessage({ text }: { text: string }) {
  return (
    <div className="flex justify-end">
      <div className="max-w-[85%] rounded-2xl rounded-br-md bg-violet-500/15 px-4 py-2.5 text-[15px] leading-relaxed whitespace-pre-wrap text-zinc-100 ring-1 ring-violet-400/20">
        {text}
      </div>
    </div>
  )
}

const PENDING_TEXT: Partial<Record<Reply['status'], string>> = {
  waiting: 'Waiting for the server…',
  queued: 'Queued behind another request…',
  loading: 'Loading the model…',
}

interface ReplyProps {
  reply: Reply
  canRegenerate: boolean
  canReproduce: boolean
  onRegenerate: () => void
  onReproduce: () => void
}

function ReplyMessage({ reply, canRegenerate, canReproduce, onRegenerate, onReproduce }: ReplyProps) {
  const [showDetails, setShowDetails] = useState(false)
  const active = isActive(reply.status)
  const pending = PENDING_TEXT[reply.status]
  const empty = !reply.text && !active && reply.status !== 'error'

  return (
    <div className="group flex gap-3">
      <div
        className={clsx(
          'mt-0.5 size-7 shrink-0 rounded-lg bg-gradient-to-br from-violet-500 to-cyan-400 ring-1 ring-white/10',
          active && 'animate-pulse',
        )}
      />
      <div className="min-w-0 flex-1">
        <div className="mb-1 flex items-center gap-2 text-xs">
          <span className="font-mono text-zinc-400">{reply.model}</span>
          {reply.mode && <span className="text-zinc-600">· {reply.mode}</span>}
        </div>

        {pending && !reply.text && <div className="text-[15px] text-zinc-500 italic">{pending}</div>}
        {reply.status === 'streaming' && !reply.text && <TypingDots />}
        {reply.text && (
          <div className="text-[15px] leading-relaxed break-words whitespace-pre-wrap text-zinc-200">
            {reply.text}
            {reply.status === 'streaming' && (
              <span className="ml-0.5 inline-block h-[1.1em] w-[0.5ch] translate-y-[0.2em] animate-pulse bg-violet-300/80" />
            )}
          </div>
        )}
        {empty && <div className="text-[15px] text-zinc-500 italic">(empty response — the model ended immediately)</div>}

        {reply.status === 'error' && (
          <div className="mt-2 flex gap-2 rounded-xl border border-red-500/25 bg-red-500/[0.07] px-3 py-2 text-sm text-red-200">
            <AlertTriangle className="mt-0.5 size-4 shrink-0 text-red-300" />
            <span className="min-w-0 break-words">{reply.error}</span>
          </div>
        )}

        {!active && (
          <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-zinc-500">
            {reply.status === 'stopped' && (
              <Note icon={<Square className="size-2.5 fill-current" />}>stopped</Note>
            )}
            {reply.stats?.finishReason === 'length' && (
              <Note icon={<Scissors className="size-3" />}>hit the max token limit</Note>
            )}
            {reply.truncated && (
              <Note icon={<AlertTriangle className="size-3 text-amber-400" />}>
                prompt ({reply.promptTokens} tokens) exceeded the {reply.blockSize}-token context and was cut
              </Note>
            )}
            {reply.stats && reply.stats.tokens > 0 && (
              <span className="font-mono text-zinc-600 tabular-nums">
                {reply.stats.tokens} tokens{reply.stats.tokensPerSec != null && ` · ${reply.stats.tokensPerSec} tok/s`}
              </span>
            )}
            <span
              className={clsx(
                'ml-auto flex items-center gap-0.5 transition group-hover:opacity-100 focus-within:opacity-100',
                showDetails ? 'opacity-100' : 'opacity-0',
              )}
            >
              <IconButton label={showDetails ? 'Hide details' : 'Details'} onClick={() => setShowDetails((v) => !v)} active={showDetails}>
                <ChartNoAxesColumn className="size-3.5" />
              </IconButton>
              {reply.text && <CopyButton text={reply.text} />}
              <CopyButton text={JSON.stringify(reply.request, null, 2)} label="Copy request as JSON" icon={<Braces className="size-3.5" />} />
              {canReproduce && (
                <IconButton label="Reproduce (same model, settings and seed)" onClick={onReproduce}>
                  <Repeat2 className="size-3.5" />
                </IconButton>
              )}
              {canRegenerate && (
                <IconButton label="Regenerate (current model and settings, new seed)" onClick={onRegenerate}>
                  <RotateCcw className="size-3.5" />
                </IconButton>
              )}
            </span>
          </div>
        )}
        {showDetails && !active && <ReplyDetails reply={reply} />}
      </div>
    </div>
  )
}

function Note({ icon, children }: { icon: ReactNode; children: ReactNode }) {
  return (
    <span className="flex items-center gap-1">
      {icon}
      {children}
    </span>
  )
}

function TypingDots() {
  return (
    <div className="flex h-6 items-center gap-1">
      {[0, 150, 300].map((delay) => (
        <span key={delay} className="size-1.5 animate-bounce rounded-full bg-zinc-500" style={{ animationDelay: `${delay}ms` }} />
      ))}
    </div>
  )
}

function IconButton({ label, onClick, children, active }: { label: string; onClick: () => void; children: ReactNode; active?: boolean }) {
  return (
    <button
      type="button"
      title={label}
      aria-label={label}
      aria-pressed={active}
      onClick={onClick}
      className={clsx(
        'rounded-md p-1.5 transition hover:bg-white/5 hover:text-zinc-200',
        active ? 'text-violet-300' : 'text-zinc-500',
      )}
    >
      {children}
    </button>
  )
}

function CopyButton({ text, label = 'Copy', icon }: { text: string; label?: string; icon?: ReactNode }) {
  const [copied, setCopied] = useState(false)
  return (
    <IconButton
      label={copied ? 'Copied' : label}
      onClick={() => {
        void navigator.clipboard?.writeText(text).then(() => {
          setCopied(true)
          setTimeout(() => setCopied(false), 1500)
        })
      }}
    >
      {copied ? <Check className="size-3.5 text-emerald-400" /> : (icon ?? <Copy className="size-3.5" />)}
    </IconButton>
  )
}
