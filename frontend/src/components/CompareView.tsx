import clsx from 'clsx'
import { AlertTriangle, ChartNoAxesColumn, Check, Loader2, Play, Plus, Save, Scissors, Square, Trash2, X } from 'lucide-react'
import { useEffect, useMemo, useState, type ReactNode } from 'react'
import type { ModelInfo } from '../api/types'
import { isActive, type Reply } from '../chat/reply'
import { cellKey } from '../compare/plan'
import { loadDraft, loadSuites, saveDraft, saveSuites, upsertSuite, type Suite } from '../compare/suites'
import type { CompareRun } from '../hooks/useCompare'
import type { GenerationSettings } from '../settings/settings'
import { Badge } from './Badge'
import { ReplyDetails } from './ReplyDetails'

interface Props {
  models: ModelInfo[]
  settings: GenerationSettings
  run: CompareRun | null
  running: boolean
  /** Why a run can't start right now (e.g. a chat reply is streaming). */
  blockedReason: string | null
  onStart: (models: string[], prompts: string[]) => void
  onStop: () => void
  onClear: () => void
}

function Card({ title, aside, children }: { title: ReactNode; aside?: ReactNode; children: ReactNode }) {
  return (
    <section className="flex min-w-0 flex-col rounded-2xl border border-white/5 bg-zinc-900/50">
      <div className="flex items-center gap-3 border-b border-white/5 px-4 py-3">
        <h2 className="text-sm font-semibold text-zinc-200">{title}</h2>
        <div className="ml-auto flex items-center gap-1.5">{aside}</div>
      </div>
      <div className="flex-1 p-4">{children}</div>
    </section>
  )
}

const smallButton =
  'flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs text-zinc-400 ring-1 ring-white/10 transition hover:bg-white/5 hover:text-zinc-100 disabled:pointer-events-none disabled:opacity-40'

export function CompareView({ models, settings, run, running, blockedReason, onStart, onStop, onClear }: Props) {
  const [draft, setDraft] = useState(loadDraft)
  const [suites, setSuites] = useState<Suite[]>(loadSuites)
  const [suiteName, setSuiteName] = useState<string | null>(null) // non-null: "save as" input open

  useEffect(() => saveDraft(draft), [draft])

  const usable = models.filter((m) => !m.error)
  const selected = draft.models.filter((id) => usable.some((m) => m.id === id))
  const prompts = draft.prompts.map((p) => p.trim()).filter(Boolean)
  const suite = suites.find((s) => s.id === draft.suiteId) ?? null
  const canRun = !running && !blockedReason && selected.length > 0 && prompts.length > 0

  const toggleModel = (id: string) =>
    setDraft((d) => ({ ...d, models: d.models.includes(id) ? d.models.filter((m) => m !== id) : [...d.models, id] }))
  const setPrompt = (i: number, text: string) =>
    setDraft((d) => ({ ...d, prompts: d.prompts.map((p, j) => (j === i ? text : p)) }))
  const removePrompt = (i: number) =>
    setDraft((d) => ({ ...d, prompts: d.prompts.length > 1 ? d.prompts.filter((_, j) => j !== i) : [''] }))

  const saveSuite = () => {
    if (!suiteName?.trim() || prompts.length === 0) return
    const result = upsertSuite(suites, suiteName, prompts)
    setSuites(result.suites)
    saveSuites(result.suites)
    setDraft((d) => ({ ...d, suiteId: result.suite.id }))
    setSuiteName(null)
  }
  const deleteSuite = () => {
    if (!suite) return
    const next = suites.filter((s) => s.id !== suite.id)
    setSuites(next)
    saveSuites(next)
    setDraft((d) => ({ ...d, suiteId: null }))
  }

  const runs = selected.length * prompts.length
  const seedNote = settings.seedMode === 'fixed' ? `seed ${settings.seed}` : 'one random seed'

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-7xl space-y-5 px-8 pt-8 pb-16">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Compare models</h1>
          <p className="mt-1 text-sm text-zinc-400">
            Run the same prompts through several models with identical settings and seed. Models run one after
            another — each loads once and answers every prompt before the next.
          </p>
        </div>

        <div className="grid gap-5 lg:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
          <Card
            title="Models"
            aside={
              <>
                <span className="text-xs text-zinc-500">{selected.length} selected</span>
                <button type="button" className={smallButton} onClick={() => setDraft((d) => ({ ...d, models: usable.map((m) => m.id) }))}>
                  All
                </button>
                <button type="button" className={smallButton} onClick={() => setDraft((d) => ({ ...d, models: [] }))}>
                  None
                </button>
              </>
            }
          >
            <div className="flex flex-wrap gap-2">
              {usable.map((m) => {
                const on = selected.includes(m.id)
                return (
                  <button
                    key={m.id}
                    type="button"
                    aria-pressed={on}
                    onClick={() => toggleModel(m.id)}
                    className={clsx(
                      'flex items-center gap-2 rounded-xl px-3 py-2 text-left ring-1 transition',
                      on ? 'bg-violet-500/15 ring-violet-400/40' : 'bg-black/20 ring-white/10 hover:ring-white/20',
                    )}
                  >
                    <span
                      className={clsx(
                        'grid size-4 place-items-center rounded ring-1',
                        on ? 'bg-violet-500 ring-violet-400' : 'ring-zinc-600',
                      )}
                    >
                      {on && <Check className="size-3 text-white" />}
                    </span>
                    <span className="font-mono text-[13px] text-zinc-200">{m.id}</span>
                    {m.meta?.prompt_mode && <Badge tone={m.meta.prompt_mode}>{m.meta.prompt_mode}</Badge>}
                  </button>
                )
              })}
              {usable.length === 0 && <p className="text-sm text-zinc-500">No readable checkpoints in models/.</p>}
            </div>
          </Card>

          <Card
            title={
              <>
                Prompts{' '}
                {suite && (
                  <span className="ml-1 font-normal text-zinc-500">
                    · suite <span className="text-zinc-300">{suite.name}</span>
                  </span>
                )}
              </>
            }
            aside={
              <>
                <select
                  aria-label="Load prompt suite"
                  value=""
                  onChange={(e) => {
                    const s = suites.find((x) => x.id === e.target.value)
                    if (s) setDraft((d) => ({ ...d, prompts: [...s.prompts], suiteId: s.id }))
                  }}
                  disabled={suites.length === 0}
                  className="rounded-lg bg-black/30 px-2 py-1.5 text-xs text-zinc-300 ring-1 ring-white/10 focus:outline-none disabled:opacity-40"
                >
                  <option value="">{suites.length ? 'Load suite…' : 'No saved suites'}</option>
                  {suites.map((s) => (
                    <option key={s.id} value={s.id}>
                      {s.name} ({s.prompts.length})
                    </option>
                  ))}
                </select>
                <button type="button" className={smallButton} disabled={prompts.length === 0} onClick={() => setSuiteName(suite?.name ?? '')}>
                  <Save className="size-3.5" /> Save as suite
                </button>
                {suite && (
                  <button type="button" className={smallButton} onClick={deleteSuite} title={`Delete suite "${suite.name}"`} aria-label="Delete suite">
                    <Trash2 className="size-3.5" />
                  </button>
                )}
              </>
            }
          >
            {suiteName !== null && (
              <form
                className="mb-3 flex items-center gap-2"
                onSubmit={(e) => {
                  e.preventDefault()
                  saveSuite()
                }}
              >
                <input
                  autoFocus
                  aria-label="Suite name"
                  placeholder="Suite name"
                  value={suiteName}
                  onChange={(e) => setSuiteName(e.target.value)}
                  className="flex-1 rounded-lg bg-black/30 px-3 py-1.5 text-sm text-zinc-100 ring-1 ring-white/10 focus:ring-violet-400/50 focus:outline-none"
                />
                <button type="submit" disabled={!suiteName.trim()} className={smallButton}>
                  Save
                </button>
                <button type="button" onClick={() => setSuiteName(null)} className={smallButton} aria-label="Cancel">
                  <X className="size-3.5" />
                </button>
              </form>
            )}
            <ol className="space-y-2">
              {draft.prompts.map((p, i) => (
                <li key={i} className="flex items-start gap-2">
                  <span className="mt-2 w-5 shrink-0 text-right font-mono text-xs text-zinc-600">{i + 1}</span>
                  <textarea
                    aria-label={`Prompt ${i + 1}`}
                    value={p}
                    rows={Math.min(4, Math.max(1, p.split('\n').length))}
                    onChange={(e) => setPrompt(i, e.target.value)}
                    placeholder="Enter a prompt…"
                    className="min-h-9 flex-1 resize-y rounded-lg bg-black/30 px-3 py-2 text-sm text-zinc-100 ring-1 ring-white/10 placeholder:text-zinc-600 focus:ring-violet-400/50 focus:outline-none"
                  />
                  <button
                    type="button"
                    onClick={() => removePrompt(i)}
                    aria-label={`Remove prompt ${i + 1}`}
                    className="mt-1 rounded-md p-1.5 text-zinc-600 transition hover:bg-white/5 hover:text-zinc-300"
                  >
                    <X className="size-3.5" />
                  </button>
                </li>
              ))}
            </ol>
            <button type="button" className={clsx(smallButton, 'mt-3 ml-7')} onClick={() => setDraft((d) => ({ ...d, prompts: [...d.prompts, ''] }))}>
              <Plus className="size-3.5" /> Add prompt
            </button>
          </Card>
        </div>

        <div className="flex flex-wrap items-center gap-3 rounded-2xl border border-white/5 bg-zinc-900/50 px-4 py-3">
          <span className="text-sm text-zinc-400">
            <span className="text-zinc-200">{selected.length}</span> model{selected.length === 1 ? '' : 's'} ×{' '}
            <span className="text-zinc-200">{prompts.length}</span> prompt{prompts.length === 1 ? '' : 's'} ={' '}
            <span className="text-zinc-200">{runs}</span> run{runs === 1 ? '' : 's'} · {seedNote}, temperature {settings.temperature},
            max {settings.maxNewTokens} tokens
          </span>
          {blockedReason && !running && <span className="text-xs text-amber-300">{blockedReason}</span>}
          <div className="ml-auto flex items-center gap-2">
            {run && !running && (
              <button type="button" className={smallButton} onClick={onClear}>
                Clear results
              </button>
            )}
            {running ? (
              <button
                type="button"
                onClick={onStop}
                className="flex items-center gap-2 rounded-xl bg-zinc-100 px-4 py-2 text-sm font-medium text-zinc-900 transition hover:bg-white"
              >
                <Square className="size-3 fill-current" /> Stop
              </button>
            ) : (
              <button
                type="button"
                disabled={!canRun}
                onClick={() => onStart(selected, prompts)}
                className="flex items-center gap-2 rounded-xl bg-gradient-to-br from-violet-500 to-cyan-500 px-4 py-2 text-sm font-medium text-white shadow-lg shadow-violet-500/20 transition hover:brightness-110 disabled:opacity-30 disabled:shadow-none"
              >
                <Play className="size-3.5 fill-current" /> Run comparison
              </button>
            )}
          </div>
        </div>

        {run && <Results run={run} models={models} />}
      </div>
    </div>
  )
}

function Results({ run, models }: { run: CompareRun; models: ModelInfo[] }) {
  const total = run.models.length * run.prompts.length
  const finished = Object.values(run.cells).filter((r) => !isActive(r.status)).length
  // Columns share the width but never shrink below 20rem (then the table
  // scrolls horizontally); text wraps inside each column.
  const columns = `minmax(11rem, 15rem) repeat(${run.models.length}, minmax(20rem, 1fr))`
  const minWidth = `${11 + 20 * run.models.length}rem`

  const loadByModel = useMemo(
    () =>
      run.models.map((_, m) => {
        for (let p = 0; p < run.prompts.length; p++) {
          const load = run.cells[cellKey(m, p)]?.load
          if (load) return load
        }
        return null
      }),
    [run],
  )

  return (
    <section aria-label="Comparison results">
      <div className="mb-3 flex items-center gap-3 text-sm">
        <h2 className="font-semibold text-zinc-200">Results</h2>
        <span className="text-xs text-zinc-500">
          {finished}/{total} done · seed {run.seed}
          {run.state === 'stopped' && ' · stopped'}
        </span>
        {run.state === 'running' && <Loader2 className="size-3.5 animate-spin text-violet-300" />}
      </div>
      <div className="overflow-x-auto rounded-2xl border border-white/5 bg-zinc-900/30">
        <div className="grid" style={{ gridTemplateColumns: columns, minWidth }}>
          <div className="sticky left-0 z-10 border-b border-white/5 bg-zinc-950 px-4 py-3 text-[11px] font-semibold tracking-wide text-zinc-500 uppercase">
            Prompt
          </div>
          {run.models.map((id, m) => {
            const info = models.find((x) => x.id === id)
            const load = loadByModel[m]
            return (
              <div key={id} className="border-b border-l border-white/5 px-4 py-3">
                <div className="flex items-center gap-2">
                  <span className="truncate font-mono text-sm text-zinc-100">{id}</span>
                  {info?.meta?.prompt_mode && <Badge tone={info.meta.prompt_mode}>{info.meta.prompt_mode}</Badge>}
                </div>
                <div className="mt-0.5 text-[11px] text-zinc-500">
                  {load ? `loaded in ${load.load_seconds.toFixed(2)}s${load.vram_mb != null ? ` · ${load.vram_mb} MB` : ''}` : 'already in memory / not yet run'}
                </div>
              </div>
            )
          })}

          {run.prompts.map((prompt, p) => (
            <Row key={p} run={run} prompt={prompt} index={p} />
          ))}
        </div>
      </div>
    </section>
  )
}

function Row({ run, prompt, index }: { run: CompareRun; prompt: string; index: number }) {
  return (
    <>
      <div className="sticky left-0 z-10 border-b border-white/5 bg-zinc-950 px-4 py-3 text-sm whitespace-pre-wrap text-zinc-300">
        <span className="mr-2 font-mono text-xs text-zinc-600">{index + 1}</span>
        {prompt}
      </div>
      {run.models.map((_, m) => {
        const key = cellKey(m, index)
        return <Cell key={key} reply={run.cells[key]} ended={run.state !== 'running'} current={run.current === key} />
      })}
    </>
  )
}

const PENDING: Partial<Record<Reply['status'], string>> = {
  waiting: 'Starting…',
  queued: 'Queued behind another request…',
  loading: 'Loading model…',
}

function Cell({ reply, ended, current }: { reply: Reply | undefined; ended: boolean; current: boolean }) {
  const [details, setDetails] = useState(false)
  const base = clsx('border-b border-l border-white/5 px-4 py-3 text-sm', current && 'bg-violet-500/[0.04]')

  if (!reply) {
    return <div className={clsx(base, 'text-xs text-zinc-600 italic')}>{ended ? 'Skipped' : 'Pending'}</div>
  }
  const active = isActive(reply.status)
  const pending = PENDING[reply.status]
  const s = reply.stats

  return (
    <div className={base}>
      {pending && !reply.text ? (
        <div className="flex items-center gap-2 text-xs text-zinc-500 italic">
          <Loader2 className="size-3 animate-spin" /> {pending}
        </div>
      ) : (
        <div className="max-h-64 overflow-y-auto leading-relaxed break-words whitespace-pre-wrap text-zinc-200">
          {reply.text || (!active && reply.status !== 'error' && <span className="text-zinc-500 italic">(empty response)</span>)}
          {reply.status === 'streaming' && <span className="ml-0.5 inline-block h-[1em] w-[0.5ch] translate-y-[0.15em] animate-pulse bg-violet-300/80" />}
        </div>
      )}
      {reply.status === 'error' && (
        <div className="mt-2 flex gap-2 text-xs text-red-300">
          <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
          <span className="break-words">{reply.error}</span>
        </div>
      )}
      {!active && (
        <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-zinc-500">
          {reply.status === 'stopped' && (
            <span className="flex items-center gap-1">
              <Square className="size-2.5 fill-current" /> stopped
            </span>
          )}
          {s?.finishReason === 'length' && (
            <span className="flex items-center gap-1">
              <Scissors className="size-3" /> max tokens
            </span>
          )}
          {reply.truncated && (
            <span className="flex items-center gap-1 text-amber-300/90">
              <AlertTriangle className="size-3" /> prompt cut to context
            </span>
          )}
          {s && (
            <span className="font-mono text-zinc-600 tabular-nums">
              {s.tokens} tok{s.tokensPerSec != null && ` · ${s.tokensPerSec} tok/s`}
              {s.ttftMs != null && ` · ${Math.round(s.ttftMs)} ms first`}
            </span>
          )}
          <button
            type="button"
            onClick={() => setDetails((v) => !v)}
            aria-label="Cell details"
            aria-pressed={details}
            className={clsx('ml-auto rounded p-1 transition hover:bg-white/5', details ? 'text-violet-300' : 'text-zinc-500 hover:text-zinc-200')}
          >
            <ChartNoAxesColumn className="size-3.5" />
          </button>
        </div>
      )}
      {details && !active && <ReplyDetails reply={reply} />}
    </div>
  )
}
