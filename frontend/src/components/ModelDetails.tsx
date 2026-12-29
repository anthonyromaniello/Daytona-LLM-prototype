import { AlertTriangle, Box, ChevronRight, FlaskConical, History } from 'lucide-react'
import type { ReactNode } from 'react'
import type { ModelInfo } from '../api/types'
import { formatDateTime, formatNumber, formatParams, formatRelative } from '../lib/format'
import { ModelBadges } from './ModelBadges'

function Stat({ label, value, hint }: { label: string; value: ReactNode; hint?: string }) {
  return (
    <div className="rounded-xl border border-white/5 bg-zinc-900/50 px-4 py-3">
      <div className="text-[11px] font-medium tracking-wide text-zinc-500 uppercase">{label}</div>
      <div className="mt-1 font-mono text-lg text-zinc-100 tabular-nums">{value}</div>
      {hint && <div className="mt-0.5 text-[11px] text-zinc-500">{hint}</div>}
    </div>
  )
}

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-6 py-2.5">
      <dt className="text-sm text-zinc-500">{label}</dt>
      <dd className="truncate text-right font-mono text-[13px] text-zinc-200">{children ?? '—'}</dd>
    </div>
  )
}

function Callout({ tone, icon, children }: { tone: 'dummy' | 'info' | 'danger'; icon: ReactNode; children: ReactNode }) {
  const styles = {
    dummy: 'border-fuchsia-500/20 bg-fuchsia-500/[0.06] text-fuchsia-200/90',
    info: 'border-sky-500/20 bg-sky-500/[0.06] text-sky-200/90',
    danger: 'border-red-500/25 bg-red-500/[0.07] text-red-200',
  }[tone]
  return (
    <div className={`flex gap-3 rounded-xl border px-4 py-3 text-sm ${styles}`}>
      <span className="mt-0.5 shrink-0">{icon}</span>
      <div className="min-w-0">{children}</div>
    </div>
  )
}

export function ModelDetails({ model }: { model: ModelInfo }) {
  const meta = model.meta
  const cfg = meta?.config
  const isBase = meta?.prompt_mode === 'raw'

  return (
    <div className="mx-auto w-full max-w-4xl px-8 py-10">
      <div className="flex items-start gap-4">
        <div className="grid size-12 shrink-0 place-items-center rounded-2xl bg-gradient-to-br from-violet-500/25 to-cyan-400/20 ring-1 ring-white/10">
          <Box className="size-5 text-violet-200" />
        </div>
        <div className="min-w-0">
          <h1 className="truncate font-mono text-2xl font-medium tracking-tight text-zinc-50">{model.id}</h1>
          <div className="mt-2 flex flex-wrap items-center gap-1.5">
            <ModelBadges model={model} />
            {meta?.created_at && (
              <span className="ml-1 text-xs text-zinc-500" title={meta.created_at}>
                Created {formatDateTime(meta.created_at)} · {formatRelative(meta.created_at)}
              </span>
            )}
          </div>
        </div>
      </div>

      <div className="mt-6 space-y-3">
        {model.error && (
          <Callout tone="danger" icon={<AlertTriangle className="size-4" />}>
            <div className="font-medium">This checkpoint can't be read</div>
            <div className="mt-1 font-mono text-xs break-words text-red-200/80">{model.error}</div>
          </Callout>
        )}
        {meta?.dummy && (
          <Callout tone="dummy" icon={<FlaskConical className="size-4" />}>
            Random-weight dummy checkpoint for UI development — it loads and streams like a real model, but
            its output is gibberish. Remove with <code className="font-mono">python scripts/make_dummy_models.py --clean</code>.
          </Callout>
        )}
        {meta?.legacy && (
          <Callout tone="info" icon={<History className="size-4" />}>
            Saved before checkpoint metadata existed — architecture and mode are inferred, training details
            are unavailable.
          </Callout>
        )}
      </div>

      {cfg && (
        <section className="mt-8">
          <h2 className="mb-3 text-sm font-semibold text-zinc-300">Architecture</h2>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
            <Stat label="Parameters" value={formatParams(meta?.param_count)} hint={meta?.preset ? `preset: ${meta.preset}` : 'custom size'} />
            <Stat label="Context" value={cfg.block_size.toLocaleString()} hint="tokens" />
            <Stat label="Layers" value={cfg.n_layer} />
            <Stat label="Heads" value={cfg.n_head} hint={`${cfg.n_embd / cfg.n_head} dims each`} />
            <Stat label="Embedding" value={cfg.n_embd.toLocaleString()} hint={`vocab ${cfg.vocab_size.toLocaleString()}`} />
          </div>
        </section>
      )}

      {meta && !meta.legacy && (
        <section className="mt-8">
          <h2 className="mb-3 text-sm font-semibold text-zinc-300">{isBase ? 'Pretraining' : 'Fine-tuning'}</h2>
          <dl className="divide-y divide-white/5 rounded-xl border border-white/5 bg-zinc-900/50 px-4">
            <Row label="Steps">{formatNumber(meta.steps)}</Row>
            {isBase ? (
              <Row label="Best validation loss">{formatNumber(meta.best_val_loss)}</Row>
            ) : (
              <Row label="Final loss">{formatNumber(meta.final_loss)}</Row>
            )}
            {!isBase && <Row label="Dataset">{meta.dataset}</Row>}
            {!isBase && <Row label="Data fraction">{meta.data_fraction}</Row>}
            {meta.learning_rate != null && <Row label="Learning rate">{meta.learning_rate}</Row>}
            {!isBase && <Row label="Base checkpoint">{meta.base_checkpoint ?? 'none (trained from scratch)'}</Row>}
            {meta.interrupted != null && (
              <Row label="Completed">{meta.interrupted ? 'No — stopped early (Ctrl+C)' : 'Yes'}</Row>
            )}
          </dl>
        </section>
      )}

      {meta && (
        <details className="group mt-8">
          <summary className="flex cursor-pointer list-none items-center gap-1.5 text-sm font-semibold text-zinc-400 transition hover:text-zinc-200">
            <ChevronRight className="size-4 transition group-open:rotate-90" />
            Raw metadata
          </summary>
          <pre className="mt-3 overflow-x-auto rounded-xl border border-white/5 bg-black/40 p-4 font-mono text-xs leading-relaxed text-zinc-400">
            {JSON.stringify(meta, null, 2)}
          </pre>
        </details>
      )}
    </div>
  )
}
