import { useCallback, useEffect, useRef, useState } from 'react'
import { streamChat } from '../api/chat'
import type { ChatEvent } from '../api/types'
import { applyEvent, fail, finalize, newId, newReply, stop as stopReply, type Reply } from '../chat/reply'
import { buildPlan, cellKey } from '../compare/plan'
import { buildRequest, randomSeed, type GenerationSettings } from '../settings/settings'

export interface CompareRun {
  id: string
  models: string[]
  prompts: string[]
  /** Shared by every cell, so differences come from the models, not sampling luck. */
  seed: number
  settings: GenerationSettings
  /** Keyed by cellKey(model, prompt); absent = not started (or skipped). */
  cells: Record<string, Reply>
  state: 'running' | 'done' | 'stopped'
  /** Cell currently running. */
  current: string | null
}

interface Options {
  onEvent?: (event: ChatEvent) => void
  onSettled?: () => void
}

/** Runs a models × prompts comparison one request at a time (model-major). */
export function useCompare({ onEvent, onSettled }: Options = {}) {
  const [run, setRun] = useState<CompareRun | null>(null)
  const abortRef = useRef<AbortController | null>(null)
  const callbacks = useRef({ onEvent, onSettled })
  useEffect(() => {
    callbacks.current = { onEvent, onSettled }
  })

  const start = useCallback(async (models: string[], prompts: string[], settings: GenerationSettings) => {
    if (abortRef.current || models.length === 0 || prompts.length === 0) return
    const ctrl = new AbortController()
    abortRef.current = ctrl
    const seed = settings.seedMode === 'fixed' ? settings.seed : randomSeed()
    const runId = newId('compare')
    setRun({ id: runId, models, prompts, seed, settings, cells: {}, state: 'running', current: null })

    const setCell = (key: string, fn: (r: Reply | undefined) => Reply) =>
      setRun((r) => (r && r.id === runId ? { ...r, cells: { ...r.cells, [key]: fn(r.cells[key]) } } : r))

    try {
      for (const step of buildPlan(models.length, prompts.length)) {
        if (ctrl.signal.aborted) break
        const key = cellKey(step.model, step.prompt)
        const request = buildRequest(prompts[step.prompt], models[step.model], settings, seed)
        setRun((r) => (r && r.id === runId ? { ...r, current: key } : r))
        setCell(key, () => newReply(request))
        try {
          for await (const event of streamChat(request, ctrl.signal)) {
            setCell(key, (r) => applyEvent(r ?? newReply(request), event))
            callbacks.current.onEvent?.(event)
          }
          setCell(key, (r) => finalize(r ?? newReply(request)))
        } catch (e) {
          // A failing cell (e.g. a model that won't load) doesn't end the run.
          if (ctrl.signal.aborted) setCell(key, (r) => stopReply(r ?? newReply(request)))
          else setCell(key, (r) => fail(r ?? newReply(request), e instanceof Error ? e.message : String(e)))
        }
      }
    } finally {
      abortRef.current = null
      setRun((r) => (r && r.id === runId ? { ...r, state: ctrl.signal.aborted ? 'stopped' : 'done', current: null } : r))
      callbacks.current.onSettled?.()
    }
  }, [])

  const stop = useCallback(() => abortRef.current?.abort(), [])
  const clear = useCallback(() => {
    abortRef.current?.abort()
    setRun(null)
  }, [])

  useEffect(() => () => abortRef.current?.abort(), [])

  return { run, running: run?.state === 'running', start, stop, clear }
}
