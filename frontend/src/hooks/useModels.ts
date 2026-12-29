import { useCallback, useEffect, useRef, useState } from 'react'
import { listModels, rescanModels } from '../api/models'
import type { ModelsResponse } from '../api/types'

const POLL_MS = 4000

/**
 * Model registry state from GET /api/models, polled so the loaded/loading
 * status stays current (e.g. when another tab or curl switches models).
 */
export function useModels() {
  const [data, setData] = useState<ModelsResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [rescanning, setRescanning] = useState(false)
  const controller = useRef<AbortController | null>(null)

  const refresh = useCallback(async () => {
    controller.current?.abort()
    const ctrl = new AbortController()
    controller.current = ctrl
    try {
      setData(await listModels(ctrl.signal))
      setError(null)
    } catch (e) {
      if (ctrl.signal.aborted) return
      setError(e instanceof Error ? e.message : String(e))
    }
  }, [])

  const rescan = useCallback(async () => {
    setRescanning(true)
    try {
      setData(await rescanModels())
      setError(null)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setRescanning(false)
    }
  }, [])

  useEffect(() => {
    // refresh() only sets state after awaiting the fetch, not synchronously.
    // oxlint-disable-next-line react/set-state-in-effect
    void refresh()
    const id = setInterval(() => {
      if (document.visibilityState === 'visible') void refresh()
    }, POLL_MS)
    return () => {
      clearInterval(id)
      controller.current?.abort()
    }
  }, [refresh])

  return { data, error, refresh, rescan, rescanning }
}
