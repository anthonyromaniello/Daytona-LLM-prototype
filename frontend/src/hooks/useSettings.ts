import { useCallback, useEffect, useState } from 'react'
import type { GenerationConfig } from '../api/types'
import { defaultSettings, loadSettings, sanitize, saveSettings, type GenerationSettings } from '../settings/settings'

/** Generation settings, persisted in localStorage and kept within the
 *  server's limits once those are known. */
export function useSettings(gen: GenerationConfig | undefined) {
  const [settings, setSettings] = useState<GenerationSettings>(() => loadSettings())

  // Re-validate against the server's actual limits when they arrive.
  useEffect(() => {
    // oxlint-disable-next-line react/set-state-in-effect -- syncing with the server-provided limits
    if (gen) setSettings((s) => sanitize(s, gen))
  }, [gen])

  useEffect(() => saveSettings(settings), [settings])

  const update = useCallback(
    (patch: Partial<GenerationSettings>) => setSettings((s) => sanitize({ ...s, ...patch }, gen)),
    [gen],
  )
  const reset = useCallback(() => setSettings(defaultSettings(gen)), [gen])

  return { settings, update, reset }
}
