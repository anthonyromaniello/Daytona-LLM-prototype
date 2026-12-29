import { useCallback, useLayoutEffect, useRef } from 'react'

const THRESHOLD_PX = 80

/**
 * Keeps a scroll container pinned to the bottom as content grows -- but only
 * while the user is already near the bottom, so scrolling up to read earlier
 * output isn't fought by streaming tokens.
 */
export function useStickToBottom<T extends HTMLElement>(contentVersion: unknown) {
  const ref = useRef<T>(null)
  const pinned = useRef(true)

  const onScroll = useCallback(() => {
    const el = ref.current
    if (el) pinned.current = el.scrollHeight - el.scrollTop - el.clientHeight < THRESHOLD_PX
  }, [])

  useLayoutEffect(() => {
    const el = ref.current
    if (el && pinned.current) el.scrollTop = el.scrollHeight
  }, [contentVersion])

  /** Jump to the bottom and re-pin (e.g. after the user sends a message). */
  const pin = useCallback(() => {
    pinned.current = true
    const el = ref.current
    if (el) el.scrollTop = el.scrollHeight
  }, [])

  return { ref, onScroll, pin }
}
