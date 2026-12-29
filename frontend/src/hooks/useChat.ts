import { useCallback, useEffect, useRef, useState } from 'react'
import { streamChat } from '../api/chat'
import type { ChatEvent, ChatRequest } from '../api/types'
import { applyEvent, fail, finalize, newId, newReply, stop as stopReply, type Reply, type Turn } from '../chat/reply'

interface Options {
  /** Every streamed event, e.g. to mirror loading status outside the chat. */
  onEvent?: (event: ChatEvent) => void
  /** After each request finishes, however it ended. */
  onSettled?: () => void
}

/**
 * Conversation state: a list of turns, one request streaming at a time.
 * stop() aborts the HTTP request, which makes the server stop generating.
 */
export function useChat({ onEvent, onSettled }: Options = {}) {
  const [turns, setTurns] = useState<Turn[]>([])
  const [streaming, setStreaming] = useState(false)
  const abortRef = useRef<AbortController | null>(null)

  // Latest callbacks without re-creating run() when they change.
  const callbacks = useRef({ onEvent, onSettled })
  useEffect(() => {
    callbacks.current = { onEvent, onSettled }
  })

  const updateReply = useCallback((turnId: string, fn: (r: Reply) => Reply) => {
    setTurns((ts) => ts.map((t) => (t.id === turnId ? { ...t, reply: fn(t.reply) } : t)))
  }, [])

  const run = useCallback(
    async (turnId: string, request: ChatRequest) => {
      const ctrl = new AbortController()
      abortRef.current = ctrl
      setStreaming(true)
      try {
        for await (const event of streamChat(request, ctrl.signal)) {
          updateReply(turnId, (r) => applyEvent(r, event))
          callbacks.current.onEvent?.(event)
        }
        updateReply(turnId, finalize)
      } catch (e) {
        if (ctrl.signal.aborted) updateReply(turnId, stopReply)
        else updateReply(turnId, (r) => fail(r, e instanceof Error ? e.message : String(e)))
      } finally {
        abortRef.current = null
        setStreaming(false)
        callbacks.current.onSettled?.()
      }
    },
    [updateReply],
  )

  /** Start a new turn. `request.prompt` is shown as the user's message. */
  const send = useCallback(
    (request: ChatRequest) => {
      if (abortRef.current) return
      const turn: Turn = { id: newId('turn'), prompt: request.prompt, reply: newReply(request) }
      setTurns((ts) => [...ts, turn])
      void run(turn.id, request)
    },
    [run],
  )

  /** Replace a turn's reply with a fresh one from `request`. */
  const regenerate = useCallback(
    (turnId: string, request: ChatRequest) => {
      if (abortRef.current) return
      updateReply(turnId, () => newReply(request))
      void run(turnId, request)
    },
    [run, updateReply],
  )

  const stop = useCallback(() => abortRef.current?.abort(), [])

  const clear = useCallback(() => {
    abortRef.current?.abort()
    setTurns([])
  }, [])

  useEffect(() => () => abortRef.current?.abort(), [])

  return { turns, streaming, send, regenerate, stop, clear }
}
