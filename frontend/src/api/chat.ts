import { toApiError } from './http'
import { SSEParser } from './sse'
import type { ChatEvent, ChatRequest } from './types'

const EVENT_TYPES = new Set(['status', 'token', 'done', 'error'])

/**
 * Stream a chat response as typed events. Abort `signal` to stop generation:
 * the server stops as soon as it notices the disconnect.
 *
 * Throws ApiError for non-2xx responses (unknown model, validation errors)
 * and an AbortError DOMException when aborted.
 */
export async function* streamChat(
  request: ChatRequest,
  signal?: AbortSignal,
): AsyncGenerator<ChatEvent, void, undefined> {
  const res = await fetch('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
    body: JSON.stringify(request),
    signal,
  })
  if (!res.ok) throw await toApiError(res)
  if (!res.body) throw new Error('Response has no body to stream')

  const reader = res.body.getReader()
  const decoder = new TextDecoder() // stream mode keeps split multi-byte chars intact
  const parser = new SSEParser()
  let finished = false
  try {
    while (!finished) {
      const { done, value } = await reader.read()
      finished = done
      const messages = done
        ? [...parser.push(decoder.decode()), ...parser.end()]
        : parser.push(decoder.decode(value, { stream: true }))
      for (const { event, data } of messages) {
        if (!EVENT_TYPES.has(event)) continue // forward-compatible: ignore unknown events
        yield { type: event, ...JSON.parse(data) } as ChatEvent
      }
    }
  } finally {
    // Consumer stopped early (break/return/throw): close the connection so
    // the server sees the disconnect and stops generating.
    if (!finished) await reader.cancel().catch(() => {})
    reader.releaseLock()
  }
}
