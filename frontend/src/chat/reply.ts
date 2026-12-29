import type { ChatEvent, ChatRequest, FinishReason, LoadInfo, PromptMode } from '../api/types'

export type ReplyStatus =
  | 'waiting' // request sent, nothing heard yet
  | 'queued' // another request holds the model
  | 'loading' // the server is loading this reply's model
  | 'streaming' // tokens arriving
  | 'done'
  | 'stopped' // user pressed Stop
  | 'error'

export interface ReplyStats {
  finishReason: FinishReason
  tokens: number
  tokensPerSec: number | null
  ttftMs: number | null
  seconds: number
}

export interface Reply {
  id: string
  /** The exact request sent (model, settings, seed): re-sending it reproduces this reply. */
  request: ChatRequest
  /** Model requested; replaced by the server-confirmed id once generating. */
  model: string
  status: ReplyStatus
  text: string
  error?: string
  mode?: PromptMode
  promptTokens?: number
  blockSize?: number
  /** The prompt exceeded the model's context window and was cut. */
  truncated?: boolean
  /** Exactly what the model received, after the instruct template. */
  promptText?: string
  /** Set when this request had to load the model first. */
  load?: LoadInfo
  stats?: ReplyStats
}

/** One prompt and its reply. The models are single-turn (no chat history is
 *  sent), so a conversation is a list of independent turns. */
export interface Turn {
  id: string
  prompt: string
  reply: Reply
}

export const isActive = (status: ReplyStatus) =>
  status === 'waiting' || status === 'queued' || status === 'loading' || status === 'streaming'

let counter = 0
export const newId = (prefix: string) => `${prefix}-${Date.now().toString(36)}-${(counter++).toString(36)}`

export function newReply(request: ChatRequest): Reply {
  return { id: newId('reply'), request, model: request.model ?? '', status: 'waiting', text: '' }
}

/** Fold one streamed server event into a reply. */
export function applyEvent(reply: Reply, event: ChatEvent): Reply {
  switch (event.type) {
    case 'status':
      switch (event.state) {
        case 'queued':
          return { ...reply, status: 'queued' }
        case 'loading':
          return { ...reply, status: 'loading' }
        case 'loaded': {
          const { model, load_seconds, vram_mb, device } = event
          return { ...reply, load: { model, load_seconds, vram_mb, device } }
        }
        case 'generating':
          return {
            ...reply,
            status: 'streaming',
            model: event.model,
            mode: event.mode,
            promptTokens: event.prompt_tokens,
            blockSize: event.block_size,
            truncated: event.truncated,
            promptText: event.prompt_text,
          }
      }
      return reply
    case 'token':
      return { ...reply, status: 'streaming', text: reply.text + event.text }
    case 'done':
      return {
        ...reply,
        status: event.finish_reason === 'aborted' ? 'stopped' : 'done',
        stats: {
          finishReason: event.finish_reason,
          tokens: event.tokens,
          tokensPerSec: event.tokens_per_sec,
          ttftMs: event.ttft_ms,
          seconds: event.seconds,
        },
      }
    case 'error':
      return { ...reply, status: 'error', error: event.message }
  }
}

/** Called when the stream closes: a reply still "active" never got its
 *  done/error event, so the connection dropped mid-response. */
export function finalize(reply: Reply): Reply {
  return isActive(reply.status)
    ? { ...reply, status: 'error', error: 'The connection closed before the response finished.' }
    : reply
}

export function stop(reply: Reply): Reply {
  return isActive(reply.status) ? { ...reply, status: 'stopped' } : reply
}

export function fail(reply: Reply, message: string): Reply {
  return { ...reply, status: 'error', error: message }
}
