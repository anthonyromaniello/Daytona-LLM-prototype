import { describe, expect, it } from 'vitest'
import type { ChatEvent } from '../api/types'
import { applyEvent, finalize, newReply, stop, type Reply } from './reply'

const request = { prompt: 'hi', model: 'm1', seed: 1 }
const run = (events: ChatEvent[], start: Reply = newReply(request)) => events.reduce(applyEvent, start)

const generating: ChatEvent = {
  type: 'status',
  state: 'generating',
  model: 'm1',
  mode: 'instruct',
  prompt_tokens: 40,
  block_size: 128,
  truncated: false,
  prompt_text: '### Instruction:\nhi',
  seed: 1,
}

describe('applyEvent', () => {
  it('walks through queue, load, stream and done', () => {
    const seen: string[] = []
    let r = newReply(request)
    const events: ChatEvent[] = [
      { type: 'status', state: 'queued', model: 'm1' },
      { type: 'status', state: 'loading', model: 'm1' },
      { type: 'status', state: 'loaded', model: 'm1', load_seconds: 1.5, vram_mb: 512, device: 'cuda' },
      generating,
      { type: 'token', text: 'Hel' },
      { type: 'token', text: 'lo' },
      { type: 'done', finish_reason: 'eos', tokens: 2, tokens_per_sec: 20, ttft_ms: 12, seconds: 0.1 },
    ]
    for (const e of events) {
      r = applyEvent(r, e)
      seen.push(r.status)
    }
    expect(seen).toEqual(['queued', 'loading', 'loading', 'streaming', 'streaming', 'streaming', 'done'])
    expect(r.text).toBe('Hello')
    expect(r.load).toEqual({ model: 'm1', load_seconds: 1.5, vram_mb: 512, device: 'cuda' })
    expect(r).toMatchObject({ mode: 'instruct', promptTokens: 40, blockSize: 128, truncated: false, promptText: '### Instruction:\nhi' })
    expect(r.request).toBe(request)
    expect(r.stats).toEqual({ finishReason: 'eos', tokens: 2, tokensPerSec: 20, ttftMs: 12, seconds: 0.1 })
  })

  it('takes the model id confirmed by the server', () => {
    expect(run([{ ...generating, model: 'actual' }]).model).toBe('actual')
  })

  it('records server errors', () => {
    const r = run([{ type: 'error', message: "Failed to load 'm1'" }])
    expect(r).toMatchObject({ status: 'error', error: "Failed to load 'm1'" })
  })

  it('treats an aborted finish as stopped', () => {
    const r = run([generating, { type: 'done', finish_reason: 'aborted', tokens: 1, tokens_per_sec: 1, ttft_ms: 1, seconds: 1 }])
    expect(r.status).toBe('stopped')
  })

  it('does not mutate the input', () => {
    const r = newReply(request)
    applyEvent(r, { type: 'token', text: 'x' })
    expect(r.text).toBe('')
  })
})

describe('finalize / stop', () => {
  it('flags a stream that ended without done as an error', () => {
    expect(finalize(run([generating, { type: 'token', text: 'x' }])).status).toBe('error')
  })

  it('leaves finished replies alone', () => {
    const done = run([{ type: 'done', finish_reason: 'length', tokens: 1, tokens_per_sec: 1, ttft_ms: 1, seconds: 1 }])
    expect(finalize(done)).toBe(done)
    expect(stop(done)).toBe(done)
  })

  it('stop marks an active reply as stopped and keeps its text', () => {
    const r = stop(run([generating, { type: 'token', text: 'partial' }]))
    expect(r).toMatchObject({ status: 'stopped', text: 'partial' })
  })
})
