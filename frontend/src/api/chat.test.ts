import { afterEach, describe, expect, it, vi } from 'vitest'
import { streamChat } from './chat'
import { ApiError } from './http'
import type { ChatEvent } from './types'

/** A fetch Response whose body delivers `chunks` as separate network reads. */
function streamResponse(chunks: string[], onCancel?: () => void): Response {
  const encoder = new TextEncoder()
  let i = 0
  const body = new ReadableStream<Uint8Array>({
    pull(controller) {
      if (i < chunks.length) controller.enqueue(encoder.encode(chunks[i++]))
      else controller.close()
    },
    cancel: onCancel,
  })
  return new Response(body, { status: 200, headers: { 'Content-Type': 'text/event-stream' } })
}

async function collect(gen: AsyncGenerator<ChatEvent>): Promise<ChatEvent[]> {
  const out: ChatEvent[] = []
  for await (const e of gen) out.push(e)
  return out
}

afterEach(() => vi.unstubAllGlobals())

describe('streamChat', () => {
  it('yields typed events and posts the request', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      streamResponse([
        'event: status\ndata: {"state":"generating","model":"m","mode":"raw","prompt_tokens":3,"block_size":64,"truncated":false}\n\nevent: tok',
        'en\ndata: {"text":"Hi"}\n\nevent: future\ndata: {}\n\n',
        'event: done\ndata: {"finish_reason":"eos","tokens":1,"tokens_per_sec":10,"ttft_ms":5,"seconds":0.1}\n\n',
      ]),
    )
    vi.stubGlobal('fetch', fetchMock)

    const events = await collect(streamChat({ prompt: 'hello', model: 'm' }))

    expect(events.map((e) => e.type)).toEqual(['status', 'token', 'done']) // unknown "future" skipped
    expect(events[1]).toEqual({ type: 'token', text: 'Hi' })
    const [url, init] = fetchMock.mock.calls[0]
    expect(url).toBe('/api/chat')
    expect(JSON.parse(init.body)).toEqual({ prompt: 'hello', model: 'm' })
  })

  it('decodes multi-byte characters split across network chunks', async () => {
    const bytes = new TextEncoder().encode('event: token\ndata: {"text":"🙂"}\n\n')
    const cut = bytes.indexOf(0xf0) + 2 // inside the 4-byte emoji
    const body = new ReadableStream<Uint8Array>({
      start(c) {
        c.enqueue(bytes.slice(0, cut))
        c.enqueue(bytes.slice(cut))
        c.close()
      },
    })
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(body)))
    expect(await collect(streamChat({ prompt: 'x' }))).toEqual([{ type: 'token', text: '🙂' }])
  })

  it('throws ApiError with the server detail on HTTP errors', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(Response.json({ detail: "Unknown model 'nope'." }, { status: 404 })),
    )
    const err = await collect(streamChat({ prompt: 'x', model: 'nope' })).catch((e) => e)
    expect(err).toBeInstanceOf(ApiError)
    expect(err).toMatchObject({ status: 404, message: "Unknown model 'nope'." })
  })

  it('formats validation errors', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        Response.json(
          { detail: [{ loc: ['body', 'temperature'], msg: 'Input should be greater than 0' }] },
          { status: 422 },
        ),
      ),
    )
    const err = await collect(streamChat({ prompt: 'x', temperature: 0 })).catch((e) => e)
    expect(err.message).toBe('temperature: Input should be greater than 0')
  })

  it('cancels the HTTP stream when the consumer stops early', async () => {
    const onCancel = vi.fn()
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        streamResponse(['event: token\ndata: {"text":"a"}\n\n', 'event: token\ndata: {"text":"b"}\n\n'], onCancel),
      ),
    )
    for await (const e of streamChat({ prompt: 'x' })) {
      expect(e).toEqual({ type: 'token', text: 'a' })
      break
    }
    expect(onCancel).toHaveBeenCalled()
  })
})
