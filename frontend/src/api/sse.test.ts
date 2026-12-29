import { describe, expect, it } from 'vitest'
import { SSEParser, type SSEMessage } from './sse'

function parseAll(chunks: string[]): SSEMessage[] {
  const parser = new SSEParser()
  return [...chunks.flatMap((c) => parser.push(c)), ...parser.end()]
}

const STREAM =
  'event: status\ndata: {"state":"loading","model":"m"}\n\n' +
  'event: token\ndata: {"text":"Hé 🙂"}\n\n' +
  'event: done\ndata: {"finish_reason":"eos"}\n\n'

const EXPECTED: SSEMessage[] = [
  { event: 'status', data: '{"state":"loading","model":"m"}' },
  { event: 'token', data: '{"text":"Hé 🙂"}' },
  { event: 'done', data: '{"finish_reason":"eos"}' },
]

describe('SSEParser', () => {
  it('parses several events in one chunk', () => {
    expect(parseAll([STREAM])).toEqual(EXPECTED)
  })

  it('handles a split at every possible position', () => {
    for (let i = 0; i <= STREAM.length; i++) {
      expect(parseAll([STREAM.slice(0, i), STREAM.slice(i)]), `split at ${i}`).toEqual(EXPECTED)
    }
  })

  it('handles one character per chunk', () => {
    expect(parseAll([...STREAM])).toEqual(EXPECTED)
  })

  it('accepts CRLF and CR line endings, including CRLF split across chunks', () => {
    const crlf = STREAM.replaceAll('\n', '\r\n')
    expect(parseAll([crlf])).toEqual(EXPECTED)
    expect(parseAll([STREAM.replaceAll('\n', '\r')])).toEqual(EXPECTED)
    const cut = crlf.indexOf('\r\n') + 1 // between \r and \n
    expect(parseAll([crlf.slice(0, cut), crlf.slice(cut)])).toEqual(EXPECTED)
  })

  it('joins multi-line data, ignores comments, defaults the event name', () => {
    expect(parseAll([': keep-alive\ndata: a\ndata: b\n\n'])).toEqual([{ event: 'message', data: 'a\nb' }])
  })

  it('strips only one leading space from values', () => {
    expect(parseAll(['data:  x\n\n'])).toEqual([{ event: 'message', data: ' x' }])
    expect(parseAll(['data:x\n\n'])).toEqual([{ event: 'message', data: 'x' }])
  })

  it('ignores events without data and does not leak the event name', () => {
    expect(parseAll(['event: ping\n\ndata: y\n\n'])).toEqual([{ event: 'message', data: 'y' }])
  })

  it('dispatches a final event that lacks its blank line at end of stream', () => {
    expect(parseAll(['event: done\ndata: {}'])).toEqual([{ event: 'done', data: '{}' }])
  })
})
