export interface SSEMessage {
  event: string
  data: string
}

/**
 * Incremental Server-Sent Events parser. Network chunks can end anywhere --
 * mid-line or mid-event -- so incomplete input is buffered until the blank
 * line that terminates an event arrives.
 */
export class SSEParser {
  private buffer = ''
  private event = ''
  private data: string[] = []

  /** Feed decoded text; returns every event completed by it. */
  push(chunk: string): SSEMessage[] {
    this.buffer += chunk
    const out: SSEMessage[] = []
    let newline: number
    while ((newline = this.buffer.search(/\r\n|\r|\n/)) !== -1) {
      // A lone trailing \r may be the first half of \r\n; wait for more input.
      if (this.buffer[newline] === '\r' && newline === this.buffer.length - 1) break
      const line = this.buffer.slice(0, newline)
      const sepLength = this.buffer.startsWith('\r\n', newline) ? 2 : 1
      this.buffer = this.buffer.slice(newline + sepLength)
      const message = this.processLine(line)
      if (message) out.push(message)
    }
    return out
  }

  /** Call at end of stream: dispatches a final event missing its blank line. */
  end(): SSEMessage[] {
    const out: SSEMessage[] = []
    if (this.buffer) {
      const message = this.processLine(this.buffer)
      this.buffer = ''
      if (message) out.push(message)
    }
    const last = this.dispatch()
    if (last) out.push(last)
    return out
  }

  private processLine(line: string): SSEMessage | null {
    if (line === '') return this.dispatch()
    if (line.startsWith(':')) return null // comment
    const colon = line.indexOf(':')
    const field = colon === -1 ? line : line.slice(0, colon)
    let value = colon === -1 ? '' : line.slice(colon + 1)
    if (value.startsWith(' ')) value = value.slice(1)
    if (field === 'event') this.event = value
    else if (field === 'data') this.data.push(value)
    return null
  }

  private dispatch(): SSEMessage | null {
    if (this.data.length === 0) {
      this.event = ''
      return null
    }
    const message = { event: this.event || 'message', data: this.data.join('\n') }
    this.event = ''
    this.data = []
    return message
  }
}
