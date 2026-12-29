import { describe, expect, it } from 'vitest'
import { formatNumber, formatParams, formatRelative } from './format'

describe('formatParams', () => {
  it.each([
    [16058112, '16.1M'],
    [124439808, '124M'],
    [254053376, '254M'],
    [1.3e9, '1.3B'],
    [37120, '37.1K'],
    [2e6, '2M'],
    [512, '512'],
    [undefined, '—'],
  ])('%s -> %s', (n, expected) => expect(formatParams(n)).toBe(expected))
})

describe('formatRelative', () => {
  const now = Date.parse('2026-12-28T12:00:00Z')
  it.each([
    ['2026-12-28T11:59:40Z', 'just now'],
    ['2026-12-28T09:00:00Z', '3 hours ago'],
    ['2026-12-27T12:00:00Z', 'yesterday'],
    ['2026-11-20T12:00:00Z', 'last month'],
    [null, '—'],
    ['garbage', '—'],
  ])('%s -> %s', (iso, expected) => expect(formatRelative(iso, now)).toBe(expected))
})

describe('formatNumber', () => {
  it('formats integers with separators and floats to precision', () => {
    expect(formatNumber(5000)).toBe('5,000')
    expect(formatNumber(2.41234)).toBe('2.41')
    expect(formatNumber(null)).toBe('—')
  })
})
