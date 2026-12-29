import { describe, expect, it } from 'vitest'
import { buildRequest, defaultSettings, randomSeed, sanitize } from './settings'

describe('buildRequest', () => {
  const base = defaultSettings()

  it('always includes a seed; random mode varies it within range', () => {
    const seeds = new Set(Array.from({ length: 20 }, () => buildRequest('p', 'm', base).seed))
    expect(seeds.size).toBeGreaterThan(1)
    for (const s of seeds) expect(s).toBeGreaterThanOrEqual(0)
  })

  it('uses the fixed seed and omits mode when auto', () => {
    const req = buildRequest('hi', 'm1', { ...base, seedMode: 'fixed', seed: 7 })
    expect(req).toEqual({ prompt: 'hi', model: 'm1', max_new_tokens: 100, temperature: 0.7, top_k: 40, seed: 7 })
  })

  it('sends an explicit mode and top_k null', () => {
    const req = buildRequest('hi', 'm1', { ...base, mode: 'raw', topK: null }, 3)
    expect(req).toMatchObject({ mode: 'raw', top_k: null, seed: 3 })
  })
})

describe('sanitize', () => {
  it('falls back to defaults for junk', () => {
    expect(sanitize('nonsense')).toEqual(defaultSettings())
    expect(sanitize({ temperature: -1, maxNewTokens: 'x', mode: 'weird' })).toEqual(defaultSettings())
  })

  it('clamps to limits and rounds integers', () => {
    const s = sanitize({ temperature: 99, maxNewTokens: 99999, topK: 3.6, seed: -5, seedMode: 'fixed' })
    expect(s).toMatchObject({ temperature: 5, maxNewTokens: 4096, topK: 4, seed: 0, seedMode: 'fixed' })
  })

  it('keeps top-k off', () => {
    expect(sanitize({ topK: null }).topK).toBeNull()
  })
})

it('randomSeed stays within the server limit', () => {
  for (let i = 0; i < 100; i++) expect(randomSeed(10)).toBeLessThanOrEqual(10)
})
