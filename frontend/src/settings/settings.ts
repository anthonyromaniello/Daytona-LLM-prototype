import type { ChatRequest, GenerationConfig, PromptMode } from '../api/types'

export interface GenerationSettings {
  temperature: number
  /** null: sample from the whole vocabulary. */
  topK: number | null
  maxNewTokens: number
  /** "random": a fresh seed per request (still recorded, so any reply can be
   *  reproduced); "fixed": always `seed`. */
  seedMode: 'random' | 'fixed'
  seed: number
  /** "auto": each model's own prompt_mode. */
  mode: 'auto' | PromptMode
}

/** Used until the server's defaults arrive (mirrors app.py GENERATION). */
export const FALLBACK_GENERATION: GenerationConfig = {
  defaults: { max_new_tokens: 100, temperature: 0.7, top_k: 40 },
  limits: { max_new_tokens: 4096, temperature: 5, top_k: 50257, seed: 2 ** 31 - 1 },
}

export function defaultSettings(gen: GenerationConfig = FALLBACK_GENERATION): GenerationSettings {
  return {
    temperature: gen.defaults.temperature,
    topK: gen.defaults.top_k,
    maxNewTokens: gen.defaults.max_new_tokens,
    seedMode: 'random',
    seed: 42,
    mode: 'auto',
  }
}

const clamp = (n: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, n))
const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)

/** Coerce anything (e.g. stale localStorage) into valid settings. */
export function sanitize(raw: unknown, gen: GenerationConfig = FALLBACK_GENERATION): GenerationSettings {
  const d = defaultSettings(gen)
  const r = (raw && typeof raw === 'object' ? raw : {}) as Partial<Record<keyof GenerationSettings, unknown>>
  const { limits } = gen
  return {
    temperature: isNum(r.temperature) && r.temperature > 0 ? clamp(r.temperature, 0.01, limits.temperature) : d.temperature,
    topK: r.topK === null ? null : isNum(r.topK) ? clamp(Math.round(r.topK), 1, limits.top_k) : d.topK,
    maxNewTokens: isNum(r.maxNewTokens) ? clamp(Math.round(r.maxNewTokens), 1, limits.max_new_tokens) : d.maxNewTokens,
    seedMode: r.seedMode === 'fixed' ? 'fixed' : 'random',
    seed: isNum(r.seed) ? clamp(Math.round(r.seed), 0, limits.seed) : d.seed,
    mode: r.mode === 'instruct' || r.mode === 'raw' ? r.mode : 'auto',
  }
}

export function randomSeed(max = FALLBACK_GENERATION.limits.seed): number {
  const buf = new Uint32Array(1)
  crypto.getRandomValues(buf)
  return buf[0] % (max + 1)
}

/** The request for one generation. A seed is always included, so the reply
 *  can be reproduced exactly by sending the same request again. */
export function buildRequest(
  prompt: string,
  model: string,
  s: GenerationSettings,
  seed: number = s.seedMode === 'fixed' ? s.seed : randomSeed(),
): ChatRequest {
  return {
    prompt,
    model,
    ...(s.mode !== 'auto' && { mode: s.mode }),
    max_new_tokens: s.maxNewTokens,
    temperature: s.temperature,
    top_k: s.topK,
    seed,
  }
}

const STORAGE_KEY = 'daytona.settings.v1'

export function loadSettings(gen?: GenerationConfig): GenerationSettings {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    return raw ? sanitize(JSON.parse(raw), gen) : defaultSettings(gen)
  } catch {
    return defaultSettings(gen)
  }
}

export function saveSettings(s: GenerationSettings): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(s))
  } catch {
    // storage full or disabled: settings just won't persist
  }
}
