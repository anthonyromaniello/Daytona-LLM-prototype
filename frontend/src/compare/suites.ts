/** Saved prompt suites and the compare form's last state, in localStorage. */

export interface Suite {
  id: string
  name: string
  prompts: string[]
}

export interface CompareDraft {
  models: string[]
  prompts: string[]
  suiteId: string | null
}

const SUITES_KEY = 'daytona.suites.v1'
const DRAFT_KEY = 'daytona.compare-draft.v1'

const isStringArray = (v: unknown): v is string[] => Array.isArray(v) && v.every((x) => typeof x === 'string')

function read(key: string): unknown {
  try {
    const raw = localStorage.getItem(key)
    return raw ? JSON.parse(raw) : null
  } catch {
    return null
  }
}

function write(key: string, value: unknown): void {
  try {
    localStorage.setItem(key, JSON.stringify(value))
  } catch {
    // storage full or disabled: just not persisted
  }
}

export function parseSuites(raw: unknown): Suite[] {
  if (!Array.isArray(raw)) return []
  return raw.filter(
    (s): s is Suite =>
      !!s && typeof s.id === 'string' && typeof s.name === 'string' && isStringArray(s.prompts) && s.prompts.length > 0,
  )
}

export const loadSuites = (): Suite[] => parseSuites(read(SUITES_KEY))
export const saveSuites = (suites: Suite[]) => write(SUITES_KEY, suites)

/** Insert or replace (by name, case-insensitive) a suite; returns the new list and the saved suite. */
export function upsertSuite(suites: Suite[], name: string, prompts: string[]): { suites: Suite[]; suite: Suite } {
  const clean = prompts.map((p) => p.trim()).filter(Boolean)
  const existing = suites.find((s) => s.name.toLowerCase() === name.trim().toLowerCase())
  const suite: Suite = { id: existing?.id ?? `suite-${Date.now().toString(36)}`, name: name.trim(), prompts: clean }
  return {
    suite,
    suites: existing ? suites.map((s) => (s.id === existing.id ? suite : s)) : [...suites, suite],
  }
}

export function loadDraft(): CompareDraft {
  const raw = read(DRAFT_KEY) as Partial<CompareDraft> | null
  return {
    models: isStringArray(raw?.models) ? raw.models : [],
    prompts: isStringArray(raw?.prompts) && raw.prompts.length > 0 ? raw.prompts : [''],
    suiteId: typeof raw?.suiteId === 'string' ? raw.suiteId : null,
  }
}

export const saveDraft = (draft: CompareDraft) => write(DRAFT_KEY, draft)
