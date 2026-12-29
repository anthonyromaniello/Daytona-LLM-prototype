import { describe, expect, it } from 'vitest'
import { buildPlan, cellKey } from './plan'
import { parseSuites, upsertSuite } from './suites'

describe('buildPlan', () => {
  it('is model-major so each model loads once', () => {
    const plan = buildPlan(2, 3)
    expect(plan.map((s) => cellKey(s.model, s.prompt))).toEqual(['0:0', '0:1', '0:2', '1:0', '1:1', '1:2'])
    const loads = plan.filter((s, i) => i === 0 || plan[i - 1].model !== s.model).length
    expect(loads).toBe(2)
  })

  it('handles empty inputs', () => {
    expect(buildPlan(0, 3)).toEqual([])
    expect(buildPlan(2, 0)).toEqual([])
  })
})

describe('suites', () => {
  it('parseSuites drops invalid entries', () => {
    expect(
      parseSuites([
        { id: 'a', name: 'ok', prompts: ['p'] },
        { id: 'b', name: 'empty', prompts: [] },
        { id: 'c', name: 'bad', prompts: [1] },
        null,
        'x',
      ]),
    ).toEqual([{ id: 'a', name: 'ok', prompts: ['p'] }])
    expect(parseSuites({ not: 'an array' })).toEqual([])
  })

  it('upsertSuite adds, trims, and replaces by name', () => {
    const first = upsertSuite([], ' Smoke ', ['  hi ', '', 'there'])
    expect(first.suite).toMatchObject({ name: 'Smoke', prompts: ['hi', 'there'] })
    const second = upsertSuite(first.suites, 'smoke', ['new'])
    expect(second.suites).toHaveLength(1)
    expect(second.suite.id).toBe(first.suite.id)
    expect(second.suites[0].prompts).toEqual(['new'])
  })
})
