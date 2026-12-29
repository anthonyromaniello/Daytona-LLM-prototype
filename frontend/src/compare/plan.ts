export interface PlanStep {
  model: number
  prompt: number
}

/**
 * Order of runs for a models × prompts comparison: model-major, so each
 * model runs all prompts before the next one is loaded. Only one model is
 * resident at a time, so this loads each model exactly once.
 */
export function buildPlan(modelCount: number, promptCount: number): PlanStep[] {
  const steps: PlanStep[] = []
  for (let model = 0; model < modelCount; model++) {
    for (let prompt = 0; prompt < promptCount; prompt++) steps.push({ model, prompt })
  }
  return steps
}

export const cellKey = (model: number, prompt: number) => `${model}:${prompt}`
