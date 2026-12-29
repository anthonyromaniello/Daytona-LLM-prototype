import { requestJson } from './http'
import type { PreviewResponse, PromptMode } from './types'

export const previewPrompt = (body: { prompt: string; model?: string; mode?: PromptMode }, signal?: AbortSignal) =>
  requestJson<PreviewResponse>('/api/prompt/preview', { method: 'POST', body: JSON.stringify(body), signal })
