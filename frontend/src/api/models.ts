import { requestJson } from './http'
import type { LoadResponse, ModelsResponse } from './types'

export const listModels = (signal?: AbortSignal) =>
  requestJson<ModelsResponse>('/api/models', { signal })

export const rescanModels = () =>
  requestJson<ModelsResponse>('/api/models/rescan', { method: 'POST' })

export const loadModel = (model: string) =>
  requestJson<LoadResponse>('/api/models/load', { method: 'POST', body: JSON.stringify({ model }) })

export const unloadModel = () =>
  requestJson<ModelsResponse>('/api/models/unload', { method: 'POST' })
