// Mirrors the FastAPI contract in app.py / model_manager.py / checkpoints.py.

export type PromptMode = 'instruct' | 'raw'

export interface ModelConfig {
  vocab_size: number
  block_size: number
  n_layer: number
  n_head: number
  n_embd: number
}

/** Checkpoint metadata (checkpoints.build_meta). Older checkpoints have
 *  inferred metadata (`legacy: true`), so most fields are optional. */
export interface ModelMeta {
  created_at?: string | null
  preset?: string | null
  param_count?: number
  config?: ModelConfig
  prompt_mode?: PromptMode
  dummy?: boolean
  legacy?: boolean
  steps?: number | null
  final_loss?: number | null
  best_val_loss?: number | null
  dataset?: string
  data_fraction?: string
  learning_rate?: number
  base_checkpoint?: string | null
  interrupted?: boolean
  [key: string]: unknown
}

export interface ModelInfo {
  id: string
  meta: ModelMeta | null
  /** Set when the checkpoint couldn't be read; `meta` is then null. */
  error: string | null
  loaded: boolean
}

export interface LoadInfo {
  model: string
  load_seconds: number
  vram_mb: number | null
  device: string
}

export interface GenerationConfig {
  defaults: { max_new_tokens: number; temperature: number; top_k: number | null }
  limits: { max_new_tokens: number; temperature: number; top_k: number; seed: number }
}

export interface ModelsResponse {
  generation: GenerationConfig
  device: string
  loaded: string | null
  loading: string | null
  last_load: LoadInfo | null
  busy: boolean
  default: string | null
  models: ModelInfo[]
}

export interface LoadResponse extends LoadInfo {
  already_loaded: boolean
}

export interface ChatRequest {
  prompt: string
  /** Omitted: the loaded model, else the newest instruct checkpoint. */
  model?: string
  /** Omitted: the model's own prompt_mode. */
  mode?: PromptMode
  max_new_tokens?: number
  temperature?: number
  top_k?: number | null
  seed?: number | null
}

export interface PreviewResponse {
  model: string
  mode: PromptMode
  text: string
  tokens: number
  block_size: number | null
  /** Leading tokens the model won't see (prompt longer than its context). */
  dropped_tokens: number
}

export type FinishReason = 'eos' | 'length' | 'aborted'

/** Events streamed by POST /api/chat, in order:
 *  queued? -> loading? -> loaded? -> generating -> token* -> done | error */
export type ChatEvent =
  | { type: 'status'; state: 'queued'; model: string }
  | { type: 'status'; state: 'loading'; model: string }
  | ({ type: 'status'; state: 'loaded' } & LoadInfo)
  | {
      type: 'status'
      state: 'generating'
      model: string
      mode: PromptMode
      prompt_tokens: number
      block_size: number
      truncated: boolean
      /** Exactly what the model receives (after the instruct template). */
      prompt_text: string
      seed: number | null
    }
  | { type: 'token'; text: string }
  | {
      type: 'done'
      finish_reason: FinishReason
      tokens: number
      tokens_per_sec: number | null
      ttft_ms: number | null
      seconds: number
    }
  | { type: 'error'; message: string }
