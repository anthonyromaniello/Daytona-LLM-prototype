import type { ModelInfo } from '../api/types'
import { formatParams } from '../lib/format'
import { Badge } from './Badge'

/** Mode, size and provenance badges shared by the model list and details. */
export function ModelBadges({ model, showParams = true }: { model: ModelInfo; showParams?: boolean }) {
  const meta = model.meta
  if (!meta) return <Badge tone="danger">unreadable</Badge>
  return (
    <>
      {meta.prompt_mode && (
        <Badge
          tone={meta.prompt_mode}
          title={
            meta.prompt_mode === 'instruct'
              ? 'Fine-tuned: prompts are wrapped in the Alpaca instruction template'
              : 'Base model: prompts are continued as plain text'
          }
        >
          {meta.prompt_mode}
        </Badge>
      )}
      {showParams && <Badge>{meta.preset ?? formatParams(meta.param_count)}</Badge>}
      {meta.dummy && (
        <Badge tone="dummy" title="Random-weight checkpoint from scripts/make_dummy_models.py">
          dummy
        </Badge>
      )}
      {meta.legacy && (
        <Badge tone="info" title="Saved before checkpoint metadata existed; details are inferred">
          legacy
        </Badge>
      )}
    </>
  )
}
