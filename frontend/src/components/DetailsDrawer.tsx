import { X } from 'lucide-react'
import { useEffect } from 'react'
import type { ModelInfo } from '../api/types'
import { ModelDetails } from './ModelDetails'

export function DetailsDrawer({ model, onClose }: { model: ModelInfo; onClose: () => void }) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  return (
    <div className="fixed inset-0 z-30 flex justify-end">
      <div className="absolute inset-0 bg-black/50 backdrop-blur-[2px]" onClick={onClose} />
      <aside className="relative h-full w-full max-w-3xl overflow-y-auto border-l border-white/10 bg-zinc-950 shadow-2xl">
        <button
          type="button"
          onClick={onClose}
          aria-label="Close details"
          className="absolute top-4 right-4 rounded-lg p-2 text-zinc-500 transition hover:bg-white/5 hover:text-zinc-100"
        >
          <X className="size-4" />
        </button>
        <ModelDetails model={model} />
      </aside>
    </div>
  )
}
