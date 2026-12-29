import clsx from 'clsx'
import type { ReactNode } from 'react'

const TONES = {
  neutral: 'bg-zinc-800/80 text-zinc-300 ring-zinc-700/60',
  instruct: 'bg-emerald-500/10 text-emerald-300 ring-emerald-500/25',
  raw: 'bg-amber-500/10 text-amber-300 ring-amber-500/25',
  dummy: 'bg-fuchsia-500/10 text-fuchsia-300 ring-fuchsia-500/25',
  danger: 'bg-red-500/10 text-red-300 ring-red-500/25',
  info: 'bg-sky-500/10 text-sky-300 ring-sky-500/25',
} as const

export type BadgeTone = keyof typeof TONES

export function Badge({ tone = 'neutral', children, title }: { tone?: BadgeTone; children: ReactNode; title?: string }) {
  return (
    <span
      title={title}
      className={clsx(
        'inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[11px] leading-4 font-medium ring-1 ring-inset',
        TONES[tone],
      )}
    >
      {children}
    </span>
  )
}
