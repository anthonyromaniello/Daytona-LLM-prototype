import clsx from 'clsx'

export type DotState = 'loaded' | 'loading' | 'idle' | 'error'

export function StatusDot({ state, className }: { state: DotState; className?: string }) {
  return (
    <span className={clsx('relative inline-flex size-2 shrink-0', className)}>
      {(state === 'loaded' || state === 'loading') && (
        <span
          className={clsx(
            'absolute inline-flex size-full animate-ping rounded-full opacity-60',
            state === 'loaded' ? 'bg-emerald-400' : 'bg-amber-400',
          )}
        />
      )}
      <span
        className={clsx('relative inline-flex size-2 rounded-full', {
          'bg-emerald-400': state === 'loaded',
          'bg-amber-400': state === 'loading',
          'bg-zinc-600': state === 'idle',
          'bg-red-400': state === 'error',
        })}
      />
    </span>
  )
}
