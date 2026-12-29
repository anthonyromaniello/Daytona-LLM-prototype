/** 16058112 -> "16.1M", 124439808 -> "124M", 1.3e9 -> "1.3B" */
export function formatParams(n: number | null | undefined): string {
  if (n == null) return '—'
  const units: [number, string][] = [
    [1e9, 'B'],
    [1e6, 'M'],
    [1e3, 'K'],
  ]
  for (const [size, unit] of units) {
    if (n >= size) {
      const v = n / size
      return `${v >= 100 ? Math.round(v) : v.toFixed(1).replace(/\.0$/, '')}${unit}`
    }
  }
  return String(n)
}

const relative = new Intl.RelativeTimeFormat('en', { numeric: 'auto' })

/** ISO timestamp -> "3 hours ago" (relative to `now`). */
export function formatRelative(iso: string | null | undefined, now = Date.now()): string {
  if (!iso) return '—'
  const t = Date.parse(iso)
  if (Number.isNaN(t)) return '—'
  const seconds = Math.round((t - now) / 1000)
  const steps: [Intl.RelativeTimeFormatUnit, number][] = [
    ['year', 31536000],
    ['month', 2592000],
    ['week', 604800],
    ['day', 86400],
    ['hour', 3600],
    ['minute', 60],
  ]
  for (const [unit, size] of steps) {
    if (Math.abs(seconds) >= size) return relative.format(Math.round(seconds / size), unit)
  }
  return 'just now'
}

export function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return '—'
  const d = new Date(iso)
  return Number.isNaN(d.getTime())
    ? '—'
    : d.toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })
}

export function formatNumber(n: number | null | undefined, digits = 3): string {
  if (n == null) return '—'
  return Number.isInteger(n) ? n.toLocaleString() : n.toPrecision(digits)
}
