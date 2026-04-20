import { cn } from '@/lib/utils'

/**
 * PerClassMetricsTable
 * Props:
 *   metrics - Array of { relation, precision, recall, f1, support }
 */
export default function PerClassMetricsTable({ metrics }) {
  if (!metrics || metrics.length === 0) {
    return (
      <div className="text-sm text-muted-foreground text-center py-6">
        No per-class metrics available.
      </div>
    )
  }

  function f1Color(f1) {
    if (f1 > 0.7) return 'text-green-600 font-semibold'
    if (f1 > 0.5) return 'text-amber-600 font-semibold'
    return 'text-red-600 font-semibold'
  }

  function fmt(v) {
    if (v === null || v === undefined || isNaN(v)) return '—'
    return Number(v).toFixed(4)
  }

  return (
    <div className="overflow-x-auto">
      <table className="w-full text-xs border-collapse">
        <thead>
          <tr className="border-b border-border">
            <th className="text-left py-2 px-3 font-semibold text-muted-foreground">Relation</th>
            <th className="text-right py-2 px-3 font-semibold text-muted-foreground">Precision</th>
            <th className="text-right py-2 px-3 font-semibold text-muted-foreground">Recall</th>
            <th className="text-right py-2 px-3 font-semibold text-muted-foreground">F1</th>
            <th className="text-right py-2 px-3 font-semibold text-muted-foreground">Support</th>
          </tr>
        </thead>
        <tbody>
          {metrics.map((row, i) => (
            <tr
              key={row.relation ?? i}
              className={cn(
                'border-b border-border/50',
                i % 2 === 0 ? 'bg-white' : 'bg-muted/30',
              )}
            >
              <td className="py-1.5 px-3 font-medium text-foreground">{row.relation}</td>
              <td className="py-1.5 px-3 text-right tabular-nums text-foreground">
                {fmt(row.precision)}
              </td>
              <td className="py-1.5 px-3 text-right tabular-nums text-foreground">
                {fmt(row.recall)}
              </td>
              <td className={cn('py-1.5 px-3 text-right tabular-nums', f1Color(row.f1))}>
                {fmt(row.f1)}
              </td>
              <td className="py-1.5 px-3 text-right tabular-nums text-muted-foreground">
                {row.support ?? '—'}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
