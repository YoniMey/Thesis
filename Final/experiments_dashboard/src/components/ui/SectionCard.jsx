import { cn } from '@/lib/utils'

/**
 * Reusable card wrapper with optional title.
 */
export default function SectionCard({ title, children, className }) {
  return (
    <div className={cn('bg-white rounded-lg border border-border shadow-sm p-5', className)}>
      {title && (
        <h3 className="text-sm font-semibold text-foreground mb-4">{title}</h3>
      )}
      {children}
    </div>
  )
}
