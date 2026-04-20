import { cn } from '@/lib/utils'

/**
 * Reusable horizontal tab bar.
 *
 * @param {{ tabs: Array<{id: string, label: string}>, activeTab: string, onTabChange: (id: string) => void }} props
 */
export default function TabBar({ tabs, activeTab, onTabChange }) {
  return (
    <div className="flex gap-1 border-b border-border mb-4">
      {tabs.map((tab) => (
        <button
          key={tab.id}
          onClick={() => onTabChange(tab.id)}
          className={cn(
            'px-4 py-2 text-sm font-medium transition-colors rounded-t-md -mb-px border border-transparent',
            activeTab === tab.id
              ? 'border-border border-b-white bg-white text-primary'
              : 'text-muted-foreground hover:text-foreground hover:bg-muted',
          )}
        >
          {tab.label}
        </button>
      ))}
    </div>
  )
}
