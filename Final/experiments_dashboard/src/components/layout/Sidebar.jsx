import { useState } from 'react'
import { NavLink } from 'react-router-dom'
import {
  FlaskConical,
  Settings,
  Zap,
  BarChart3,
  ChevronDown,
  ChevronRight,
  Eye,
  EyeOff,
} from 'lucide-react'
import { cn } from '@/lib/utils'
import { useMetricsVariant } from '@/context/MetricsVariantContext'

const NAV_SECTIONS = [
  {
    id: 'preparatory',
    title: 'Preparatory Work',
    icon: FlaskConical,
    iconColor: 'text-blue-500',
    links: [
      { to: '/preparatory/exp-1a', label: 'Exp 1a', title: 'Pairs Difficulty Scorer' },
      { to: '/preparatory/exp-1b', label: 'Exp 1b', title: 'Document Difficulty Scorer' },
      { to: '/preparatory/exp-2',  label: 'Exp 2',  title: 'Confidence Calibration' },
    ],
  },
  {
    id: 'config',
    title: 'Config Selection',
    icon: Settings,
    iconColor: 'text-amber-500',
    links: [
      { to: '/config/exp-3',   label: 'Exp 3',   title: 'Conflict Resolution' },
      { to: '/config/exp-56',  label: 'Exp 5+6', title: 'Batch Ordering' },
      { to: '/config/exp-7',   label: 'Exp 7',   title: 'Confidence Threshold' },
    ],
  },
  {
    id: 'inference',
    title: 'Inference',
    icon: Zap,
    iconColor: 'text-green-500',
    links: [
      { to: '/inference/exp-4',       label: 'Exp 4',      title: 'Baseline Pairs' },
      { to: '/inference/exp-8',       label: 'Exp 8',      title: 'Full Pipeline' },
      { to: '/inference/comparison',  label: 'Comparison', title: 'Unified Comparison' },
    ],
  },
  {
    id: 'analysis',
    title: 'Analysis',
    icon: BarChart3,
    iconColor: 'text-purple-500',
    links: [
      { to: '/analysis/exp-9',  label: 'Exp 9',  title: 'Ablation Study' },
      { to: '/analysis/exp-10', label: 'Exp 10', title: 'Document Difficulty' },
      { to: '/analysis/exp-11', label: 'Exp 11', title: 'Isolation & UNKNOWN' },
      { to: '/analysis/exp-12', label: 'Exp 12', title: 'Cross-Dataset Comparison' },
    ],
  },
]

export default function Sidebar() {
  const { variant, setVariant } = useMetricsVariant()
  // Preparatory is open by default; others start collapsed
  const [openSections, setOpenSections] = useState({ preparatory: true })

  function toggleSection(id) {
    setOpenSections((prev) => ({ ...prev, [id]: !prev[id] }))
  }

  return (
    <aside className="w-64 bg-white border-r border-border h-screen overflow-y-auto flex flex-col shrink-0">
      {/* Title */}
      <div className="flex items-center gap-2 px-4 py-4 border-b border-border">
        <FlaskConical className="w-5 h-5 text-primary" />
        <span className="font-bold text-sm text-foreground">TRE Experiments V2</span>
      </div>

      {/* Nav sections */}
      <nav className="flex-1 py-2">
        {NAV_SECTIONS.map((section) => {
          const Icon = section.icon
          const isOpen = !!openSections[section.id]

          return (
            <div key={section.id} className="mb-1">
              {/* Section header */}
              <button
                onClick={() => toggleSection(section.id)}
                className="w-full flex items-center justify-between px-3 py-2 text-sm font-semibold cursor-pointer hover:bg-muted rounded-md mx-1 transition-colors"
                style={{ width: 'calc(100% - 8px)' }}
              >
                <div className="flex items-center gap-2">
                  <Icon className={cn('w-4 h-4', section.iconColor)} />
                  <span className="text-foreground">{section.title}</span>
                </div>
                {isOpen
                  ? <ChevronDown className="w-3.5 h-3.5 text-muted-foreground" />
                  : <ChevronRight className="w-3.5 h-3.5 text-muted-foreground" />
                }
              </button>

              {/* Child links */}
              {isOpen && (
                <div className="mt-0.5 mb-1 px-2 space-y-0.5">
                  {section.links.map((link) => (
                    <NavLink
                      key={link.to}
                      to={link.to}
                      className={({ isActive }) =>
                        cn(
                          'text-sm py-1.5 px-3 rounded-md block transition-colors',
                          isActive
                            ? 'bg-primary/10 text-primary font-medium'
                            : 'text-muted-foreground hover:bg-muted hover:text-foreground',
                        )
                      }
                    >
                      <span className="font-medium">{link.label}</span>
                      <span className="text-xs ml-1.5 opacity-75">— {link.title}</span>
                    </NavLink>
                  ))}
                </div>
              )}
            </div>
          )
        })}
      </nav>

      {/* UNKNOWN metrics toggle */}
      <div className="border-t border-border px-3 py-3">
        <p className="text-[10px] font-semibold text-muted-foreground uppercase tracking-wide mb-2">
          UNKNOWN Relations
        </p>
        <div className="flex rounded-md border border-border overflow-hidden">
          <button
            onClick={() => setVariant('included')}
            className={cn(
              'flex-1 flex items-center justify-center gap-1 px-2 py-1.5 text-xs font-medium transition-colors cursor-pointer',
              variant === 'included'
                ? 'bg-primary text-primary-foreground'
                : 'bg-white text-muted-foreground hover:bg-muted',
            )}
          >
            <Eye className="w-3 h-3" />
            Include
          </button>
          <button
            onClick={() => setVariant('excluded')}
            className={cn(
              'flex-1 flex items-center justify-center gap-1 px-2 py-1.5 text-xs font-medium transition-colors cursor-pointer',
              variant === 'excluded'
                ? 'bg-primary text-primary-foreground'
                : 'bg-white text-muted-foreground hover:bg-muted',
            )}
          >
            <EyeOff className="w-3 h-3" />
            Exclude
          </button>
        </div>
      </div>
    </aside>
  )
}
