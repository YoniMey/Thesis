import React from 'react';
import { Link, useLocation } from 'react-router-dom';
import {
  LayoutDashboard,
  GitBranch,
  Layers,
  Users,
  Database,
  BarChart3,
  ChevronLeft,
  ChevronRight,
  GitCompare,
  Activity
} from 'lucide-react';
import { cn } from '@/lib/utils';
import { useAppContext } from '../../App';

const navigationItems = [
  {
    section: 'Experiments',
    items: [
      { name: 'Closure Run', path: '/experiments/closure', icon: GitBranch },
      { name: 'Pairs Batches', path: '/experiments/pairs', icon: Layers },
      { name: 'Isolated Classifications', path: '/experiments/isolated', icon: Users },
      { name: 'Comparison', path: '/experiments/comparison', icon: GitCompare },
    ]
  },
  {
    section: 'Data Overview',
    items: [
      { name: 'Dataset Statistics', path: '/data', icon: Database },
      { name: 'Difficulty Analysis', path: '/data/difficulty', icon: Activity },
    ]
  }
];

export default function Sidebar() {
  const { sidebarCollapsed, setSidebarCollapsed, experimentsByMode } = useAppContext();
  const location = useLocation();

  const getExperimentCount = (mode) => {
    switch(mode) {
      case 'closure': return experimentsByMode.closure?.length || 0;
      case 'pairs': return experimentsByMode.pairs?.length || 0;
      case 'isolated': return experimentsByMode.isolated?.length || 0;
      default: return 0;
    }
  };

  return (
    <div
      className={cn(
        "fixed left-0 top-0 h-screen bg-white border-r border-border flex flex-col transition-all duration-300 z-20",
        sidebarCollapsed ? "w-16" : "w-64"
      )}
    >
      {/* Logo/Title */}
      <div className="p-4 border-b border-border flex items-center justify-between">
        {!sidebarCollapsed && (
          <div>
            <h1 className="font-bold text-lg text-primary">TRE Dashboard</h1>
            <p className="text-xs text-muted-foreground">Temporal Relation Extraction</p>
          </div>
        )}
        <button
          onClick={() => setSidebarCollapsed(!sidebarCollapsed)}
          className="p-1.5 rounded-md hover:bg-secondary transition-colors"
        >
          {sidebarCollapsed ? (
            <ChevronRight className="w-4 h-4" />
          ) : (
            <ChevronLeft className="w-4 h-4" />
          )}
        </button>
      </div>

      {/* Navigation */}
      <nav className="flex-1 overflow-y-auto p-2">
        {navigationItems.map((section) => (
          <div key={section.section} className="mb-4">
            {!sidebarCollapsed && (
              <h2 className="px-3 py-2 text-xs font-semibold text-muted-foreground uppercase tracking-wider">
                {section.section}
              </h2>
            )}
            <ul className="space-y-1">
              {section.items.map((item) => {
                const isActive = location.pathname === item.path ||
                  (item.path.includes('/experiments/') && location.pathname.startsWith(item.path));
                const Icon = item.icon;

                // Get count for experiment modes
                let count = null;
                if (item.path.includes('/experiments/closure')) count = getExperimentCount('closure');
                if (item.path.includes('/experiments/pairs')) count = getExperimentCount('pairs');
                if (item.path.includes('/experiments/isolated')) count = getExperimentCount('isolated');

                return (
                  <li key={item.path}>
                    <Link
                      to={item.path}
                      className={cn(
                        "flex items-center gap-3 px-3 py-2 rounded-md transition-colors",
                        isActive
                          ? "bg-primary text-primary-foreground"
                          : "text-foreground hover:bg-secondary",
                        sidebarCollapsed && "justify-center"
                      )}
                      title={sidebarCollapsed ? item.name : undefined}
                    >
                      <Icon className="w-5 h-5 flex-shrink-0" />
                      {!sidebarCollapsed && (
                        <>
                          <span className="flex-1">{item.name}</span>
                          {count !== null && count > 0 && (
                            <span className={cn(
                              "px-2 py-0.5 rounded-full text-xs",
                              isActive
                                ? "bg-primary-foreground/20 text-primary-foreground"
                                : "bg-secondary text-secondary-foreground"
                            )}>
                              {count}
                            </span>
                          )}
                        </>
                      )}
                    </Link>
                  </li>
                );
              })}
            </ul>
          </div>
        ))}
      </nav>

      {/* Footer */}
      {!sidebarCollapsed && (
        <div className="p-4 border-t border-border text-xs text-muted-foreground">
          <p>TRE Research v1.0</p>
        </div>
      )}
    </div>
  );
}
