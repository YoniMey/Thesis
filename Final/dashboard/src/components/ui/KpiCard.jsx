import React from 'react';
import { cn } from '@/lib/utils';

export default function KpiCard({ label, value, icon: Icon, className, tooltip, trend }) {
  return (
    <div
      className={cn(
        "bg-white p-4 rounded-lg border border-border shadow-sm",
        className
      )}
      title={tooltip}
    >
      <div className="flex items-center justify-between">
        <div className="text-sm text-muted-foreground">{label}</div>
        {Icon && <Icon className="w-4 h-4 text-muted-foreground" />}
      </div>
      <div className="text-2xl font-bold text-primary mt-1">{value}</div>
      {trend !== undefined && (
        <div className={cn(
          "text-xs mt-1",
          trend > 0 ? "text-green-600" : trend < 0 ? "text-red-600" : "text-gray-500"
        )}>
          {trend > 0 ? '+' : ''}{trend}%
        </div>
      )}
    </div>
  );
}
