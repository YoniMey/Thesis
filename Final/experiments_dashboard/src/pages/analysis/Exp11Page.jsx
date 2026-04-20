import { useState, useMemo } from 'react'
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell, ScatterChart, Scatter, ReferenceLine } from 'recharts'
import { exp11Data } from '@/data/experimentsData'
import KpiCard from '@/components/ui/KpiCard'
import SectionCard from '@/components/ui/SectionCard'
import TabBar from '@/components/ui/TabBar'
import DataUnavailableNotice from '@/components/ui/DataUnavailableNotice'
import { cn } from '@/lib/utils'
import { Eye, AlertCircle, Database } from 'lucide-react'

const fmt4 = (v) => (v != null ? Number(v).toFixed(4) : '—')
const fmtPct = (v) => (v != null ? `${(v * 100).toFixed(1)}%` : '—')

const TABS = [
  { id: 'overview', label: 'Overview' },
  { id: 'dataset', label: 'Per-Dataset Analysis' },
  { id: 'documents', label: 'Per-Document Analysis' },
]

export default function Exp11Page() {
  const [tab, setTab] = useState('overview')
  const ds = exp11Data?.datasets?.[0]
  const docs = ds?.documents ?? []

  const [sortKey, setSortKey] = useState('unknownRatio')
  const [sortAsc, setSortAsc] = useState(false)

  const sortedDocs = useMemo(() =>
    [...docs].sort((a, b) => sortAsc ? (a[sortKey] ?? 0) - (b[sortKey] ?? 0) : (b[sortKey] ?? 0) - (a[sortKey] ?? 0)),
  [docs, sortKey, sortAsc])

  const handleSort = (key) => {
    if (sortKey === key) setSortAsc(!sortAsc)
    else { setSortKey(key); setSortAsc(false) }
  }

  if (!exp11Data || !ds || docs.length === 0) {
    return <DataUnavailableNotice experiment="Experiment 11" />
  }

  const unknownDist = useMemo(() =>
    docs.map(d => ({ name: d.name.slice(-12), unknownRatio: d.unknownRatio, isolationRatio: d.isolationRatio }))
      .sort((a, b) => b.unknownRatio - a.unknownRatio),
  [docs])

  const scatterData = useMemo(() =>
    docs.map(d => ({ unknownRatio: d.unknownRatio, f1Baseline: d.f1Baseline, f1Pipeline: d.f1Pipeline, name: d.name })),
  [docs])

  if (tab === 'overview') {
    return (
      <div className="space-y-6 animate-fade-in">
        <TabBar tabs={TABS} activeTab={tab} onTabChange={setTab} />
        <div>
          <h1 className="text-xl font-bold text-foreground">Experiment 11 — Isolation & UNKNOWN Analysis</h1>
          <p className="text-sm text-muted-foreground mt-1">Analyse patterns of isolated entities and UNKNOWN relations and their relationship with performance.</p>
        </div>

        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <KpiCard label="Total Documents" value={ds.totalDocs} icon={Database} />
          <KpiCard label="Avg Unknown Ratio" value={fmtPct(ds.avgUnknownRatio)} icon={AlertCircle} />
          <KpiCard label="Avg Isolation Ratio" value={fmtPct(ds.avgIsolationRatio)} icon={Eye} />
          <KpiCard label="Dataset" value={ds.name} />
        </div>

        <SectionCard title="Goal">
          <p className="text-sm text-muted-foreground">
            Understand which documents have the most isolated entities and UNKNOWN relations,
            how these correlate with extraction difficulty, and whether the full pipeline
            reduces UNKNOWN counts compared to baseline.
          </p>
        </SectionCard>

        <div className="bg-amber-50 border border-amber-200 rounded-lg p-4">
          <div className="flex items-center gap-2 mb-1">
            <AlertCircle className="w-4 h-4 text-amber-600" />
            <span className="text-sm font-semibold text-amber-800">Open Design Questions</span>
          </div>
          <p className="text-xs text-amber-700">
            This experiment is partially defined. Exact metrics for isolation analysis and whether
            to merge with dataset comparison pages are still under discussion.
          </p>
        </div>
      </div>
    )
  }

  if (tab === 'dataset') {
    return (
      <div className="space-y-6 animate-fade-in">
        <TabBar tabs={TABS} activeTab={tab} onTabChange={setTab} />
        <h2 className="text-lg font-bold">{ds.name} — Dataset Analysis</h2>

        <div className="grid grid-cols-3 gap-4">
          <KpiCard label="Total Docs" value={ds.totalDocs} />
          <KpiCard label="Avg Unknown Ratio" value={fmtPct(ds.avgUnknownRatio)} />
          <KpiCard label="Avg Isolation Ratio" value={fmtPct(ds.avgIsolationRatio)} />
        </div>

        <SectionCard title="UNKNOWN Ratio Distribution">
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={unknownDist} margin={{ left: 10, right: 10, top: 5, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="name" tick={{ fontSize: 9 }} angle={-45} textAnchor="end" height={60} />
              <YAxis tickFormatter={v => `${(v * 100).toFixed(0)}%`} />
              <Tooltip formatter={v => `${(v * 100).toFixed(1)}%`} />
              <ReferenceLine y={ds.avgUnknownRatio} stroke="#f59e0b" strokeDasharray="4 4" label={{ value: 'Avg', fill: '#f59e0b', fontSize: 11 }} />
              <Bar dataKey="unknownRatio" radius={[2, 2, 0, 0]}>
                {unknownDist.map((d, i) => (
                  <Cell key={i} fill={d.unknownRatio > 0.2 ? '#ef4444' : d.unknownRatio > 0.1 ? '#f59e0b' : '#22c55e'} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </SectionCard>

        <SectionCard title="Isolation Ratio Distribution">
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={unknownDist} margin={{ left: 10, right: 10, top: 5, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="name" tick={{ fontSize: 9 }} angle={-45} textAnchor="end" height={60} />
              <YAxis tickFormatter={v => `${(v * 100).toFixed(0)}%`} />
              <Tooltip formatter={v => `${(v * 100).toFixed(1)}%`} />
              <Bar dataKey="isolationRatio" fill="#8b5cf6" radius={[2, 2, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </SectionCard>
      </div>
    )
  }

  // Per-Document Analysis
  return (
    <div className="space-y-6 animate-fade-in">
      <TabBar tabs={TABS} activeTab={tab} onTabChange={setTab} />
      <h2 className="text-lg font-bold">Per-Document Analysis</h2>

      <SectionCard title="UNKNOWN Ratio vs Baseline F1">
        <ResponsiveContainer width="100%" height={300}>
          <ScatterChart margin={{ left: 10, right: 20, top: 10, bottom: 10 }}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis type="number" dataKey="unknownRatio" name="Unknown Ratio" tickFormatter={v => `${(v * 100).toFixed(0)}%`} />
            <YAxis type="number" dataKey="f1Baseline" name="F1 Baseline" domain={[0.2, 0.9]} />
            <Tooltip formatter={(v, name) => name.includes('Ratio') ? `${(v * 100).toFixed(1)}%` : v.toFixed(4)} />
            <Scatter data={scatterData} fill="#3b82f6" />
          </ScatterChart>
        </ResponsiveContainer>
      </SectionCard>

      <SectionCard title="UNKNOWN Ratio vs Pipeline F1">
        <ResponsiveContainer width="100%" height={300}>
          <ScatterChart margin={{ left: 10, right: 20, top: 10, bottom: 10 }}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis type="number" dataKey="unknownRatio" name="Unknown Ratio" tickFormatter={v => `${(v * 100).toFixed(0)}%`} />
            <YAxis type="number" dataKey="f1Pipeline" name="F1 Pipeline" domain={[0.2, 0.9]} />
            <Tooltip formatter={(v, name) => name.includes('Ratio') ? `${(v * 100).toFixed(1)}%` : v.toFixed(4)} />
            <Scatter data={scatterData} fill="#16a34a" />
          </ScatterChart>
        </ResponsiveContainer>
      </SectionCard>

      <SectionCard title="Document Details">
        <div className="overflow-x-auto max-h-[500px] overflow-y-auto">
          <table className="w-full text-sm">
            <thead className="sticky top-0 bg-white">
              <tr className="border-b text-left">
                {[
                  { key: 'name', label: 'Document' },
                  { key: 'unknownCount', label: 'Unknown #' },
                  { key: 'unknownRatio', label: 'Unknown %' },
                  { key: 'isolatedCount', label: 'Isolated #' },
                  { key: 'isolationRatio', label: 'Isolation %' },
                  { key: 'totalEntities', label: 'Entities' },
                  { key: 'totalTlinks', label: 'TLinks' },
                  { key: 'f1Baseline', label: 'F1 Base' },
                  { key: 'f1Pipeline', label: 'F1 Pipe' },
                ].map(c => (
                  <th key={c.key} className="py-2 px-2 font-medium cursor-pointer hover:text-primary text-xs"
                    onClick={() => handleSort(c.key)}>
                    {c.label} {sortKey === c.key ? (sortAsc ? '▲' : '▼') : ''}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {sortedDocs.map((d, i) => (
                <tr key={i} className={cn('border-b hover:bg-muted/50',
                  d.unknownRatio > 0.2 ? 'bg-red-50/50' : ''
                )}>
                  <td className="py-1.5 px-2 font-mono text-xs">{d.name}</td>
                  <td className="py-1.5 px-2 text-right">{d.unknownCount}</td>
                  <td className="py-1.5 px-2 text-right">{fmtPct(d.unknownRatio)}</td>
                  <td className="py-1.5 px-2 text-right">{d.isolatedCount}</td>
                  <td className="py-1.5 px-2 text-right">{fmtPct(d.isolationRatio)}</td>
                  <td className="py-1.5 px-2 text-right">{d.totalEntities}</td>
                  <td className="py-1.5 px-2 text-right">{d.totalTlinks}</td>
                  <td className="py-1.5 px-2 text-right font-mono">{fmt4(d.f1Baseline)}</td>
                  <td className="py-1.5 px-2 text-right font-mono">{fmt4(d.f1Pipeline)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SectionCard>
    </div>
  )
}
