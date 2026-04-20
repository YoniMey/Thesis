import { useState, useMemo } from 'react'
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell } from 'recharts'
import { exp12Data } from '@/data/experimentsData'
import KpiCard from '@/components/ui/KpiCard'
import SectionCard from '@/components/ui/SectionCard'
import TabBar from '@/components/ui/TabBar'
import DataUnavailableNotice from '@/components/ui/DataUnavailableNotice'
import { cn } from '@/lib/utils'
import { Database, GitCompare, AlertTriangle } from 'lucide-react'

const fmt4 = (v) => (v != null ? Number(v).toFixed(4) : '—')
const fmtPct = (v) => (v != null ? `${(v * 100).toFixed(1)}%` : '—')

const TABS = [
  { id: 'overview', label: 'Overview' },
  { id: 'agreement', label: 'Agreement Matrix' },
  { id: 'unknown', label: 'UNKNOWN Rates' },
  { id: 'disagreement', label: 'Disagreement Patterns' },
  { id: 'documents', label: 'Per-Document' },
]

function heatColor(val) {
  if (val >= 1.0) return '#d1d5db'
  if (val >= 0.80) return '#bbf7d0'
  if (val >= 0.70) return '#fef08a'
  return '#fecaca'
}

export default function Exp12Page() {
  const [tab, setTab] = useState('overview')
  const { datasets, agreementMatrix, unknownRates, disagreementPatterns, perDocDisagreement } = exp12Data ?? {
    datasets: [],
    agreementMatrix: [],
    unknownRates: [],
    disagreementPatterns: [],
    perDocDisagreement: [],
  }

  const avgAgreement = useMemo(() => {
    let sum = 0, count = 0
    for (let i = 0; i < agreementMatrix.length; i++)
      for (let j = 0; j < agreementMatrix[i].length; j++)
        if (i !== j) { sum += agreementMatrix[i][j]; count++ }
    return sum / count
  }, [agreementMatrix])

  const [sortKey, setSortKey] = useState('avgAgreement')
  const [sortAsc, setSortAsc] = useState(true)
  const sortedDocs = useMemo(() =>
    [...perDocDisagreement].sort((a, b) => sortAsc ? (a[sortKey] ?? 0) - (b[sortKey] ?? 0) : (b[sortKey] ?? 0) - (a[sortKey] ?? 0)),
  [perDocDisagreement, sortKey, sortAsc])

  if (!exp12Data || datasets.length === 0) {
    return <DataUnavailableNotice experiment="Experiment 12" />
  }

  if (tab === 'overview') {
    return (
      <div className="space-y-6 animate-fade-in">
        <TabBar tabs={TABS} activeTab={tab} onTabChange={setTab} />
        <div>
          <h1 className="text-xl font-bold text-foreground">Experiment 12 — Cross-Dataset Gold Label Comparison</h1>
          <p className="text-sm text-muted-foreground mt-1">Compare gold labels across 4 datasets to quantify annotation disagreements.</p>
        </div>

        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <KpiCard label="Datasets Compared" value={datasets.length} icon={Database} />
          <KpiCard label="Avg Pairwise Agreement" value={fmtPct(avgAgreement)} icon={GitCompare} />
          <KpiCard label="Top Disagreement" value={`${disagreementPatterns[0]?.label1} vs ${disagreementPatterns[0]?.label2}`} icon={AlertTriangle} />
          <KpiCard label="Disagreement Count" value={disagreementPatterns[0]?.count?.toLocaleString()} />
        </div>

        <SectionCard title="Datasets">
          <div className="flex flex-wrap gap-2">
            {datasets.map((d, i) => (
              <span key={i} className="px-3 py-1.5 rounded-full text-sm font-medium bg-blue-100 text-blue-800">{d}</span>
            ))}
          </div>
        </SectionCard>

        <SectionCard title="Key Questions">
          <ul className="text-sm text-muted-foreground space-y-1 list-disc list-inside">
            <li>How consistent are gold annotations across datasets?</li>
            <li>Which dataset has the most UNKNOWN/VAGUE labels?</li>
            <li>Are disagreements concentrated in specific relation types?</li>
            <li>Do start-point datasets agree more than full-interval datasets?</li>
          </ul>
        </SectionCard>
      </div>
    )
  }

  if (tab === 'agreement') {
    return (
      <div className="space-y-6 animate-fade-in">
        <TabBar tabs={TABS} activeTab={tab} onTabChange={setTab} />
        <h2 className="text-lg font-bold">Pairwise Agreement Matrix</h2>
        <SectionCard>
          <div className="overflow-x-auto">
            <table className="text-sm">
              <thead>
                <tr>
                  <th className="py-2 px-3 text-left font-medium"></th>
                  {datasets.map((d, i) => (
                    <th key={i} className="py-2 px-3 font-medium text-center text-xs whitespace-nowrap">{d}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {datasets.map((d, ri) => (
                  <tr key={ri}>
                    <td className="py-2 px-3 font-medium text-xs whitespace-nowrap">{d}</td>
                    {agreementMatrix[ri].map((val, ci) => (
                      <td key={ci} className="py-2 px-3 text-center font-mono text-xs"
                        style={{ backgroundColor: heatColor(val) }}>
                        {ri === ci ? '—' : fmtPct(val)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="flex gap-4 mt-4 text-xs text-muted-foreground">
            <span className="flex items-center gap-1"><span className="w-3 h-3 rounded" style={{ backgroundColor: '#bbf7d0' }}></span> &gt;80%</span>
            <span className="flex items-center gap-1"><span className="w-3 h-3 rounded" style={{ backgroundColor: '#fef08a' }}></span> 70-80%</span>
            <span className="flex items-center gap-1"><span className="w-3 h-3 rounded" style={{ backgroundColor: '#fecaca' }}></span> &lt;70%</span>
          </div>
        </SectionCard>
      </div>
    )
  }

  if (tab === 'unknown') {
    const chartData = unknownRates.map(r => ({ name: r.dataset, unknownRatio: r.unknownRatio, unknownCount: r.unknownCount }))
    const maxRatio = Math.max(...unknownRates.map(r => r.unknownRatio))
    return (
      <div className="space-y-6 animate-fade-in">
        <TabBar tabs={TABS} activeTab={tab} onTabChange={setTab} />
        <h2 className="text-lg font-bold">UNKNOWN / VAGUE Rates by Dataset</h2>
        <SectionCard title="UNKNOWN Ratio">
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={chartData} margin={{ left: 10, right: 10, top: 5, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="name" tick={{ fontSize: 10 }} />
              <YAxis tickFormatter={v => `${(v * 100).toFixed(0)}%`} />
              <Tooltip formatter={(v, name) => name === 'unknownRatio' ? fmtPct(v) : v.toLocaleString()} />
              <Bar dataKey="unknownRatio" radius={[4, 4, 0, 0]}>
                {chartData.map((d, i) => (
                  <Cell key={i} fill={d.unknownRatio === maxRatio ? '#ef4444' : '#3b82f6'} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </SectionCard>
        <SectionCard title="Details">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b text-left">
                <th className="py-2 px-3 font-medium">Dataset</th>
                <th className="py-2 px-3 font-medium text-right">Unknown Count</th>
                <th className="py-2 px-3 font-medium text-right">Unknown Ratio</th>
                <th className="py-2 px-3 font-medium text-right">Total Pairs</th>
              </tr>
            </thead>
            <tbody>
              {unknownRates.map((r, i) => (
                <tr key={i} className={cn('border-b', r.unknownRatio === maxRatio && 'bg-red-50')}>
                  <td className="py-2 px-3">{r.dataset}</td>
                  <td className="py-2 px-3 text-right">{r.unknownCount.toLocaleString()}</td>
                  <td className="py-2 px-3 text-right font-mono">{fmtPct(r.unknownRatio)}</td>
                  <td className="py-2 px-3 text-right">{r.totalPairs.toLocaleString()}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </SectionCard>
      </div>
    )
  }

  if (tab === 'disagreement') {
    const chartData = disagreementPatterns.map(d => ({
      pair: `${d.label1} vs ${d.label2}`,
      count: d.count,
    }))
    return (
      <div className="space-y-6 animate-fade-in">
        <TabBar tabs={TABS} activeTab={tab} onTabChange={setTab} />
        <h2 className="text-lg font-bold">Disagreement Patterns</h2>
        <SectionCard title="Most Common Disagreements">
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={chartData} layout="vertical" margin={{ left: 150, right: 20, top: 5, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis type="number" />
              <YAxis type="category" dataKey="pair" width={140} tick={{ fontSize: 11 }} />
              <Tooltip />
              <Bar dataKey="count" fill="#f59e0b" radius={[0, 4, 4, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </SectionCard>
        <SectionCard title="Details">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b text-left">
                <th className="py-2 px-3 font-medium">Label 1</th>
                <th className="py-2 px-3 font-medium">Label 2</th>
                <th className="py-2 px-3 font-medium text-right">Count</th>
              </tr>
            </thead>
            <tbody>
              {disagreementPatterns.map((d, i) => (
                <tr key={i} className="border-b hover:bg-muted/50">
                  <td className="py-2 px-3">
                    <span className="px-2 py-0.5 rounded text-xs font-medium bg-blue-100 text-blue-700">{d.label1}</span>
                  </td>
                  <td className="py-2 px-3">
                    <span className="px-2 py-0.5 rounded text-xs font-medium bg-amber-100 text-amber-700">{d.label2}</span>
                  </td>
                  <td className="py-2 px-3 text-right font-mono">{d.count.toLocaleString()}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </SectionCard>
        <SectionCard title="Insight">
          <p className="text-sm text-muted-foreground">
            The most common disagreements are between definite temporal relations (BEFORE, AFTER) and VAGUE.
            This suggests that much of the inter-dataset inconsistency comes from annotators&apos; differing
            thresholds for labelling a relation as uncertain/vague rather than committing to a specific direction.
          </p>
        </SectionCard>
      </div>
    )
  }

  // Per-Document tab
  return (
    <div className="space-y-6 animate-fade-in">
      <TabBar tabs={TABS} activeTab={tab} onTabChange={setTab} />
      <h2 className="text-lg font-bold">Per-Document Disagreement</h2>
      <SectionCard>
        <div className="overflow-x-auto max-h-[500px] overflow-y-auto">
          <table className="w-full text-sm">
            <thead className="sticky top-0 bg-white">
              <tr className="border-b text-left">
                <th className="py-2 px-3 font-medium cursor-pointer hover:text-primary"
                  onClick={() => { setSortKey('document'); setSortAsc(!sortAsc) }}>
                  Document {sortKey === 'document' ? (sortAsc ? '▲' : '▼') : ''}
                </th>
                <th className="py-2 px-3 font-medium text-right cursor-pointer hover:text-primary"
                  onClick={() => { if (sortKey === 'avgAgreement') setSortAsc(!sortAsc); else { setSortKey('avgAgreement'); setSortAsc(true) } }}>
                  Avg Agreement {sortKey === 'avgAgreement' ? (sortAsc ? '▲' : '▼') : ''}
                </th>
                <th className="py-2 px-3 font-medium">Worst Dataset Pair</th>
              </tr>
            </thead>
            <tbody>
              {sortedDocs.map((d, i) => (
                <tr key={i} className={cn('border-b hover:bg-muted/50',
                  d.avgAgreement < 0.72 ? 'bg-red-50/50' : d.avgAgreement > 0.82 ? 'bg-green-50/50' : ''
                )}>
                  <td className="py-2 px-3 font-mono text-xs">{d.document}</td>
                  <td className={cn('py-2 px-3 text-right font-mono',
                    d.avgAgreement < 0.72 ? 'text-red-600' : d.avgAgreement > 0.82 ? 'text-green-600' : ''
                  )}>{fmtPct(d.avgAgreement)}</td>
                  <td className="py-2 px-3 text-xs text-muted-foreground">{d.worstPair}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SectionCard>
    </div>
  )
}
