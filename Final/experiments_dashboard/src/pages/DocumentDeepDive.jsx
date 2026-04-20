import { useState, useMemo } from 'react'
import { useParams, useNavigate, useSearchParams } from 'react-router-dom'
import { ArrowLeft, Check, AlertTriangle, RefreshCw, HelpCircle } from 'lucide-react'
import { cn } from '@/lib/utils'
import { useRunDetails } from '@/hooks/useRunDetails'
import { useMetricsVariant } from '@/context/MetricsVariantContext'
import { getMetrics } from '@/lib/metrics'
import SectionCard from '@/components/ui/SectionCard'
import ConfusionMatrix from '@/components/ui/ConfusionMatrix'
import PerClassMetricsTable from '@/components/ui/PerClassMetricsTable'
import RelationMatrix from '@/components/ui/RelationMatrix'

// ─── helpers ────────────────────────────────────────────────────────────────

const fmt4 = (v) => (v != null ? Number(v).toFixed(4) : '—')
const fmtPct = (v) => (v != null ? `${(v * 100).toFixed(1)}%` : '—')

const HIGHLIGHT_COLORS = {
  source: 'bg-yellow-200 border-yellow-400',
  target: 'bg-purple-200 border-purple-400',
}

const UNESCAPE_REPLACEMENTS = [
  [/\\n/g, '\n'],
  [/\\r/g, '\r'],
  [/\\t/g, '\t'],
]

function unescapeUnicodeSequences(text) {
  if (!text || typeof text !== 'string') return text
  return text.replace(/\\u([0-9a-fA-F]{4})/g, (_, code) => {
    try {
      return String.fromCharCode(parseInt(code, 16))
    } catch (err) {
      return `\\u${code}`
    }
  })
}

function formatPromptExample(text) {
  if (!text || typeof text !== 'string') return text
  let result = text
  UNESCAPE_REPLACEMENTS.forEach(([pattern, replacement]) => {
    result = result.replace(pattern, replacement)
  })
  return unescapeUnicodeSequences(result)
}

const VIEW_TABS = [
  { id: 'all_pairs', label: 'All pairs' },
  { id: 'direct_predictions', label: 'Direct' },
  { id: 'inferred_tlinks', label: 'Inferred' },
  { id: 'corrected_tlinks', label: 'Corrected' },
]

// ─── Text viewer with entity highlighting ───────────────────────────────────

function HighlightedText({ textContent, selectedPair, onPairClick }) {
  if (!textContent) {
    return <div className="text-muted-foreground p-4 bg-muted/30 rounded-md text-sm">No text content available.</div>
  }

  const highlights = []
  if (selectedPair) {
    if (selectedPair.entity1?.start != null) highlights.push({ ...selectedPair.entity1, type: 'source' })
    if (selectedPair.entity2?.start != null) highlights.push({ ...selectedPair.entity2, type: 'target' })
  }
  highlights.sort((a, b) => a.start - b.start)

  const segments = []
  let last = 0
  highlights.forEach((ent) => {
    if (ent.start < 0 || ent.end < 0) return
    if (ent.start > last) segments.push(<span key={`t-${last}`}>{textContent.substring(last, ent.start)}</span>)
    segments.push(
      <span
        key={`e-${ent.id}-${ent.start}`}
        className={cn('px-0.5 border-b-2 rounded', HIGHLIGHT_COLORS[ent.type])}
        title={`${ent.type.toUpperCase()}: ${ent.text} (${ent.id})`}
      >
        {textContent.substring(ent.start, ent.end)}
      </span>,
    )
    last = ent.end
  })
  if (last < textContent.length) segments.push(<span key="end">{textContent.substring(last)}</span>)

  return (
    <div className="whitespace-pre-wrap font-mono text-sm leading-relaxed p-4 bg-muted/20 rounded-md border border-border h-full overflow-auto max-h-[500px]">
      {segments.length > 0 ? segments : textContent}
    </div>
  )
}

// ─── Pair filters ───────────────────────────────────────────────────────────

function FilterSelect({ label, value, onChange, options }) {
  return (
    <label className="flex items-center gap-1.5 text-xs">
      <span className="text-muted-foreground">{label}:</span>
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="border border-border rounded px-1.5 py-0.5 text-xs bg-white"
      >
        <option value="ALL">All</option>
        {options.map((o) => (
          <option key={o} value={o}>{o}</option>
        ))}
      </select>
    </label>
  )
}

// ─── Pair table ─────────────────────────────────────────────────────────────

function PairTable({ pairs, onPairClick, selectedPair }) {
  const [filterGold, setFilterGold] = useState('ALL')
  const [filterPred, setFilterPred] = useState('ALL')
  const [filterCorrectness, setFilterCorrectness] = useState('ALL')
  const [explanationModal, setExplanationModal] = useState(null)

  const goldRelations = useMemo(() => [...new Set(pairs.map((p) => p.goldRelation).filter(Boolean))].sort(), [pairs])
  const predRelations = useMemo(() => [...new Set(pairs.map((p) => p.predRelation).filter(Boolean))].sort(), [pairs])

  const filtered = useMemo(() => {
    return pairs
      .filter((p) => p.entity1?.id !== p.entity2?.id)
      .filter((p) => filterGold === 'ALL' || p.goldRelation === filterGold)
      .filter((p) => filterPred === 'ALL' || p.predRelation === filterPred)
      .filter((p) => {
        if (filterCorrectness === 'ALL') return true
        const isCorrect = p.goldRelation === p.predRelation
        return filterCorrectness === 'CORRECT' ? isCorrect : !isCorrect
      })
  }, [pairs, filterGold, filterPred, filterCorrectness])

  const correctCount = filtered.filter((p) => p.goldRelation === p.predRelation).length
  const wrongCount = filtered.length - correctCount

  return (
    <div className="flex flex-col border border-border rounded-lg bg-white overflow-hidden">
      {/* Filters */}
      <div className="p-2 border-b border-border bg-muted/20 flex flex-wrap gap-3 items-center">
        <FilterSelect label="Gold" value={filterGold} onChange={setFilterGold} options={goldRelations} />
        <FilterSelect label="Pred" value={filterPred} onChange={setFilterPred} options={predRelations} />
        <FilterSelect label="Result" value={filterCorrectness} onChange={setFilterCorrectness} options={['CORRECT', 'WRONG']} />
        <span className="text-xs text-muted-foreground ml-auto">
          {filtered.length} pairs ({correctCount} <span className="text-green-600">correct</span>, {wrongCount} <span className="text-red-600">wrong</span>)
        </span>
      </div>

      {/* Table */}
      <div className="overflow-auto max-h-[450px]">
        <table className="w-full text-xs border-collapse">
          <thead className="sticky top-0 bg-white z-10">
            <tr className="border-b border-border">
              <th className="py-1.5 px-2 text-left font-medium">Source → Target</th>
              <th className="py-1.5 px-2 text-left font-medium">Gold</th>
              <th className="py-1.5 px-2 text-left font-medium">Predicted</th>
              <th className="py-1.5 px-2 text-right font-medium">Raw Conf</th>
              <th className="py-1.5 px-2 text-right font-medium">Cal Conf</th>
              <th className="py-1.5 px-2 text-center font-medium w-8" />
            </tr>
          </thead>
          <tbody>
            {filtered.map((pair, i) => {
              const isCorrect = pair.goldRelation === pair.predRelation
              const isSelected =
                selectedPair?.entity1?.id === pair.entity1?.id &&
                selectedPair?.entity2?.id === pair.entity2?.id
              return (
                <tr
                  key={pair.id ?? i}
                  onClick={() => onPairClick?.(pair)}
                  className={cn(
                    'border-b border-border/50 cursor-pointer hover:bg-primary/5',
                    i % 2 === 0 ? 'bg-white' : 'bg-muted/20',
                    isSelected && 'bg-primary/10',
                  )}
                >
                  <td className="py-1 px-2 max-w-[200px] truncate">
                    <span className="font-medium">{pair.entity1?.text}</span>
                    <span className="text-muted-foreground mx-1">→</span>
                    <span className="font-medium">{pair.entity2?.text}</span>
                  </td>
                  <td className="py-1 px-2 font-mono">{pair.goldRelation}</td>
                  <td className={cn('py-1 px-2 font-mono font-semibold', isCorrect ? 'text-green-600' : 'text-red-600')}>
                    {pair.predRelation}
                  </td>
                  <td className="py-1 px-2 text-right font-mono tabular-nums">
                    {pair.confidenceScore != null ? (pair.confidenceScore > 1 ? pair.confidenceScore.toFixed(0) : fmtPct(pair.confidenceScore)) : '—'}
                  </td>
                  <td className="py-1 px-2 text-right font-mono tabular-nums">
                    {pair.calibratedConfidenceScore != null ? fmtPct(pair.calibratedConfidenceScore) : '—'}
                  </td>
                  <td className="py-1 px-2 text-center">
                    {pair.explanation && (
                      <button
                        onClick={(e) => { e.stopPropagation(); setExplanationModal(pair.explanation) }}
                        className="text-muted-foreground hover:text-foreground"
                        title="Show explanation"
                      >
                        💬
                      </button>
                    )}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>

      {/* Explanation modal */}
      {explanationModal && (
        <div className="fixed inset-0 z-50 bg-black/40 flex items-center justify-center p-4" onClick={() => setExplanationModal(null)}>
          <div className="bg-white rounded-lg shadow-xl max-w-xl w-full max-h-[60vh] overflow-auto p-6" onClick={(e) => e.stopPropagation()}>
            <h3 className="font-semibold mb-3">LLM Explanation</h3>
            <p className="text-sm whitespace-pre-wrap">{explanationModal}</p>
            <button onClick={() => setExplanationModal(null)} className="mt-4 px-3 py-1.5 bg-primary text-primary-foreground rounded text-sm">
              Close
            </button>
          </div>
        </div>
      )}
    </div>
  )
}

// ─── DocumentDeepDive page ──────────────────────────────────────────────────

export default function DocumentDeepDive() {
  const { section, exp, docName } = useParams()
  const [searchParams] = useSearchParams()
  const navigate = useNavigate()
  const { variant } = useMetricsVariant()

  const detailFile = searchParams.get('detail')
  const { data, loading, error } = useRunDetails(detailFile)

  const [selectedPair, setSelectedPair] = useState(null)
  const [selectedEntityId, setSelectedEntityId] = useState(null)
  const [activeView, setActiveView] = useState('all_pairs')
  const [promptModal, setPromptModal] = useState(null)

  // Find the document in the detail data
  const doc = useMemo(() => {
    if (!data?.documents) return null
    return data.documents.find((d) => d.name === docName) ?? null
  }, [data, docName])

  const pairs = doc?.pairs ?? []

  // Extract unique entities from pairs
  const entities = useMemo(() => {
    const map = new Map()
    pairs.forEach((p) => {
      if (p.entity1) map.set(p.entity1.id, p.entity1)
      if (p.entity2) map.set(p.entity2.id, p.entity2)
    })
    return Array.from(map.values())
  }, [pairs])

  const availableViews = useMemo(() => {
    if (!doc) return VIEW_TABS
    return VIEW_TABS.filter((tab) => tab.id === 'all_pairs' || doc?.viewData?.[tab.id])
  }, [doc])

  const viewKey = useMemo(() => {
    if (!availableViews.length) return 'all_pairs'
    const hasActive = availableViews.some((tab) => tab.id === activeView)
    return hasActive ? activeView : availableViews[0].id
  }, [availableViews, activeView])

  const viewPairs = useMemo(() => {
    if (!pairs.length) return []
    if (viewKey === 'all_pairs') return pairs
    return pairs.filter((p) => p.sourceGroups?.includes(viewKey))
  }, [pairs, viewKey])

  const displayPairs = useMemo(() => {
    return viewPairs.map((pair) => {
      let effectivePred = pair.predRelation
      if (viewKey === 'direct_predictions' && pair.directRelation && pair.directRelation !== 'NONE') {
        effectivePred = pair.directRelation
      } else if (viewKey === 'corrected_tlinks' && pair.correctedRelation && pair.correctedRelation !== 'NONE') {
        effectivePred = pair.correctedRelation
      }
      return {
        ...pair,
        predRelation: effectivePred,
      }
    })
  }, [viewPairs, viewKey])

  // Metrics with variant applied
  const metricsSource = doc?.viewData?.[viewKey] ?? doc?.metrics
  const metrics = useMemo(() => {
    if (!metricsSource) return {}
    return getMetrics(metricsSource, variant)
  }, [metricsSource, variant])

  const promptExample = useMemo(() => {
    const responses = doc?.runData?.uniqueResponses
    if (!Array.isArray(responses) || responses.length === 0) return null
    return formatPromptExample(responses[0])
  }, [doc])

  // Per-class metrics and confusion matrix
  const confusionMatrix =
    doc?.viewData?.[viewKey]?.confusionMatrix ??
    doc?.confusionMatrix ??
    doc?.viewData?.all_pairs?.confusionMatrix ??
    null
  const relationLabels =
    doc?.viewData?.[viewKey]?.relationLabels ??
    doc?.relationLabels ??
    doc?.viewData?.all_pairs?.relationLabels ??
    null
  const perClassMetrics = metrics?.perClassMetrics ?? null

  // Run data
  const contradictions = doc?.runData?.contradictions ?? 0
  const iterations = doc?.runData?.iterations

  // Unknown stats
  const unknownCount = viewPairs.filter(
    (p) => p.goldRelation === 'UNKNOWN' || p.goldRelation === 'UNKNOWN_START_POINT',
  ).length
  const unknownPct = viewPairs.length > 0 ? (unknownCount / viewPairs.length) * 100 : 0

  // Navigation
  function goBack() {
    navigate(`/${section}/${exp}`)
  }

  function handlePairClick(pair) {
    setSelectedPair(pair)
    setSelectedEntityId(null)
  }

  function handleEntityClick(entityId) {
    setSelectedEntityId(entityId === selectedEntityId ? null : entityId)
    setSelectedPair(null)
  }

  function handleCellClick(e1Id, e2Id, pair) {
    if (pair) {
      setSelectedPair(pair)
    } else {
      setSelectedEntityId(e1Id)
    }
  }

  // ── Loading / error states ──
  if (loading) {
    return (
      <div className="flex items-center justify-center h-64">
        <div className="text-center">
          <div className="animate-spin w-8 h-8 border-2 border-primary border-t-transparent rounded-full mx-auto mb-3" />
          <p className="text-sm text-muted-foreground">Loading document details...</p>
        </div>
      </div>
    )
  }

  if (error) {
    return (
      <div className="flex items-center justify-center h-64">
        <div className="text-center">
          <p className="text-sm text-red-600 mb-2">Failed to load document details: {error}</p>
          <button onClick={goBack} className="px-4 py-2 bg-primary text-primary-foreground rounded-md text-sm">
            Back
          </button>
        </div>
      </div>
    )
  }

  if (!doc) {
    return (
      <div className="flex items-center justify-center h-64">
        <div className="text-center">
          <p className="text-muted-foreground mb-2">Document "{docName}" not found.</p>
          <button onClick={goBack} className="px-4 py-2 bg-primary text-primary-foreground rounded-md text-sm">
            Back
          </button>
        </div>
      </div>
    )
  }

  // ── Selected pair for highlighting ──
  const highlightPair = selectedPair ?? (selectedEntityId ? displayPairs.find((p) => p.entity1?.id === selectedEntityId || p.entity2?.id === selectedEntityId) : null)

  return (
    <div className="space-y-6">
      {/* ── Header ── */}
      <div className="flex items-center gap-3 border-b border-border pb-4">
        <button onClick={goBack} className="p-2 hover:bg-secondary rounded-full">
          <ArrowLeft className="w-5 h-5" />
        </button>
        <div className="flex-1">
          <h2 className="text-xl font-bold">{docName}</h2>
          <div className="flex gap-4 text-sm text-muted-foreground mt-1 flex-wrap">
            <span className="flex items-center gap-1">
              <Check className="w-3.5 h-3.5 text-green-500" /> Acc: {fmtPct(metrics.accuracy)}
            </span>
            <span className="flex items-center gap-1">F1 Mac: {fmtPct(metrics.f1Macro)}</span>
            <span className="flex items-center gap-1">F1 Mic: {fmtPct(metrics.f1Micro)}</span>
            <span className="flex items-center gap-1" title={`${unknownCount} / ${viewPairs.length} pairs`}>
              <HelpCircle className="w-3.5 h-3.5 text-orange-500" /> Unk: {unknownPct.toFixed(1)}%
            </span>
            {contradictions > 0 && (
              <span className="flex items-center gap-1">
                <AlertTriangle className="w-3.5 h-3.5 text-orange-500" /> Contra: {contradictions}
              </span>
            )}
            {iterations != null && (
              <span className="flex items-center gap-1">
                <RefreshCw className="w-3.5 h-3.5 text-gray-500" /> Iters: {iterations}
              </span>
            )}
          </div>
        </div>
        {promptExample && (
          <button
            onClick={() => setPromptModal(promptExample)}
            className="px-3 py-1.5 text-xs border border-border rounded-md bg-white text-muted-foreground hover:text-foreground"
            title="Show a full prompt example for this document"
          >
            Full prompt example
          </button>
        )}
      </div>

      {/* ── Row 1: Text + Pair table ── */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div>
          <h3 className="text-xs font-semibold uppercase text-muted-foreground mb-2">Document Text</h3>
          <HighlightedText
            textContent={doc.textContent}
            selectedPair={highlightPair}
          />
          <div className="mt-1.5 flex gap-3 text-[10px]">
            <span className="flex items-center gap-1"><span className="w-2.5 h-2.5 rounded bg-yellow-200 border border-yellow-400" /> Source</span>
            <span className="flex items-center gap-1"><span className="w-2.5 h-2.5 rounded bg-purple-200 border border-purple-400" /> Target</span>
          </div>
        </div>
        <div>
          <div className="flex items-center justify-between mb-2 gap-2 flex-wrap">
            <h3 className="text-xs font-semibold uppercase text-muted-foreground">
              Pair Predictions ({viewPairs.length} pairs)
            </h3>
            <div className="flex gap-1.5 flex-wrap">
              {availableViews.map((tab) => (
                <button
                  key={tab.id}
                  onClick={() => setActiveView(tab.id)}
                  className={cn(
                    'px-2.5 py-1 text-[10px] uppercase tracking-wide rounded border',
                    viewKey === tab.id
                      ? 'bg-primary text-primary-foreground border-primary'
                      : 'bg-white text-muted-foreground border-border hover:text-foreground',
                  )}
                >
                  {tab.label}
                </button>
              ))}
            </div>
          </div>
          <PairTable pairs={displayPairs} onPairClick={handlePairClick} selectedPair={selectedPair} />
        </div>
      </div>

      {/* ── Row 2: Relation matrix ── */}
      {entities.length > 0 && displayPairs.length > 0 && (
        <RelationMatrix
          entities={entities}
          pairs={displayPairs}
          selectedEntityId={selectedEntityId}
          selectedPairIds={selectedPair ? { source: selectedPair.entity1?.id, target: selectedPair.entity2?.id } : null}
          onEntityClick={handleEntityClick}
          onCellClick={handleCellClick}
        />
      )}

      {/* ── Row 3: Per-class metrics + Confusion matrix ── */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {perClassMetrics && (
          <SectionCard title="Per-Class Metrics">
            <PerClassMetricsTable metrics={perClassMetrics} />
          </SectionCard>
        )}
        {confusionMatrix && (
          <SectionCard title="Confusion Matrix">
            <ConfusionMatrix matrix={confusionMatrix} labels={relationLabels} />
          </SectionCard>
        )}
      </div>

      {promptModal && (
        <div
          className="fixed inset-0 z-50 bg-black/40 flex items-center justify-center p-4"
          onClick={() => setPromptModal(null)}
        >
          <div
            className="bg-white rounded-lg shadow-xl max-w-5xl w-full max-h-[80vh] overflow-hidden flex flex-col"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="p-4 border-b border-border flex items-center justify-between">
              <h3 className="font-semibold">Full prompt example</h3>
              <button
                onClick={() => setPromptModal(null)}
                className="text-sm text-muted-foreground hover:text-foreground"
              >
                Close
              </button>
            </div>
            <div className="p-4 overflow-auto bg-slate-950 text-slate-100 font-mono text-xs whitespace-pre-wrap">
              {promptModal}
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
