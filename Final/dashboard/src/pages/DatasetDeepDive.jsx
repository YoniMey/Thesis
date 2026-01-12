import React, { useState, useMemo } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { ArrowLeft, ChevronLeft, ChevronRight } from 'lucide-react';
import { cn } from '@/lib/utils';
import { useAppContext } from '../App';
import RelationMatrix from '../components/ui/RelationMatrix';

const ENTITY_COLORS = {
  EVENT: "bg-blue-100 border-blue-300 text-blue-800",
  TIMEX: "bg-green-100 border-green-300 text-green-800",
  TIMEX3: "bg-green-100 border-green-300 text-green-800"
};

// NT Type badge styles - bounded vs unbounded
const NT_TYPE_STYLES = {
  bounded: "bg-purple-100 text-purple-700 border-purple-300",
  unbounded: "bg-orange-100 text-orange-700 border-orange-300",
  unknown: "bg-gray-100 text-gray-500 border-gray-300"
};

/**
 * Parse NT type string to determine if bounded or unbounded
 * Bounded: [B], {B], [B}, {B}
 * Unbounded: [U], {U], [U}, {U}
 */
function parseNtType(ntType) {
  if (!ntType) return null;
  const upper = ntType.toUpperCase();
  if (upper.includes('B')) return 'bounded';
  if (upper.includes('U')) return 'unbounded';
  return 'unknown';
}

/**
 * NtTypeBadge - Visual indicator for bounded/unbounded events
 */
function NtTypeBadge({ ntType }) {
  const parsed = parseNtType(ntType);
  if (!parsed) return null;

  const label = parsed === 'bounded' ? 'B' : parsed === 'unbounded' ? 'U' : '?';
  const title = parsed === 'bounded' ? 'Bounded event' : parsed === 'unbounded' ? 'Unbounded event' : 'Unknown type';

  return (
    <span
      className={cn(
        "inline-flex items-center justify-center w-5 h-5 text-xs font-bold rounded border",
        NT_TYPE_STYLES[parsed]
      )}
      title={`${title} (${ntType})`}
    >
      {label}
    </span>
  );
}

/**
 * NtBranchBadge - Shows branch information when present
 */
function NtBranchBadge({ branch }) {
  if (!branch || branch.trim() === '') return null;

  return (
    <span
      className="inline-flex items-center px-1.5 py-0.5 text-xs font-mono bg-amber-50 text-amber-700 border border-amber-200 rounded"
      title={`Branch: ${branch}`}
    >
      ⑂ {branch}
    </span>
  );
}

export default function DatasetDeepDive() {
  const { docId } = useParams();
  const navigate = useNavigate();
  const { activeDataset, datasets } = useAppContext();

  const [selectedEntityId, setSelectedEntityId] = useState(null);
  const [markAllEvents, setMarkAllEvents] = useState(false);
  const [markAllTimexes, setMarkAllTimexes] = useState(false);

  const dataset = activeDataset || datasets?.[0];

  // Find document and get navigation
  const { doc, prevDoc, nextDoc } = useMemo(() => {
    if (!dataset?.documents) return { doc: null, prevDoc: null, nextDoc: null };

    const docs = dataset.documents;
    const currentIdx = docs.findIndex(d => (d.id || d.name) === docId);

    return {
      doc: docs[currentIdx] || null,
      prevDoc: currentIdx > 0 ? docs[currentIdx - 1] : null,
      nextDoc: currentIdx < docs.length - 1 ? docs[currentIdx + 1] : null
    };
  }, [dataset, docId]);

  if (!doc) {
    return (
      <div className="flex items-center justify-center h-64">
        <div className="text-center">
          <p className="text-lg text-muted-foreground">Document not found.</p>
          <button
            onClick={() => navigate('/data')}
            className="mt-4 px-4 py-2 bg-primary text-primary-foreground rounded-md"
          >
            Back to Data Overview
          </button>
        </div>
      </div>
    );
  }

  // Extract entities
  const entities = useMemo(() => {
    const events = doc.events || [];
    const timexes = doc.timexes || doc.timex3s || [];

    return [
      ...events.map(e => ({ ...e, entityType: 'EVENT' })),
      ...timexes.map(t => ({ ...t, entityType: 'TIMEX' }))
    ].sort((a, b) => (a.start || 0) - (b.start || 0));
  }, [doc]);

  const events = entities.filter(e => e.entityType === 'EVENT');
  const timexes = entities.filter(e => e.entityType === 'TIMEX');

  // Build pairs from tlinks for the matrix
  const pairs = useMemo(() => {
    if (!doc.tlinks) return [];

    return doc.tlinks.map((tlink, idx) => {
      const entity1 = entities.find(e => e.id === tlink.entity1Id || e.id === tlink.sourceId);
      const entity2 = entities.find(e => e.id === tlink.entity2Id || e.id === tlink.targetId);

      return {
        id: `tlink-${idx}`,
        entity1: entity1 || { id: tlink.entity1Id || tlink.sourceId, text: 'Unknown' },
        entity2: entity2 || { id: tlink.entity2Id || tlink.targetId, text: 'Unknown' },
        goldRelation: tlink.relationType || tlink.relation || 'UNKNOWN',
        predRelation: tlink.relationType || tlink.relation || 'UNKNOWN' // In data view, gold=pred
      };
    });
  }, [doc.tlinks, entities]);

  // Compute NT annotation statistics
  const ntStats = useMemo(() => {
    const bounded = events.filter(e => parseNtType(e.ntType) === 'bounded').length;
    const unbounded = events.filter(e => parseNtType(e.ntType) === 'unbounded').length;
    const withBranch = events.filter(e => e.ntBranch && e.ntBranch.trim() !== '').length;
    const withNtAnnotation = events.filter(e => e.ntType).length;
    return { bounded, unbounded, withBranch, withNtAnnotation };
  }, [events]);

  // Render document text with entity highlights
  const renderText = () => {
    if (!doc.text) return <div className="text-muted-foreground">No text content available.</div>;

    const text = doc.text;
    let segments = [];
    let lastIndex = 0;

    // Determine which entities to highlight
    const entitiesToHighlight = entities.filter(ent => {
      if (selectedEntityId === ent.id) return true;
      if (markAllEvents && ent.entityType === 'EVENT') return true;
      if (markAllTimexes && ent.entityType === 'TIMEX') return true;
      return false;
    }).sort((a, b) => (a.start || 0) - (b.start || 0));

    // Handle overlapping entities by filtering
    const nonOverlapping = [];
    let lastEnd = -1;
    entitiesToHighlight.forEach(ent => {
      if ((ent.start || 0) >= lastEnd) {
        nonOverlapping.push(ent);
        lastEnd = ent.end || ent.start || 0;
      }
    });

    nonOverlapping.forEach(ent => {
      const start = ent.start || 0;
      const end = ent.end || start;

      if (start > lastIndex) {
        segments.push(<span key={`text-${lastIndex}`}>{text.substring(lastIndex, start)}</span>);
      }

      const colorClass = ENTITY_COLORS[ent.entityType] || ENTITY_COLORS.EVENT;
      const isSelected = selectedEntityId === ent.id;

      segments.push(
        <span
          key={`ent-${ent.id}`}
          className={cn(
            "px-0.5 border rounded cursor-pointer transition-all",
            colorClass,
            isSelected && "ring-2 ring-primary"
          )}
          title={`${ent.entityType}: ${ent.text} (${ent.id})`}
          onClick={() => setSelectedEntityId(ent.id === selectedEntityId ? null : ent.id)}
        >
          {text.substring(start, end)}
        </span>
      );

      lastIndex = end;
    });

    if (lastIndex < text.length) {
      segments.push(<span key="text-end">{text.substring(lastIndex)}</span>);
    }

    return (
      <div className="whitespace-pre-wrap font-mono text-sm leading-relaxed p-4 bg-gray-50 rounded-md border border-border h-full overflow-auto">
        {segments.length > 0 ? segments : text}
      </div>
    );
  };

  return (
    <div className="h-full flex flex-col gap-4">
      {/* Header with Navigation */}
      <div className="flex items-center justify-between border-b border-border pb-4">
        <div className="flex items-center gap-4">
          <button onClick={() => navigate('/data')} className="p-2 hover:bg-secondary rounded-full">
            <ArrowLeft className="w-5 h-5" />
          </button>
          <div>
            <h2 className="text-xl font-bold">{doc.name}</h2>
            <div className="flex gap-4 text-sm text-muted-foreground mt-1">
              <span>Events: {events.length}</span>
              <span>Timexes: {timexes.length}</span>
              <span>TLinks: {doc.tlinks?.length || 0}</span>
            </div>
          </div>
        </div>

        {/* Document Navigation */}
        <div className="flex items-center gap-2">
          <button
            onClick={() => prevDoc && navigate(`/data/document/${prevDoc.id || prevDoc.name}`)}
            disabled={!prevDoc}
            className={cn(
              "p-2 rounded-md",
              prevDoc ? "hover:bg-secondary" : "opacity-50 cursor-not-allowed"
            )}
          >
            <ChevronLeft className="w-5 h-5" />
          </button>
          <button
            onClick={() => nextDoc && navigate(`/data/document/${nextDoc.id || nextDoc.name}`)}
            disabled={!nextDoc}
            className={cn(
              "p-2 rounded-md",
              nextDoc ? "hover:bg-secondary" : "opacity-50 cursor-not-allowed"
            )}
          >
            <ChevronRight className="w-5 h-5" />
          </button>
        </div>
      </div>

      {/* Controls */}
      <div className="flex items-center justify-between text-sm">
        <div className="flex items-center gap-4">
          <label className="flex items-center gap-2 cursor-pointer">
            <input
              type="checkbox"
              checked={markAllEvents}
              onChange={(e) => setMarkAllEvents(e.target.checked)}
            />
            Mark All Events
          </label>
          <label className="flex items-center gap-2 cursor-pointer">
            <input
              type="checkbox"
              checked={markAllTimexes}
              onChange={(e) => setMarkAllTimexes(e.target.checked)}
            />
            Mark All Timexes
          </label>
          {selectedEntityId && (
            <button
              onClick={() => setSelectedEntityId(null)}
              className="text-xs text-muted-foreground hover:text-foreground"
            >
              Clear Selection
            </button>
          )}
        </div>

        {/* NT Legend */}
        <div className="flex items-center gap-3 text-xs text-muted-foreground">
          <span className="font-medium">NT:</span>
          <span className="flex items-center gap-1">
            <span className={cn("inline-flex items-center justify-center w-5 h-5 font-bold rounded border", NT_TYPE_STYLES.bounded)}>B</span>
            Bounded
          </span>
          <span className="flex items-center gap-1">
            <span className={cn("inline-flex items-center justify-center w-5 h-5 font-bold rounded border", NT_TYPE_STYLES.unbounded)}>U</span>
            Unbounded
          </span>
          <span className="flex items-center gap-1">
            <span className="inline-flex items-center px-1.5 py-0.5 font-mono bg-amber-50 text-amber-700 border border-amber-200 rounded">⑂</span>
            Branch
          </span>
        </div>
      </div>

      {/* Main Content */}
      <div className="flex-1 min-h-0 overflow-y-auto">
        <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
          {/* Left: Document Text */}
          <div className="xl:col-span-1 flex flex-col min-h-[400px]">
            <h3 className="text-sm font-semibold mb-2 uppercase text-muted-foreground">Document Text</h3>
            <div className="flex-1 overflow-auto">
              {renderText()}
            </div>
          </div>

          {/* Center: Entity Lists */}
          <div className="xl:col-span-1 space-y-4">
            {/* Events */}
            <div className="bg-white rounded-lg border border-border overflow-hidden">
              <div className="p-2 border-b border-border bg-secondary/20 font-medium text-sm">
                Events ({events.length})
              </div>
              <div className="max-h-48 overflow-y-auto">
                {events.map(event => (
                  <div
                    key={event.id}
                    className={cn(
                      "p-2 border-b last:border-0 cursor-pointer hover:bg-muted/50 text-sm",
                      selectedEntityId === event.id && "bg-blue-50"
                    )}
                    onClick={() => setSelectedEntityId(event.id === selectedEntityId ? null : event.id)}
                  >
                    <div className="flex items-center gap-2">
                      <NtTypeBadge ntType={event.ntType} />
                      <span className="font-medium">{event.text}</span>
                      <NtBranchBadge branch={event.ntBranch} />
                    </div>
                    <div className="text-xs text-muted-foreground mt-0.5 ml-7">
                      {event.tense && `Tense: ${event.tense}`}
                      {event.aspect && ` | Aspect: ${event.aspect}`}
                      {event.ntTime && ` | NT Time: ${event.ntTime}`}
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* Timexes */}
            <div className="bg-white rounded-lg border border-border overflow-hidden">
              <div className="p-2 border-b border-border bg-secondary/20 font-medium text-sm">
                Timexes ({timexes.length})
              </div>
              <div className="max-h-48 overflow-y-auto">
                {timexes.map(timex => (
                  <div
                    key={timex.id}
                    className={cn(
                      "p-2 border-b last:border-0 cursor-pointer hover:bg-muted/50 text-sm",
                      selectedEntityId === timex.id && "bg-blue-50"
                    )}
                    onClick={() => setSelectedEntityId(timex.id === selectedEntityId ? null : timex.id)}
                  >
                    <div className="flex items-center gap-2">
                      {timex.ntType && <NtTypeBadge ntType={timex.ntType} />}
                      <span className="font-medium">{timex.text}</span>
                      <NtBranchBadge branch={timex.ntBranch} />
                    </div>
                    <div className="text-xs text-muted-foreground mt-0.5">
                      {timex.type && `Type: ${timex.type}`}
                      {timex.value && ` | Value: ${timex.value}`}
                      {timex.ntTime && ` | NT Time: ${timex.ntTime}`}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Right: Relation Matrix */}
          <div className="xl:col-span-1">
            <RelationMatrix
              entities={entities}
              pairs={pairs}
              selectedEntityId={selectedEntityId}
              onEntityClick={(id) => setSelectedEntityId(id === selectedEntityId ? null : id)}
              onCellClick={(e1, e2) => setSelectedEntityId(e1)}
              showUnknownOnly={false}
            />
          </div>
        </div>

        {/* Document Statistics */}
        <div className="mt-6 border-t pt-6">
          <h3 className="text-lg font-bold mb-4">Document Statistics</h3>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <div className="bg-white p-4 rounded-lg border border-border">
              <div className="text-sm text-muted-foreground">Word Count</div>
              <div className="text-2xl font-bold">{doc.text?.split(/\s+/).length || 0}</div>
            </div>
            <div className="bg-white p-4 rounded-lg border border-border">
              <div className="text-sm text-muted-foreground">Events</div>
              <div className="text-2xl font-bold">{events.length}</div>
            </div>
            <div className="bg-white p-4 rounded-lg border border-border">
              <div className="text-sm text-muted-foreground">Timexes</div>
              <div className="text-2xl font-bold">{timexes.length}</div>
            </div>
            <div className="bg-white p-4 rounded-lg border border-border">
              <div className="text-sm text-muted-foreground">TLinks</div>
              <div className="text-2xl font-bold">{doc.tlinks?.length || 0}</div>
            </div>
          </div>

          {/* NT Statistics - only show if document has NT annotations */}
          {ntStats.withNtAnnotation > 0 && (
            <div className="mt-4">
              <h4 className="text-sm font-semibold mb-2 text-muted-foreground">NarrativeTime Annotations</h4>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                <div className="bg-purple-50 p-4 rounded-lg border border-purple-200">
                  <div className="text-sm text-purple-600">Bounded Events</div>
                  <div className="text-2xl font-bold text-purple-700">{ntStats.bounded}</div>
                </div>
                <div className="bg-orange-50 p-4 rounded-lg border border-orange-200">
                  <div className="text-sm text-orange-600">Unbounded Events</div>
                  <div className="text-2xl font-bold text-orange-700">{ntStats.unbounded}</div>
                </div>
                <div className="bg-amber-50 p-4 rounded-lg border border-amber-200">
                  <div className="text-sm text-amber-600">With Branch</div>
                  <div className="text-2xl font-bold text-amber-700">{ntStats.withBranch}</div>
                </div>
                <div className="bg-gray-50 p-4 rounded-lg border border-gray-200">
                  <div className="text-sm text-gray-600">NT Coverage</div>
                  <div className="text-2xl font-bold text-gray-700">
                    {events.length > 0 ? Math.round((ntStats.withNtAnnotation / events.length) * 100) : 0}%
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
