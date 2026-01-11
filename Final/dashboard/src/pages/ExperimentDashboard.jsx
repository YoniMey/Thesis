import React, { useMemo } from 'react';
import { useParams } from 'react-router-dom';
import { Clock, FileText, Zap, Hash, Target, TrendingUp, Users, CheckCircle, XCircle } from 'lucide-react';
import { useAppContext } from '../App';
import { getMetrics } from '@/lib/metrics';
import KpiCard from '../components/ui/KpiCard';
import ConfusionMatrix from '../components/ui/ConfusionMatrix';
import PerClassMetricsTable from '../components/ui/PerClassMetricsTable';
import DocumentList from '../components/ui/DocumentList';
import ConfidenceChart from '../components/charts/ConfidenceChart';
import DocumentPerformanceChart from '../components/charts/DocumentPerformanceChart';
import IsolatedConfidenceChart from '../components/charts/IsolatedConfidenceChart';

export default function ExperimentDashboard() {
  const { mode } = useParams();
  const {
    activeExperiment,
    metricsVariant,
    dataSourceFilter,
    experimentsByMode
  } = useAppContext();

  // Get the experiment matching current mode
  const modeExperiments = useMemo(() => {
    if (mode === 'closure') return experimentsByMode.closure || [];
    if (mode === 'pairs') return experimentsByMode.pairs || [];
    if (mode === 'isolated') return experimentsByMode.isolated || [];
    return [];
  }, [mode, experimentsByMode]);

  // Use activeExperiment if it matches the mode, otherwise use first of mode
  const experiment = useMemo(() => {
    if (activeExperiment && modeExperiments.some(e => e.id === activeExperiment.id)) {
      return activeExperiment;
    }
    return modeExperiments[0] || null;
  }, [activeExperiment, modeExperiments]);

  // Check if this is isolated mode
  const isIsolatedMode = mode === 'isolated';

  // Handle different document structures:
  // - closure/pairs: documents is an array
  // - isolated (new format): documents is an array with entity_predictions
  const documents = useMemo(() => {
    if (!experiment) return [];

    if (Array.isArray(experiment.documents)) {
      return experiment.documents;
    }
    if (Array.isArray(experiment.docs)) {
      return experiment.docs;
    }
    return [];
  }, [experiment]);

  // For isolated mode, collect all entity predictions across documents
  const allEntityPredictions = useMemo(() => {
    if (!isIsolatedMode || !documents.length) return [];

    return documents.flatMap(doc => {
      const predictions = doc.entity_predictions || {};
      return Object.entries(predictions).map(([entityId, pred]) => ({
        ...pred,
        docName: doc.name,
        docId: doc.id
      }));
    });
  }, [isIsolatedMode, documents]);

  // Collect all pairs from documents (HOOK - must come before any conditional returns)
  const allPairs = useMemo(() => {
    if (!documents || !Array.isArray(documents)) return [];
    return documents.flatMap(doc => {
      const pairs = doc?.pairs || [];
      // Filter pairs based on data source
      if (dataSourceFilter === 'all_pairs') return pairs;
      return pairs.filter(p => p.sourceGroups?.includes(dataSourceFilter));
    });
  }, [documents, dataSourceFilter]);

  // NOW safe to check for experiment and return early - all hooks have been called
  if (!experiment) {
    return (
      <div className="flex items-center justify-center h-64">
        <div className="text-center">
          <p className="text-lg text-muted-foreground">No experiments found for this mode.</p>
          <p className="text-sm text-muted-foreground mt-2">Please run the sync script to load experiment data.</p>
        </div>
      </div>
    );
  }

  const globalMetrics = experiment.globalMetrics || experiment.overall_metrics || {};

  // Get metrics based on data source filter
  const getFilteredMetrics = () => {
    // If we have view-level data in globalMetrics, use it based on filter
    if (globalMetrics.views && globalMetrics.views[dataSourceFilter]) {
      return getMetrics(globalMetrics.views[dataSourceFilter], metricsVariant);
    }
    // Fallback to global metrics
    return getMetrics(globalMetrics, metricsVariant);
  };

  const activeMetrics = getFilteredMetrics();

  // Calculate totals (handle different data structures)
  const totalTime = globalMetrics.totalTime || globalMetrics.total_time || 0;
  const totalLLMCalls = globalMetrics.totalLLMCalls || globalMetrics.total_llm_calls || 0;
  const totalTokensIn = globalMetrics.totalTokensIn || globalMetrics.total_tokens_in || 0;
  const totalTokensOut = globalMetrics.totalTokensOut || globalMetrics.total_tokens_out || 0;
  const totalDocs = globalMetrics.totalDocs || documents.length || 0;

  // Get labels for confusion matrix (check inside variants first, then top level)
  const labels = activeMetrics.relationLabels ||
    globalMetrics.variants?.[metricsVariant]?.relationLabels ||
    globalMetrics.relationLabels ||
    ["BEFORE", "AFTER", "SIMULTANEOUS", "INCLUDES", "IS_INCLUDED", "VAGUE"];

  // Render isolated mode dashboard
  if (isIsolatedMode) {
    const isolatedMetrics = globalMetrics;
    const totalEntities = isolatedMetrics.totalEntities || allEntityPredictions.length;
    const isolationRateGT = isolatedMetrics.isolationRateGT || 0;
    const isolationRatePred = isolatedMetrics.isolationRatePred || 0;

    return (
      <div className="space-y-6 animate-fade-in">
        {/* Section 4.1: Metadata Stats for Isolated */}
        <section>
          <h2 className="text-lg font-semibold mb-4 text-muted-foreground">Isolation Experiment Metadata</h2>
          <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-6 gap-4">
            <KpiCard
              label="Documents"
              value={totalDocs}
              icon={FileText}
            />
            <KpiCard
              label="Total Entities"
              value={totalEntities}
              icon={Users}
            />
            <KpiCard
              label="Total Time"
              value={totalTime ? `${(totalTime / 60).toFixed(1)}m` : 'N/A'}
              icon={Clock}
            />
            <KpiCard
              label="LLM Calls"
              value={totalLLMCalls || 'N/A'}
              icon={Zap}
            />
            <KpiCard
              label="GT Isolation Rate"
              value={`${(isolationRateGT * 100).toFixed(1)}%`}
              icon={Target}
            />
            <KpiCard
              label="Pred Isolation Rate"
              value={`${(isolationRatePred * 100).toFixed(1)}%`}
              icon={Target}
            />
          </div>
        </section>

        {/* Section 4.1: Global Performance Metrics for Binary Classification */}
        <section>
          <h2 className="text-lg font-semibold mb-4 text-muted-foreground">Global Performance (Binary Classification)</h2>
          <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-8 gap-4">
            <KpiCard
              label="Accuracy"
              value={`${((isolatedMetrics.accuracy || 0) * 100).toFixed(1)}%`}
              icon={Target}
            />
            <KpiCard
              label="Precision"
              value={`${((isolatedMetrics.precision || 0) * 100).toFixed(1)}%`}
            />
            <KpiCard
              label="Recall"
              value={`${((isolatedMetrics.recall || 0) * 100).toFixed(1)}%`}
            />
            <KpiCard
              label="F1 Score"
              value={`${((isolatedMetrics.f1 || 0) * 100).toFixed(1)}%`}
              icon={TrendingUp}
            />
            <KpiCard
              label="True Positives"
              value={isolatedMetrics.tp || 0}
              icon={CheckCircle}
            />
            <KpiCard
              label="False Positives"
              value={isolatedMetrics.fp || 0}
              icon={XCircle}
            />
            <KpiCard
              label="True Negatives"
              value={isolatedMetrics.tn || 0}
              icon={CheckCircle}
            />
            <KpiCard
              label="False Negatives"
              value={isolatedMetrics.fn || 0}
              icon={XCircle}
            />
          </div>
        </section>

        {/* Document Performance Chart for Isolated */}
        <section>
          <DocumentPerformanceChart
            documents={documents}
            metricsVariant={metricsVariant}
            isIsolated={true}
          />
        </section>

        {/* Confusion Matrix for Isolated (2x2) */}
        <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <ConfusionMatrix
            matrix={isolatedMetrics.confusionMatrix}
            labels={['Isolated', 'Not Isolated']}
            title="Isolation Confusion Matrix"
          />
          <IsolatedConfidenceChart
            entities={allEntityPredictions}
            title="Confidence Distribution by Status"
          />
        </section>

        {/* Confidence Analysis for Isolated */}
        <section>
          <div className="bg-card rounded-lg shadow p-4">
            <h3 className="text-sm font-medium text-muted-foreground mb-4">Average Confidence by Outcome</h3>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
              <div className="text-center p-4 bg-green-500/10 rounded-lg">
                <div className="text-2xl font-bold text-green-600">
                  {((isolatedMetrics.avgConfidenceTP || 0) * 100).toFixed(1)}%
                </div>
                <div className="text-sm text-muted-foreground">True Positives</div>
              </div>
              <div className="text-center p-4 bg-blue-500/10 rounded-lg">
                <div className="text-2xl font-bold text-blue-600">
                  {((isolatedMetrics.avgConfidenceTN || 0) * 100).toFixed(1)}%
                </div>
                <div className="text-sm text-muted-foreground">True Negatives</div>
              </div>
              <div className="text-center p-4 bg-orange-500/10 rounded-lg">
                <div className="text-2xl font-bold text-orange-600">
                  {((isolatedMetrics.avgConfidenceFP || 0) * 100).toFixed(1)}%
                </div>
                <div className="text-sm text-muted-foreground">False Positives</div>
              </div>
              <div className="text-center p-4 bg-red-500/10 rounded-lg">
                <div className="text-2xl font-bold text-red-600">
                  {((isolatedMetrics.avgConfidenceFN || 0) * 100).toFixed(1)}%
                </div>
                <div className="text-sm text-muted-foreground">False Negatives</div>
              </div>
            </div>
          </div>
        </section>

        {/* Document List for Isolated */}
        <section>
          <DocumentList
            documents={documents}
            metricsVariant={metricsVariant}
            mode={mode}
            basePath={`/experiments/${mode}`}
            isIsolated={true}
          />
        </section>
      </div>
    );
  }

  // Standard closure/pairs mode rendering
  return (
    <div className="space-y-6 animate-fade-in">
      {/* Section 3.1: Metadata Stats */}
      <section>
        <h2 className="text-lg font-semibold mb-4 text-muted-foreground">Experiment Metadata</h2>
        <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-6 gap-4">
          <KpiCard
            label="Documents"
            value={totalDocs}
            icon={FileText}
          />
          <KpiCard
            label="Total Time"
            value={totalTime ? `${(totalTime / 60).toFixed(1)}m` : 'N/A'}
            icon={Clock}
          />
          <KpiCard
            label="LLM Calls"
            value={totalLLMCalls || 'N/A'}
            icon={Zap}
          />
          <KpiCard
            label="Tokens In"
            value={totalTokensIn ? totalTokensIn.toLocaleString() : 'N/A'}
            icon={Hash}
          />
          <KpiCard
            label="Tokens Out"
            value={totalTokensOut ? totalTokensOut.toLocaleString() : 'N/A'}
            icon={Hash}
          />
          <KpiCard
            label="Total Pairs"
            value={globalMetrics.totalPairs || allPairs.length}
            icon={Target}
          />
        </div>
      </section>

      {/* Section 3.2: Global Performance Metrics */}
      <section>
        <h2 className="text-lg font-semibold mb-4 text-muted-foreground">Global Performance</h2>
        <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-7 gap-4">
          <KpiCard
            label="Accuracy"
            value={`${((activeMetrics.accuracy || 0) * 100).toFixed(1)}%`}
            icon={Target}
          />
          <KpiCard
            label="Precision Macro"
            value={`${((activeMetrics.precisionMacro || 0) * 100).toFixed(1)}%`}
          />
          <KpiCard
            label="Precision Micro"
            value={`${((activeMetrics.precisionMicro || 0) * 100).toFixed(1)}%`}
          />
          <KpiCard
            label="Recall Macro"
            value={`${((activeMetrics.recallMacro || 0) * 100).toFixed(1)}%`}
          />
          <KpiCard
            label="Recall Micro"
            value={`${((activeMetrics.recallMicro || 0) * 100).toFixed(1)}%`}
          />
          <KpiCard
            label="F1 Macro"
            value={`${((activeMetrics.f1Macro || 0) * 100).toFixed(1)}%`}
            icon={TrendingUp}
          />
          <KpiCard
            label="F1 Micro"
            value={`${((activeMetrics.f1Micro || 0) * 100).toFixed(1)}%`}
          />
        </div>
      </section>

      {/* Section 3.3: Document Performance Chart */}
      <section>
        <DocumentPerformanceChart
          documents={documents}
          metricsVariant={metricsVariant}
        />
      </section>

      {/* Section 3.4 & 3.2 continued: Per-Class Metrics and Confusion Matrix */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <PerClassMetricsTable
          perClassMetrics={activeMetrics.perClassMetrics}
          title="Per-Class Metrics"
        />
        <ConfusionMatrix
          matrix={activeMetrics.confusionMatrix}
          labels={labels}
          title="Aggregate Confusion Matrix"
        />
      </section>

      {/* Section 3.5: Confidence Analysis */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <ConfidenceChart
          pairs={allPairs}
          title="Raw Confidence vs Outcomes"
          scoreKey="confidenceScore"
        />
        <ConfidenceChart
          pairs={allPairs}
          title="Calibrated Confidence vs Outcomes"
          scoreKey="calibratedConfidenceScore"
        />
      </section>

      {/* Section 3.6: Document Analysis */}
      <section>
        <DocumentList
          documents={documents}
          metricsVariant={metricsVariant}
          mode={mode}
          basePath={`/experiments/${mode}`}
        />
      </section>
    </div>
  );
}
