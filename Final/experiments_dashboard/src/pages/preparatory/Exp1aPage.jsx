import { useState, useMemo } from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Cell,
} from 'recharts';
import { exp1aData } from '@/data/experimentsData';
import DataUnavailableNotice from '@/components/ui/DataUnavailableNotice';
import KpiCard from '@/components/ui/KpiCard';
import ScatterPlot from '@/components/charts/ScatterPlot';
import { cn } from '@/lib/utils';
import {
  FlaskConical,
  CheckCircle2,
  XCircle,
  BarChart2,
  TrendingUp,
  Filter,
  Table2,
} from 'lucide-react';

// ─── helpers ────────────────────────────────────────────────────────────────

const fmt4 = (v) =>
  typeof v === 'number' ? v.toFixed(4) : String(v ?? '—');
const fmtPct = (v) =>
  typeof v === 'number' ? `${(v * 100).toFixed(2)} %` : '—';
const fmtE = (v) =>
  typeof v === 'number' && v < 0.001 ? v.toExponential(2) : fmt4(v);

// ─── sub-components ─────────────────────────────────────────────────────────

function TabButton({ label, active, onClick }) {
  return (
    <button
      onClick={onClick}
      className={cn(
        'px-4 py-2 text-sm font-medium rounded-md transition-colors',
        active
          ? 'bg-blue-600 text-white shadow-sm'
          : 'text-slate-600 hover:bg-slate-100',
      )}
    >
      {label}
    </button>
  );
}

function SectionCard({ title, children, className }) {
  return (
    <div
      className={cn(
        'bg-white rounded-lg border border-slate-200 shadow-sm p-5',
        className,
      )}
    >
      {title && (
        <h3 className="text-sm font-semibold text-slate-700 mb-4">{title}</h3>
      )}
      {children}
    </div>
  );
}

function PassBadge({ pass }) {
  return pass ? (
    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-xs font-medium bg-emerald-50 text-emerald-700 border border-emerald-200">
      <CheckCircle2 size={11} />
      Pass
    </span>
  ) : (
    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-xs font-medium bg-red-50 text-red-600 border border-red-200">
      <XCircle size={11} />
      Fail
    </span>
  );
}

// ─── tabs ───────────────────────────────────────────────────────────────────

function OverviewTab({ data }) {
  const { features, testResults } = data;
  const passing = useMemo(
    () => features.filter((f) => f.passedBonferroni).length,
    [features],
  );
  const selected = useMemo(
    () => features.filter((f) => f.selected).length,
    [features],
  );

  return (
    <div className="space-y-5">
      {/* Goal */}
      <SectionCard title="Goal & Hypothesis">
        <p className="text-sm text-slate-600 leading-relaxed">
          Train a lightweight regression model that predicts <strong>per-pair
          labelling difficulty</strong> from linguistic and structural features.
          The difficulty score (0 = easy, 1 = hard) is defined as{' '}
          <code className="bg-slate-100 px-1 rounded text-xs">
            1 − (correct_count / 6)
          </code>{' '}
          where <em>correct_count</em> is the number of model runs (3 models × 2
          runs each) that predicted the gold label for that pair.
        </p>
        <p className="mt-3 text-sm text-slate-600 leading-relaxed">
          <strong>Hypothesis:</strong> structural signals such as sentence
          distance, tense/aspect agreement, and shared syntactic arguments
          reliably predict whether a pair will be mis-labelled, enabling smarter
          batch ordering downstream.
        </p>
      </SectionCard>

      {/* Inputs */}
      <SectionCard title="Experimental Setup">
        <dl className="grid grid-cols-1 sm:grid-cols-2 gap-y-2 gap-x-8 text-sm">
          {[
            ['Training data', 'Val split — first 7 documents'],
            ['Ensemble', '3 models × 2 independent runs = 6 judgements per pair'],
            ['Feature pool', '~107 candidate features (lexical, syntactic, structural)'],
            ['Feature selection', 'Spearman screening + Bonferroni correction → Mutual Information ranking'],
            ['Regression model', 'Gradient-boosted regressor (GBR) with 5-fold CV'],
            ['Evaluation split', 'Held-out test docs (not used during feature selection)'],
          ].map(([k, v]) => (
            <div key={k} className="flex flex-col">
              <dt className="font-medium text-slate-700">{k}</dt>
              <dd className="text-slate-500">{v}</dd>
            </div>
          ))}
        </dl>
      </SectionCard>

      {/* KPIs */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
        <KpiCard
          label="Candidate Features"
          value="107"
          icon={Filter}
          tooltip="Total features extracted from the pair corpus before screening"
        />
        <KpiCard
          label="Passed Bonferroni"
          value={String(passing)}
          icon={CheckCircle2}
          tooltip="Features whose Spearman p-value survived Bonferroni correction (α=0.05)"
        />
        <KpiCard
          label="Selected Features"
          value={String(selected)}
          icon={BarChart2}
          tooltip="Final features selected after MI-score threshold filtering"
        />
        <KpiCard
          label="Test R²"
          value={testResults.r2.toFixed(2)}
          icon={TrendingUp}
          tooltip="Coefficient of determination on the held-out test split"
        />
      </div>
    </div>
  );
}

function FeatureScreeningTab({ data }) {
  const { features } = data;

  const [spearmanSortKey, setSpearmanSortKey] = useState('spearmanRho');
  const [spearmanSortDir, setSpearmanSortDir] = useState('desc');

  const passedFeatures = useMemo(
    () => features.filter((f) => f.passedBonferroni),
    [features],
  );

  const sortedAll = useMemo(() => {
    return [...features].sort((a, b) => {
      const dir = spearmanSortDir === 'asc' ? 1 : -1;
      return (a[spearmanSortKey] - b[spearmanSortKey]) * dir;
    });
  }, [features, spearmanSortKey, spearmanSortDir]);

  const miChartData = useMemo(
    () =>
      [...passedFeatures]
        .sort((a, b) => b.miScore - a.miScore)
        .map((f) => ({ name: f.name, miScore: f.miScore, selected: f.selected })),
    [passedFeatures],
  );

  function toggleSort(key) {
    if (spearmanSortKey === key) {
      setSpearmanSortDir((d) => (d === 'asc' ? 'desc' : 'asc'));
    } else {
      setSpearmanSortKey(key);
      setSpearmanSortDir('desc');
    }
  }

  function SortIndicator({ col }) {
    if (spearmanSortKey !== col) return <span className="text-slate-300 ml-1">↕</span>;
    return (
      <span className="text-blue-500 ml-1">
        {spearmanSortDir === 'asc' ? '↑' : '↓'}
      </span>
    );
  }

  const thClass =
    'px-3 py-2 text-left text-xs font-semibold text-slate-500 uppercase tracking-wide cursor-pointer select-none whitespace-nowrap hover:text-slate-700';
  const tdClass = 'px-3 py-2 text-sm text-slate-700';

  return (
    <div className="space-y-6">
      {/* Spearman + Bonferroni table */}
      <SectionCard title="Spearman Correlation + Bonferroni Screening (all features)">
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-slate-200">
                <th
                  className={thClass}
                  onClick={() => toggleSort('name')}
                >
                  Feature Name <SortIndicator col="name" />
                </th>
                <th
                  className={thClass}
                  onClick={() => toggleSort('spearmanRho')}
                >
                  Spearman ρ <SortIndicator col="spearmanRho" />
                </th>
                <th
                  className={thClass}
                  onClick={() => toggleSort('pValue')}
                >
                  p-value <SortIndicator col="pValue" />
                </th>
                <th className={thClass}>Bonferroni Threshold</th>
                <th className={thClass}>Result</th>
              </tr>
            </thead>
            <tbody>
              {sortedAll.map((f, i) => (
                <tr
                  key={f.name}
                  className={cn(
                    i % 2 === 0 ? 'bg-white' : 'bg-slate-50',
                    f.passedBonferroni ? '' : 'opacity-60',
                  )}
                >
                  <td className={cn(tdClass, 'font-mono text-xs')}>{f.name}</td>
                  <td className={cn(tdClass, 'tabular-nums')}>
                    {fmt4(f.spearmanRho)}
                  </td>
                  <td className={cn(tdClass, 'tabular-nums')}>{fmtE(f.pValue)}</td>
                  <td className={cn(tdClass, 'tabular-nums')}>
                    {fmtE(f.bonferroniThreshold)}
                  </td>
                  <td className={tdClass}>
                    <PassBadge pass={f.passedBonferroni} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SectionCard>

      {/* MI table (passed features only) */}
      <SectionCard title="Mutual Information Ranking (Bonferroni-passing features)">
        <div className="overflow-x-auto mb-6">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-slate-200">
                <th className={thClass}>Feature Name</th>
                <th className={thClass}>MI Score</th>
                <th className={thClass}>MI Rank</th>
                <th className={thClass}>Selected</th>
              </tr>
            </thead>
            <tbody>
              {[...passedFeatures]
                .sort((a, b) => a.miRank - b.miRank)
                .map((f, i) => (
                  <tr
                    key={f.name}
                    className={cn(
                      i % 2 === 0 ? 'bg-white' : 'bg-slate-50',
                      f.selected ? 'ring-inset' : '',
                    )}
                  >
                    <td
                      className={cn(
                        tdClass,
                        'font-mono text-xs',
                        f.selected && 'font-semibold text-blue-700',
                      )}
                    >
                      {f.name}
                    </td>
                    <td className={cn(tdClass, 'tabular-nums')}>
                      {fmt4(f.miScore)}
                    </td>
                    <td className={cn(tdClass, 'tabular-nums')}>{f.miRank}</td>
                    <td className={tdClass}>
                      {f.selected ? (
                        <span className="inline-flex items-center gap-1 text-xs font-medium text-blue-700">
                          <CheckCircle2 size={12} /> Yes
                        </span>
                      ) : (
                        <span className="text-xs text-slate-400">—</span>
                      )}
                    </td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>

        {/* MI bar chart */}
        <p className="text-xs text-slate-500 mb-3">
          MI score for each Bonferroni-passing feature — blue bars are selected
          in the final model.
        </p>
        <ResponsiveContainer width="100%" height={260}>
          <BarChart
            data={miChartData}
            margin={{ top: 4, right: 16, left: 0, bottom: 80 }}
          >
            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
            <XAxis
              dataKey="name"
              tick={{ fontSize: 10, fill: '#64748b' }}
              angle={-45}
              textAnchor="end"
              interval={0}
            />
            <YAxis tick={{ fontSize: 11, fill: '#64748b' }} width={46} />
            <Tooltip
              formatter={(v) => [v.toFixed(4), 'MI Score']}
              contentStyle={{ fontSize: 12 }}
            />
            <Bar dataKey="miScore" radius={[3, 3, 0, 0]}>
              {miChartData.map((entry) => (
                <Cell
                  key={entry.name}
                  fill={entry.selected ? '#2563eb' : '#94a3b8'}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </SectionCard>
    </div>
  );
}

function TestResultsTab({ data }) {
  const { testResults } = data;

  const scatterData = useMemo(
    () =>
      testResults.predictedVsActual.map((pt) => ({
        x: pt.actual,
        y: pt.predicted,
      })),
    [testResults],
  );

  return (
    <div className="space-y-5">
      {/* KPIs */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
        <KpiCard
          label="MAE"
          value={testResults.mae.toFixed(3)}
          tooltip="Mean Absolute Error on held-out test pairs"
        />
        <KpiCard
          label="RMSE"
          value={testResults.rmse.toFixed(3)}
          tooltip="Root Mean Squared Error on held-out test pairs"
        />
        <KpiCard
          label="Spearman ρ"
          value={testResults.spearmanCorrelation.toFixed(2)}
          icon={TrendingUp}
          tooltip="Spearman rank correlation between predicted and actual difficulty"
        />
        <KpiCard
          label="R²"
          value={testResults.r2.toFixed(2)}
          icon={TrendingUp}
          tooltip="Coefficient of determination — proportion of difficulty variance explained"
        />
      </div>

      {/* Scatter: predicted vs actual */}
      <SectionCard title="Predicted vs Actual Difficulty (test set)">
        <p className="text-xs text-slate-500 mb-4">
          Each point is a held-out pair. The dashed line shows perfect
          prediction. Points closer to the diagonal indicate better calibration.
        </p>
        <ScatterPlot
          data={scatterData}
          xLabel="Actual Difficulty"
          yLabel="Predicted Difficulty"
          height={340}
        />
      </SectionCard>

      {/* Residual distribution */}
      <SectionCard title="Residual Distribution">
        <ResidualChart data={testResults.predictedVsActual} />
      </SectionCard>
    </div>
  );
}

function ResidualChart({ data }) {
  const buckets = useMemo(() => {
    const bins = Array.from({ length: 11 }, (_, i) => ({
      range: `${((i - 5) * 0.1).toFixed(1)}`,
      count: 0,
    }));
    data.forEach(({ predicted, actual }) => {
      const r = predicted - actual;
      const idx = Math.min(10, Math.max(0, Math.round(r / 0.1) + 5));
      bins[idx].count += 1;
    });
    return bins;
  }, [data]);

  return (
    <div>
      <p className="text-xs text-slate-500 mb-3">
        Residual = Predicted − Actual. A distribution centered at 0 with low
        spread indicates unbiased predictions.
      </p>
      <ResponsiveContainer width="100%" height={200}>
        <BarChart data={buckets} margin={{ top: 4, right: 16, left: 0, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
          <XAxis
            dataKey="range"
            label={{
              value: 'Residual',
              position: 'insideBottom',
              offset: -2,
              fontSize: 11,
              fill: '#64748b',
            }}
            tick={{ fontSize: 11, fill: '#64748b' }}
          />
          <YAxis tick={{ fontSize: 11, fill: '#64748b' }} width={36} />
          <Tooltip formatter={(v) => [v, 'Pairs']} contentStyle={{ fontSize: 12 }} />
          <Bar dataKey="count" fill="#6366f1" radius={[3, 3, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

// ─── page ────────────────────────────────────────────────────────────────────

const TABS = [
  { id: 'overview', label: 'Overview' },
  { id: 'screening', label: 'Feature Screening' },
  { id: 'results', label: 'Test Results' },
];

export default function Exp1aPage() {
  const [activeTab, setActiveTab] = useState('overview');

  if (!exp1aData) {
    return (
      <div className="max-w-5xl mx-auto space-y-6 p-6">
        <DataUnavailableNotice experiment="Experiment 1a" />
      </div>
    );
  }

  return (
    <div className="max-w-5xl mx-auto space-y-6 p-6">
      {/* Page header */}
      <div className="flex items-start gap-3">
        <div className="mt-0.5 p-2 rounded-lg bg-blue-50 text-blue-600">
          <FlaskConical size={20} />
        </div>
        <div>
          <h1 className="text-xl font-bold text-slate-800">
            Experiment 1a — Pairs Difficulty Scorer Training
          </h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Preparatory · Feature selection + regression model training for
            per-pair difficulty prediction
          </p>
        </div>
      </div>

      {/* Tab bar */}
      <div className="flex gap-1 p-1 bg-slate-100 rounded-lg w-fit">
        {TABS.map((t) => (
          <TabButton
            key={t.id}
            label={t.label}
            active={activeTab === t.id}
            onClick={() => setActiveTab(t.id)}
          />
        ))}
      </div>

      {/* Tab content */}
      {activeTab === 'overview' && <OverviewTab data={exp1aData} />}
      {activeTab === 'screening' && <FeatureScreeningTab data={exp1aData} />}
      {activeTab === 'results' && <TestResultsTab data={exp1aData} />}
    </div>
  );
}
