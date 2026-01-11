import React, { useMemo } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer,
  PieChart, Pie, Cell
} from 'recharts';
import { FileText, Calendar, Link2, Eye } from 'lucide-react';
import { useAppContext } from '../App';
import KpiCard from '../components/ui/KpiCard';
import { cn } from '@/lib/utils';

const COLORS = ['#8884d8', '#82ca9d', '#ffc658', '#ff7300', '#0088FE', '#00C49F'];

export default function DataOverview({ showDifficulty = false }) {
  const navigate = useNavigate();
  const { activeDataset, datasets } = useAppContext();

  // Use first dataset if none selected
  const dataset = activeDataset || datasets?.[0];

  // Calculate statistics
  const stats = useMemo(() => {
    if (!dataset?.documents) return null;

    const documents = dataset.documents;
    let totalEvents = 0;
    let totalTimexes = 0;
    let totalTlinks = 0;
    const tlinkCounts = {};

    documents.forEach(doc => {
      totalEvents += doc.metadata?.numEvents || 0;
      totalTimexes += doc.metadata?.numTimexes || 0;
      totalTlinks += doc.tlinks?.length || doc.metadata?.numTlinks || 0;

      // Count TLink types
      doc.tlinks?.forEach(tlink => {
        const rel = tlink.relationType || tlink.relation || 'UNKNOWN';
        tlinkCounts[rel] = (tlinkCounts[rel] || 0) + 1;
      });
    });

    // TLink distribution data
    const tlinkDistribution = Object.entries(tlinkCounts)
      .map(([relation, count]) => ({
        relation,
        count,
        percentage: totalTlinks > 0 ? (count / totalTlinks) * 100 : 0
      }))
      .sort((a, b) => b.count - a.count);

    return {
      totalDocs: documents.length,
      totalEvents,
      totalTimexes,
      totalTlinks,
      tlinkDistribution,
      documents
    };
  }, [dataset]);

  if (!dataset || !stats) {
    return (
      <div className="flex items-center justify-center h-64">
        <div className="text-center">
          <p className="text-lg text-muted-foreground">No dataset loaded.</p>
          <p className="text-sm text-muted-foreground mt-2">Please run the sync script to load dataset data.</p>
        </div>
      </div>
    );
  }

  if (showDifficulty) {
    return (
      <div className="space-y-6 animate-fade-in">
        <section>
          <h2 className="text-lg font-semibold mb-4 text-muted-foreground">Difficulty Regression Analysis</h2>
          <div className="bg-white p-6 rounded-lg border border-border shadow-sm">
            <p className="text-muted-foreground text-center py-8">
              Difficulty regression model visualization will be integrated here.
              <br />
              <span className="text-sm">Load tournament_dashboard.html data for detailed analysis.</span>
            </p>
          </div>
        </section>
      </div>
    );
  }

  return (
    <div className="space-y-6 animate-fade-in">
      {/* Section 5.1: General Statistics */}
      <section>
        <h2 className="text-lg font-semibold mb-4 text-muted-foreground">General Statistics</h2>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <KpiCard
            label="Total Documents"
            value={stats.totalDocs}
            icon={FileText}
          />
          <KpiCard
            label="Total Events"
            value={stats.totalEvents}
            icon={Calendar}
          />
          <KpiCard
            label="Total Timexes"
            value={stats.totalTimexes}
            icon={Calendar}
          />
          <KpiCard
            label="Total TLinks"
            value={stats.totalTlinks}
            icon={Link2}
          />
        </div>
      </section>

      {/* Section 5.2: TLinks Analysis */}
      <section>
        <h2 className="text-lg font-semibold mb-4 text-muted-foreground">TLinks Analysis</h2>
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Distribution Chart */}
          <div className="bg-white p-4 rounded-lg border border-border shadow-sm">
            <h3 className="text-lg font-semibold mb-4">TLink Type Distribution</h3>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={stats.tlinkDistribution}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="relation" />
                  <YAxis />
                  <Tooltip
                    formatter={(value, name) => {
                      if (name === 'count') return [value, 'Count'];
                      return [value, name];
                    }}
                  />
                  <Legend />
                  <Bar dataKey="count" fill="#8884d8" name="Count" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Pie Chart */}
          <div className="bg-white p-4 rounded-lg border border-border shadow-sm">
            <h3 className="text-lg font-semibold mb-4">TLink Distribution (%)</h3>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={stats.tlinkDistribution}
                    dataKey="percentage"
                    nameKey="relation"
                    cx="50%"
                    cy="50%"
                    outerRadius={80}
                    label={({ relation, percentage }) => `${relation}: ${percentage.toFixed(1)}%`}
                  >
                    {stats.tlinkDistribution.map((entry, index) => (
                      <Cell key={entry.relation} fill={COLORS[index % COLORS.length]} />
                    ))}
                  </Pie>
                  <Tooltip formatter={(value) => `${value.toFixed(1)}%`} />
                </PieChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      </section>

      {/* Per-Document List */}
      <section className="bg-white rounded-lg border border-border shadow-sm">
        <div className="p-4 border-b border-border">
          <h3 className="text-lg font-semibold">Per-Document Statistics</h3>
        </div>
        <div className="overflow-x-auto max-h-96">
          <table className="w-full text-sm">
            <thead className="bg-secondary sticky top-0">
              <tr>
                <th className="p-3 text-left">Document</th>
                <th className="p-3 text-center">Events</th>
                <th className="p-3 text-center">Timexes</th>
                <th className="p-3 text-center">TLinks</th>
                <th className="p-3 text-center">% Unknown</th>
                <th className="p-3 text-right">Actions</th>
              </tr>
            </thead>
            <tbody>
              {stats.documents.map(doc => {
                const numEvents = doc.metadata?.numEvents || 0;
                const numTimexes = doc.metadata?.numTimexes || 0;
                const numTlinks = doc.tlinks?.length || doc.metadata?.numTlinks || 0;
                const unknownTlinks = doc.tlinks?.filter(t =>
                  t.relationType === 'UNKNOWN' || t.relation === 'UNKNOWN'
                ).length || 0;
                const unknownPct = numTlinks > 0 ? (unknownTlinks / numTlinks) * 100 : 0;

                return (
                  <tr key={doc.id || doc.name} className="border-b hover:bg-muted/50">
                    <td className="p-3 font-medium">{doc.name}</td>
                    <td className="p-3 text-center">{numEvents}</td>
                    <td className="p-3 text-center">{numTimexes}</td>
                    <td className="p-3 text-center">{numTlinks}</td>
                    <td className="p-3 text-center">
                      <span className={cn(
                        "px-2 py-0.5 rounded-full text-xs",
                        unknownPct > 50 ? "bg-red-100 text-red-700" :
                        unknownPct > 25 ? "bg-yellow-100 text-yellow-700" :
                        "bg-green-100 text-green-700"
                      )}>
                        {unknownPct.toFixed(1)}%
                      </span>
                    </td>
                    <td className="p-3 text-right">
                      <button
                        onClick={() => navigate(`/data/document/${doc.id || doc.name}`)}
                        className="inline-flex items-center gap-1 px-3 py-1.5 bg-primary text-primary-foreground rounded-md text-xs hover:bg-primary/90 transition-colors"
                      >
                        <Eye className="w-3 h-3" />
                        Deep Dive
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
