import React from 'react';
import { 
  Sparkles, 
  Dna, 
  Utensils, 
  Cpu, 
  Info,
  HelpCircle
} from 'lucide-react';
import { 
  BarChart, 
  Bar, 
  XAxis, 
  YAxis, 
  Tooltip, 
  ResponsiveContainer, 
  Cell 
} from 'recharts';

export default function ExplainableAI({ prediction, setActiveTab }) {
  if (!prediction) {
    return (
      <div className="max-w-4xl mx-auto bg-white rounded-2xl border border-slate-200 p-12 text-center shadow-sm">
        <Sparkles className="w-12 h-12 text-slate-300 mx-auto mb-3" />
        <h3 className="text-lg font-bold text-slate-800">No Active Prediction To Explain</h3>
        <p className="text-xs text-slate-500 max-w-md mx-auto mt-1 mb-6">
          Generate a prediction from the profile forms or select a clinical test participant to view explainability attributions.
        </p>
        <button
          onClick={() => setActiveTab('prediction')}
          className="px-5 py-2.5 rounded-xl bg-emerald-600 text-white font-bold text-xs shadow-md hover:bg-emerald-700 transition"
        >
          Go to Predictions
        </button>
      </div>
    );
  }

  const { top_microbial_contributors, top_diet_health_contributors, transformer_attention_profile } = prediction;

  // Prepare data for Recharts
  const microChartData = top_microbial_contributors.map(m => ({
    name: m.feature,
    score: m.attribution_score,
    isAlpha: m.is_alpha_diversity,
    value: m.raw_value
  }));

  const healthChartData = top_diet_health_contributors.map(h => ({
    name: h.feature,
    score: h.attribution_score,
    value: h.raw_value
  }));

  return (
    <div className="max-w-5xl mx-auto space-y-6">
      {/* Header */}
      <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm">
        <div className="flex items-center space-x-3 mb-2">
          <div className="p-2.5 rounded-xl bg-purple-50 text-purple-600">
            <Sparkles className="w-6 h-6" />
          </div>
          <div>
            <h2 className="text-xl font-bold text-slate-900">Explainable AI (XAI) Attribution Engine</h2>
            <p className="text-xs text-slate-500">
              Feature contributions derived via Gradient Saliency & Transformer Self-Attention Pooling
            </p>
          </div>
        </div>
      </div>

      {/* Grid: Microbial Genera Attributions & Diet/Health Attributions */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Microbial Genera Contributions */}
        <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-4">
              <div className="flex items-center space-x-2">
                <Dna className="w-4 h-4 text-purple-600" />
                <h3 className="text-sm font-bold text-slate-900">Top Microbial Genera Attributions</h3>
              </div>
              <span className="text-[10px] bg-purple-50 text-purple-700 px-2 py-0.5 rounded-full font-bold border border-purple-200">
                Branch A
              </span>
            </div>

            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={microChartData} layout="vertical" margin={{ top: 5, right: 20, left: 40, bottom: 5 }}>
                  <XAxis type="number" unit="%" tick={{ fontSize: 10 }} />
                  <YAxis dataKey="name" type="category" tick={{ fontSize: 10, fill: '#334155' }} width={90} />
                  <Tooltip 
                    formatter={(val) => [`${val}% Contribution`, 'Attribution Score']}
                    contentStyle={{ borderRadius: '8px', fontSize: '11px', boxShadow: '0 4px 6px -1px rgb(0 0 0 / 0.1)' }}
                  />
                  <Bar dataKey="score" radius={[0, 4, 4, 0]}>
                    {microChartData.map((entry, index) => (
                      <Cell key={`cell-${index}`} fill={entry.isAlpha ? '#3b82f6' : '#8b5cf6'} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <p className="text-[11px] text-slate-500 mt-4 border-t border-slate-100 pt-3">
            <span className="font-semibold text-purple-700">Purple bars</span> represent 16S bacterial genera. <span className="font-semibold text-blue-700">Blue bars</span> indicate global alpha diversity indices.
          </p>
        </div>

        {/* Dietary & Lifestyle Attributions */}
        <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-4">
              <div className="flex items-center space-x-2">
                <Utensils className="w-4 h-4 text-emerald-600" />
                <h3 className="text-sm font-bold text-slate-900">Top Health & Dietary Attributions</h3>
              </div>
              <span className="text-[10px] bg-emerald-50 text-emerald-700 px-2 py-0.5 rounded-full font-bold border border-emerald-200">
                Branch B
              </span>
            </div>

            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={healthChartData} layout="vertical" margin={{ top: 5, right: 20, left: 50, bottom: 5 }}>
                  <XAxis type="number" unit="%" tick={{ fontSize: 10 }} />
                  <YAxis dataKey="name" type="category" tick={{ fontSize: 9.5, fill: '#334155' }} width={100} />
                  <Tooltip 
                    formatter={(val) => [`${val}% Contribution`, 'Attribution Score']}
                    contentStyle={{ borderRadius: '8px', fontSize: '11px', boxShadow: '0 4px 6px -1px rgb(0 0 0 / 0.1)' }}
                  />
                  <Bar dataKey="score" fill="#10b981" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <p className="text-[11px] text-slate-500 mt-4 border-t border-slate-100 pt-3">
            Identifies dietary macros, food group calories, and clinical intolerant triggers driving enteric predictions.
          </p>
        </div>
      </div>

      {/* Transformer Self-Attention Weights */}
      <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm">
        <div className="flex items-center justify-between mb-3">
          <div className="flex items-center space-x-2">
            <Cpu className="w-4 h-4 text-indigo-600" />
            <h3 className="text-sm font-bold text-slate-900">Transformer Self-Attention Pooling Profile</h3>
          </div>
          <span className="text-xs text-slate-400">29 Sequence Token Windows</span>
        </div>
        <p className="text-xs text-slate-500 mb-4">
          Visualizes the attention weights assigned by the Transformer Attention Pooling layer when aggregating microbial representations into the 64-dim embedding.
        </p>

        <div className="flex items-end space-x-1 h-20 bg-slate-50 p-2.5 rounded-xl border border-slate-100 overflow-x-auto">
          {transformer_attention_profile?.map((w, idx) => {
            const heightPct = Math.min(100, Math.max(10, Math.round((w / 0.1) * 100)));
            return (
              <div key={idx} className="flex-1 min-w-[12px] flex flex-col items-center group relative cursor-pointer">
                <div
                  className="w-full bg-gradient-to-t from-indigo-600 to-purple-500 rounded-t-sm group-hover:from-indigo-700 group-hover:to-purple-600 transition"
                  style={{ height: `${heightPct}%` }}
                />
                {/* Tooltip on hover */}
                <div className="absolute -top-7 hidden group-hover:block bg-slate-900 text-white text-[9px] px-1.5 py-0.5 rounded shadow pointer-events-none whitespace-nowrap z-10">
                  T{idx+1}: {w}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
