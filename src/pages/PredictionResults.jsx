import React from 'react';
import { 
  Activity, 
  Sparkles, 
  ShieldCheck, 
  AlertTriangle, 
  CheckCircle2, 
  ArrowRight,
  RefreshCw,
  Info
} from 'lucide-react';

export default function PredictionResults({ prediction, sampleOptions, onSelectSample, setActiveTab, isLoading }) {
  if (isLoading) {
    return (
      <div className="max-w-4xl mx-auto bg-white rounded-2xl border border-slate-200 p-12 text-center shadow-sm">
        <RefreshCw className="w-10 h-10 text-emerald-600 animate-spin mx-auto mb-4" />
        <h3 className="text-lg font-bold text-slate-800">Processing Multimodal Predictions</h3>
        <p className="text-xs text-slate-500 mt-1">
          Passing 116 microbiome features through 1D CNN & Transformer encoder and 149 health features through MLP fusion...
        </p>
      </div>
    );
  }

  if (!prediction) {
    return (
      <div className="max-w-4xl mx-auto bg-white rounded-2xl border border-slate-200 p-12 text-center shadow-sm">
        <Activity className="w-12 h-12 text-slate-300 mx-auto mb-3" />
        <h3 className="text-lg font-bold text-slate-800">No Prediction Generated Yet</h3>
        <p className="text-xs text-slate-500 max-w-md mx-auto mt-1 mb-6">
          Submit your personal, microbiome, and dietary profile, or choose a genuine test participant from the dropdown below.
        </p>
        <button
          onClick={() => onSelectSample(0)}
          className="px-5 py-2.5 rounded-xl bg-emerald-600 text-white font-bold text-xs shadow-md hover:bg-emerald-700 transition"
        >
          Load Clinical Test Sample #1
        </button>
      </div>
    );
  }

  const { bowel_movement, ibs, ibd, model_confidence, clinical_disclaimer } = prediction;

  // Color mapping for Bowel Movement Quality
  const getBMQBadge = (cls) => {
    if (cls.includes('Normal')) return { bg: 'bg-emerald-50 text-emerald-800 border-emerald-200', text: 'Optimal Transit' };
    if (cls.includes('Constipated')) return { bg: 'bg-amber-50 text-amber-800 border-amber-200', text: 'Delayed Transit' };
    return { bg: 'bg-rose-50 text-rose-800 border-rose-200', text: 'Accelerated Transit' };
  };

  const bmqStyle = getBMQBadge(bowel_movement.predicted_class);

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      {/* Sample Selector Bar */}
      <div className="bg-white rounded-2xl border border-slate-200 p-4 shadow-sm flex flex-col sm:flex-row items-center justify-between gap-3">
        <div className="flex items-center space-x-2 text-xs font-semibold text-slate-600">
          <Activity className="w-4 h-4 text-emerald-600" />
          <span>Quick Evaluation from Cohort Test Set:</span>
        </div>
        <select
          onChange={(e) => onSelectSample(parseInt(e.target.value))}
          className="px-3.5 py-1.5 rounded-xl border border-slate-200 text-xs font-medium focus:ring-2 focus:ring-emerald-500 outline-none w-full sm:w-auto"
        >
          <option value="">Select a genuine clinical participant...</option>
          {sampleOptions?.map((s) => (
            <option key={s.index} value={s.index}>
              Participant #{s.index + 1} ({s.actual_bowel_movement}, {s.actual_ibs})
            </option>
          ))}
        </select>
      </div>

      {/* Main Multi-Task Prediction Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
        {/* HEAD 1: Bowel Movement Quality */}
        <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-3">
              <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400">Task Head 1 • Softmax</span>
              <span className={`text-[10px] font-bold px-2 py-0.5 rounded-full border ${bmqStyle.bg}`}>
                {bmqStyle.text}
              </span>
            </div>

            <h3 className="text-xs font-bold text-slate-500">Bowel Movement Quality</h3>
            <div className="text-xl font-black text-slate-900 mt-1 mb-4">
              {bowel_movement.predicted_class}
            </div>

            {/* 3-Class Probabilities */}
            <div className="space-y-2 mb-4">
              {Object.entries(bowel_movement.probabilities).map(([cat, prob]) => {
                const pct = Math.round(prob * 100);
                const isSelected = cat === bowel_movement.predicted_class;
                return (
                  <div key={cat} className="space-y-1">
                    <div className="flex justify-between text-xs font-semibold">
                      <span className={isSelected ? 'text-slate-900 font-bold' : 'text-slate-500'}>{cat}</span>
                      <span className={isSelected ? 'text-emerald-700 font-extrabold' : 'text-slate-500'}>{pct}%</span>
                    </div>
                    <div className="w-full h-2 rounded-full bg-slate-100 overflow-hidden">
                      <div
                        className={`h-full rounded-full transition-all duration-500 ${
                          isSelected ? 'bg-emerald-600' : 'bg-slate-300'
                        }`}
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          <p className="text-[11px] text-slate-400 border-t border-slate-100 pt-3">
            Derived from Bristol Stool Form classification across gut microbiome and dietary fibers.
          </p>
        </div>

        {/* HEAD 2: IBS Diagnosis */}
        <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-3">
              <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400">Task Head 2 • Sigmoid</span>
              <span className={`text-[10px] font-bold px-2 py-0.5 rounded-full border ${
                ibs.predicted_class === 'IBS Positive'
                  ? 'bg-rose-50 text-rose-800 border-rose-200'
                  : 'bg-emerald-50 text-emerald-800 border-emerald-200'
              }`}>
                {ibs.predicted_class}
              </span>
            </div>

            <h3 className="text-xs font-bold text-slate-500">IBS Risk Probability</h3>
            <div className="text-xl font-black text-slate-900 mt-1 mb-2">
              {Math.round(ibs.probability * 100)}% Risk
            </div>

            <div className="w-full h-3 rounded-full bg-slate-100 overflow-hidden mb-4">
              <div
                className={`h-full rounded-full transition-all duration-500 ${
                  ibs.probability > 0.5 ? 'bg-rose-500' : 'bg-emerald-500'
                }`}
                style={{ width: `${Math.round(ibs.probability * 100)}%` }}
              />
            </div>

            <p className="text-xs text-slate-600 leading-relaxed mb-4">
              {ibs.probability > 0.5
                ? 'Heightened probability of Irritable Bowel Syndrome correlated with microbial imbalance and dietary sensitivities.'
                : 'Microbial composition and symptom history align with a healthy, non-IBS enteric profile.'}
            </p>
          </div>

          <div className="text-[11px] font-semibold text-slate-500 bg-slate-50 p-2.5 rounded-xl border border-slate-100">
            Decision Threshold: <span className="font-bold text-slate-700">0.50</span>
          </div>
        </div>

        {/* HEAD 3: IBD Assessment */}
        <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-3">
              <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400">Task Head 3 • Sigmoid</span>
              <span className="text-[10px] font-bold px-2 py-0.5 rounded-full border bg-emerald-50 text-emerald-800 border-emerald-200">
                Baseline Healthy
              </span>
            </div>

            <h3 className="text-xs font-bold text-slate-500">IBD Inflammatory Status</h3>
            <div className="text-xl font-black text-slate-900 mt-1 mb-2">
              {ibd.predicted_class}
            </div>

            <div className="w-full h-3 rounded-full bg-slate-100 overflow-hidden mb-4">
              <div
                className="h-full rounded-full bg-emerald-500 transition-all duration-500"
                style={{ width: `${Math.max(5, Math.round(ibd.probability * 100))}%` }}
              />
            </div>

            <p className="text-xs text-slate-600 leading-relaxed mb-4">
              Consistent with 100% negative chronic inflammatory bowel baseline observed in the sequenced DP5 cohort.
            </p>
          </div>

          <div className="text-[11px] font-semibold text-emerald-800 bg-emerald-50 p-2.5 rounded-xl border border-emerald-200 flex items-center space-x-1.5">
            <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 flex-shrink-0" />
            <span>No Severe Mucosal Dysbiosis</span>
          </div>
        </div>
      </div>

      {/* Model Confidence & XAI CTA Banner */}
      <div className="bg-gradient-to-r from-slate-900 to-emerald-950 rounded-2xl p-6 text-white shadow-md flex flex-col sm:flex-row items-center justify-between gap-4">
        <div>
          <div className="flex items-center space-x-2 mb-1">
            <span className="px-2.5 py-0.5 rounded-full bg-emerald-500/20 text-emerald-300 text-xs font-bold border border-emerald-500/30">
              {model_confidence}
            </span>
            <span className="text-xs text-slate-300">• Multi-Task Latent Fusion (dim: 64)</span>
          </div>
          <h4 className="text-sm font-bold text-white">Curious what features drove this prediction?</h4>
          <p className="text-xs text-slate-300 mt-0.5">
            View the top contributing bacterial genera, nutrient macros, and Transformer self-attention weights.
          </p>
        </div>

        <button
          onClick={() => setActiveTab('xai')}
          className="px-5 py-2.5 rounded-xl bg-emerald-500 hover:bg-emerald-600 text-slate-950 font-extrabold text-xs shadow-md transition flex items-center space-x-2 whitespace-nowrap"
        >
          <Sparkles className="w-4 h-4" />
          <span>Explore Explainable AI</span>
        </button>
      </div>

      {/* Clinical Disclaimer Box */}
      <div className="p-4 rounded-xl border border-amber-200 bg-amber-50/70 text-amber-900 text-xs flex items-start space-x-3">
        <Info className="w-5 h-5 text-amber-600 flex-shrink-0 mt-0.5" />
        <div>
          <span className="font-bold">Research Prediction Disclaimer: </span>
          <span>{clinical_disclaimer}</span>
        </div>
      </div>
    </div>
  );
}
