import React from 'react';
import { 
  Dna, 
  Layers, 
  Activity, 
  Sparkles, 
  BarChart3, 
  CheckCircle2, 
  ArrowRight,
  Database,
  Cpu,
  ShieldCheck
} from 'lucide-react';
import HorizontalArchitecture from '../components/HorizontalArchitecture';

export default function Dashboard({ setActiveTab, onQuickSample, modelInfo }) {
  const stats = [
    { label: 'Multimodal Samples', value: '744', subtext: '100% matched DP5 participants', icon: Database, color: 'text-emerald-600 bg-emerald-50' },
    { label: 'Microbial Genera', value: '111', subtext: 'Extracted from Genera.RData', icon: Dna, color: 'text-purple-600 bg-purple-50' },
    { label: 'Food Groups (kcal)', value: '31', subtext: 'Complete nutritional profiles', icon: Activity, color: 'text-blue-600 bg-blue-50' },
    { label: 'Model Validation Loss', value: '2.193', subtext: 'Cosine Annealing + Early Stopping', icon: Cpu, color: 'text-amber-600 bg-amber-50' },
  ];

  return (
    <div className="space-y-6">
      {/* Hero Banner */}
      <div className="bg-gradient-to-r from-slate-900 via-emerald-950 to-slate-900 rounded-3xl p-8 text-white shadow-xl relative overflow-hidden">
        <div className="absolute -right-10 -bottom-10 w-80 h-80 bg-emerald-500/10 rounded-full blur-3xl pointer-events-none" />
        <div className="max-w-3xl relative z-10 space-y-4">
          <div className="inline-flex items-center space-x-2 px-3 py-1 rounded-full bg-emerald-500/20 text-emerald-300 text-xs font-bold border border-emerald-500/30">
            <Sparkles className="w-3.5 h-3.5" />
            <span>B.Tech Major Project • Hybrid Deep Learning & Transformer Framework</span>
          </div>

          <h1 className="text-3xl sm:text-4xl font-black tracking-tight leading-tight">
            Hybrid Deep Learning & Transformer-Based Framework for <span className="text-emerald-400">Personalized Gut Health Prediction</span>
          </h1>

          <p className="text-sm sm:text-base text-slate-300 leading-relaxed">
            An intelligent clinical-grade AI system unifying 16S rRNA genus-level microbial abundance, alpha diversity, dietary habits, and personal health factors. Built upon a horizontal CNN–Transformer multi-task architecture with zero data leakage.
          </p>

          <div className="flex flex-wrap items-center gap-3 pt-2">
            <button
              onClick={() => setActiveTab('profile')}
              className="px-5 py-2.5 rounded-xl bg-emerald-500 hover:bg-emerald-600 text-slate-950 font-bold text-sm shadow-md transition flex items-center space-x-2"
            >
              <span>Start Personalized Evaluation</span>
              <ArrowRight className="w-4 h-4" />
            </button>

            <button
              onClick={onQuickSample}
              className="px-5 py-2.5 rounded-xl bg-white/10 hover:bg-white/20 text-white font-semibold text-sm border border-white/10 transition flex items-center space-x-2"
            >
              <Activity className="w-4 h-4 text-emerald-400" />
              <span>Test Real Clinical Sample</span>
            </button>

            <button
              onClick={() => setActiveTab('performance')}
              className="px-5 py-2.5 rounded-xl bg-transparent hover:bg-white/5 text-slate-300 font-semibold text-sm transition flex items-center space-x-1.5"
            >
              <BarChart3 className="w-4 h-4" />
              <span>View Benchmarks</span>
            </button>
          </div>
        </div>
      </div>

      {/* Cohort Key Metrics */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {stats.map((s, idx) => {
          const Icon = s.icon;
          return (
            <div key={idx} className="bg-white rounded-2xl border border-slate-200 p-5 shadow-2xs hover:shadow-md transition">
              <div className="flex items-center justify-between mb-3">
                <span className="text-xs font-bold uppercase tracking-wider text-slate-400">{s.label}</span>
                <div className={`p-2 rounded-xl ${s.color}`}>
                  <Icon className="w-5 h-5" />
                </div>
              </div>
              <div className="text-2xl font-black text-slate-900">{s.value}</div>
              <div className="text-xs text-slate-500 mt-1">{s.subtext}</div>
            </div>
          );
        })}
      </div>

      {/* Horizontal Model Architecture Diagram */}
      <HorizontalArchitecture />

      {/* Three Multi-Task Prediction Heads Overview */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
        <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm hover:border-blue-300 transition">
          <div className="w-10 h-10 rounded-xl bg-blue-50 text-blue-600 flex items-center justify-center font-black text-sm mb-4">
            01
          </div>
          <h3 className="text-base font-bold text-slate-900 mb-1">Bowel Movement Quality</h3>
          <p className="text-xs font-semibold text-blue-600 mb-2">3-Class Classification (Softmax)</p>
          <p className="text-xs text-slate-600 leading-relaxed mb-4">
            Stratifies gut transit and stool consistency into <strong>Normal (3–4)</strong>, <strong>Constipated (1–2)</strong>, and <strong>Diarrhea (5–7)</strong> based on the Bristol Stool Form Scale.
          </p>
          <div className="text-xs font-bold text-slate-500 bg-slate-50 px-3 py-1.5 rounded-lg border border-slate-100 flex items-center justify-between">
            <span>Macro F1-Score</span>
            <span className="text-blue-700 font-extrabold">0.5687 Recall</span>
          </div>
        </div>

        <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm hover:border-emerald-300 transition">
          <div className="w-10 h-10 rounded-xl bg-emerald-50 text-emerald-600 flex items-center justify-center font-black text-sm mb-4">
            02
          </div>
          <h3 className="text-base font-bold text-slate-900 mb-1">Irritable Bowel Syndrome (IBS)</h3>
          <p className="text-xs font-semibold text-emerald-600 mb-2">Binary Classification (Sigmoid)</p>
          <p className="text-xs text-slate-600 leading-relaxed mb-4">
            Predicts the presence of Irritable Bowel Syndrome by learning complex microbial dysbiosis patterns and dietary intolerance triggers using weighted BCE.
          </p>
          <div className="text-xs font-bold text-slate-500 bg-slate-50 px-3 py-1.5 rounded-lg border border-slate-100 flex items-center justify-between">
            <span>Test ROC-AUC</span>
            <span className="text-emerald-700 font-extrabold">0.7593 (High AUC)</span>
          </div>
        </div>

        <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm hover:border-amber-300 transition">
          <div className="w-10 h-10 rounded-xl bg-amber-50 text-amber-600 flex items-center justify-center font-black text-sm mb-4">
            03
          </div>
          <h3 className="text-base font-bold text-slate-900 mb-1">Inflammatory Bowel Disease (IBD)</h3>
          <p className="text-xs font-semibold text-amber-600 mb-2">Binary Mucosal Assessment (Sigmoid)</p>
          <p className="text-xs text-slate-600 leading-relaxed mb-4">
            Verifies the absence of severe chronic inflammatory bowel disease (Crohn's or Ulcerative Colitis) against the healthy mucosal baseline of the DP5 cohort.
          </p>
          <div className="text-xs font-bold text-slate-500 bg-slate-50 px-3 py-1.5 rounded-lg border border-slate-100 flex items-center justify-between">
            <span>Cohort Validation</span>
            <span className="text-amber-700 font-extrabold">100% Genuine Baseline</span>
          </div>
        </div>
      </div>

      {/* Research Methodology & Trust Badge */}
      <div className="bg-slate-100/70 border border-slate-200 rounded-2xl p-4 flex flex-col sm:flex-row items-center justify-between gap-3 text-xs text-slate-600">
        <div className="flex items-center space-x-2">
          <ShieldCheck className="w-5 h-5 text-emerald-600 flex-shrink-0" />
          <span>
            <strong>Zero Data Leakage Protocol:</strong> Preprocessing scalers and encoders are fitted strictly on the 80% training set. Model evaluation is conducted on an unseen 10% test split.
          </span>
        </div>
        <span className="text-[11px] font-semibold text-slate-400 whitespace-nowrap">
          DP5 Cohort • PyTorch 2.11 • FastAPI • React 18
        </span>
      </div>
    </div>
  );
}
