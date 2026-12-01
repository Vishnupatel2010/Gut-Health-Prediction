import React from 'react';
import { ArrowRight, Dna, HeartPulse, Cpu, Layers, GitMerge, Target } from 'lucide-react';

export default function HorizontalArchitecture() {
  return (
    <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm overflow-x-auto">
      <div className="flex items-center justify-between mb-4">
        <div>
          <h3 className="text-base font-bold text-slate-900 flex items-center space-x-2">
            <span className="w-2.5 h-2.5 rounded-full bg-emerald-500"></span>
            <span>Confirmed Model Architecture (Horizontal Flow)</span>
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            End-to-end left-to-right multimodal parallel branches, feature fusion, and multi-task classification heads
          </p>
        </div>
        <span className="text-xs font-semibold px-2.5 py-1 bg-emerald-50 text-emerald-700 rounded-full border border-emerald-200">
          PyTorch CNN–Transformer
        </span>
      </div>

      {/* Horizontal Flow Container */}
      <div className="min-w-[900px] flex items-stretch space-x-3 py-3">
        {/* Stage 1: Input Modalities */}
        <div className="flex-1 bg-slate-50 border border-slate-200 rounded-xl p-3 flex flex-col justify-between">
          <div className="text-xs font-bold uppercase text-slate-400 mb-2 tracking-wider">Stage 1: Input Data</div>
          
          <div className="space-y-2">
            {/* Microbiome Modality */}
            <div className="bg-white p-2.5 rounded-lg border border-purple-200 shadow-2xs">
              <div className="flex items-center space-x-1.5 text-xs font-bold text-purple-700 mb-1">
                <Dna className="w-3.5 h-3.5 text-purple-600" />
                <span>Microbiome Features</span>
              </div>
              <ul className="text-[11px] text-slate-600 space-y-0.5">
                <li>• 111 Microbial Genera</li>
                <li>• 5 Alpha Diversities</li>
                <li className="font-semibold text-purple-900">• Dim: 116 Features</li>
              </ul>
            </div>

            {/* Health Modality */}
            <div className="bg-white p-2.5 rounded-lg border border-blue-200 shadow-2xs">
              <div className="flex items-center space-x-1.5 text-xs font-bold text-blue-700 mb-1">
                <HeartPulse className="w-3.5 h-3.5 text-blue-600" />
                <span>Health, Diet & Lifestyle</span>
              </div>
              <ul className="text-[11px] text-slate-600 space-y-0.5">
                <li>• 31 Food Groups (kcal)</li>
                <li>• Age, Sex, BMI, Clinical</li>
                <li className="font-semibold text-blue-900">• Dim: 149 Features</li>
              </ul>
            </div>
          </div>
        </div>

        <div className="flex items-center text-slate-300">
          <ArrowRight className="w-5 h-5" />
        </div>

        {/* Stage 3: Two Parallel Branches */}
        <div className="flex-1.2 bg-slate-50 border border-slate-200 rounded-xl p-3 flex flex-col justify-between">
          <div className="text-xs font-bold uppercase text-slate-400 mb-2 tracking-wider">Stage 3: Parallel Branches</div>
          
          <div className="space-y-2">
            {/* Branch A */}
            <div className="bg-purple-50/70 p-2.5 rounded-lg border border-purple-200">
              <div className="text-xs font-bold text-purple-800 mb-1 flex items-center justify-between">
                <span>Branch A: Microbiome</span>
                <span className="text-[10px] bg-purple-200 text-purple-900 px-1.5 rounded">64-dim</span>
              </div>
              <div className="text-[11px] text-purple-950 space-y-1">
                <div className="bg-white/80 px-2 py-0.5 rounded border border-purple-100 font-medium">
                  1. 1D CNN (Conv 32 → 64 + MaxPool)
                </div>
                <div className="bg-white/80 px-2 py-0.5 rounded border border-purple-100 font-medium">
                  2. Transformer (2 Layers, 4 Heads)
                </div>
                <div className="bg-white/80 px-2 py-0.5 rounded border border-purple-100 font-medium">
                  3. Attention Pooling Layer
                </div>
              </div>
            </div>

            {/* Branch B */}
            <div className="bg-blue-50/70 p-2.5 rounded-lg border border-blue-200">
              <div className="text-xs font-bold text-blue-800 mb-1 flex items-center justify-between">
                <span>Branch B: Personal Health</span>
                <span className="text-[10px] bg-blue-200 text-blue-900 px-1.5 rounded">64-dim</span>
              </div>
              <div className="text-[11px] text-blue-950 space-y-1">
                <div className="bg-white/80 px-2 py-0.5 rounded border border-blue-100 font-medium">
                  1. Scaler & Categorical One-Hot
                </div>
                <div className="bg-white/80 px-2 py-0.5 rounded border border-blue-100 font-medium">
                  2. Dense MLP (Linear 128 → 64)
                </div>
                <div className="bg-white/80 px-2 py-0.5 rounded border border-blue-100 font-medium">
                  3. ReLU + Dropout (0.25)
                </div>
              </div>
            </div>
          </div>
        </div>

        <div className="flex items-center text-slate-300">
          <ArrowRight className="w-5 h-5" />
        </div>

        {/* Stage 4: Feature Fusion */}
        <div className="w-40 bg-slate-50 border border-slate-200 rounded-xl p-3 flex flex-col justify-between">
          <div className="text-xs font-bold uppercase text-slate-400 mb-2 tracking-wider">Stage 4: Fusion</div>
          <div className="bg-emerald-50 border border-emerald-300 p-3 rounded-lg text-center my-auto">
            <GitMerge className="w-6 h-6 text-emerald-600 mx-auto mb-1.5" />
            <div className="text-xs font-bold text-emerald-900">Concatenation</div>
            <div className="text-[11px] text-emerald-700 mt-1 font-semibold">
              64 + 64 = <span className="bg-emerald-200 px-1 rounded">128-dim</span>
            </div>
            <p className="text-[10px] text-emerald-800 mt-1.5 leading-tight">Cross-modal representation</p>
          </div>
        </div>

        <div className="flex items-center text-slate-300">
          <ArrowRight className="w-5 h-5" />
        </div>

        {/* Stage 5: Shared Latent */}
        <div className="w-40 bg-slate-50 border border-slate-200 rounded-xl p-3 flex flex-col justify-between">
          <div className="text-xs font-bold uppercase text-slate-400 mb-2 tracking-wider">Stage 5: Shared</div>
          <div className="bg-amber-50 border border-amber-300 p-3 rounded-lg text-center my-auto">
            <Layers className="w-6 h-6 text-amber-600 mx-auto mb-1.5" />
            <div className="text-xs font-bold text-amber-900">Dense Latent</div>
            <div className="text-[11px] text-amber-700 mt-1 font-semibold">
              128 → <span className="bg-amber-200 px-1 rounded">64-dim</span>
            </div>
            <p className="text-[10px] text-amber-800 mt-1.5 leading-tight">ReLU + BatchNorm + Dropout</p>
          </div>
        </div>

        <div className="flex items-center text-slate-300">
          <ArrowRight className="w-5 h-5" />
        </div>

        {/* Stage 6: Multi-Task Classification Heads */}
        <div className="flex-1 bg-slate-50 border border-slate-200 rounded-xl p-3 flex flex-col justify-between">
          <div className="text-xs font-bold uppercase text-slate-400 mb-2 tracking-wider">Stage 6: Multi-Task Heads</div>
          <div className="space-y-1.5 my-auto">
            {/* Head 1 */}
            <div className="bg-white p-2 rounded-lg border border-slate-200 shadow-2xs">
              <div className="text-xs font-bold text-slate-800 flex items-center justify-between">
                <span>Head 1: Bowel Movement</span>
                <span className="text-[10px] bg-blue-100 text-blue-800 px-1.5 rounded">Softmax</span>
              </div>
              <div className="text-[10px] text-slate-500 mt-0.5">Normal / Constipated / Diarrhea</div>
            </div>

            {/* Head 2 */}
            <div className="bg-white p-2 rounded-lg border border-slate-200 shadow-2xs">
              <div className="text-xs font-bold text-slate-800 flex items-center justify-between">
                <span>Head 2: IBS Diagnosis</span>
                <span className="text-[10px] bg-emerald-100 text-emerald-800 px-1.5 rounded">Sigmoid</span>
              </div>
              <div className="text-[10px] text-slate-500 mt-0.5">Binary (Negative / Positive)</div>
            </div>

            {/* Head 3 */}
            <div className="bg-white p-2 rounded-lg border border-slate-200 shadow-2xs">
              <div className="text-xs font-bold text-slate-800 flex items-center justify-between">
                <span>Head 3: IBD Assessment</span>
                <span className="text-[10px] bg-amber-100 text-amber-800 px-1.5 rounded">Sigmoid</span>
              </div>
              <div className="text-[10px] text-slate-500 mt-0.5">Healthy Mucosal Baseline (No)</div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
