import React, { useState, useEffect } from 'react';
import { 
  Eye, 
  Layers, 
  AlertTriangle, 
  CheckCircle2, 
  Scan, 
  RefreshCw,
  Maximize2
} from 'lucide-react';
import { 
  fetchEndoscopySamples, 
  analyzeEndoscopy, 
  getEndoscopyImageUrl, 
  getEndoscopyMaskUrl 
} from '../services/api';

export default function EndoscopicVision() {
  const [samples, setSamples] = useState([]);
  const [selectedId, setSelectedId] = useState(null);
  const [analysis, setAnalysis] = useState(null);
  const [viewMode, setViewMode] = useState('overlay'); // 'overlay', 'mask', 'raw'
  const [isLoading, setIsLoading] = useState(false);

  useEffect(() => {
    async function loadSamples() {
      try {
        const data = await fetchEndoscopySamples();
        if (data.samples && data.samples.length > 0) {
          setSamples(data.samples);
          selectImage(data.samples[0].image_id);
        }
      } catch (err) {
        console.error('Failed to load endoscopy samples:', err);
      }
    }
    loadSamples();
  }, []);

  const selectImage = async (imageId) => {
    setSelectedId(imageId);
    setIsLoading(true);
    try {
      const res = await analyzeEndoscopy(imageId);
      setAnalysis(res);
    } catch (err) {
      console.error(err);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="max-w-6xl mx-auto space-y-6">
      {/* Header */}
      <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm">
        <div className="flex items-center space-x-3 mb-2">
          <div className="p-2.5 rounded-xl bg-teal-50 text-teal-600">
            <Eye className="w-6 h-6" />
          </div>
          <div>
            <h2 className="text-xl font-bold text-slate-900">
              Endoscopic Vision & Colorectal Polyp Localization (HyperKvasir)
            </h2>
            <p className="text-xs text-slate-500">
              Secondary Computer Vision Extension Module • Colorectal mucosal lesion segmentation and structural evaluation
            </p>
          </div>
        </div>
      </div>

      {/* Main Analysis Stage */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Left: Interactive Frame Viewer */}
        <div className="lg:col-span-2 bg-white rounded-2xl border border-slate-200 p-6 shadow-sm flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-4">
              <div className="flex items-center space-x-2">
                <Scan className="w-4 h-4 text-teal-600" />
                <span className="text-xs font-bold text-slate-700">
                  Frame ID: <span className="font-mono text-slate-500">{selectedId || 'None'}</span>
                </span>
              </div>

              {/* View Mode Switcher */}
              <div className="inline-flex rounded-lg border border-slate-200 p-0.5 bg-slate-50 text-xs">
                <button
                  onClick={() => setViewMode('overlay')}
                  className={`px-3 py-1 rounded-md font-semibold transition ${
                    viewMode === 'overlay' ? 'bg-white text-teal-700 shadow-xs' : 'text-slate-500 hover:text-slate-900'
                  }`}
                >
                  Bounding Box
                </button>
                <button
                  onClick={() => setViewMode('mask')}
                  className={`px-3 py-1 rounded-md font-semibold transition ${
                    viewMode === 'mask' ? 'bg-white text-teal-700 shadow-xs' : 'text-slate-500 hover:text-slate-900'
                  }`}
                >
                  Binary Mask
                </button>
                <button
                  onClick={() => setViewMode('raw')}
                  className={`px-3 py-1 rounded-md font-semibold transition ${
                    viewMode === 'raw' ? 'bg-white text-teal-700 shadow-xs' : 'text-slate-500 hover:text-slate-900'
                  }`}
                >
                  Raw Video Frame
                </button>
              </div>
            </div>

            {/* Image Canvas with Overlay */}
            <div className="relative w-full aspect-[4/3] bg-slate-900 rounded-xl overflow-hidden border border-slate-800 flex items-center justify-center">
              {selectedId ? (
                <>
                  {viewMode === 'mask' ? (
                    <img
                      src={getEndoscopyMaskUrl(selectedId)}
                      alt="Ground Truth Mask"
                      className="w-full h-full object-contain"
                    />
                  ) : (
                    <img
                      src={getEndoscopyImageUrl(selectedId)}
                      alt="Endoscopic frame"
                      className="w-full h-full object-contain"
                    />
                  )}

                  {/* Bounding Box SVG Overlay */}
                  {viewMode === 'overlay' && analysis && analysis.bounding_boxes && (
                    <svg
                      className="absolute inset-0 w-full h-full pointer-events-none"
                      viewBox={`0 0 ${analysis.width} ${analysis.height}`}
                      preserveAspectRatio="xMidYMid meet"
                    >
                      {analysis.bounding_boxes.map((b, idx) => (
                        <g key={idx}>
                          <rect
                            x={b.xmin}
                            y={b.ymin}
                            width={b.xmax - b.xmin}
                            height={b.ymax - b.ymin}
                            fill="rgba(239, 68, 68, 0.2)"
                            stroke="#ef4444"
                            strokeWidth="4"
                            strokeDasharray="6 3"
                            rx="4"
                          />
                          <rect
                            x={b.xmin}
                            y={Math.max(0, b.ymin - 26)}
                            width={110}
                            height={24}
                            fill="#ef4444"
                            rx="3"
                          />
                          <text
                            x={b.xmin + 6}
                            y={Math.max(16, b.ymin - 10)}
                            fill="white"
                            fontSize="13"
                            fontWeight="bold"
                            fontFamily="sans-serif"
                          >
                            POLYP #{idx + 1}
                          </text>
                        </g>
                      ))}
                    </svg>
                  )}
                </>
              ) : (
                <div className="text-slate-500 text-xs">No Frame Selected</div>
              )}
            </div>
          </div>

          <p className="text-[11px] text-slate-500 mt-3">
            HyperKvasir expert gastrointestinal endoscopy annotations. Red dashed bounding box indicates localized mucosal polyp.
          </p>
        </div>

        {/* Right: Clinical Assessment & Coordinates */}
        <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm flex flex-col justify-between space-y-4">
          <div>
            <div className="flex items-center justify-between mb-3">
              <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400">Computer Vision Analysis</span>
              {analysis && (
                <span className="text-[10px] font-bold px-2 py-0.5 rounded-full border bg-teal-50 text-teal-800 border-teal-200">
                  {analysis.clinical_severity}
                </span>
              )}
            </div>

            <h3 className="text-base font-bold text-slate-900 mb-1">Mucosal Lesion Metrics</h3>
            <p className="text-xs text-slate-500 mb-4">
              Automated spatial localization and boundary analysis for endoscopic surveillance.
            </p>

            {analysis ? (
              <div className="space-y-3">
                <div className="p-3 rounded-xl bg-slate-50 border border-slate-100 flex items-center justify-between">
                  <span className="text-xs text-slate-600 font-medium">Detected Polyps</span>
                  <span className="text-sm font-extrabold text-slate-900">{analysis.detected_lesions_count} lesion(s)</span>
                </div>

                <div className="p-3 rounded-xl bg-slate-50 border border-slate-100 flex items-center justify-between">
                  <span className="text-xs text-slate-600 font-medium">Mucosal Area Coverage</span>
                  <span className="text-sm font-extrabold text-rose-600">{analysis.polyp_area_percentage}%</span>
                </div>

                <div className="p-3 rounded-xl bg-slate-50 border border-slate-100 flex items-center justify-between">
                  <span className="text-xs text-slate-600 font-medium">Image Resolution</span>
                  <span className="text-xs font-mono font-semibold text-slate-700">{analysis.width} × {analysis.height} px</span>
                </div>

                {/* Bounding Box Coordinates Table */}
                <div className="border border-slate-100 rounded-xl p-3 bg-slate-50/50">
                  <span className="text-[11px] font-bold text-slate-700 block mb-2">Lesion Bounding Coordinates</span>
                  {analysis.bounding_boxes.map((b, idx) => (
                    <div key={idx} className="text-[11px] font-mono text-slate-600 space-x-2">
                      <span>#{idx+1}:</span>
                      <span>xmin={b.xmin}, ymin={b.ymin}, xmax={b.xmax}, ymax={b.ymax}</span>
                    </div>
                  ))}
                </div>
              </div>
            ) : (
              <div className="text-xs text-slate-400 py-8 text-center">Loading analysis...</div>
            )}
          </div>

          <div className="p-3.5 rounded-xl border border-teal-200 bg-teal-50/70 text-teal-900 text-xs">
            <div className="font-bold flex items-center space-x-1 mb-1">
              <CheckCircle2 className="w-3.5 h-3.5 text-teal-600" />
              <span>Multi-Modal Research Value</span>
            </div>
            <p className="text-[11px] text-teal-800 leading-relaxed">
              Provides direct optical validation of gut lining abnormalities alongside the 16S microbiome prediction model.
            </p>
          </div>
        </div>
      </div>

      {/* Frame Catalog Carousel */}
      <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm">
        <h3 className="text-sm font-bold text-slate-900 mb-3 flex items-center space-x-2">
          <span>Endoscopic Frame Catalog</span>
          <span className="text-xs font-normal text-slate-400">(Select to inspect)</span>
        </h3>

        <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-6 gap-3">
          {samples.map((s) => {
            const isSelected = s.image_id === selectedId;
            return (
              <div
                key={s.image_id}
                onClick={() => selectImage(s.image_id)}
                className={`relative aspect-[4/3] rounded-xl overflow-hidden cursor-pointer border-2 transition group ${
                  isSelected ? 'border-teal-500 shadow-md ring-2 ring-teal-500/20' : 'border-slate-200 hover:border-slate-300'
                }`}
              >
                <img
                  src={getEndoscopyImageUrl(s.image_id)}
                  alt="Thumbnail"
                  className="w-full h-full object-cover group-hover:scale-105 transition"
                  loading="lazy"
                />
                <div className="absolute bottom-0 inset-x-0 bg-gradient-to-t from-black/80 to-transparent p-1.5 text-[9px] text-white font-mono truncate">
                  {s.image_id.slice(0, 8)}... ({s.num_lesions} polyp)
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
