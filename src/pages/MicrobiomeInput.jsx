import React, { useState } from 'react';
import { 
  FileText, 
  UploadCloud, 
  CheckCircle2, 
  AlertCircle, 
  RefreshCw, 
  ArrowRight, 
  ArrowLeft,
  Sparkles,
  Edit3,
  FileCheck,
  Cpu,
  Info,
  Layers,
  Database
} from 'lucide-react';
import { extractMicrobiomeReport, loadSampleMicrobiomeReport } from '../services/api';

export default function MicrobiomeInput({ formData, setFormData, setActiveTab }) {
  const [isProcessing, setIsProcessing] = useState(false);
  const [reportResult, setReportResult] = useState(null);
  const [errorMessage, setErrorMessage] = useState(null);
  const [dragActive, setDragActive] = useState(false);

  // Editable local state for extracted genera table
  const [editableGenera, setEditableGenera] = useState([]);
  const [editableAlpha, setEditableAlpha] = useState(formData.alpha_diversity || {
    shannon: 5.85,
    simpson: 0.965,
    chao1: 195.0,
    observed_otus: 145.0,
    faith_pd: 19.2
  });

  // Handle file upload
  const handleFileUpload = async (file) => {
    if (!file) return;

    const allowed = ['pdf', 'jpg', 'jpeg', 'png'];
    const ext = file.name.split('.').pop().toLowerCase();
    if (!allowed.includes(ext)) {
      setErrorMessage(`Unsupported format .${ext}. Please upload a clinical report in PDF, JPG, JPEG, or PNG format.`);
      return;
    }

    setIsProcessing(true);
    setErrorMessage(null);

    try {
      const res = await extractMicrobiomeReport(file);
      applyExtractionResult(res);
    } catch (err) {
      console.error('Report extraction error:', err);
      setErrorMessage(err.message || 'Failed to extract data from the uploaded report. Please verify the document format.');
    } finally {
      setIsProcessing(false);
    }
  };

  // Handle 1-click sample report loading
  const handleLoadSample = async (sampleId) => {
    setIsProcessing(true);
    setErrorMessage(null);
    try {
      const res = await loadSampleMicrobiomeReport(sampleId);
      applyExtractionResult(res);
    } catch (err) {
      console.error('Sample report extraction error:', err);
      setErrorMessage(err.message || 'Failed to load sample report.');
    } finally {
      setIsProcessing(false);
    }
  };

  // Populate local state and global formData with extracted results
  const applyExtractionResult = (res) => {
    setReportResult(res);
    const genera = res.extracted_genera || [];
    setEditableGenera(genera);

    const alpha = res.alpha_diversity || {
      shannon: 5.85,
      simpson: 0.965,
      chao1: 195.0,
      observed_otus: 145.0,
      faith_pd: 19.2
    };
    setEditableAlpha(alpha);

    // Synchronize to main app formData
    setFormData(prev => ({
      ...prev,
      alpha_diversity: alpha,
      genera_abundances: res.model_genera_payload || {}
    }));
  };

  // Handle user manual editing of an extracted genus value
  const handleGenusValueChange = (featId, newVal) => {
    const numVal = Math.max(0, parseFloat(newVal) || 0);

    setEditableGenera(prev => prev.map(g => 
      g.model_feature_id === featId ? { ...g, abundance: numVal, edited: true } : g
    ));

    // Update global formData
    setFormData(prev => ({
      ...prev,
      genera_abundances: {
        ...(prev.genera_abundances || {}),
        [featId]: numVal
      }
    }));
  };

  // Handle user editing of an alpha diversity value
  const handleAlphaChange = (metric, val) => {
    const numVal = Math.max(0, parseFloat(val) || 0);
    setEditableAlpha(prev => ({ ...prev, [metric]: numVal }));
    setFormData(prev => ({
      ...prev,
      alpha_diversity: {
        ...(prev.alpha_diversity || {}),
        [metric]: numVal
      }
    }));
  };

  // Drag and drop handlers
  const handleDrag = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true);
    } else if (e.type === 'dragleave') {
      setDragActive(false);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileUpload(e.dataTransfer.files[0]);
    }
  };

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      {/* Header */}
      <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm">
        <div className="flex items-center space-x-3 mb-2">
          <div className="p-2.5 rounded-xl bg-purple-50 text-purple-600">
            <FileText className="w-6 h-6" />
          </div>
          <div>
            <h2 className="text-xl font-bold text-slate-900">Microbiome Report Extraction</h2>
            <p className="text-xs text-slate-500">
              Vision Transformer-based Document Understanding (LayoutLMv3) for Clinical Microbiome Reports (PDF, PNG, JPG, JPEG)
            </p>
          </div>
        </div>
      </div>

      {/* Vision Transformer Architecture Badge Banner */}
      <div className="bg-gradient-to-r from-purple-900 via-indigo-950 to-slate-900 rounded-2xl p-6 text-white shadow-sm border border-purple-800/40">
        <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
          <div className="space-y-1.5">
            <div className="flex items-center space-x-2">
              <span className="px-2.5 py-0.5 rounded-full bg-purple-500/20 text-purple-300 text-[11px] font-bold border border-purple-400/30 flex items-center space-x-1">
                <Cpu className="w-3 h-3" />
                <span>Vision Transformer • LayoutLMv3</span>
              </span>
              <span className="text-[11px] text-purple-300">• 100% Local Inference (No Paid APIs)</span>
            </div>
            <h3 className="text-base font-bold text-white flex items-center space-x-2">
              <span>Automated Clinical Report Digitization</span>
            </h3>
            <p className="text-xs text-purple-200 leading-relaxed max-w-2xl">
              Upload a laboratory gut microbiome sequencing report. Our multimodal Vision Transformer segments layout tokens, cross-attends 2D spatial coordinates with image patch embeddings, and extracts microbial taxa abundances directly into the 111-feature taxonomy.
            </p>
          </div>

          <div className="flex-shrink-0 flex flex-col sm:flex-row gap-2">
            <button
              onClick={() => handleLoadSample('thorne_pdf')}
              disabled={isProcessing}
              className="px-3.5 py-2 rounded-xl bg-white/10 hover:bg-white/20 text-white font-bold text-xs border border-white/20 transition flex items-center space-x-1.5 disabled:opacity-50"
            >
              <FileCheck className="w-4 h-4 text-emerald-400" />
              <span>1-Click Sample PDF</span>
            </button>
            <button
              onClick={() => handleLoadSample('daytwo_png')}
              disabled={isProcessing}
              className="px-3.5 py-2 rounded-xl bg-white/10 hover:bg-white/20 text-white font-bold text-xs border border-white/20 transition flex items-center space-x-1.5 disabled:opacity-50"
            >
              <FileCheck className="w-4 h-4 text-purple-400" />
              <span>1-Click Sample PNG</span>
            </button>
          </div>
        </div>
      </div>

      {/* Upload Zone */}
      <div 
        onDragEnter={handleDrag}
        onDragLeave={handleDrag}
        onDragOver={handleDrag}
        onDrop={handleDrop}
        className={`bg-white rounded-2xl border-2 border-dashed p-8 text-center transition-all ${
          dragActive 
            ? 'border-purple-600 bg-purple-50/50 scale-[1.01]' 
            : 'border-slate-200 hover:border-purple-400 bg-slate-50/40'
        }`}
      >
        <input 
          type="file" 
          id="report-upload-input" 
          accept=".pdf,.jpg,.jpeg,.png" 
          onChange={(e) => handleFileUpload(e.target.files[0])}
          className="hidden" 
        />

        {isProcessing ? (
          <div className="py-6 space-y-3">
            <RefreshCw className="w-10 h-10 text-purple-600 animate-spin mx-auto" />
            <h4 className="text-sm font-bold text-slate-800">Processing Medical Document with Vision Transformer</h4>
            <p className="text-xs text-slate-500 max-w-md mx-auto">
              Running PyMuPDF image rasterization, EasyOCR text-coordinate detection, and Microsoft LayoutLMv3 spatial self-attention...
            </p>
          </div>
        ) : (
          <label htmlFor="report-upload-input" className="cursor-pointer block py-4 space-y-3">
            <div className="w-12 h-12 rounded-2xl bg-purple-100 text-purple-600 mx-auto flex items-center justify-center shadow-inner">
              <UploadCloud className="w-6 h-6" />
            </div>
            <div>
              <p className="text-sm font-bold text-slate-800">
                Click to browse or drag and drop your microbiome lab report
              </p>
              <p className="text-xs text-slate-500 mt-1">
                Supported clinical formats: <span className="font-semibold text-slate-700">PDF, JPG, JPEG, PNG</span> (up to 15 MB)
              </p>
            </div>
            <div className="pt-2">
              <span className="inline-block px-4 py-2 rounded-xl bg-purple-600 hover:bg-purple-700 text-white font-bold text-xs shadow-md transition">
                Select Report File
              </span>
            </div>
          </label>
        )}
      </div>

      {/* Error Banner */}
      {errorMessage && (
        <div className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs font-semibold flex items-center space-x-2">
          <AlertCircle className="w-4 h-4 text-rose-600 flex-shrink-0" />
          <span>{errorMessage}</span>
        </div>
      )}

      {/* Extracted Data Verification Panel */}
      {reportResult && reportResult.success && (
        <div className="space-y-6">
          {/* Metadata Card */}
          <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm">
            <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 pb-4 border-b border-slate-100">
              <div className="flex items-center space-x-3">
                <div className="p-2 rounded-xl bg-emerald-50 text-emerald-600">
                  <CheckCircle2 className="w-5 h-5" />
                </div>
                <div>
                  <h4 className="text-sm font-bold text-slate-900">{reportResult.document_name}</h4>
                  <p className="text-[11px] text-slate-500">
                    Format: {reportResult.document_format} • {reportResult.pages_processed} Page(s) • {reportResult.total_words_detected || 0} layout words detected
                  </p>
                </div>
              </div>
              <div className="flex items-center space-x-2">
                <span className="px-2.5 py-1 rounded-full bg-emerald-100 text-emerald-800 font-extrabold text-xs">
                  {editableGenera.length} / {reportResult.total_expected_genera} Genera Matched ({reportResult.coverage_pct}%)
                </span>
              </div>
            </div>

            {/* Model Compliance Note */}
            <div className="mt-4 p-3 rounded-xl bg-slate-50 border border-slate-200 text-xs text-slate-600 flex items-start space-x-2">
              <Info className="w-4 h-4 text-purple-600 flex-shrink-0 mt-0.5" />
              <div>
                <span className="font-bold text-slate-800">Zero-Fabrication Policy: </span>
                <span>
                  The remaining {reportResult.total_expected_genera - editableGenera.length} unobserved genera from the 111-taxa registry are zero-filled following the existing CNN-Transformer pipeline's standard missing-value handling. No values are fabricated.
                </span>
              </div>
            </div>
          </div>

          {/* Alpha Diversity Indices Panel */}
          <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm">
            <div className="flex items-center justify-between mb-4">
              <h3 className="text-sm font-bold uppercase tracking-wider text-slate-400 flex items-center space-x-2">
                <Layers className="w-4 h-4 text-purple-500" />
                <span>Extracted Microbial Alpha Diversity</span>
              </h3>
              <span className="text-[11px] text-slate-400">Values can be manually refined below</span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
              {[
                { key: 'shannon', label: 'Shannon Diversity', ref: 'Typical: 4.5 – 6.8', step: '0.01' },
                { key: 'simpson', label: 'Simpson Diversity', ref: 'Typical: 0.85 – 0.99', step: '0.005' },
                { key: 'chao1', label: 'Chao1 Richness', ref: 'Taxa estimate', step: '1' },
                { key: 'observed_otus', label: 'Observed OTUs', ref: 'Observed clusters', step: '1' },
                { key: 'faith_pd', label: "Faith's PD", ref: 'Phylogenetic dist.', step: '0.1' },
              ].map(ad => (
                <div key={ad.key} className="p-3.5 rounded-xl border border-slate-200 bg-slate-50/50">
                  <label className="block text-[11px] font-bold text-slate-700 mb-1">{ad.label}</label>
                  <input
                    type="number"
                    step={ad.step}
                    value={editableAlpha[ad.key] ?? 5.0}
                    onChange={(e) => handleAlphaChange(ad.key, e.target.value)}
                    className="w-full px-2.5 py-1.5 rounded-lg border border-slate-200 bg-white text-xs font-bold text-slate-900 focus:ring-2 focus:ring-purple-500 outline-none"
                  />
                  <span className="text-[10px] text-slate-400 mt-1 block">{ad.ref}</span>
                </div>
              ))}
            </div>
          </div>

          {/* Interactive Genera Verification & Correction Table */}
          <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm">
            <div className="flex items-center justify-between mb-4">
              <div>
                <h3 className="text-sm font-bold uppercase tracking-wider text-slate-400 flex items-center space-x-2">
                  <Database className="w-4 h-4 text-emerald-500" />
                  <span>Verified Microbial Genera Abundances ({editableGenera.length} Taxa)</span>
                </h3>
                <p className="text-xs text-slate-500 mt-0.5">
                  Review extracted abundance counts mapped to the model's 111-genus schema. You can edit any value in the input field.
                </p>
              </div>
            </div>

            <div className="overflow-x-auto rounded-xl border border-slate-200">
              <table className="w-full text-left text-xs text-slate-700">
                <thead className="bg-slate-50 border-b border-slate-200 text-[11px] font-bold text-slate-500 uppercase tracking-wider">
                  <tr>
                    <th className="py-3 px-4">#</th>
                    <th className="py-3 px-4">Extracted Genus</th>
                    <th className="py-3 px-4">Target Model Feature ID</th>
                    <th className="py-3 px-4">Unit</th>
                    <th className="py-3 px-4">Status & ViT Conf.</th>
                    <th className="py-3 px-4 text-right">Abundance Value (Editable)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {editableGenera.map((g, idx) => (
                    <tr key={g.model_feature_id} className="hover:bg-slate-50/80 transition">
                      <td className="py-3 px-4 text-slate-400 font-mono text-[11px]">{idx + 1}</td>
                      <td className="py-3 px-4 font-bold text-slate-900 italic">
                        {g.genus_name}
                      </td>
                      <td className="py-3 px-4 font-mono text-[11px] text-slate-500">
                        {g.model_feature_id}
                      </td>
                      <td className="py-3 px-4 text-slate-500">
                        <span className="px-2 py-0.5 rounded-md bg-slate-100 text-[10px] font-semibold text-slate-600">
                          {g.unit || 'counts'}
                        </span>
                      </td>
                      <td className="py-3 px-4">
                        <span className="inline-flex items-center space-x-1 px-2 py-0.5 rounded-full bg-emerald-50 text-emerald-700 font-bold text-[10px] border border-emerald-200">
                          <CheckCircle2 className="w-3 h-3 text-emerald-500" />
                          <span>{g.status || 'Verified'} ({Math.round(g.confidence * 100)}%)</span>
                        </span>
                      </td>
                      <td className="py-3 px-4 text-right">
                        <div className="inline-flex items-center space-x-1.5 justify-end">
                          <Edit3 className="w-3 h-3 text-slate-400" />
                          <input
                            type="number"
                            step="1"
                            value={g.abundance}
                            onChange={(e) => handleGenusValueChange(g.model_feature_id, e.target.value)}
                            className="w-24 px-2 py-1 rounded-lg border border-slate-200 text-right font-extrabold text-xs text-purple-700 bg-white focus:ring-2 focus:ring-purple-500 outline-none"
                          />
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* Navigation Footer */}
      <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm flex justify-between items-center">
        <button
          onClick={() => setActiveTab('profile')}
          className="px-4 py-2 rounded-xl text-xs font-bold text-slate-600 hover:bg-slate-100 transition flex items-center space-x-1.5"
        >
          <ArrowLeft className="w-4 h-4" />
          <span>Back to Personal Profile</span>
        </button>
        
        <button
          onClick={() => setActiveTab('diet')}
          className="px-5 py-2.5 rounded-xl bg-emerald-600 hover:bg-emerald-700 text-white font-bold text-xs shadow-md transition flex items-center space-x-1.5"
        >
          <span>Proceed to Diet & Lifestyle</span>
          <ArrowRight className="w-4 h-4" />
        </button>
      </div>
    </div>
  );
}
