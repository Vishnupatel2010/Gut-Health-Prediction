import React from 'react';
import { 
  Activity, 
  Dna, 
  User, 
  Utensils, 
  BarChart3, 
  Sparkles, 
  Layers, 
  CheckCircle2, 
  AlertCircle,
  Eye
} from 'lucide-react';

export default function Navbar({ activeTab, setActiveTab, backendStatus, onQuickSample }) {
  const navItems = [
    { id: 'dashboard', label: 'Dashboard', icon: Layers },
    { id: 'profile', label: 'Personal Profile', icon: User },
    { id: 'microbiome', label: 'Microbiome Input', icon: Dna },
    { id: 'diet', label: 'Diet & Lifestyle', icon: Utensils },
    { id: 'prediction', label: 'Gut Prediction', icon: Activity },
    { id: 'xai', label: 'Explainable AI', icon: Sparkles },
    { id: 'endoscopy', label: 'Endoscopic Vision', icon: Eye },
    { id: 'performance', label: 'Model Performance', icon: BarChart3 },
  ];

  return (
    <header className="sticky top-0 z-50 bg-white/95 backdrop-blur-md border-b border-slate-200 shadow-sm">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex items-center justify-between h-16">
          {/* Logo & Title */}
          <div className="flex items-center space-x-3 cursor-pointer" onClick={() => setActiveTab('dashboard')}>
            <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-emerald-600 to-teal-500 flex items-center justify-center text-white shadow-md shadow-emerald-500/20">
              <Dna className="w-6 h-6 animate-pulse" />
            </div>
            <div>
              <span className="text-lg font-black tracking-tight text-slate-900 block leading-none">
                GUT HEALTH <span className="text-emerald-600">INTELLIGENCE</span>
              </span>
              <span className="text-xs font-semibold text-slate-500 tracking-wider uppercase block mt-1">
                CNN–Transformer Multimodal Framework
              </span>
            </div>
          </div>

          {/* Navigation Tabs */}
          <nav className="hidden lg:flex items-center space-x-1">
            {navItems.map((item) => {
              const Icon = item.icon;
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setActiveTab(item.id)}
                  className={`flex items-center space-x-2 px-3 py-2 rounded-lg text-sm font-semibold transition-all duration-200 ${
                    isActive
                      ? 'bg-emerald-50 text-emerald-700 shadow-sm border border-emerald-200'
                      : 'text-slate-600 hover:text-slate-900 hover:bg-slate-100'
                  }`}
                >
                  <Icon className={`w-4 h-4 ${isActive ? 'text-emerald-600' : 'text-slate-400'}`} />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>

          {/* Quick Action & Status */}
          <div className="flex items-center space-x-3">
            <button
              onClick={onQuickSample}
              className="hidden sm:inline-flex items-center space-x-1.5 px-3 py-1.5 rounded-lg text-xs font-bold bg-gradient-to-r from-emerald-600 to-teal-600 text-white shadow-sm hover:from-emerald-700 hover:to-teal-700 transition"
              title="Loads genuine test sample from the clinical cohort"
            >
              <Activity className="w-3.5 h-3.5" />
              <span>1-Click Test Sample</span>
            </button>

            {/* Backend Indicator */}
            <div className="flex items-center space-x-1.5 text-xs font-semibold px-2.5 py-1 rounded-full border bg-slate-50">
              {backendStatus === 'online' ? (
                <>
                  <span className="w-2 h-2 rounded-full bg-emerald-500 animate-ping" />
                  <span className="text-emerald-700">API Live</span>
                </>
              ) : (
                <>
                  <AlertCircle className="w-3.5 h-3.5 text-amber-500" />
                  <span className="text-amber-700">Connecting</span>
                </>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Mobile Submenu */}
      <div className="lg:hidden flex overflow-x-auto py-2 px-4 space-x-2 border-t border-slate-100 bg-slate-50 text-xs">
        {navItems.map((item) => (
          <button
            key={item.id}
            onClick={() => setActiveTab(item.id)}
            className={`whitespace-nowrap px-3 py-1.5 rounded-md font-medium ${
              activeTab === item.id ? 'bg-emerald-600 text-white' : 'bg-white text-slate-600'
            }`}
          >
            {item.label}
          </button>
        ))}
      </div>
    </header>
  );
}
