import React, { useState, useEffect } from 'react';
import Navbar from './components/Navbar';
import Dashboard from './pages/Dashboard';
import PersonalProfile from './pages/PersonalProfile';
import MicrobiomeInput from './pages/MicrobiomeInput';
import DietLifestyle from './pages/DietLifestyle';
import PredictionResults from './pages/PredictionResults';
import ExplainableAI from './pages/ExplainableAI';
import EndoscopicVision from './pages/EndoscopicVision';
import ModelPerformance from './pages/ModelPerformance';
import { 
  checkBackendHealth, 
  fetchModelInfo, 
  fetchSampleOptions, 
  predictSample, 
  predictCustom 
} from './services/api';

export default function App() {
  const [activeTab, setActiveTab] = useState('dashboard');
  const [backendStatus, setBackendStatus] = useState('connecting');
  const [modelInfo, setModelInfo] = useState(null);
  const [sampleOptions, setSampleOptions] = useState([]);
  const [prediction, setPrediction] = useState(null);
  const [isLoadingPrediction, setIsLoadingPrediction] = useState(false);
  const [errorMessage, setErrorMessage] = useState(null);

  // Default Form State
  const [formData, setFormData] = useState({
    // Personal Profile
    age: 38,
    sex: 'female',
    bmi: 24.2,
    cardiovascular_disease: 'No',
    autoimmune: 'No',
    lung_disease: 'No',
    skin_condition: 'No',
    thyroid: 'No',
    seasonal_allergies: 'No',
    gluten: 'No',
    lactose: 'No',

    // Diet & Lifestyle
    diet_type: 'Omnivore',
    exercise_frequency: 'Regularly',
    smoking_frequency: 'Rarely',
    homecooked_meals_frequency: 'Regularly',
    ready_to_eat_meals_frequency: 'Rarely',
    alcohol_frequency: 'Occasionally',
    alcohol_types_red_wine: 'No',
    total_dietary_fiber_g: 24.5,
    soluble_fiber_g: 8.0,
    insoluble_fiber_g: 16.5,
    vegetable_protein_g: 28.0,
    animal_protein_g: 65.0,
    protein_ratio: 2.3,
    water_ml: 1200.0,
    vioscreen_kcal: 2050.0,
    carb_cal_pct: 42.0,
    fat_cal_pct: 35.0,
    protein_cal_pct: 23.0,
    sugar_cal_pct: 2.5,
    total_score: 75.0,
    vegetable_frequency: 'Regularly',
    fruit_frequency: 'Regularly',
    whole_grain_frequency: 'Occasionally',
    meat_eggs_frequency: 'Regularly',
    red_meat_frequency: 'Occasionally',
    seafood_frequency: 'Occasionally',
    milk_cheese_frequency: 'Occasionally',
    milk_substitute_frequency: 'Rarely',
    olive_oil: 'Regularly',
    sugary_sweets_frequency: 'Rarely',
    sugar_sweetened_drink_frequency: 'Rarely',
    probiotic_frequency: 'Regularly',
    one_liter_water_frequency: 'Regularly',

    // Microbiome
    alpha_diversity: {
      shannon: 5.85,
      simpson: 0.965,
      chao1: 195.0,
      observed_otus: 145.0,
      faith_pd: 19.2
    },
    genera_abundances: {}
  });

  // Check health and load initial metadata
  // Auto-probe backend health and initialize metadata
  useEffect(() => {
    let isMounted = true;
    let intervalId;

    async function checkHealthAndLoad() {
      try {
        const health = await checkBackendHealth();
        if (!isMounted) return;
        setBackendStatus(health.status);

        if (health.status === 'online') {
          if (!modelInfo) {
            const [info, options] = await Promise.all([
              fetchModelInfo(),
              fetchSampleOptions(),
            ]);
            if (isMounted) {
              setModelInfo(info);
              setSampleOptions(options);
            }
          }
          if (!prediction) {
            try {
              const initialPred = await predictSample(0);
              if (isMounted) setPrediction(initialPred);
            } catch (pErr) {
              // initial preview optional
            }
          }
        }
      } catch (err) {
        if (isMounted) setBackendStatus('offline');
      }
    }

    checkHealthAndLoad();
    intervalId = setInterval(checkHealthAndLoad, 4000);

    return () => {
      isMounted = false;
      clearInterval(intervalId);
    };
  }, [modelInfo, prediction]);

  // Handler for custom prediction execution
  const handleRunPrediction = async () => {
    setIsLoadingPrediction(true);
    setErrorMessage(null);
    try {
      const pred = await predictCustom(formData);
      setPrediction(pred);
      setActiveTab('prediction');
      window.scrollTo({ top: 0, behavior: 'smooth' });
    } catch (err) {
      console.error('Prediction failed:', err);
      setErrorMessage(err.message || 'Prediction execution failed. Please verify the FastAPI backend is running on http://127.0.0.1:8000.');
    } finally {
      setIsLoadingPrediction(false);
    }
  };

  // Handler for loading a clinical test sample
  const handleSelectSample = async (index) => {
    setIsLoadingPrediction(true);
    setErrorMessage(null);
    try {
      const pred = await predictSample(index);
      setPrediction(pred);
      setActiveTab('prediction');
      window.scrollTo({ top: 0, behavior: 'smooth' });
    } catch (err) {
      console.error('Sample prediction failed:', err);
      setErrorMessage(err.message || 'Failed to load test sample.');
    } finally {
      setIsLoadingPrediction(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-50 flex flex-col">
      <Navbar
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        backendStatus={backendStatus}
        onQuickSample={() => handleSelectSample(0)}
      />

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8">
        {errorMessage && (
          <div className="mb-6 p-4 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs font-semibold flex items-center justify-between">
            <span>{errorMessage}</span>
            <button onClick={() => setErrorMessage(null)} className="text-rose-600 hover:text-rose-900 font-bold ml-4">
              Dismiss
            </button>
          </div>
        )}

        {activeTab === 'dashboard' && (
          <Dashboard
            setActiveTab={setActiveTab}
            onQuickSample={() => handleSelectSample(0)}
            modelInfo={modelInfo}
          />
        )}

        {activeTab === 'profile' && (
          <PersonalProfile
            formData={formData}
            setFormData={setFormData}
            setActiveTab={setActiveTab}
          />
        )}

        {activeTab === 'microbiome' && (
          <MicrobiomeInput
            formData={formData}
            setFormData={setFormData}
            setActiveTab={setActiveTab}
          />
        )}

        {activeTab === 'diet' && (
          <DietLifestyle
            formData={formData}
            setFormData={setFormData}
            setActiveTab={setActiveTab}
            onRunPrediction={handleRunPrediction}
            isPredicting={isLoadingPrediction}
            errorMessage={errorMessage}
          />
        )}

        {activeTab === 'prediction' && (
          <PredictionResults
            prediction={prediction}
            sampleOptions={sampleOptions}
            onSelectSample={handleSelectSample}
            setActiveTab={setActiveTab}
            isLoading={isLoadingPrediction}
          />
        )}

        {activeTab === 'xai' && (
          <ExplainableAI
            prediction={prediction}
            setActiveTab={setActiveTab}
          />
        )}

        {activeTab === 'endoscopy' && (
          <EndoscopicVision />
        )}

        {activeTab === 'performance' && (
          <ModelPerformance
            modelInfo={modelInfo}
          />
        )}
      </main>

      <footer className="bg-white border-t border-slate-200 py-6 text-center text-xs text-slate-500">
        <p className="font-semibold text-slate-700">
          GUT HEALTH INTELLIGENCE • B.Tech Major Project
        </p>
        <p className="text-[11px] text-slate-400 mt-1">
          Hybrid Deep Learning and Transformer-Based Multimodal Feature Fusion Framework • Powered by PyTorch & FastAPI
        </p>
      </footer>
    </div>
  );
}
