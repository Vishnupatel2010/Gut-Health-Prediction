import React from 'react';
import { Utensils, Droplets, Flame, Dumbbell, ArrowRight, ArrowLeft } from 'lucide-react';

export default function DietLifestyle({ formData, setFormData, setActiveTab, onRunPrediction, isPredicting, errorMessage }) {
  const handleChange = (e) => {
    const { name, value, type } = e.target;
    setFormData(prev => ({
      ...prev,
      [name]: type === 'number' ? parseFloat(value) || 0 : value
    }));
  };

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      {/* Header */}
      <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm">
        <div className="flex items-center space-x-3 mb-2">
          <div className="p-2.5 rounded-xl bg-emerald-50 text-emerald-600">
            <Utensils className="w-6 h-6" />
          </div>
          <div>
            <h2 className="text-xl font-bold text-slate-900">Dietary Habits & Lifestyle Factors</h2>
            <p className="text-xs text-slate-500">
              Nutrient macros, caloric breakdowns, food frequencies, and physical activity habits
            </p>
          </div>
        </div>
      </div>

      <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm space-y-6">
        {/* Section 1: Dietary Macro Breakdown */}
        <div>
          <h3 className="text-sm font-bold uppercase tracking-wider text-slate-400 mb-4 flex items-center space-x-2">
            <Flame className="w-4 h-4 text-amber-500" />
            <span>1. Nutritional Macros & Caloric Profile</span>
          </h3>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-5">
            <div>
              <label className="block text-xs font-bold text-slate-700 mb-1.5">Dietary Type</label>
              <select
                name="diet_type"
                value={formData.diet_type}
                onChange={handleChange}
                className="w-full px-3.5 py-2.5 rounded-xl border border-slate-200 text-sm focus:ring-2 focus:ring-emerald-500 outline-none"
              >
                <option value="Omnivore">Omnivore</option>
                <option value="Vegetarian">Vegetarian</option>
                <option value="Intermediate pattern">Intermediate Pattern</option>
              </select>
            </div>

            <div>
              <label className="block text-xs font-bold text-slate-700 mb-1.5">Total Dietary Fiber (g/day)</label>
              <input
                type="number"
                step="0.5"
                name="total_dietary_fiber_g"
                value={formData.total_dietary_fiber_g}
                onChange={handleChange}
                className="w-full px-3.5 py-2.5 rounded-xl border border-slate-200 text-sm focus:ring-2 focus:ring-emerald-500 outline-none"
              />
              <span className="text-[11px] text-slate-400 mt-1 block">Recommended: ≥25g / day</span>
            </div>

            <div>
              <label className="block text-xs font-bold text-slate-700 mb-1.5">Daily Water Intake (ml/day)</label>
              <input
                type="number"
                step="50"
                name="water_ml"
                value={formData.water_ml}
                onChange={handleChange}
                className="w-full px-3.5 py-2.5 rounded-xl border border-slate-200 text-sm focus:ring-2 focus:ring-emerald-500 outline-none"
              />
              <span className="text-[11px] text-slate-400 mt-1 block">Bottled or Tap Water</span>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-4 gap-4 mt-4">
            <div>
              <label className="block text-xs font-semibold text-slate-600 mb-1">Total Calories (kcal)</label>
              <input
                type="number"
                name="vioscreen_kcal"
                value={formData.vioscreen_kcal}
                onChange={handleChange}
                className="w-full px-3 py-2 rounded-xl border border-slate-200 text-sm"
              />
            </div>
            <div>
              <label className="block text-xs font-semibold text-slate-600 mb-1">Carbohydrates (%)</label>
              <input
                type="number"
                step="0.5"
                name="carb_cal_pct"
                value={formData.carb_cal_pct}
                onChange={handleChange}
                className="w-full px-3 py-2 rounded-xl border border-slate-200 text-sm"
              />
            </div>
            <div>
              <label className="block text-xs font-semibold text-slate-600 mb-1">Total Fat (%)</label>
              <input
                type="number"
                step="0.5"
                name="fat_cal_pct"
                value={formData.fat_cal_pct}
                onChange={handleChange}
                className="w-full px-3 py-2 rounded-xl border border-slate-200 text-sm"
              />
            </div>
            <div>
              <label className="block text-xs font-semibold text-slate-600 mb-1">Protein (%)</label>
              <input
                type="number"
                step="0.5"
                name="protein_cal_pct"
                value={formData.protein_cal_pct}
                onChange={handleChange}
                className="w-full px-3 py-2 rounded-xl border border-slate-200 text-sm"
              />
            </div>
          </div>
        </div>

        <hr className="border-slate-100" />

        {/* Section 2: Dietary Frequencies */}
        <div>
          <h3 className="text-sm font-bold uppercase tracking-wider text-slate-400 mb-4">
            2. Food Consumption Frequencies
          </h3>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            {[
              { id: 'vegetable_frequency', label: 'Vegetables Intake' },
              { id: 'fruit_frequency', label: 'Fresh Fruits Intake' },
              { id: 'whole_grain_frequency', label: 'Whole Grains & Cereals' },
              { id: 'meat_eggs_frequency', label: 'Poultry & Eggs' },
              { id: 'red_meat_frequency', label: 'Red Meat Consumption' },
              { id: 'probiotic_frequency', label: 'Probiotics (Yogurt / Fermented)' },
            ].map(item => (
              <div key={item.id}>
                <label className="block text-xs font-semibold text-slate-700 mb-1">{item.label}</label>
                <select
                  name={item.id}
                  value={formData[item.id]}
                  onChange={handleChange}
                  className="w-full px-3 py-2 rounded-xl border border-slate-200 text-xs font-medium focus:ring-2 focus:ring-emerald-500 outline-none"
                >
                  <option value="Regularly">Regularly (Daily / ≥4x wk)</option>
                  <option value="Occasionally">Occasionally (1–3x wk)</option>
                  <option value="Rarely">Rarely (&lt;1x wk / Never)</option>
                </select>
              </div>
            ))}
          </div>
        </div>

        <hr className="border-slate-100" />

        {/* Section 3: Lifestyle Habits */}
        <div>
          <h3 className="text-sm font-bold uppercase tracking-wider text-slate-400 mb-4 flex items-center space-x-2">
            <Dumbbell className="w-4 h-4 text-emerald-500" />
            <span>3. Lifestyle & Behavioral Factors</span>
          </h3>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1">Physical Exercise</label>
              <select
                name="exercise_frequency"
                value={formData.exercise_frequency}
                onChange={handleChange}
                className="w-full px-3 py-2 rounded-xl border border-slate-200 text-xs font-medium"
              >
                <option value="Regularly">Regularly</option>
                <option value="Occasionally">Occasionally</option>
                <option value="Rarely">Rarely</option>
              </select>
            </div>

            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1">Homecooked Meals</label>
              <select
                name="homecooked_meals_frequency"
                value={formData.homecooked_meals_frequency}
                onChange={handleChange}
                className="w-full px-3 py-2 rounded-xl border border-slate-200 text-xs font-medium"
              >
                <option value="Regularly">Regularly</option>
                <option value="Occasionally">Occasionally</option>
                <option value="Rarely">Rarely</option>
              </select>
            </div>

            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1">Smoking Frequency</label>
              <select
                name="smoking_frequency"
                value={formData.smoking_frequency}
                onChange={handleChange}
                className="w-full px-3 py-2 rounded-xl border border-slate-200 text-xs font-medium"
              >
                <option value="Rarely">Rarely / Never</option>
                <option value="Occasionally">Occasionally</option>
                <option value="Regularly">Regularly</option>
              </select>
            </div>

            <div>
              <label className="block text-xs font-semibold text-slate-700 mb-1">Alcohol Consumption</label>
              <select
                name="alcohol_frequency"
                value={formData.alcohol_frequency}
                onChange={handleChange}
                className="w-full px-3 py-2 rounded-xl border border-slate-200 text-xs font-medium"
              >
                <option value="Occasionally">Occasionally</option>
                <option value="Regularly">Regularly</option>
                <option value="Rarely">Rarely / None</option>
              </select>
            </div>
          </div>
        </div>

        {/* Error notification if prediction fails */}
        {errorMessage && (
          <div className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs font-semibold flex items-center space-x-2">
            <span className="font-bold">Error:</span>
            <span>{errorMessage}</span>
          </div>
        )}

        {/* Action Button */}
        <div className="flex justify-between items-center pt-6 mt-6 border-t border-slate-100">
          <button
            onClick={() => setActiveTab('microbiome')}
            className="px-4 py-2 rounded-xl text-xs font-bold text-slate-600 hover:bg-slate-100 transition flex items-center space-x-1.5"
          >
            <ArrowLeft className="w-4 h-4" />
            <span>Back to Microbiome Input</span>
          </button>
          
          <button
            onClick={onRunPrediction}
            disabled={isPredicting}
            className={`px-6 py-3 rounded-xl font-black text-sm shadow-lg transition flex items-center space-x-2 ${
              isPredicting
                ? 'bg-emerald-400 text-white cursor-wait'
                : 'bg-gradient-to-r from-emerald-600 to-teal-600 hover:from-emerald-700 hover:to-teal-700 text-white shadow-emerald-600/20 active:scale-95'
            }`}
          >
            <span>{isPredicting ? 'Running CNN–Transformer Model...' : 'Execute Multimodal Prediction'}</span>
            <ArrowRight className="w-4 h-4" />
          </button>
        </div>
      </div>
    </div>
  );
}
