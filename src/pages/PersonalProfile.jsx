import React from 'react';
import { User, HeartPulse, ShieldAlert, ArrowRight, ArrowLeft } from 'lucide-react';

export default function PersonalProfile({ formData, setFormData, setActiveTab }) {
  const handleChange = (e) => {
    const { name, value } = e.target;
    setFormData(prev => ({
      ...prev,
      [name]: e.target.type === 'number' ? parseFloat(value) || 0 : value
    }));
  };

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      {/* Header */}
      <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm">
        <div className="flex items-center space-x-3 mb-2">
          <div className="p-2.5 rounded-xl bg-blue-50 text-blue-600">
            <User className="w-6 h-6" />
          </div>
          <div>
            <h2 className="text-xl font-bold text-slate-900">Personal Health Profile</h2>
            <p className="text-xs text-slate-500">
              Individual demographic metrics, clinical history, and dietary sensitivities (Branch B Features)
            </p>
          </div>
        </div>
      </div>

      {/* Profile Form */}
      <div className="bg-white rounded-2xl border border-slate-200 p-6 shadow-sm space-y-6">
        {/* Section 1: Demographics */}
        <div>
          <h3 className="text-sm font-bold uppercase tracking-wider text-slate-400 mb-4 flex items-center space-x-2">
            <span>1. Biometrics & Demographics</span>
          </h3>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-5">
            <div>
              <label className="block text-xs font-bold text-slate-700 mb-1.5">Age (Years)</label>
              <input
                type="number"
                name="age"
                value={formData.age}
                onChange={handleChange}
                min="18"
                max="100"
                className="w-full px-3.5 py-2.5 rounded-xl border border-slate-200 text-sm focus:ring-2 focus:ring-emerald-500 focus:border-emerald-500 outline-none transition"
              />
            </div>

            <div>
              <label className="block text-xs font-bold text-slate-700 mb-1.5">Sex</label>
              <select
                name="sex"
                value={formData.sex}
                onChange={handleChange}
                className="w-full px-3.5 py-2.5 rounded-xl border border-slate-200 text-sm focus:ring-2 focus:ring-emerald-500 focus:border-emerald-500 outline-none transition"
              >
                <option value="female">Female</option>
                <option value="male">Male</option>
              </select>
            </div>

            <div>
              <label className="block text-xs font-bold text-slate-700 mb-1.5">Body Mass Index (BMI)</label>
              <input
                type="number"
                step="0.1"
                name="bmi"
                value={formData.bmi}
                onChange={handleChange}
                min="14"
                max="50"
                className="w-full px-3.5 py-2.5 rounded-xl border border-slate-200 text-sm focus:ring-2 focus:ring-emerald-500 focus:border-emerald-500 outline-none transition"
              />
              <span className="text-[11px] text-slate-400 mt-1 block">Normal range: 18.5 – 24.9</span>
            </div>
          </div>
        </div>

        <hr className="border-slate-100" />

        {/* Section 2: Clinical Conditions */}
        <div>
          <h3 className="text-sm font-bold uppercase tracking-wider text-slate-400 mb-4 flex items-center space-x-2">
            <HeartPulse className="w-4 h-4 text-rose-500" />
            <span>2. Diagnosed Health Conditions</span>
          </h3>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
            {[
              { id: 'cardiovascular_disease', label: 'Cardiovascular Disease' },
              { id: 'autoimmune', label: 'Autoimmune Condition' },
              { id: 'lung_disease', label: 'Chronic Lung Disease' },
              { id: 'skin_condition', label: 'Skin Condition (Eczema / Psoriasis)' },
              { id: 'thyroid', label: 'Thyroid Disorder' },
              { id: 'seasonal_allergies', label: 'Seasonal Allergies' },
            ].map(cond => (
              <div key={cond.id} className="p-3.5 rounded-xl border border-slate-100 bg-slate-50/50 hover:bg-slate-50 transition">
                <label className="block text-xs font-semibold text-slate-700 mb-2">{cond.label}</label>
                <div className="flex space-x-3">
                  <label className="inline-flex items-center text-xs font-medium cursor-pointer">
                    <input
                      type="radio"
                      name={cond.id}
                      value="No"
                      checked={formData[cond.id] === 'No'}
                      onChange={handleChange}
                      className="text-emerald-600 focus:ring-emerald-500"
                    />
                    <span className="ml-1.5 text-slate-600">No</span>
                  </label>
                  <label className="inline-flex items-center text-xs font-medium cursor-pointer">
                    <input
                      type="radio"
                      name={cond.id}
                      value="Yes"
                      checked={formData[cond.id] === 'Yes'}
                      onChange={handleChange}
                      className="text-emerald-600 focus:ring-emerald-500"
                    />
                    <span className="ml-1.5 text-slate-600">Yes</span>
                  </label>
                </div>
              </div>
            ))}
          </div>
        </div>

        <hr className="border-slate-100" />

        {/* Section 3: Food Sensitivities */}
        <div>
          <h3 className="text-sm font-bold uppercase tracking-wider text-slate-400 mb-4 flex items-center space-x-2">
            <ShieldAlert className="w-4 h-4 text-amber-500" />
            <span>3. Dietary Sensitivities & Intolerances</span>
          </h3>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div className="p-3.5 rounded-xl border border-slate-100 bg-slate-50/50">
              <label className="block text-xs font-semibold text-slate-700 mb-2">Gluten Sensitivity / Celiac History</label>
              <div className="flex space-x-4">
                <label className="inline-flex items-center text-xs font-medium cursor-pointer">
                  <input
                    type="radio"
                    name="gluten"
                    value="No"
                    checked={formData.gluten === 'No'}
                    onChange={handleChange}
                    className="text-emerald-600 focus:ring-emerald-500"
                  />
                  <span className="ml-1.5 text-slate-600">No (Tolerates Gluten)</span>
                </label>
                <label className="inline-flex items-center text-xs font-medium cursor-pointer">
                  <input
                    type="radio"
                    name="gluten"
                    value="Yes"
                    checked={formData.gluten === 'Yes'}
                    onChange={handleChange}
                    className="text-emerald-600 focus:ring-emerald-500"
                  />
                  <span className="ml-1.5 text-slate-600">Yes (Gluten Sensitive)</span>
                </label>
              </div>
            </div>

            <div className="p-3.5 rounded-xl border border-slate-100 bg-slate-50/50">
              <label className="block text-xs font-semibold text-slate-700 mb-2">Lactose Intolerance</label>
              <div className="flex space-x-4">
                <label className="inline-flex items-center text-xs font-medium cursor-pointer">
                  <input
                    type="radio"
                    name="lactose"
                    value="No"
                    checked={formData.lactose === 'No'}
                    onChange={handleChange}
                    className="text-emerald-600 focus:ring-emerald-500"
                  />
                  <span className="ml-1.5 text-slate-600">No (Tolerates Dairy)</span>
                </label>
                <label className="inline-flex items-center text-xs font-medium cursor-pointer">
                  <input
                    type="radio"
                    name="lactose"
                    value="Yes"
                    checked={formData.lactose === 'Yes'}
                    onChange={handleChange}
                    className="text-emerald-600 focus:ring-emerald-500"
                  />
                  <span className="ml-1.5 text-slate-600">Yes (Lactose Intolerant)</span>
                </label>
              </div>
            </div>
          </div>
        </div>

        {/* Navigation buttons */}
        <div className="flex justify-between items-center pt-4 border-t border-slate-100">
          <button
            onClick={() => setActiveTab('dashboard')}
            className="px-4 py-2 rounded-xl text-xs font-bold text-slate-600 hover:bg-slate-100 transition flex items-center space-x-1.5"
          >
            <ArrowLeft className="w-4 h-4" />
            <span>Back to Dashboard</span>
          </button>
          
          <button
            onClick={() => setActiveTab('microbiome')}
            className="px-5 py-2.5 rounded-xl bg-emerald-600 hover:bg-emerald-700 text-white font-bold text-xs shadow-md transition flex items-center space-x-1.5"
          >
            <span>Proceed to Microbiome Input</span>
            <ArrowRight className="w-4 h-4" />
          </button>
        </div>
      </div>
    </div>
  );
}
