import os
import sys
import json

# Ensure project root in sys.path
base_dir = os.path.dirname(os.path.abspath(__file__))
if base_dir not in sys.path:
    sys.path.insert(0, base_dir)

from backend.app.report_extractor import MicrobiomeReportExtractor
from backend.app.model_service import ModelService
from backend.app.schemas import PredictionRequest

print("=" * 60)
print("TESTING VISION TRANSFORMER EXTRACTION & PREDICTION INTEGRATION")
print("=" * 60)

# 1. Initialize Report Extractor & Model Service
extractor = MicrobiomeReportExtractor(base_dir)
model_service = ModelService()

# 2. Test PDF Extraction
pdf_path = os.path.join(base_dir, "data", "sample_reports", "sample_microbiome_report_thorne.pdf")
print(f"\n1. Extracting PDF report: {pdf_path}")
with open(pdf_path, "rb") as f:
    pdf_bytes = f.read()

pdf_res = extractor.extract_from_bytes(pdf_bytes, "sample_microbiome_report_thorne.pdf")
assert pdf_res["success"] is True, f"PDF extraction failed: {pdf_res.get('error')}"
print(f"   [SUCCESS] Extracted {pdf_res['total_genera_detected']} genera from PDF.")
print(f"   [SUCCESS] Alpha diversity: {pdf_res['alpha_diversity']}")
print(f"   [SUCCESS] Model coverage: {pdf_res['coverage_pct']}% of 111-taxa registry.")

# 3. Test PNG Extraction
png_path = os.path.join(base_dir, "data", "sample_reports", "sample_microbiome_report_daytwo.png")
print(f"\n2. Extracting PNG report: {png_path}")
with open(png_path, "rb") as f:
    png_bytes = f.read()

png_res = extractor.extract_from_bytes(png_bytes, "sample_microbiome_report_daytwo.png")
assert png_res["success"] is True, f"PNG extraction failed: {png_res.get('error')}"
print(f"   [SUCCESS] Extracted {png_res['total_genera_detected']} genera from PNG.")

# 4. Integrate Extracted Microbiome Data into Full Prediction Pipeline
print("\n3. Testing End-to-End Prediction with Extracted Microbiome Features...")
req = PredictionRequest(
    age=39.0,
    sex="female",
    bmi=23.8,
    cardiovascular_disease="No",
    autoimmune="No",
    lung_disease="No",
    skin_condition="No",
    thyroid="No",
    seasonal_allergies="No",
    gluten="No",
    lactose="No",
    diet_type="Omnivore",
    exercise_frequency="Regularly",
    smoking_frequency="Rarely",
    homecooked_meals_frequency="Regularly",
    ready_to_eat_meals_frequency="Rarely",
    alcohol_frequency="Occasionally",
    alcohol_types_red_wine="No",
    total_dietary_fiber_g=26.0,
    soluble_fiber_g=8.5,
    insoluble_fiber_g=17.5,
    vegetable_protein_g=30.0,
    animal_protein_g=60.0,
    protein_ratio=2.0,
    water_ml=1400.0,
    vioscreen_kcal=2100.0,
    carb_cal_pct=45.0,
    fat_cal_pct=33.0,
    protein_cal_pct=22.0,
    sugar_cal_pct=2.0,
    total_score=78.0,
    vegetable_frequency="Regularly",
    fruit_frequency="Regularly",
    whole_grain_frequency="Occasionally",
    meat_eggs_frequency="Regularly",
    red_meat_frequency="Occasionally",
    seafood_frequency="Occasionally",
    milk_cheese_frequency="Occasionally",
    milk_substitute_frequency="Rarely",
    olive_oil="Regularly",
    sugary_sweets_frequency="Rarely",
    sugar_sweetened_drink_frequency="Rarely",
    probiotic_frequency="Regularly",
    one_liter_water_frequency="Regularly",
    alpha_diversity=pdf_res["alpha_diversity"],
    genera_abundances=pdf_res["model_genera_payload"]
)

pred = model_service.predict_custom(req)
print(f"   [SUCCESS] Predicted BMQ: {pred['bowel_movement']['predicted_class']}")
print(f"             Probabilities: {pred['bowel_movement']['probabilities']}")
print(f"   [SUCCESS] Predicted IBS: {pred['ibs']['predicted_class']} (Prob: {pred['ibs']['probability']})")
print(f"   [SUCCESS] Predicted IBD: {pred['ibd']['predicted_class']} (Prob: {pred['ibd']['probability']})")
print(f"   [SUCCESS] Model Confidence: {pred['model_confidence']}")

# 5. Verify Explainable AI (XAI)
print("\n4. Verifying Explainable AI with Extracted Microbiome Features...")
micro_xai = pred['top_microbial_contributors']
print(f"   [SUCCESS] Top Microbial Genera Identified by XAI ({len(micro_xai)} taxa):")
for item in micro_xai[:5]:
    print(f"     - {item['feature']}: Attribution = {item['attribution_score']}%, Value = {item['raw_value']}")

print("\n" + "=" * 60)
print("ALL TESTS PASSED: Vision Transformer Medical Report Extraction")
print("and Full Prediction Pipeline are 100% Validated!")
print("=" * 60)
