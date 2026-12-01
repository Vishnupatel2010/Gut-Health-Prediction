import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from backend.app.model_service import ModelService
from backend.app.schemas import PredictionRequest

print("[1] Initializing ModelService...")
s = ModelService()
print("[2] Loaded ModelService successfully!")

print("[3] Testing sample prediction (index 0)...")
res_sample = s.predict_from_test_index(0)
print("  Sample BMQ:", res_sample['bowel_movement']['predicted_class'])
print("  Sample IBS:", res_sample['ibs']['predicted_class'])
print("  Sample IBD:", res_sample['ibd']['predicted_class'])

print("[4] Testing custom prediction with default values...")
req = PredictionRequest(age=42, sex='female', bmi=24.5, diet_type='Omnivore')
res_custom = s.predict_custom(req)
print("  Custom BMQ:", res_custom['bowel_movement']['predicted_class'])
print("  Custom IBS:", res_custom['ibs']['predicted_class'])
print("  Top 3 Genera:", [m['feature'] for m in res_custom['top_microbial_contributors'][:3]])

print("All backend services verified successfully!")
