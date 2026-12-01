import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import torch

# Ensure paths
current_dir = os.path.dirname(os.path.abspath(__file__)) # backend/app
backend_dir = os.path.dirname(current_dir) # backend
project_root = os.path.dirname(backend_dir) # gut-health-prediction
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from models.cnn_transformer import GutHealthCNNTransformer
from preprocessing.pipeline import GutHealthPreprocessor
import __main__
__main__.GutHealthPreprocessor = GutHealthPreprocessor
from explainability.shap_explainer import GutHealthExplainer
from backend.app.schemas import PredictionRequest, PredictionResponse

class ModelService:
    """Singleton service for model loading, data transformation, and inference."""
    def __init__(self):
        self.project_root = project_root
        self.saved_models_dir = os.path.join(project_root, "saved_models")
        self.processed_dir = os.path.join(project_root, "data", "processed")
        self.eval_dir = os.path.join(project_root, "evaluation")

        self.model_path = os.path.join(self.saved_models_dir, "best_multitask_model.pt")
        self.preprocessor_path = os.path.join(self.saved_models_dir, "preprocessor.joblib")
        self.bundle_path = os.path.join(self.processed_dir, "processed_tensors_bundle.joblib")
        self.schema_path = os.path.join(self.processed_dir, "feature_schema.json")
        self.eval_path = os.path.join(self.eval_dir, "evaluation_report.json")

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load Preprocessor and Schema
        self.preprocessor: GutHealthPreprocessor = joblib.load(self.preprocessor_path)
        with open(self.schema_path) as f:
            self.schema = json.load(f)

        # Load Explainer
        self.explainer = GutHealthExplainer(self.model_path, self.preprocessor_path, device='cpu')
        
        # Load processed bundle for fast sample retrieval
        self.bundle = joblib.load(self.bundle_path)
        
        # Load evaluation report
        if os.path.exists(self.eval_path):
            with open(self.eval_path) as f:
                self.eval_report = json.load(f)
        else:
            self.eval_report = {}

        # Baseline average values for missing fields
        raw_merged = pd.read_csv(os.path.join(self.processed_dir, "merged_dataset.csv"))
        self.default_food_groups = raw_merged[self.schema['diet_food_groups_kcal']].median().to_dict()
        self.default_alpha = raw_merged[self.schema['microbiome_alpha_diversity']].median().to_dict()
        self.default_genera = raw_merged[self.schema['microbiome_genera']].median().to_dict()

    def get_model_info(self):
        return {
            "architecture": "Hybrid 1D CNN + Multi-Head Self-Attention Transformer Encoder with Multi-Task Heads",
            "horizontal_flow": "Microbiome (116) -> 1D CNN -> Transformer -> Attn Pooling (64) + Health/Diet/Lifestyle (149) -> MLP (64) => Fusion (128) -> Shared Latent (64) => [Head 1: BMQ (3-class), Head 2: IBS (Binary), Head 3: IBD (Binary)]",
            "input_microbiome_dim": self.explainer.meta.get('micro_dim', 116),
            "input_health_dim": self.explainer.meta.get('health_dim', 149),
            "total_usable_samples": 744,
            "best_validation_loss": self.eval_report.get('validation_loss', 2.193),
            "benchmark_metrics": self.eval_report.get('test_metrics', {}),
            "feature_schema": self.schema
        }

    def get_sample_options(self):
        """Returns sample IDs and ground truth classes from the test set for quick testing."""
        test_samples = []
        ids = self.bundle['test']['ids']
        targets = self.bundle['test']['targets']
        bmq_labels = ["Normal (3-4)", "Constipated (1-2)", "Diarrhea (5-7)"]
        
        for idx in range(min(15, len(ids))):
            is_valid_bmq = targets['mask_bmq'][idx] == 1.0
            bmq_name = bmq_labels[int(targets['y_bmq'][idx])] if is_valid_bmq else "Unknown"
            ibs_name = "IBS Positive" if targets['y_ibs'][idx] == 1.0 else "IBS Negative"
            test_samples.append({
                "index": idx,
                "sample_id": ids[idx]['sample_id_microbiome'],
                "survey_id": ids[idx]['survey_id'],
                "actual_bowel_movement": bmq_name,
                "actual_ibs": ibs_name,
                "actual_ibd": "IBD Negative"
            })
        return test_samples

    def predict_from_test_index(self, index: int):
        """Runs prediction and XAI on a genuine held-out test sample."""
        if index < 0 or index >= len(self.bundle['test']['X_micro']):
            index = 0
        xm = self.bundle['test']['X_micro'][index:index+1]
        xh = self.bundle['test']['X_health'][index:index+1]
        
        explanation = self.explainer.explain_instance(xm, xh, top_k=8)
        
        # Confidence assessment
        max_bmq_p = max(explanation['prediction']['bowel_movement']['probabilities'].values())
        conf_level = "High Confidence" if max_bmq_p > 0.65 else ("Moderate Confidence" if max_bmq_p > 0.45 else "Low Confidence")
        
        return {
            "bowel_movement": explanation['prediction']['bowel_movement'],
            "ibs": explanation['prediction']['ibs'],
            "ibd": explanation['prediction']['ibd'],
            "top_microbial_contributors": explanation['top_microbial_contributors'],
            "top_diet_health_contributors": explanation['top_diet_health_contributors'],
            "transformer_attention_profile": explanation['transformer_attention_profile'],
            "model_confidence": conf_level,
            "clinical_disclaimer": "This tool is a research-grade predictive framework powered by deep learning and microbiome sequencing. It is NOT intended as a diagnostic device or replacement for formal clinical consultation."
        }

    def predict_custom(self, req: PredictionRequest):
        """Builds DataFrame from user input, applies preprocessing, and runs model."""
        # 1. Dietary & Health metadata dictionary
        data_row = {
            'AGE_YEARS': req.age,
            'SEX': req.sex,
            'BMI': req.bmi,
            'CARDIOVASCULAR_DISEASE': req.cardiovascular_disease,
            'AUTOIMMUNE': req.autoimmune,
            'LUNG_DISEASE': req.lung_disease,
            'SKIN_CONDITION': req.skin_condition,
            'THYROID': req.thyroid,
            'SEASONAL_ALLERGIES': req.seasonal_allergies,
            'GLUTEN': req.gluten,
            'LACTOSE': req.lactose,
            'DIET_TYPE': req.diet_type,
            'EXERCISE_FREQUENCY': req.exercise_frequency,
            'SMOKING_FREQUENCY': req.smoking_frequency,
            'HOMECOOKED_MEALS_FREQUENCY': req.homecooked_meals_frequency,
            'READY_TO_EAT_MEALS_FREQUENCY': req.ready_to_eat_meals_frequency,
            'ALCOHOL_FREQUENCY': req.alcohol_frequency,
            'ALCOHOL_TYPES_RED_WINE': req.alcohol_types_red_wine,
            'Total_Dietary_Fiber_in_g': req.total_dietary_fiber_g,
            'Soluble_Dietary_Fiber_in_g': req.soluble_fiber_g,
            'Insoluble_Dietary_Fiber_in_g': req.insoluble_fiber_g,
            'Vegetable_Protein_in_g': req.vegetable_protein_g,
            'Animal_Protein_in_g': req.animal_protein_g,
            'Protein_Ratio': req.protein_ratio,
            'Water__tap_or_bottled_': req.water_ml,
            'VIOSCREEN_KCAL': req.vioscreen_kcal,
            'Percent_of_calories_from_Carbohydrate': req.carb_cal_pct,
            'Percent_of_calories_from_Fat': req.fat_cal_pct,
            'Percent_of_calories_from_Protein': req.protein_cal_pct,
            'Percent_of_calories_from_Added_Sugar': req.sugar_cal_pct,
            'TotalScore': req.total_score,
            'VEGETABLE_FREQUENCY': req.vegetable_frequency,
            'FRUIT_FREQUENCY': req.fruit_frequency,
            'WHOLE_GRAIN_FREQUENCY': req.whole_grain_frequency,
            'MEAT_EGGS_FREQUENCY': req.meat_eggs_frequency,
            'RED_MEAT_FREQUENCY': req.red_meat_frequency,
            'SEAFOOD_FREQUENCY': req.seafood_frequency,
            'MILK_CHEESE_FREQUENCY': req.milk_cheese_frequency,
            'MILK_SUBSTITUTE_FREQUENCY': req.milk_substitute_frequency,
            'OLIVE_OIL': req.olive_oil,
            'SUGARY_SWEETS_FREQUENCY': req.sugary_sweets_frequency,
            'SUGAR_SWEETENED_DRINK_FREQUENCY': req.sugar_sweetened_drink_frequency,
            'PROBIOTIC_FREQUENCY': req.probiotic_frequency,
            'ONE_LITER_OF_WATER_A_DAY_FREQUENCY': req.one_liter_water_frequency
        }

        # 2. Food Groups Kcal
        food_dict = req.food_groups_kcal if req.food_groups_kcal else self.default_food_groups
        for fg, val in food_dict.items():
            if fg in self.schema['diet_food_groups_kcal']:
                data_row[fg] = val
        for fg in self.schema['diet_food_groups_kcal']:
            if fg not in data_row:
                data_row[fg] = self.default_food_groups.get(fg, 50.0)

        # 3. Alpha Diversity
        alpha_dict = req.alpha_diversity if req.alpha_diversity else self.default_alpha
        for ad, val in alpha_dict.items():
            if ad in self.schema['microbiome_alpha_diversity']:
                data_row[ad] = val
        for ad in self.schema['microbiome_alpha_diversity']:
            if ad not in data_row:
                data_row[ad] = self.default_alpha.get(ad, 5.0)

        # 4. Genera Abundances
        genera_dict = req.genera_abundances if req.genera_abundances else self.default_genera
        for g, val in genera_dict.items():
            if g in self.schema['microbiome_genera']:
                data_row[g] = val
        for g in self.schema['microbiome_genera']:
            if g not in data_row:
                data_row[g] = self.default_genera.get(g, 0.0)

        df_single = pd.DataFrame([data_row])

        # Apply preprocessor
        xm = self.preprocessor.transform_microbiome(df_single)
        xh = self.preprocessor.transform_health_diet_lifestyle(df_single)

        explanation = self.explainer.explain_instance(xm, xh, top_k=8)
        
        max_bmq_p = max(explanation['prediction']['bowel_movement']['probabilities'].values())
        conf_level = "High Confidence" if max_bmq_p > 0.65 else ("Moderate Confidence" if max_bmq_p > 0.45 else "Low Confidence")

        return {
            "bowel_movement": explanation['prediction']['bowel_movement'],
            "ibs": explanation['prediction']['ibs'],
            "ibd": explanation['prediction']['ibd'],
            "top_microbial_contributors": explanation['top_microbial_contributors'],
            "top_diet_health_contributors": explanation['top_diet_health_contributors'],
            "transformer_attention_profile": explanation['transformer_attention_profile'],
            "model_confidence": conf_level,
            "clinical_disclaimer": "This tool is a research-grade predictive framework powered by deep learning and microbiome sequencing. It is NOT intended as a diagnostic device or replacement for formal clinical consultation."
        }
