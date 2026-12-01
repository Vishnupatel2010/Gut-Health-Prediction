import os
import json
import pandas as pd
import numpy as np
from preprocessing.data_extractor import DP5Extractor

class DP5IDMatcher:
    """Matches IDs across multimodal tables and constructs unified processed dataset."""
    def __init__(self, raw_data_dir: str, processed_data_dir: str):
        self.extractor = DP5Extractor(raw_data_dir)
        self.processed_data_dir = processed_data_dir
        os.makedirs(processed_data_dir, exist_ok=True)

    def run_matching_and_merge(self) -> pd.DataFrame:
        print("[1/5] Extracting raw tables...")
        genera_df = self.extractor.extract_genera()
        alpha_df = self.extractor.extract_alpha_diversity()
        food_df = self.extractor.extract_food_groups_kcal()
        meta_df = self.extractor.extract_metadata()
        corresp_df = self.extractor.extract_correspondence()

        print(f"  Genera table shape: {genera_df.shape}")
        print(f"  Alpha diversity shape: {alpha_df.shape}")
        print(f"  Food groups shape: {food_df.shape}")
        print(f"  Metadata shape: {meta_df.shape}")
        print(f"  Correspondence shape: {corresp_df.shape}")

        print("[2/5] Filtering correspondence mapping for microbiome samples...")
        # Samples with sequenced microbiome
        corresp_micro = corresp_df.dropna(subset=['sample_id_microbiome']).copy()
        corresp_micro['sample_id_microbiome'] = corresp_micro['sample_id_microbiome'].str.strip()
        corresp_micro['survey_id'] = corresp_micro['survey_id'].str.strip()
        print(f"  Available microbiome participants in correspondence: {len(corresp_micro)}")

        print("[3/5] Merging Microbiome Branch (111 Genera + 5 Alpha Diversity)...")
        # Merge Genera and AlphaDiv
        microbiome_df = pd.merge(genera_df, alpha_df, on='sample_id_microbiome', how='inner')
        print(f"  Merged microbiome features shape: {microbiome_df.shape} (744 expected)")
        assert len(microbiome_df) == 744, f"Expected 744 matched microbiome samples, got {len(microbiome_df)}"

        print("[4/5] Merging with Survey Data via Correspondence...")
        # Merge correspondence with microbiome
        micro_with_corresp = pd.merge(corresp_micro, microbiome_df, on='sample_id_microbiome', how='inner')
        print(f"  Microbiome with correspondence shape: {micro_with_corresp.shape}")

        # Merge with food groups
        micro_food = pd.merge(micro_with_corresp, food_df, on='survey_id', how='inner')
        print(f"  After food groups merge shape: {micro_food.shape}")

        # Select relevant health, diet, lifestyle, and target columns from MetadataClean
        # Target columns: BOWEL_MOVEMENT_QUALITY, IBS, IBD
        # Feature columns:
        lifestyle_features = [
            'EXERCISE_FREQUENCY', 'SMOKING_FREQUENCY', 'HOMECOOKED_MEALS_FREQUENCY',
            'READY_TO_EAT_MEALS_FREQUENCY', 'ALCOHOL_FREQUENCY', 'ALCOHOL_TYPES_RED_WINE'
        ]
        
        health_features = [
            'AGE_YEARS', 'SEX', 'BMI', 'CARDIOVASCULAR_DISEASE', 'AUTOIMMUNE',
            'LUNG_DISEASE', 'SKIN_CONDITION', 'THYROID', 'SEASONAL_ALLERGIES',
            'GLUTEN', 'LACTOSE'
        ]
        
        diet_metadata_features = [
            'DIET_TYPE', 'Total_Dietary_Fiber_in_g', 'Soluble_Dietary_Fiber_in_g',
            'Insoluble_Dietary_Fiber_in_g', 'Vegetable_Protein_in_g', 'Animal_Protein_in_g',
            'Protein_Ratio', 'Water__tap_or_bottled_', 'VIOSCREEN_KCAL',
            'Percent_of_calories_from_Carbohydrate', 'Percent_of_calories_from_Fat',
            'Percent_of_calories_from_Protein', 'Percent_of_calories_from_Added_Sugar',
            'TotalScore', 'VEGETABLE_FREQUENCY', 'FRUIT_FREQUENCY', 'WHOLE_GRAIN_FREQUENCY',
            'MEAT_EGGS_FREQUENCY', 'RED_MEAT_FREQUENCY', 'SEAFOOD_FREQUENCY',
            'MILK_CHEESE_FREQUENCY', 'MILK_SUBSTITUTE_FREQUENCY', 'OLIVE_OIL',
            'SUGARY_SWEETS_FREQUENCY', 'SUGAR_SWEETENED_DRINK_FREQUENCY',
            'PROBIOTIC_FREQUENCY', 'ONE_LITER_OF_WATER_A_DAY_FREQUENCY'
        ]

        target_columns = ['BOWEL_MOVEMENT_QUALITY', 'IBS', 'IBD']

        meta_selected_cols = ['survey_id'] + lifestyle_features + health_features + diet_metadata_features + target_columns
        meta_subset = meta_df[meta_selected_cols].copy()

        # Merge with metadata
        full_merged = pd.merge(micro_food, meta_subset, on='survey_id', how='inner')
        print(f"  Final unified merged dataset shape: {full_merged.shape}")
        assert len(full_merged) == 744, f"Expected 744 total matched samples, got {len(full_merged)}"

        print("[5/5] Saving processed tables...")
        # Save individual modalities and full merged
        genera_cols = [c for c in genera_df.columns if c != 'sample_id_microbiome']
        alpha_cols = ['shannon', 'observed_otus', 'chao1', 'simpson', 'faith_pd']
        food_cols = [c for c in food_df.columns if c != 'survey_id']

        genera_df.to_csv(os.path.join(self.processed_data_dir, "genera_abundance.csv"), index=False)
        alpha_df.to_csv(os.path.join(self.processed_data_dir, "alpha_diversity.csv"), index=False)
        food_df.to_csv(os.path.join(self.processed_data_dir, "food_groups_kcal.csv"), index=False)
        full_merged.to_csv(os.path.join(self.processed_data_dir, "merged_dataset.csv"), index=False)

        # Save feature schema metadata
        schema = {
            "microbiome_genera": genera_cols,
            "microbiome_alpha_diversity": alpha_cols,
            "diet_food_groups_kcal": food_cols,
            "diet_metadata": diet_metadata_features,
            "lifestyle": lifestyle_features,
            "health": health_features,
            "targets": target_columns,
            "total_samples": len(full_merged),
            "num_genera": len(genera_cols),
            "num_alpha_div": len(alpha_cols),
            "num_food_groups": len(food_cols)
        }
        with open(os.path.join(self.processed_data_dir, "feature_schema.json"), "w") as f:
            json.dump(schema, f, indent=2)

        print("ID Matching and Merging completed successfully! 744 samples matched across all modalities.")
        return full_merged

if __name__ == '__main__':
    raw_dir = r"c:\Users\kodur\OneDrive\Desktop\VII Sem\Major project\model\gut-health-prediction\data\raw\dp5"
    proc_dir = r"c:\Users\kodur\OneDrive\Desktop\VII Sem\Major project\model\gut-health-prediction\data\processed"
    matcher = DP5IDMatcher(raw_dir, proc_dir)
    matcher.run_matching_and_merge()
