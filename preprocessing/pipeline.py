import os
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.utils.class_weight import compute_class_weight

class GutHealthPreprocessor:
    """End-to-end preprocessing pipeline for multimodal gut health data preventing data leakage."""
    def __init__(self, processed_data_dir: str, saved_models_dir: str):
        self.processed_data_dir = processed_data_dir
        self.saved_models_dir = saved_models_dir
        os.makedirs(saved_models_dir, exist_ok=True)

        with open(os.path.join(processed_data_dir, "feature_schema.json")) as f:
            self.schema = json.load(f)

        self.genera_cols = self.schema['microbiome_genera']
        self.alpha_cols = self.schema['microbiome_alpha_diversity']
        self.food_cols = self.schema['diet_food_groups_kcal']
        
        # Categorical vs Numerical splits in Health, Diet metadata, Lifestyle
        self.cat_cols = [
            'SEX', 'CARDIOVASCULAR_DISEASE', 'AUTOIMMUNE', 'LUNG_DISEASE',
            'SKIN_CONDITION', 'THYROID', 'SEASONAL_ALLERGIES', 'GLUTEN', 'LACTOSE',
            'DIET_TYPE', 'VEGETABLE_FREQUENCY', 'FRUIT_FREQUENCY', 'WHOLE_GRAIN_FREQUENCY',
            'MEAT_EGGS_FREQUENCY', 'RED_MEAT_FREQUENCY', 'SEAFOOD_FREQUENCY',
            'MILK_CHEESE_FREQUENCY', 'MILK_SUBSTITUTE_FREQUENCY', 'OLIVE_OIL',
            'SUGARY_SWEETS_FREQUENCY', 'SUGAR_SWEETENED_DRINK_FREQUENCY',
            'PROBIOTIC_FREQUENCY', 'ONE_LITER_OF_WATER_A_DAY_FREQUENCY',
            'EXERCISE_FREQUENCY', 'SMOKING_FREQUENCY', 'HOMECOOKED_MEALS_FREQUENCY',
            'READY_TO_EAT_MEALS_FREQUENCY', 'ALCOHOL_FREQUENCY', 'ALCOHOL_TYPES_RED_WINE'
        ]

        self.num_cols = [
            'AGE_YEARS', 'BMI',
            'Total_Dietary_Fiber_in_g', 'Soluble_Dietary_Fiber_in_g', 'Insoluble_Dietary_Fiber_in_g',
            'Vegetable_Protein_in_g', 'Animal_Protein_in_g', 'Protein_Ratio',
            'Water__tap_or_bottled_', 'VIOSCREEN_KCAL',
            'Percent_of_calories_from_Carbohydrate', 'Percent_of_calories_from_Fat',
            'Percent_of_calories_from_Protein', 'Percent_of_calories_from_Added_Sugar',
            'TotalScore'
        ] + self.food_cols

        # Fitted components
        self.alpha_scaler = StandardScaler()
        self.num_imputer = SimpleImputer(strategy='median')
        self.num_scaler = StandardScaler()
        self.cat_imputer = SimpleImputer(strategy='most_frequent')
        self.cat_encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        
        self.cat_encoded_feature_names = []
        self.is_fitted = False

    def transform_microbiome(self, df: pd.DataFrame) -> np.ndarray:
        """Total Sum Scaling (relative abundance) + log10 transform for genera + scaled alpha diversity."""
        # 1. Genera relative abundance + log10 transform
        genera_counts = df[self.genera_cols].values.astype(np.float32)
        sample_sums = genera_counts.sum(axis=1, keepdims=True)
        sample_sums[sample_sums == 0] = 1.0
        rel_abund = genera_counts / sample_sums
        log_rel_abund = np.log10(rel_abund + 1e-5)

        # 2. Alpha diversity
        alpha_vals = df[self.alpha_cols].values.astype(np.float32)
        if self.is_fitted:
            alpha_scaled = self.alpha_scaler.transform(alpha_vals)
        else:
            alpha_scaled = self.alpha_scaler.fit_transform(alpha_vals)

        # Concatenate: (N, 111 + 5 = 116)
        micro_features = np.concatenate([log_rel_abund, alpha_scaled], axis=1).astype(np.float32)
        return micro_features

    def transform_health_diet_lifestyle(self, df: pd.DataFrame) -> np.ndarray:
        """Imputes and scales numerical features and one-hot encodes categoricals."""
        # Numerical
        num_vals = df[self.num_cols].values.astype(np.float32)
        if self.is_fitted:
            num_imp = self.num_imputer.transform(num_vals)
            num_scaled = self.num_scaler.transform(num_imp)
        else:
            num_imp = self.num_imputer.fit_transform(num_vals)
            num_scaled = self.num_scaler.fit_transform(num_imp)

        # Categorical
        cat_vals = df[self.cat_cols].astype(str).values
        if self.is_fitted:
            cat_imp = self.cat_imputer.transform(cat_vals)
            cat_enc = self.cat_encoder.transform(cat_imp)
        else:
            cat_imp = self.cat_imputer.fit_transform(cat_vals)
            cat_enc = self.cat_encoder.fit_transform(cat_imp)
            self.cat_encoded_feature_names = self.cat_encoder.get_feature_names_out(self.cat_cols).tolist()

        # Concatenate: (N, num_features + cat_features)
        hdl_features = np.concatenate([num_scaled, cat_enc], axis=1).astype(np.float32)
        return hdl_features

    def encode_targets(self, df: pd.DataFrame):
        """Encodes target columns and produces validity masks for multi-task loss."""
        N = len(df)
        
        # Target 1: Bowel Movement Quality (3 classes: Normal=0, Constipated=1, Diarrhea=2)
        bmq_map = {'Normal (3-4)': 0, 'Constipated (1-2)': 1, 'Diarrhea (5-7)': 2}
        y_bmq = np.zeros(N, dtype=np.int64)
        mask_bmq = np.zeros(N, dtype=np.float32)
        for i, val in enumerate(df['BOWEL_MOVEMENT_QUALITY']):
            if pd.notna(val) and val in bmq_map:
                y_bmq[i] = bmq_map[val]
                mask_bmq[i] = 1.0

        # Target 2: IBS (Binary: No=0, Yes=1)
        y_ibs = np.zeros(N, dtype=np.float32)
        mask_ibs = np.zeros(N, dtype=np.float32)
        for i, val in enumerate(df['IBS']):
            if pd.notna(val) and str(val).strip().lower() in ['yes', 'no']:
                y_ibs[i] = 1.0 if str(val).strip().lower() == 'yes' else 0.0
                mask_ibs[i] = 1.0

        # Target 3: IBD (Binary: No=0, Yes=1)
        y_ibd = np.zeros(N, dtype=np.float32)
        mask_ibd = np.zeros(N, dtype=np.float32)
        for i, val in enumerate(df['IBD']):
            if pd.notna(val) and str(val).strip().lower() in ['yes', 'no']:
                y_ibd[i] = 1.0 if str(val).strip().lower() == 'yes' else 0.0
                mask_ibd[i] = 1.0

        return {
            'y_bmq': y_bmq, 'mask_bmq': mask_bmq,
            'y_ibs': y_ibs, 'mask_ibs': mask_ibs,
            'y_ibd': y_ibd, 'mask_ibd': mask_ibd
        }

    def fit_and_process_splits(self, df: pd.DataFrame, test_size=0.10, val_size=0.10, random_state=42):
        """Splits data first, fits transformers only on train, and generates clean datasets."""
        # Stratify by Bowel Movement Quality (Normal: 582, Diarrhea: 90, Constipated: 53, Missing: 19)
        strat_col = df['BOWEL_MOVEMENT_QUALITY'].fillna('Missing')

        train_val_df, test_df = train_test_split(
            df, test_size=test_size, random_state=random_state, stratify=strat_col
        )
        
        # Second split for validation
        strat_val = train_val_df['BOWEL_MOVEMENT_QUALITY'].fillna('Missing')
        rel_val_size = val_size / (1.0 - test_size)
        train_df, val_df = train_test_split(
            train_val_df, test_size=rel_val_size, random_state=random_state, stratify=strat_val
        )

        print(f"Data Split: Train={len(train_df)} ({len(train_df)/len(df)*100:.1f}%), "
              f"Val={len(val_df)} ({len(val_df)/len(df)*100:.1f}%), "
              f"Test={len(test_df)} ({len(test_df)/len(df)*100:.1f}%)")

        # FIT strictly on train_df
        self.is_fitted = False
        X_micro_train = self.transform_microbiome(train_df)
        X_health_train = self.transform_health_diet_lifestyle(train_df)
        self.is_fitted = True

        # TRANSFORM validation and test
        X_micro_val = self.transform_microbiome(val_df)
        X_health_val = self.transform_health_diet_lifestyle(val_df)

        X_micro_test = self.transform_microbiome(test_df)
        X_health_test = self.transform_health_diet_lifestyle(test_df)

        # Targets
        targets_train = self.encode_targets(train_df)
        targets_val = self.encode_targets(val_df)
        targets_test = self.encode_targets(test_df)

        # Compute Class Weights for training
        valid_bmq_train = targets_train['y_bmq'][targets_train['mask_bmq'] == 1.0]
        bmq_classes = np.array([0, 1, 2])
        bmq_weights = compute_class_weight('balanced', classes=bmq_classes, y=valid_bmq_train)
        
        # IBS pos_weight
        valid_ibs_train = targets_train['y_ibs'][targets_train['mask_ibs'] == 1.0]
        n_pos = np.sum(valid_ibs_train == 1.0)
        n_neg = np.sum(valid_ibs_train == 0.0)
        ibs_pos_weight = float(n_neg / max(n_pos, 1.0))

        # Bundle everything
        processed_bundle = {
            'train': {
                'X_micro': X_micro_train, 'X_health': X_health_train,
                'targets': targets_train, 'ids': train_df[['sample_id_microbiome', 'survey_id']].to_dict(orient='records')
            },
            'val': {
                'X_micro': X_micro_val, 'X_health': X_health_val,
                'targets': targets_val, 'ids': val_df[['sample_id_microbiome', 'survey_id']].to_dict(orient='records')
            },
            'test': {
                'X_micro': X_micro_test, 'X_health': X_health_test,
                'targets': targets_test, 'ids': test_df[['sample_id_microbiome', 'survey_id']].to_dict(orient='records')
            },
            'meta': {
                'micro_dim': X_micro_train.shape[1],
                'health_dim': X_health_train.shape[1],
                'bmq_class_weights': bmq_weights.tolist(),
                'ibs_pos_weight': ibs_pos_weight,
                'cat_encoded_feature_names': self.cat_encoded_feature_names,
                'num_cols': self.num_cols,
                'cat_cols': self.cat_cols,
                'genera_cols': self.genera_cols,
                'alpha_cols': self.alpha_cols
            }
        }

        # Save processed bundle and fitted pipeline
        bundle_path = os.path.join(self.processed_data_dir, "processed_tensors_bundle.joblib")
        joblib.dump(processed_bundle, bundle_path)
        
        pipeline_path = os.path.join(self.saved_models_dir, "preprocessor.joblib")
        joblib.dump(self, pipeline_path)

        meta_json_path = os.path.join(self.saved_models_dir, "feature_meta.json")
        with open(meta_json_path, "w") as f:
            json.dump({
                'micro_dim': X_micro_train.shape[1],
                'health_dim': X_health_train.shape[1],
                'bmq_class_weights': bmq_weights.tolist(),
                'ibs_pos_weight': ibs_pos_weight,
                'num_features': len(self.num_cols),
                'cat_features': len(self.cat_encoded_feature_names),
                'total_health_features': X_health_train.shape[1]
            }, f, indent=2)

        print(f"Preprocessing completed!")
        print(f"  Microbiome input dimension: {X_micro_train.shape[1]}")
        print(f"  Health/Diet/Lifestyle dimension: {X_health_train.shape[1]}")
        print(f"  Bowel Movement Quality Class Weights: {bmq_weights.round(3).tolist()}")
        print(f"  IBS Positive Weight: {ibs_pos_weight:.3f}")
        print(f"  Saved preprocessor to: {pipeline_path}")
        print(f"  Saved processed bundle to: {bundle_path}")

        return processed_bundle

if __name__ == '__main__':
    proc_dir = r"c:\Users\kodur\OneDrive\Desktop\VII Sem\Major project\model\gut-health-prediction\data\processed"
    models_dir = r"c:\Users\kodur\OneDrive\Desktop\VII Sem\Major project\model\gut-health-prediction\saved_models"
    df = pd.read_csv(os.path.join(proc_dir, "merged_dataset.csv"))
    preprocessor = GutHealthPreprocessor(proc_dir, models_dir)
    preprocessor.fit_and_process_splits(df)
