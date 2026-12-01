import os
import pandas as pd
import numpy as np
import rdata

class DP5Extractor:
    """Extracts raw data tables and Genera abundance matrix from DP5 dataset files."""
    def __init__(self, raw_data_dir: str):
        self.raw_data_dir = raw_data_dir

    def extract_genera(self) -> pd.DataFrame:
        """Extracts genus count matrix from Genera.RData into a pandas DataFrame."""
        genera_path = os.path.join(self.raw_data_dir, "Genera.RData")
        parsed = rdata.parser.parse_file(genera_path)
        converted = rdata.conversion.convert(parsed)
        ps = converted['genera_filter']
        otu = getattr(ps, 'otu_table')
        
        genera_names = [str(g) for g in otu.coords['dim_0'].values]
        sample_ids = [str(s) for s in otu.coords['dim_1'].values]
        
        # Shape: (744 samples, 111 genera)
        otu_df = pd.DataFrame(otu.values.T, index=sample_ids, columns=genera_names)
        otu_df.index.name = 'sample_id_microbiome'
        otu_df = otu_df.reset_index()
        return otu_df

    def extract_alpha_diversity(self) -> pd.DataFrame:
        """Extracts alpha diversity indices from AlphaDiv.csv."""
        alpha_path = os.path.join(self.raw_data_dir, "AlphaDiv.csv")
        alpha_df = pd.read_csv(alpha_path, dtype={'SAMPLE_NAME': str})
        alpha_df = alpha_df.rename(columns={'SAMPLE_NAME': 'sample_id_microbiome'})
        return alpha_df

    def extract_food_groups_kcal(self) -> pd.DataFrame:
        """Extracts 31 food group caloric intake features from FoodGroupsKcal.csv."""
        food_path = os.path.join(self.raw_data_dir, "FoodGroupsKcal.csv")
        food_df = pd.read_csv(food_path, dtype={'survey_id': str})
        return food_df

    def extract_metadata(self) -> pd.DataFrame:
        """Extracts clinical, demographic, dietary, and lifestyle metadata from MetadataClean.csv."""
        meta_path = os.path.join(self.raw_data_dir, "MetadataClean.csv")
        meta_df = pd.read_csv(meta_path, dtype={'survey_id': str})
        return meta_df

    def extract_correspondence(self) -> pd.DataFrame:
        """Extracts ID correspondence from VioscreenIDsCorresp.csv."""
        corresp_path = os.path.join(self.raw_data_dir, "VioscreenIDsCorresp.csv")
        corresp_df = pd.read_csv(corresp_path, dtype=str)
        return corresp_df
