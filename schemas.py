from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field

class PredictionRequest(BaseModel):
    # Personal Profile
    age: float = Field(default=35.0, description="Age in years")
    sex: str = Field(default="female", description="Sex: male or female")
    bmi: float = Field(default=23.5, description="Body Mass Index")
    cardiovascular_disease: str = Field(default="No", description="Yes / No")
    autoimmune: str = Field(default="No", description="Yes / No")
    lung_disease: str = Field(default="No", description="Yes / No")
    skin_condition: str = Field(default="No", description="Yes / No")
    thyroid: str = Field(default="No", description="Yes / No")
    seasonal_allergies: str = Field(default="No", description="Yes / No")
    gluten: str = Field(default="No", description="Yes / No")
    lactose: str = Field(default="No", description="Yes / No")

    # Diet & Lifestyle
    diet_type: str = Field(default="Omnivore", description="Omnivore / Vegetarian / Intermediate pattern")
    exercise_frequency: str = Field(default="Regularly", description="Regularly / Occasionally / Rarely")
    smoking_frequency: str = Field(default="Rarely", description="Rarely / Occasionally / Regularly")
    homecooked_meals_frequency: str = Field(default="Regularly", description="Regularly / Occasionally / Rarely")
    ready_to_eat_meals_frequency: str = Field(default="Rarely", description="Rarely / Occasionally / Regularly")
    alcohol_frequency: str = Field(default="Occasionally", description="Occasionally / Regularly / Rarely")
    alcohol_types_red_wine: str = Field(default="No", description="Yes / No")
    
    # Nutrition values
    total_dietary_fiber_g: float = Field(default=22.5, description="Dietary fiber in grams")
    soluble_fiber_g: float = Field(default=7.5, description="Soluble fiber in grams")
    insoluble_fiber_g: float = Field(default=15.0, description="Insoluble fiber in grams")
    vegetable_protein_g: float = Field(default=25.0, description="Vegetable protein in grams")
    animal_protein_g: float = Field(default=60.0, description="Animal protein in grams")
    protein_ratio: float = Field(default=2.4, description="Animal to Vegetable protein ratio")
    water_ml: float = Field(default=800.0, description="Daily water intake in ml")
    vioscreen_kcal: float = Field(default=1950.0, description="Total daily calories")
    carb_cal_pct: float = Field(default=45.0, description="Percent calories from carbs")
    fat_cal_pct: float = Field(default=35.0, description="Percent calories from fat")
    protein_cal_pct: float = Field(default=20.0, description="Percent calories from protein")
    sugar_cal_pct: float = Field(default=2.0, description="Percent calories from added sugar")
    total_score: float = Field(default=72.0, description="Diet quality total score")

    # Dietary consumption frequencies
    vegetable_frequency: str = Field(default="Regularly")
    fruit_frequency: str = Field(default="Regularly")
    whole_grain_frequency: str = Field(default="Occasionally")
    meat_eggs_frequency: str = Field(default="Regularly")
    red_meat_frequency: str = Field(default="Occasionally")
    seafood_frequency: str = Field(default="Occasionally")
    milk_cheese_frequency: str = Field(default="Occasionally")
    milk_substitute_frequency: str = Field(default="Rarely")
    olive_oil: str = Field(default="Regularly")
    sugary_sweets_frequency: str = Field(default="Rarely")
    sugar_sweetened_drink_frequency: str = Field(default="Rarely")
    probiotic_frequency: str = Field(default="Occasionally")
    one_liter_water_frequency: str = Field(default="Regularly")

    # Optional Food Groups Kcal dict (if not provided, defaults to average)
    food_groups_kcal: Optional[Dict[str, float]] = None

    # Optional Microbiome inputs (if not provided, median healthy baseline is used)
    alpha_diversity: Optional[Dict[str, float]] = None
    genera_abundances: Optional[Dict[str, float]] = None

class PredictionResponse(BaseModel):
    bowel_movement: Dict[str, Any]
    ibs: Dict[str, Any]
    ibd: Dict[str, Any]
    top_microbial_contributors: List[Dict[str, Any]]
    top_diet_health_contributors: List[Dict[str, Any]]
    transformer_attention_profile: List[float]
    model_confidence: str
    clinical_disclaimer: str

class ModelInfoResponse(BaseModel):
    architecture: str
    horizontal_flow: str
    input_microbiome_dim: int
    input_health_dim: int
    total_usable_samples: int
    best_validation_loss: float
    benchmark_metrics: Dict[str, Any]
    feature_schema: Dict[str, Any]
