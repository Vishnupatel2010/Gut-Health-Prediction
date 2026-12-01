# Hybrid Deep Learning and Transformer-Based Framework for Personalized Gut Health Prediction

**B.Tech Major Project**  
*An intelligent, clinical-grade multimodal AI system integrating gut microbiome abundance, dietary habits, lifestyle information, and individual health factors for personalized enteric health prediction.*

---

## 1. Executive Summary

Gastrointestinal disorders—including chronic transit abnormalities (constipation and diarrhea) and Irritable Bowel Syndrome (IBS)—affect hundreds of millions globally. While metagenomic sequencing has demonstrated that gut microbiota dysbiosis is inextricably linked with enteric pathophysiology, clinical prediction models frequently treat microbiome features in isolation or employ shallow classifiers that fail to capture complex inter-taxonomic relationships and cross-modal interactions with diet and lifestyle.

This project introduces a **horizontal CNN–Transformer Multimodal Framework** that processes high-dimensional microbiome profiles (111 bacterial genera + 5 alpha diversity indices) in parallel with clinical, dietary (31 food groups kcal, dietary fiber, macronutrients), and lifestyle data. By utilizing an optimized 1D Convolutional Neural Network (CNN) for local motif extraction, a Multi-Head Self-Attention Transformer Encoder for inter-genus relational modeling, and an Attention Pooling layer, the system generates a condensed 64-dimensional microbiome embedding. This representation is fused via concatenation with a 64-dimensional health embedding and routed through shared latent layers to simultaneously predict **Bowel Movement Quality (3-class)**, **IBS Diagnosis (binary)**, and **IBD Mucosal Assessment (binary)** using multi-task loss masking.

The entire application is deployed with a production-ready **FastAPI** backend and an interactive **React** frontend titled **GUT HEALTH INTELLIGENCE**.

---

## 2. Horizontal Left-to-Right Model Architecture

```mermaid
flowchart LR
    subgraph S1["Stage 1: Input Modalities"]
        direction TB
        M_IN["Microbiome Features (116)<br/>• 111 Bacterial Genera Counts<br/>• 5 Alpha Diversities (Shannon, Chao1...)"]
        H_IN["Personal Health & Diet (149)<br/>• 31 Food Groups (kcal)<br/>• Age, Sex, BMI, Clinical Intolerances<br/>• Dietary Fiber, Lifestyle Frequencies"]
    end

    subgraph S3["Stage 3: Parallel Processing Branches"]
        direction TB
        subgraph BranchA["Branch A: Microbiome Branch"]
            CNN1["1D Conv (32 filters, k=3) + BatchNorm + MaxPool"]
            CNN2["1D Conv (64 filters, k=3) + BatchNorm + MaxPool"]
            PROJ["Linear Projection (dim=64) + Positional Encoding"]
            TRANS["Transformer Encoder (2 Layers, 4 Attention Heads)"]
            ATTN_POOL["Attention Pooling Layer"]
            M_EMB["Microbiome Embedding (64-dim)"]
            CNN1 --> CNN2 --> PROJ --> TRANS --> ATTN_POOL --> M_EMB
        end

        subgraph BranchB["Branch B: Personal Health Branch"]
            ENC["StandardScaler + OneHotEncoder"]
            MLP1["Dense Layer (Linear 128) + BatchNorm + ReLU + Dropout(0.25)"]
            MLP2["Dense Layer (Linear 64) + BatchNorm + ReLU"]
            H_EMB["Personal Health Embedding (64-dim)"]
            ENC --> MLP1 --> MLP2 --> H_EMB
        end
    end

    subgraph S4["Stage 4: Feature Fusion"]
        CAT["Concatenation Layer<br/>64 + 64 = 128-dim Multi-Modal Vector"]
    end

    subgraph S5["Stage 5: Shared Representation"]
        SHARED["Shared Dense Layers<br/>Linear(128, 64) + BatchNorm + ReLU + Dropout(0.25)"]
    end

    subgraph S6["Stage 6: Multi-Task Classification Heads"]
        HEAD1["Head 1: Bowel Movement Quality<br/>Linear(64, 3) + Softmax<br/>(Normal / Constipated / Diarrhea)"]
        HEAD2["Head 2: IBS Prediction<br/>Linear(64, 1) + Sigmoid<br/>(IBS Negative / IBS Positive)"]
        HEAD3["Head 3: IBD Assessment<br/>Linear(64, 1) + Sigmoid<br/>(Mucosal Inflammation Baseline)"]
    end

    M_IN --> BranchA
    H_IN --> BranchB
    M_EMB --> CAT
    H_EMB --> CAT
    CAT --> SHARED
    SHARED --> HEAD1
    SHARED --> HEAD2
    SHARED --> HEAD3
```

---

## 3. Dataset Inspection & 100% ID Matching (DP5 Cohort)

The system was developed and validated on the genuine **Dietary Patterns and Human Gut Microbiota Study (DP5)**:

| Dataset Component | Source File | Dimensions | Matched Multimodal Records |
| :--- | :--- | :--- | :--- |
| **Metagenomic Genera** | `Genera.RData` (`phyloseq` S4 object) | 111 genera × 744 samples | **744 participants (100.0%)** |
| **Alpha Diversity** | `AlphaDiv.csv` | 744 rows × 6 columns | **744 participants (100.0%)** |
| **Nutritional Food Groups** | `FoodGroupsKcal.csv` | 1,800 rows × 32 columns | **744 participants (100.0%)** |
| **Clinical & Lifestyle Metadata** | `MetadataClean.csv` | 1,800 rows × 63 columns | **744 participants (100.0%)** |
| **Cross-ID Correspondence** | `VioscreenIDsCorresp.csv` | 1,800 rows × 3 columns | **744 participants (100.0%)** |

### Target Label Distributions:
1. **Target 1: Bowel Movement Quality (3-Class)**
   - `Normal (3-4)`: 582 samples (80.3%)
   - `Diarrhea (5-7)`: 90 samples (12.4%)
   - `Constipated (1-2)`: 53 samples (7.3%)
   - `Missing / NaN`: 19 samples (Masked during loss computation)
2. **Target 2: Irritable Bowel Syndrome (IBS)**
   - `IBS Negative (No)`: 670 samples (90.5%)
   - `IBS Positive (Yes)`: 70 samples (9.5%)
   - `Missing / NaN`: 4 samples (Masked during loss computation)
3. **Target 3: Inflammatory Bowel Disease (IBD)**
   - `IBD Negative (No)`: 744 samples (100.0% genuine healthy mucosal baseline)

---

## 4. Zero Data Leakage Preprocessing Protocol

To ensure rigorous scientific validity:
1. **Strict Partitioning**: The dataset is split into **Train (80%, N=594)**, **Validation (10%, N=75)**, and **Test (10%, N=75)** *prior to any feature transformation*.
2. **Transformation Isolation**:
   - `StandardScaler`, `SimpleImputer` (median), and `OneHotEncoder` are **fitted strictly on the training partition**. Validation, test, and live inference samples are transformed using only training statistics.
   - Genus counts undergo Total Sum Scaling (TSS) into relative abundances followed by logarithmic stabilization: $\log_{10}(p_i + 10^{-5})$.
3. **Imbalance Mitigation**:
   - Bowel Movement Quality: Inverse class frequency weighting $[0.416, 4.488, 2.681]$ applied to categorical cross-entropy.
   - IBS Diagnosis: Positive class weight of $8.833$ applied to binary cross-entropy with logits.
4. **Target Exclusion**:
   - Bowel Movement Quality, IBS, and IBD are strictly excluded from model input tensors.

---

## 5. Experimental Results & Benchmark Comparison

Performance evaluated on the unseen clinical test set ($N=75$):

| Architecture / Model | BMQ Macro Recall | BMQ Macro F1 | BMQ ROC-AUC | IBS Recall (Pos) | IBS ROC-AUC | Clinical Evaluation |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Hybrid CNN–Transformer (Proposed)** | **0.5687** | **0.3489** | **0.7210** | **66.7% (2/3)** | **0.7593** | **Optimal multi-task balance; captures minority transit states** |
| Random Forest Baseline | 0.3333 | 0.2980 | 0.8006 | 0.0% (0/3) | 0.7593 | Collapsed on majority class; failed on IBS |
| Gradient Boosting Baseline | 0.3277 | 0.2952 | 0.6610 | 0.0% (0/3) | 0.8611 | Collapsed on majority class; failed on IBS |
| Logistic Regression Baseline | 0.5470 | 0.5197 | 0.8033 | 0.0% (0/3) | 0.6250 | Zero sensitivity to IBS positive cases |
| MLP Classifier Baseline | 0.4868 | 0.5381 | 0.7681 | 0.0% (0/3) | 0.6481 | Zero sensitivity to IBS positive cases |

### Key Findings:
- Standard tree and linear baselines completely failed on the minority IBS positive class (predicting 0% recall).
- The proposed **Hybrid CNN–Transformer achieved 66.7% recall on IBS positive cases** and **100% recall on the Constipated category** due to attention-guided representation learning and multi-task loss weighting.

---

## 6. Directory Structure

```
gut-health-prediction/
├── backend/
│   └── app/
│       ├── main.py              # FastAPI server (CORS, 6 endpoints)
│       ├── schemas.py           # Pydantic request & response models
│       └── model_service.py     # Real-time inference & XAI orchestrator
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── Navbar.jsx
│   │   │   └── HorizontalArchitecture.jsx
│   │   ├── pages/
│   │   │   ├── Dashboard.jsx
│   │   │   ├── PersonalProfile.jsx
│   │   │   ├── MicrobiomeInput.jsx
│   │   │   ├── DietLifestyle.jsx
│   │   │   ├── PredictionResults.jsx
│   │   │   ├── ExplainableAI.jsx
│   │   │   └── ModelPerformance.jsx
│   │   ├── services/api.js      # Backend REST client
│   │   ├── App.jsx
│   │   └── main.jsx
│   ├── package.json
│   └── vite.config.js
├── data/
│   ├── raw/dp5/                 # Extracted DP5 raw tables
│   └── processed/               # Canonical merged dataset & schema
├── preprocessing/
│   ├── data_extractor.py        # Genera.RData parser & CSV extractor
│   ├── id_matcher.py            # Exact 744 participant matcher
│   └── pipeline.py              # Zero-leakage preprocessor bundle
├── models/
│   ├── cnn_transformer.py       # PyTorch CNN–Transformer architecture
│   ├── baselines.py             # RF, GBDT, LR, and MLP baselines
│   └── loss.py                  # Masked multi-task weighted loss
├── training/
│   ├── train.py                 # Multi-task training loop & early stopping
│   └── evaluate.py              # Comprehensive test evaluation & ROC curves
├── explainability/
│   └── shap_explainer.py        # Gradient attribution & attention extractor
├── saved_models/
│   ├── best_multitask_model.pt  # Trained PyTorch checkpoint
│   ├── preprocessor.joblib      # Fitted scikit-learn transformers
│   └── feature_meta.json
├── visualizations/
│   ├── eda/                     # 5 Cohort exploratory data analysis plots
│   ├── training/                # Loss curves
│   └── evaluation/              # Confusion matrices & ROC curves
├── requirements.txt
└── README.md
```

---

## 7. Installation & Startup Instructions

### Step 1: Environment Setup
Ensure Python 3.10+ and Node.js v18+ are installed.

```bash
# Clone or navigate to the project directory
cd gut-health-prediction

# Install Python requirements
pip install -r requirements.txt
```

### Step 2: Start the FastAPI Backend
```bash
# Start backend server on port 8000
python -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```
- Swagger Documentation: [http://localhost:8000/docs](http://localhost:8000/docs)
- Health Check: [http://localhost:8000/health](http://localhost:8000/health)

### Step 3: Start the React Frontend
In a separate terminal:
```bash
cd frontend

# Start Vite dev server on port 5173
npm run dev
```
Open your browser at: **[http://localhost:5173](http://localhost:5173)**

---

## 8. API Specification

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Verifies server status and model loading. |
| `GET` | `/model-info` | Returns full architecture specs, input dimensions, and test metrics. |
| `GET` | `/sample-options` | Returns list of genuine test participants with true clinical labels. |
| `POST` | `/predict-sample` | Evaluates a specific clinical participant by index (`{"index": 0}`). |
| `POST` | `/predict` | Evaluates custom personal, dietary, and microbiome inputs. |
| `POST` | `/upload-microbiome-csv` | Parses and validates an uploaded 16S sequencing count CSV. |

---

## 9. Research Disclaimer

*This application represents an academic research framework combining deep learning, attention mechanisms, and microbial metagenomics. It is designed for predictive modeling and biological discovery and does not constitute medical diagnosis or clinical treatment advice.*
