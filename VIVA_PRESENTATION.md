# B.TECH MAJOR PROJECT VIVA DEFENSE SLIDE DECK

## TITLE: Hybrid Deep Learning and Transformer-Based Framework for Personalized Gut Health Prediction

---

### Slide 1: Title & Candidate Information
- **Project Title**: Hybrid Deep Learning and Transformer-Based Framework for Personalized Gut Health Prediction
- **Domain**: Machine Learning, Healthcare Informatics, Metagenomics, Computer Vision
- **Candidate**: B.Tech Final Year Student
- **Supervisor**: Department of Computer Science & Engineering / Data Science

---

### Slide 2: Problem Statement & Clinical Relevance
- **The Challenge**: Functional gastrointestinal disorders (IBS, constipation, diarrhea) affect over 15% of the global population.
- **Why Classical ML Fails**:
  - High-dimensional metagenomic sparsity (111+ taxa, zero-inflated counts).
  - Failure to learn co-abundance networks between symbiotic and pathogenic bacterial genera.
  - Skewed class imbalance: normal subjects dominate, causing standard models (RF, GBDT) to predict 0% recall on clinical cases.
- **Our Solution**: A unified horizontal CNN–Transformer multimodal framework combining metagenomics, dietary caloric macros, and clinical intolerance profiles.

---

### Slide 3: Confirmed Left-to-Right Horizontal Architecture
- **Stage 1**: Multimodal Inputs (116 Microbiome features + 149 Health/Diet features).
- **Stage 3**: Two Parallel Feature Processing Branches:
  - **Branch A (Microbiome)**: 1D CNN (filters 32 & 64) $\to$ Multi-Head Transformer Encoder (4 heads, 2 layers) $\to$ Attention Pooling (64-dim).
  - **Branch B (Personal Health)**: Standard scaling & One-Hot Encoding $\to$ Dense MLP (128 $\to$ 64) $\to$ ReLU + Dropout (64-dim).
- **Stage 4**: Concatenation Layer ($64 + 64 = 128$-dim).
- **Stage 5**: Shared Dense Representation (64-dim).
- **Stage 6**: Three Multi-Task Classification Heads:
  - Head 1: Bowel Movement Quality (3-class: Normal, Constipated, Diarrhea) $\to$ Softmax.
  - Head 2: IBS Diagnosis (Binary: Negative / Positive) $\to$ Sigmoid.
  - Head 3: IBD Assessment (Healthy Mucosal Baseline) $\to$ Sigmoid.

---

### Slide 4: Dataset Integrity & Leakage Prevention (DP5 Cohort)
- **Cohort**: 744 clinical participants matched 100% across all modalities.
- **Metagenomics**: 111 bacterial genera extracted directly from `Genera.RData` (`phyloseq` S4 object).
- **Zero Leakage Protocol**:
  - Split first: Train (80%, N=594), Val (10%, N=75), Test (10%, N=75).
  - Imputers and scalers fitted *strictly* on training data.
  - Targets excluded from input tensors.

---

### Slide 5: Experimental Results & Baseline Comparison
- **Test Set Performance ($N=75$ Unseen Samples)**:
  - **Proposed CNN–Transformer**:
    - Bowel Movement Quality: **Macro Recall = 56.87%**, **ROC-AUC = 0.7210**, Constipated Recall = **100.0%**.
    - IBS Positive Class Recall: **66.7% (2 out of 3 detected)**, **ROC-AUC = 0.7593**.
  - **Classical Baselines Collapse**:
    - Random Forest: IBS Recall = **0.0%**, BMQ Recall = 33.3%.
    - Gradient Boosting: IBS Recall = **0.0%**, BMQ Recall = 32.8%.
    - Logistic Regression: IBS Recall = **0.0%**, BMQ Recall = 54.7%.

---

### Slide 6: Explainable AI & Biological Significance
- **Microbial Attributions**:
  - Identified *Butyricimonas*, *Desulfovibrio*, *Anaerostipes*, and *Faecalibacterium* as primary drivers of transit time and inflammation.
- **Dietary & Lifestyle Attributions**:
  - Water intake, insoluble fiber, and lactose intolerance identified as leading functional regulators.
- **Attention Pooling**:
  - 29 Transformer token sequence weights visualize which microbial interaction windows received highest focus.

---

### Slide 7: Computer Vision Extension (HyperKvasir)
- Colorectal endoscopic frame inspection module.
- Overlays expert ground-truth polyp bounding boxes, segmentation masks, and calculates mucosal lesion coverage percentage.

---

### Slide 8: Full-Stack Implementation & Demonstration
- **Backend**: FastAPI, PyTorch, Scikit-learn, Pydantic, Uvicorn.
- **Frontend**: React 18, Tailwind CSS, Recharts, Lucide Icons.
- Live demonstration of:
  - 1-Click test participant prediction.
  - Interactive Explainable AI charts.
  - Endoscopic vision analysis.

---

### Slide 9: Viva Q&A Preparation (Examiner Questions & Answers)

**Q1: Why did you use both a 1D CNN and a Transformer in the microbiome branch?**  
*Answer*: 1D CNNs excel at extracting local motif patterns across contiguous phylogenetic groupings. The Multi-Head Transformer Encoder then captures long-range pairwise co-abundance relationships across distant bacterial taxa regardless of ordering. Attention pooling dynamically weights the most salient features into a compact embedding.

**Q2: Why did Random Forest achieve 0% recall on the IBS positive class?**  
*Answer*: In clinical cohorts, IBS is naturally imbalanced (~9.5% positive in DP5). Without joint multimodal representation learning and cost-sensitive loss weighting, standard tree models maximize global accuracy by simply classifying all subjects as negative. Our multi-task architecture incorporated positive class weighting ($pos\_weight = 8.833$) in BCE loss, capturing 66.7% of unseen positive cases.

**Q3: How did you ensure there was no data leakage?**  
*Answer*: We partitioned the dataset into 80/10/10 before fitting any scaling or imputation parameters. `StandardScaler` and `OneHotEncoder` parameters were learned strictly on the training split. Furthermore, all target variables (Bowel Movement Quality, IBS, IBD) were strictly excluded from input tensors.
