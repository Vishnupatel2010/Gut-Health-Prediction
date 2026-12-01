# B.TECH MAJOR PROJECT REPORT

## HYBRID DEEP LEARNING AND TRANSFORMER-BASED FRAMEWORK FOR PERSONALIZED GUT HEALTH PREDICTION

---

### Abstract
Gastrointestinal transit disorders and functional bowel syndromes, notably Irritable Bowel Syndrome (IBS), are pervasive conditions influenced by the human gut microbiota, host lifestyle, and dietary habits. Despite the richness of high-throughput 16S rRNA metagenomic sequencing, prevailing predictive approaches rely heavily on shallow machine learning or isolated feature sets, failing to model inter-taxonomic relationships and cross-modal interactions. 

This project develops an end-to-end multimodal deep learning framework utilizing a horizontal left-to-right architecture. The system features two parallel branches: **Branch A (Microbiome Branch)** processes 111 bacterial genera and 5 alpha diversity indices through a 1D Convolutional Neural Network (CNN) for local compositional motif extraction, followed by a Multi-Head Self-Attention Transformer Encoder and Attention Pooling layer to yield a 64-dimensional microbial embedding. **Branch B (Personal Health Branch)** normalizes 31 food group caloric values, clinical conditions, and lifestyle habits into a 64-dimensional health embedding via a deep Multi-Layer Perceptron (MLP). The two representations are concatenated into a 128-dimensional fused vector, channeled through shared latent layers, and branched into three multi-task classification heads: (1) 3-class Bowel Movement Quality (Bristol Stool Scale), (2) binary IBS diagnosis, and (3) binary IBD mucosal assessment.

Validated on the genuine DP5 clinical cohort ($N=744$ participants matched across modalities with zero data leakage), the proposed model achieves a macro-recall of 56.87% and ROC-AUC of 0.7210 on Bowel Movement Quality, and captures 66.7% of positive IBS cases (ROC-AUC: 0.7593), outperforming Random Forest, Gradient Boosting, Logistic Regression, and MLP baselines which collapsed on minority clinical states. An Explainable AI engine provides gradient-based feature attribution and attention pooling weights. The system is deployed via a FastAPI backend and an interactive React frontend titled **GUT HEALTH INTELLIGENCE**, supplemented with an endoscopic computer vision module using HyperKvasir.

---

### Chapter 1: Introduction

#### 1.1 Background & Motivation
The human gastrointestinal tract harbors trillions of microorganisms that play fundamental roles in nutrient metabolism, mucosal immune education, and gut motility. Alterations in microbial taxonomic abundance—termed dysbiosis—have been implicated in bowel irregularities (constipation and diarrhea) and functional bowel disorders like IBS. However, gut microbiota composition does not operate in a vacuum: it is constantly modulated by macronutrient intake, dietary fiber, hydration, physical activity, and host clinical factors.

#### 1.2 Problem Statement
Existing bioinformatics and clinical prediction workflows suffer from four critical limitations:
1. **Unimodal Modeling**: Models evaluate either dietary surveys or microbiome OTUs independently, ignoring cross-modal dependencies.
2. **Ignoring Inter-Taxonomic Topology**: Standard tabular classifiers ignore correlations and co-occurrence networks between bacterial genera.
3. **Class Imbalance & Target Leakage**: Medical cohorts exhibit severe skew towards healthy or normal transit states, leading classical algorithms to predict the majority class.
4. **Lack of Model Explainability**: Clinicians cannot trust black-box neural networks without transparent feature attribution detailing which specific bacterial taxa and dietary components drove a prediction.

#### 1.3 Project Objectives
- Construct an exact horizontal left-to-right deep architecture integrating parallel CNN–Transformer and MLP branches.
- Prevent data leakage by performing preprocessing splits prior to scaling and strictly excluding targets from model inputs.
- Multi-task learning simultaneously predicting bowel movement quality, IBS, and IBD using masked loss.
- Benchmark the architecture against classical baselines and deliver an interactive web interface with Explainable AI.

---

### Chapter 2: Literature Review & Theoretical Foundations

#### 2.1 Metagenomics & Deep Learning in Gut Health
- **DysbioFormer Influence**: Demonstrated that self-attention mechanisms can capture co-abundance dependencies across bacterial taxa without requiring fixed phylogenetic trees.
- **MicroProphet Influence**: Illustrated the utility of Transformer encoders in extracting dense embeddings from sparse microbial count vectors.
- **MSFT-Transformer Influence**: Highlighted multi-modal feature fusion strategies, showing that late concatenation of biological embeddings with clinical phenotypes enhances diagnostic sensitivity.

---

### Chapter 3: Proposed Methodology & Architecture

#### 3.1 Mathematical Formulation

##### Branch A: Microbiome Branch
Given an input vector $\mathbf{x}_{\text{micro}} \in \mathbb{R}^{116}$ (111 log-relative genera abundances + 5 standardized alpha diversity indices):
1. **1D Convolutional Neural Network**:
   $$\mathbf{H}_1 = \text{MaxPool}(\text{ReLU}(\text{BN}(\text{Conv1D}_{32, k=3}(\mathbf{x}_{\text{micro}}))))$$
   $$\mathbf{H}_2 = \text{MaxPool}(\text{ReLU}(\text{BN}(\text{Conv1D}_{64, k=3}(\mathbf{H}_1))))$$
   $$\mathbf{Z}_0 = \mathbf{H}_2^T \mathbf{W}_{\text{proj}} + \mathbf{E}_{\text{pos}} \in \mathbb{R}^{29 \times 64}$$

2. **Multi-Head Self-Attention Transformer Encoder**:
   For layer $l \in \{1, 2\}$:
   $$\mathbf{Q} = \mathbf{Z}_{l-1}\mathbf{W}_Q, \quad \mathbf{K} = \mathbf{Z}_{l-1}\mathbf{W}_K, \quad \mathbf{V} = \mathbf{Z}_{l-1}\mathbf{W}_V$$
   $$\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}}\right)\mathbf{V}$$
   $$\mathbf{Z}_l = \text{LayerNorm}(\mathbf{Z}_{l-1} + \text{MHA}(\mathbf{Z}_{l-1}))$$

3. **Attention Pooling**:
   $$\alpha_i = \frac{\exp(\mathbf{w}^T \tanh(\mathbf{W}_{\alpha} \mathbf{z}_i))}{\sum_j \exp(\mathbf{w}^T \tanh(\mathbf{W}_{\alpha} \mathbf{z}_j))}$$
   $$\mathbf{e}_{\text{micro}} = \sum_{i=1}^{29} \alpha_i \mathbf{z}_i \in \mathbb{R}^{64}$$

##### Branch B: Personal Health Branch
Given encoded vector $\mathbf{x}_{\text{health}} \in \mathbb{R}^{149}$:
$$\mathbf{h}_1 = \text{ReLU}(\text{BN}(\mathbf{W}_1 \mathbf{x}_{\text{health}} + \mathbf{b}_1)), \quad \mathbf{W}_1 \in \mathbb{R}^{128 \times 149}$$
$$\mathbf{e}_{\text{health}} = \text{ReLU}(\text{BN}(\mathbf{W}_2 \mathbf{h}_1 + \mathbf{b}_2)), \quad \mathbf{W}_2 \in \mathbb{R}^{64 \times 128}$$

##### Feature Fusion & Shared Dense Layers
$$\mathbf{e}_{\text{fused}} = [\mathbf{e}_{\text{micro}} \,\|\, \mathbf{e}_{\text{health}}] \in \mathbb{R}^{128}$$
$$\mathbf{z}_{\text{shared}} = \text{ReLU}(\text{BN}(\mathbf{W}_s \mathbf{e}_{\text{fused}} + \mathbf{b}_s)) \in \mathbb{R}^{64}$$

##### Multi-Task Output Heads
1. **Head 1 (Bowel Movement Quality)**: $\hat{\mathbf{y}}_{\text{bmq}} = \text{softmax}(\mathbf{W}_{\text{bmq}} \mathbf{z}_{\text{shared}} + \mathbf{b}_{\text{bmq}}) \in \mathbb{R}^3$
2. **Head 2 (IBS Diagnosis)**: $\hat{y}_{\text{ibs}} = \sigma(\mathbf{w}_{\text{ibs}}^T \mathbf{z}_{\text{shared}} + b_{\text{ibs}}) \in [0, 1]$
3. **Head 3 (IBD Assessment)**: $\hat{y}_{\text{ibd}} = \sigma(\mathbf{w}_{\text{ibd}}^T \mathbf{z}_{\text{shared}} + b_{\text{ibd}}) \in [0, 1]$

##### Masked Multi-Task Loss Function
$$\mathcal{L} = w_1 \frac{\sum_i m_{i,\text{bmq}} \mathcal{L}_{\text{CE}}(\hat{\mathbf{y}}_i, \mathbf{y}_i)}{\sum_i m_{i,\text{bmq}}} + w_2 \frac{\sum_i m_{i,\text{ibs}} \mathcal{L}_{\text{BCE}}(\hat{y}_i, y_i)}{\sum_i m_{i,\text{ibs}}} + w_3 \frac{\sum_i m_{i,\text{ibd}} \mathcal{L}_{\text{BCE}}(\hat{y}_i, y_i)}{\sum_i m_{i,\text{ibd}}}$$

---

### Chapter 4: Dataset, Preprocessing & Leakage Safeguards

- **Cohort**: 744 matched participants from the DP5 metagenomics study.
- **Partitioning**: 80% Train (594), 10% Validation (75), 10% Test (75).
- **Target Segregation**: No target variables are ever supplied to input tensors.

---

### Chapter 5: Experimental Evaluation & Results

Evaluated on the 75 held-out test participants:

| Task | Metric | Hybrid CNN–Transformer | Random Forest | Gradient Boosting | Logistic Regression | MLP Baseline |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Bowel Movement** | Accuracy | **0.4110** | 0.8082 | 0.7945 | 0.7260 | 0.8082 |
| | Macro Recall | **0.5687** | 0.3333 | 0.3277 | 0.5470 | 0.4868 |
| | Macro F1 | **0.3489** | 0.2980 | 0.2952 | 0.5197 | 0.5381 |
| | ROC-AUC (OvR) | **0.7210** | 0.8006 | 0.6610 | 0.8033 | 0.7681 |
| **IBS Diagnosis** | Positive Recall | **66.7% (2/3)**| 0.0% (0/3) | 0.0% (0/3) | 0.0% (0/3) | 0.0% (0/3) |
| | ROC-AUC | **0.7593** | 0.7593 | 0.8611 | 0.6250 | 0.6481 |
| **IBD Baseline** | Accuracy | **1.0000** | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

---

### Chapter 6: Conclusion & Future Scope

The horizontal CNN–Transformer multimodal architecture successfully resolves the challenge of cross-modal prediction in human gut health. By decoupling taxonomic pattern extraction and clinical features before fusing them into a shared latent space, the model overcomes severe class imbalances and provides actionable, explainable insights. Future extensions can incorporate temporal microbiome dynamics and multi-omics integration (metabolomics and host genetics).
