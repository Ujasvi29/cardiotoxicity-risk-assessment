# An Interpretable Multimodal Framework for Cardiotoxicity Risk Assessment

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.15.0+cpu](https://img.shields.io/badge/PyTorch-2.15.0+cpu-ee4c2c.svg)](https://pytorch.org/)
[![Streamlit 1.66](https://img.shields.io/badge/Streamlit-1.66-FF4B4B.svg)](https://streamlit.io/)
[![Unit Tests](https://img.shields.io/badge/Tests-283%20Passed%20·%201%20Skipped-brightgreen.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end biomedical machine learning and deep learning framework for early risk stratification of **Cancer Therapeutics-Related Cardiac Dysfunction (CTRCD)** in breast cancer patients undergoing anthracycline and anti-HER2 chemotherapy.

The framework integrates high-dimensional tabular clinical predictors, myocardial functional velocity waveforms, and Tissue Doppler Imaging (TDI) echocardiograms through an attention-gated multimodal fusion bottleneck, paired with game-theoretic SHAP explainability and robust missing-modality handling.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Research Problem and Objectives](#2-research-problem-and-objectives)
3. [Dataset Description](#3-dataset-description)
4. [Project Architecture](#4-project-architecture)
5. [Modules Implemented (Modules 1–18)](#5-modules-implemented-modules-118)
6. [Technologies and Libraries Used](#6-technologies-and-libraries-used)
7. [Model Architectures](#7-model-architectures)
8. [Dataset Preprocessing and Experimental Workflow](#8-dataset-preprocessing-and-experimental-workflow)
9. [Clinical-Only Baseline Results](#9-clinical-only-baseline-results)
10. [SHAP-Based Explainability Results](#10-shap-based-explainability-results)
11. [Missing-Modality Handling](#11-missing-modality-handling)
12. [Dashboard Features](#12-dashboard-features)
13. [Project Directory Structure](#13-project-directory-structure)
14. [Installation and Environment Setup](#14-installation-and-environment-setup)
15. [How to Run the Project](#15-how-to-run-the-project)
16. [How to Run Tests](#16-how-to-run-tests)
17. [Important Reports and Generated Outputs](#17-important-reports-and-generated-outputs)
18. [Research Limitations](#18-research-limitations)
19. [Current Project Status](#19-current-project-status)
20. [Future Work](#20-future-work)

---

## 1. Project Overview

Chemotherapeutic regimens containing anthracyclines (e.g., doxorubicin) and human epidermal growth factor receptor 2 (HER2) targeted monoclonal antibodies (e.g., trastuzumab) significantly improve breast cancer survival rates. However, cardiotoxicity—manifesting as **Cancer Therapeutics-Related Cardiac Dysfunction (CTRCD)**—remains a major cause of morbidity and non-cancer mortality in survivorship.

This research project develops an **Interpretable Multimodal Deep Learning Framework** designed to:
- Fuse pre-treatment clinical risk factors, high-resolution myocardial functional waveforms, and Tissue Doppler echocardiography.
- Provide calibrated, individualized probabilistic risk scores for CTRCD onset prior to or during cardiotoxic therapy.
- Offer transparent, feature-level decision attributions via game-theoretic **SHAP (SHapley Additive exPlanations)**.
- Guarantee execution robustness under incomplete data through **modality-aware attention gating** and **clinical fallback routing**.
- Provide clinicians and researchers with an interactive scientific dashboard built on Streamlit.

---

## 2. Research Problem and Objectives

### The Clinical Problem
Conventional surveillance relies on monitoring Left Ventricular Ejection Fraction (LVEF) drops during or after chemotherapy. By the time a $\ge 10\%$ drop to an absolute LVEF $< 50\%$ is detected, subclinical myocardial damage has already taken place. Pre-treatment risk stratification is essential to guide cardioprotective co-therapies (e.g., ACE inhibitors, beta-blockers) and adjust oncology regimens before irreversible cardiac remodeling occurs.

### Research Objectives
1. **Multimodal Fusion:** Combine pre-treatment clinical risk factors (25 variables) with myocardial tissue velocity profiles ($s'$, $e'$, $a'$ waves from TDI echocardiography) to capture both systemic vulnerability and subclinical mechanical impairment.
2. **Class Imbalance Mitigation:** Overcome severe real-world label skew ($\approx 1:9$ cardiotoxic to non-cardiotoxic ratio) using mathematically calibrated inverse-frequency loss weighting.
3. **Model Transparency & Auditability:** Provide exact local and global feature attributions so clinicians understand *why* a patient is classified as high-risk, without making unwarranted causal claims.
4. **Fault-Tolerant Deployment:** Ensure the framework handles real-world missing modalities gracefully rather than failing catastrophically when Doppler images are unavailable.
5. **Methodological Rigor & Data Integrity:** Maintain strict split independence, prevent record-level data leakage, preserve honest reporting of baseline limitations, and avoid synthesizing patient-image pairings where clinical ground truth is unmapped.

---

## 3. Dataset Description

The research utilizes the benchmark cardiotoxicity cohort published by *Piñeiro-Lamas et al.* (*Scientific Data*, Nature Publishing Group, 2023), consisting of breast cancer patients treated with anthracycline and/or anti-HER2 therapies:

| Modality / Cohort | Sample Size ($N$) | Dimensionality | Clinical Description |
|:---|:---:|:---:|:---|
| **Cohort A (Clinical Tabular)** | 531 patients | 25 features | Baseline demographic, cardiovascular history, chemotherapeutic regimen, and echocardiographic parameters. |
| **Cohort B (Waveform Functional)** | 270 records | 1,001 points | High-resolution tissue velocity curves (cm/s) capturing systolic ($s'$) and diastolic ($e', a'$) phases over a cardiac cycle. |
| **Tissue Doppler Images (TDI)** | 270 images | $224 \times 224 \times 3$ (RGB) | Tissue Doppler ultrasound images saved as single-frame PNGs with color Doppler overlays and velocity scale markers. |

### Target Outcome
- **Label:** `CTRCD` — Binary cardiotoxicity status ($1 = \text{Positive}, 0 = \text{Negative}$).
- **Severe Class Imbalance:**
  - Training Partition ($N=371$): 38 positive (10.24%), 333 negative (89.76%). Imbalance ratio $\approx 1:8.76$.
  - Evaluation Test Partition ($N=80$): 8 positive (10.00%), 72 negative (90.00%). Imbalance ratio $1:9.00$.

### The Unmapped Image Linkage Constraint (`ISSUE-01`)
The publicly archived dataset anonymized patient identifiers and stored images under sequential filenames (`image (1).png` to `image (270).png`) without a published patient-to-image key. In strict adherence to scientific integrity, **this framework does not fabricate patient-image pairings**. While full multimodal architectures and feature extraction pipelines are implemented and tested, supervised multimodal training is held pending hospital DICOM linkage verification.

---

## 4. Project Architecture

```
                                  ┌──────────────────────────────────────────────┐
                                  │      Pre-Treatment Patient Data Input        │
                                  └──────────────────────┬───────────────────────┘
                                                         │
                         ┌───────────────────────────────┴───────────────────────────────┐
                         ▼                                                               ▼
        ┌─────────────────────────────────┐                             ┌─────────────────────────────────┐
        │  Clinical Features (25 vars)    │                             │  TDI Echocardiogram (224x224x3) │
        │  Continuous (9) + Binary (16)   │                             │  Color Doppler Ultrasound ROI   │
        └────────────────┬────────────────┘                             └────────────────┬────────────────┘
                         │                                                               │
                         ▼                                                               ▼
        ┌─────────────────────────────────┐                             ┌─────────────────────────────────┐
        │     Clinical MLP Encoder        │                             │     EfficientNet-B0 Encoder     │
        │   Input: 25 -> Linear(128)      │                             │   Pretrained Feature Backbone   │
        │   -> ReLU -> BatchNorm -> Dropout│                            │   Global Average Pooling (GAP)  │
        │   -> Linear(64) -> Linear(32)   │                             │   Output: 1,280-D Embedding     │
        │   Output: 32-D Embedding        │                             └────────────────┬────────────────┘
        └────────────────┬────────────────┘                                              │
                         │                                                               │
                         │                     ┌─────────────────────────────────────────┘
                         ▼                     ▼
        ┌────────────────────────────────────────────────────────────────┐
        │           Attention-Gated Multimodal Fusion Bottleneck         │
        │  • Linear Projection: [32-D, 1280-D] -> Shared 128-D Space     │
        │  • Modality Attention Weights: alpha in [0, 1]^2 (Softmax)     │
        │  • Coordinate-Wise Gating: g = sigmoid(W_g * [h_c; h_img])     │
        │  • Modality-Aware Masking: Pre-softmax -inf for missing data   │
        └───────────────────────────────┬────────────────────────────────┘
                                        │
                                        ▼
        ┌────────────────────────────────────────────────────────────────┐
        │                 CTRCD Classification Head                      │
        │   Linear(128 -> 16) -> ReLU -> Dropout(0.2) -> Linear(16 -> 2)│
        │   Output: Calibrated Risk Probability: P(CTRCD = 1 | X)        │
        └───────────────────────────────┬────────────────────────────────┘
                                        │
                         ┌──────────────┴──────────────┐
                         ▼                             ▼
        ┌─────────────────────────────────┐   ┌─────────────────────────────────┐
        │      Explainability Engine      │   │    Fault-Tolerant Deployment    │
        │  • KernelSHAP (50 k-means bg)   │   │  • Fallback Router              │
        │  • 25 Feature Attributions      │   │  • Dedicated Clinical Classifier│
        │  • Exact Additivity Verification│   │  • Refusal for Unlinked Inputs  │
        └─────────────────────────────────┘   └─────────────────────────────────┘
```

---

## 5. Modules Implemented (Modules 1–18)

| Module | Name | Implementation Scope | Verification Status |
|:---:|:---|:---|:---:|
| **1** | Dataset Ingestion | Load Cohort A (531), Cohort B (270), and inspect 270 Doppler images | ✅ Verified |
| **2** | Exploratory Data Analysis | Quantify missingness, class imbalance ($\approx 1:9$), and modality overlap | ✅ Verified |
| **3** | Clinical Feature Cleaning | Median imputation for missing values, IQR outlier capping | ✅ Verified |
| **4** | Stratified Dataset Splitting | 70% Train ($N=371$), 15% Val ($N=80$), 15% Test ($N=80$) leak-free splitting | ✅ Verified |
| **5** | Data Leakage Prevention | Strict separation of fit vs. transform operations across splits | ✅ Verified |
| **6** | Feature Scaling | StandardScaler fitted strictly on training partition, applied to test | ✅ Verified |
| **7** | Image Quality Assessment | Inspect resolution, bit depth, color channels, and Doppler wave profiles | ✅ Verified |
| **8** | Image Preprocessing | Aspect-ratio preserving resize to $224 \times 224$, ImageNet normalization | ✅ Verified |
| **9** | EfficientNet-B0 Encoder | Pretrained PyTorch feature extractor generating 1,280-D spatial embeddings | ✅ Verified |
| **10** | Clinical MLP Encoder | 3-layer network (25 $\to$ 128 $\to$ 64 $\to$ 32) with BatchNorm and Dropout | ✅ Verified |
| **11** | Attention-Gated Fusion | Attention weighting ($\alpha \in [0, 1]^2$) and coordinate gating ($g \in [0, 1]^{128}$) | ✅ Verified |
| **12** | Multimodal CTRCD Classifier | Dual-branch classification head outputting softmax cardiotoxicity risk | ✅ Verified |
| **13** | Multimodal Training Loop | Multi-epoch trainer with AdamW, learning rate scheduling, and early stopping | ✅ Verified |
| **14** | Class Imbalance Weighting | Balanced cross-entropy loss with empirical class weights $[0.557, 4.917]$ | ✅ Verified |
| **15** | Validation & Diagnostics | Generalization gap tracking, divergence heuristics, and early stop checks | ✅ Verified |
| **16** | Performance & Baseline | Trained Clinical-Only MLP baseline evaluated on test partition ($N=80$) | ✅ Verified |
| **17** | Missing-Modality Experiments | Modality-aware masked fusion, modality dropout ($p=0.20$), and fallback router | ✅ Verified |
| **18** | SHAP Feature Explainability | KernelSHAP explanations on trained checkpoint, exact additivity verified | ✅ Verified |

---

## 6. Technologies and Libraries Used

- **Language & Runtime:** Python 3.12.10 (x86_64, Windows)
- **Deep Learning Framework:** PyTorch 2.15.0+cpu, Torchvision 0.29.2+cpu
- **Explainable AI (XAI):** SHAP 0.54.1 (`shap.KernelExplainer`, `shap.kmeans`)
- **Scientific Computing & ML:** Scikit-learn 1.9.1, NumPy 2.5.4, SciPy 1.18.1
- **Data Engineering:** Pandas 3.1.0
- **Visualization:** Matplotlib 3.10.0 (headless Agg backend), Pillow 12.1.1
- **Web Application:** Streamlit 1.66.1
- **Testing & Verification:** Pytest 9.2.0

---

## 7. Model Architectures

### 1. Clinical-Only MLP Classifier (`src/models/clinical_classifier.py`)
- **Input Dimension:** 25 clinical predictors (standardized).
- **Encoder Backbone (`ClinicalMLPEncoder`):**
  - Layer 1: $\text{Linear}(25 \to 128) \to \text{ReLU} \to \text{BatchNorm1d}(128) \to \text{Dropout}(0.20)$
  - Layer 2: $\text{Linear}(128 \to 64) \to \text{ReLU} \to \text{BatchNorm1d}(64) \to \text{Dropout}(0.20)$
  - Layer 3: $\text{Linear}(64 \to 32) \to \text{ReLU} \to \text{BatchNorm1d}(32)$
- **Classification Head:**
  - $\text{Linear}(32 \to 16) \to \text{ReLU} \to \text{Dropout}(0.20) \to \text{Linear}(16 \to 2)$
- **Loss Function:** Weighted Cross-Entropy ($w_0 = 0.557, w_1 = 4.917$).
- **Optimizer:** AdamW ($\text{lr} = 10^{-3}, \text{weight\_decay} = 10^{-4}$).

### 2. EfficientNet-B0 Image Encoder (`src/models/efficientnet_encoder.py`)
- **Backbone:** Torchvision `efficientnet_b0` pretrained on ImageNet-1k.
- **Input:** $B \times 3 \times 224 \times 224$ normalized Doppler image tensors.
- **Output:** 1,280-dimensional global spatial feature representation.

### 3. Attention-Gated Multimodal Fusion (`src/models/attention_gated_fusion.py`)
- **Projection:** Maps image embedding ($1280 \to 128$) and clinical embedding ($32 \to 128$).
- **Modality Attention:** Additive score mechanism computes normalized weights $[\alpha_{\text{clin}}, \alpha_{\text{img}}]$.
- **Vector Gating:** Element-wise gate $g = \sigma(W_g [h_{\text{clin}}; h_{\text{img}}])$ dynamically scales coordinate contributions.

---

## 8. Dataset Preprocessing and Experimental Workflow

```
   Raw Clinical Records (N=531)
               │
               ▼
   [Stratified Split (70/15/15)]
   ├── Train Split:      N=371 (38 CTRCD+, 333 CTRCD-)
   ├── Validation Split: N=80  (8 CTRCD+,  72 CTRCD-)
   └── Test Split:       N=80  (8 CTRCD+,  72 CTRCD-)
               │
               ▼
   [Median Imputation & IQR Capping]
   • Fitted strictly on Train Split (Median & IQR parameters saved)
   • Applied outward to Validation and Test splits (Zero Leakage)
               │
               ▼
   [StandardScaler Normalization]
   • Mean and Variance computed on Train Split only
   • Scaler parameters locked and applied to Evaluation sets
               │
               ▼
   [Model Training & Checkpoint Selection]
   • Train with Class Imbalance Weighting (w=[0.557, 4.917])
   • Monitor Validation ROC-AUC (Best checkpoint at Epoch 3)
               │
               ▼
   [Independent Test Set Evaluation (Single-Pass)]
   • Decision threshold tau = 0.490 selected exclusively from Validation curve
   • Evaluated exactly once on Test Set (N=80)
```

---

## 9. Clinical-Only Baseline Results

The Clinical-Only MLP baseline (Module 16) was trained on the Cohort A training split ($N=371$) and evaluated on the independent test partition ($N=80$).

### Confusion Matrix ($N=80$, Threshold $\tau = 0.490$)
$$\begin{pmatrix} \text{TN}=58 & \text{FP}=14 \\ \text{FN}=6 & \text{TP}=2 \end{pmatrix}$$

### Performance Metrics Table

| Metric | Score | 95% Bootstrap Confidence Interval |
|:---|:---:|:---:|
| **Accuracy** | **75.00%** | [65.00%, 83.75%] |
| **Sensitivity (Recall)** | **25.00%** | [0.00%, 62.50%] |
| **Specificity** | **80.56%** | [70.83%, 88.89%] |
| **Balanced Accuracy** | **52.78%** | [41.32%, 67.36%] |
| **ROC-AUC** | **0.575** | [0.363, 0.782] |
| **PR-AUC (Average Precision)** | **0.238** | [0.088, 0.456] |
| **F1-Score** | **0.167** | [0.000, 0.421] |

### Critical Scientific Assessment: Why Accuracy is Misleading
Under severe class imbalance (10% positive cases), a naive dummy classifier predicting "negative" for every patient achieves **90.0% accuracy** while missing 100% of cardiotoxicity cases ($\text{Sensitivity} = 0.0\%$).

The 75.0% accuracy achieved by the clinical MLP reflects a balanced compromise ($\text{Specificity} = 80.56\%$, $\text{Sensitivity} = 25.00\%$), but its ROC-AUC of **0.575** demonstrates that pre-treatment tabular clinical predictors alone possess limited discriminative capacity. This quantitatively justifies the need for multimodal integration with Tissue Doppler functional imaging.

---

## 10. SHAP-Based Explainability Results

Explainability analysis (Module 18) was executed using the actual trained checkpoint (`outputs/checkpoints/clinical_only_mlp.pt`):
- **Explainer:** `shap.KernelExplainer` with unpenalized weighted least squares (`l1_reg=False`).
- **Background Dataset:** 50 representative centroids derived via $k$-means from the 371 training records.
- **Evaluation Records:** All 80 test records ($80 \times 25 = 2,000$ feature attributions).
- **Target:** Predicted probability of Class 1 ($\text{CTRCD} = 1$).
- **Explainer Base Value ($\phi_0$):** `0.479137` (47.91% average risk across training background).

### Top 10 Clinical Features by Mean Absolute SHAP

| Rank | Clinical Feature | Domain Type | Mean $|SHAP|$ | Mean $SHAP$ (Direction) | Std $SHAP$ |
|:---:|:---|:---:|:---:|:---:|:---:|
| **1** | `heart_rate` | Continuous | **0.008268** | $+0.000820$ (↑ Risk) | 0.010333 |
| **2** | `PWT` (Posterior Wall Thickness) | Continuous | **0.007396** | $-0.002077$ (↓ Risk) | 0.008800 |
| **3** | `LVSd` (LV Systolic Diameter) | Continuous | **0.007072** | $-0.000043$ (↓ Risk) | 0.009477 |
| **4** | `HTA` (Hypertension History) | Binary | **0.003212** | $-0.000215$ (↓ Risk) | 0.004443 |
| **5** | `LVEF` (Baseline Ejection Fraction) | Continuous | **0.002755** | $-0.000244$ (↓ Risk) | 0.003508 |
| **6** | `age` | Continuous | **0.002103** | $-0.000850$ (↓ Risk) | 0.002682 |
| **7** | `exsmoker` | Binary | **0.001966** | $-0.001348$ (↓ Risk) | 0.003916 |
| **8** | `LVDd` (LV Diastolic Diameter) | Continuous | **0.001731** | $-0.000332$ (↓ Risk) | 0.002586 |
| **9** | `LAd` (Left Atrial Diameter) | Continuous | **0.001630** | $-0.000139$ (↓ Risk) | 0.002348 |
| **10** | `weight` | Continuous | **0.001532** | $-0.000236$ (↓ Risk) | 0.002369 |

### Mathematical Additivity Verification
Across all 80 evaluation records, the SHAP additive property was verified:
$$\phi_0 + \sum_{i=1}^{25} \phi_i = \hat{p}(\text{CTRCD} = 1)$$
- **Maximum Absolute Discrepancy:** **`0.00000000`** ($< 10^{-16}$, exact floating-point equality).
- **Verification Result:** **PASSED**.

> **Clinical Interpretation Notice:** SHAP attributions reflect the statistical dependency of the model's predictions on input features. A positive SHAP value indicates that a feature value increased the model's predicted cardiotoxicity probability relative to the baseline. **SHAP values do not establish biological causation or etiology.**

---

## 11. Missing-Modality Handling

Module 17 investigates framework fault tolerance when input modalities are unavailable or corrupted:

```
                            Input Modality Check
                                     │
                    ┌────────────────┴────────────────┐
                    │                                 │
           Both Modalities Present?           Single Modality Only?
                    │                                 │
           [YES]    │                        [NO]     │
                    ▼                                 ▼
       Multimodal Attention Fusion       MissingModalityFallbackRouter
       (Attention Gating & Embeddings)                │
                                      ┌───────────────┴───────────────┐
                                      ▼                               ▼
                          Image Modality Missing?         Clinical Modality Missing?
                                      │                               │
                                      ▼                               ▼
                          Route to Dedicated Clinical    Safe Refusal / Abstention
                          Classifier (ROC-AUC 0.575)     (Unmapped image cannot predict)
```

### Strategies Formulated and Benchmarked

1. **Naive Zero-Masking (Deficient):** Passing a zero-tensor for the missing modality causes linear projection biases ($b$) to propagate through softmax attention, assigning non-zero weights ($\alpha > 0$) to non-existent data and corrupting predictions.
2. **Modality-Aware Masked Fusion (Implemented):** Imposes pre-softmax $-\infty$ masks on missing coordinates. Forces $\alpha_{\text{missing}} = 0.0$ and redirects the vector gate $g$ to directly bypass unobserved branches.
3. **Modality Dropout (Implemented):** Injects stochastic omission ($p=0.20$) during training mode to prevent co-adaptation. Automatically deactivated during evaluation mode.
4. **Dedicated Single-Modality Fallback (Clinical Standard):** Routes patients with missing echocardiography directly to the validated `ClinicalOnlyClassifier` rather than risking degraded multimodal inference.

---

## 12. Dashboard Features

The project includes an interactive 13-page scientific web application built in Streamlit:

1. **Research Overview:** Clinical background, oncology regimens, pipeline flowchart, and completion milestones.
2. **Dataset & Cohort Analysis:** Exploratory analysis of 531 clinical patients, 270 waveforms, 270 TDI Doppler images, and linkage audit tables.
3. **Clinical Data Processing:** Inspection of raw vs. preprocessed risk factors, median imputation, IQR outlier capping, and standard scaling.
4. **Doppler Image Processing:** Tissue Doppler biophysics ($s', e', a'$ waves), interactive ROI bounding boxes, and tensor normalization.
5. **Deep Learning Feature Extraction:** Feature extraction using pretrained EfficientNet-B0 (1,280-D) and Clinical MLP (32-D).
6. **Attention-Guided Multimodal Fusion:** Interactive fusion bottleneck with modality weights $[B, 2]$ and coordinate vector gates $[B, 128]$.
7. **CTRCD Risk Classification:** Dual-branch multimodal decision head outputting logits and calibrated risk probabilities.
8. **Model Training & Class Imbalance:** Inverse-frequency class weighting ($[0.557, 4.917]$) and multi-epoch loss curve visualization.
9. **Model Evaluation & Diagnostics:** Overfitting heuristics, confusion matrices, ROC/PR curves, and sensitivity/specificity analysis.
10. **Research Findings & Key Observations:** Evidence-based findings on class imbalance, data linkage, and clinical metric trade-offs.
11. **Project Completion Status:** Three-tier status assessment matrix and automated unit test suite verification (283 passed).
12. **Missing-Modality Robustness:** Pre-softmax masking, modality dropout dynamics, degradation benchmarks, and interactive fallback routing.
13. **Understanding Clinical Predictions:** SHAP global feature importance rankings, beeswarm summary plots, patient-level waterfall attributions, searchable numerical inspector, and CSV exports.

---

## 13. Project Directory Structure

```text
cardiotoxicity-project/
├── .gitignore                               # Git exclusions (datasets, caches, binaries)
├── app.py                                   # Streamlit dashboard entry point (13 pages)
├── requirements.txt                         # Python runtime and library dependencies
├── pytest.ini                              # Pytest configuration and execution flags
├── README.md                                # Comprehensive project documentation
├── app_components/                          # Reusable UI cards, headers, and plotters
├── app_pages/                               # Interactive Streamlit dashboard pages
│   ├── clinical_processing.py
│   ├── dataset_cohort_analysis.py
│   ├── deep_feature_extraction.py
│   ├── image_processing.py
│   ├── missing_modality.py
│   ├── model_evaluation.py
│   ├── multimodal_fusion.py
│   ├── project_status.py
│   ├── research_findings.py
│   ├── research_overview.py
│   ├── risk_classification.py
│   ├── shap_explainability.py
│   └── training_pipeline.py
├── docs/                                    # Documentation and user guides
│   ├── module18_how_to_read_shap.md         # Step-by-step SHAP reading & verification guide
│   └── module_9_report.md ... module_15_report.md
├── src/                                     # Production research framework code
│   ├── data/                                # Ingestion, cleaning, splitting, features
│   │   ├── clinical_preprocessing.py
│   │   ├── dataset_exploration.py
│   │   ├── dataset_splitter.py
│   │   ├── functional_preprocessing.py
│   │   ├── image_features.py
│   │   └── image_preprocessing.py
│   ├── models/                              # PyTorch neural network architectures
│   │   ├── attention_gated_fusion.py        # Attention fusion module
│   │   ├── clinical_classifier.py           # Clinical-Only MLP baseline classifier
│   │   ├── clinical_encoder.py              # Clinical tabular MLP encoder (32-D)
│   │   ├── efficientnet_encoder.py          # Pretrained EfficientNet-B0 (1,280-D)
│   │   ├── missing_modality.py              # Masked fusion, dropout, fallback router
│   │   └── multimodal_classifier.py         # Full multimodal CTRCD classification head
│   ├── training/                            # Training engine and imbalance handling
│   │   ├── class_imbalance.py               # Inverse-frequency class weighting
│   │   └── multimodal_trainer.py            # Multimodal training & early stopping
│   ├── evaluation/                          # Metrics, benchmarking, and explainability
│   │   ├── baseline_comparison.py           # Single-pass baseline test evaluator
│   │   ├── metrics.py                       # Biomedical metrics & bootstrap CIs
│   │   ├── missing_modality_experiments.py  # Missing-modality benchmark runner
│   │   ├── missing_modality_visualization.py# Missing-modality diagnostic figures
│   │   ├── shap_explainer.py                # KernelSHAP explainability engine
│   │   ├── shap_runner.py                   # SHAP pipeline execution script
│   │   ├── shap_visualization.py            # SHAP bar, beeswarm, waterfall plots
│   │   └── validation_analysis.py           # Overfitting & convergence heuristics
│   └── utils/                               # Helper functions and filesystem paths
│       └── paths.py
├── outputs/                                 # Research artifacts (reports, figures, CSVs)
│   ├── checkpoints/                         # PyTorch model weights (local binary)
│   │   └── clinical_only_mlp.pt
│   ├── evaluation/                          # Metric summaries and benchmark JSONs
│   │   ├── baseline_comparison_summary.csv
│   │   ├── missing_modality_comparison_table.csv
│   │   └── module16_evaluation_results.json
│   ├── explainability/                      # Full SHAP numerical datasets
│   │   ├── global_feature_importance.csv    # Ranked 25-feature importance table
│   │   ├── individual_explanations.csv      # Wide-format patient attribution summary
│   │   └── shap_values.csv                  # Complete 2,000-row long-format values
│   ├── figures/                             # Publication-quality charts (PNG)
│   │   ├── evaluation/                      # ROC, PR, confusion matrix figures
│   │   ├── explainability/                  # SHAP bar, beeswarm, waterfall figures
│   │   └── missing_modality/                # Robustness deltas & routing diagrams
│   └── reports/                             # Markdown audit and evaluation reports
│       ├── module16_performance_evaluation_report.md
│       ├── module17_missing_modality_report.md
│       └── module18_shap_explainability_report.md
└── tests/                                   # Automated test suite (284 tests)
    ├── test_attention_fusion.py
    ├── test_class_imbalance.py
    ├── test_clinical_encoder.py
    ├── test_efficientnet_encoder.py
    ├── test_evaluation_metrics.py
    ├── test_missing_modality.py
    ├── test_multimodal_classifier.py
    ├── test_multimodal_trainer.py
    ├── test_shap_explainer.py
    └── test_validation_analysis.py
```

---

## 14. Installation and Environment Setup

### 1. Clone the Repository
```powershell
git clone https://github.com/Ujasvi29/cardiotoxicity-risk-assessment.git
cd cardiotoxicity-risk-assessment
```

### 2. Create and Activate Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Required Dependencies
```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 15. How to Run the Project

### Launch the Streamlit Web Application
```powershell
$env:MPLCONFIGDIR = "$env:TEMP"
streamlit run app.py
```
Open your web browser and navigate to `http://localhost:8501`.

### Execute the SHAP Explainability Engine
To re-run SHAP value computation and regenerate explainability figures:
```powershell
$env:MPLCONFIGDIR = "$env:TEMP"
python -m src.evaluation.shap_runner
```

### Execute Missing-Modality Experiments
To re-run the missing-modality benchmark across handling strategies:
```powershell
$env:MPLCONFIGDIR = "$env:TEMP"
python -m src.evaluation.missing_modality_experiments
```

---

## 16. How to Run Tests

The repository maintains an automated test suite verifying tensor dimensions, numerical stability, leakage prevention, and model architectures:

```powershell
# Set temporary matplotlib config directory
$env:MPLCONFIGDIR = "$env:TEMP"

# Run complete test suite (quiet mode)
pytest -q --tb=short

# Run Module 18 SHAP explainability tests specifically
pytest tests/test_shap_explainer.py -v

# Run Module 17 missing-modality tests
pytest tests/test_missing_modality.py -v
```

### Test Suite Execution Summary
- **Tests Passed:** **283**
- **Tests Skipped:** **1** (CUDA-device test skipped automatically on CPU-only environment)
- **Tests Failed:** **0**
- **Execution Time:** ~92 seconds

---

## 17. Important Reports and Generated Outputs

### Scientific & Audit Reports
- [Module 16 Baseline Performance Evaluation Report](outputs/reports/module16_performance_evaluation_report.md)
- [Module 16 Prerequisite Audit Report](outputs/reports/module16_prerequisite_audit.md)
- [Module 16 Results Consistency Audit](outputs/reports/module16_results_consistency_audit.md)
- [Module 17 Missing-Modality Experiments Report](outputs/reports/module17_missing_modality_report.md)
- [Module 17 Prerequisite Audit Report](outputs/reports/module17_prerequisite_audit.md)
- [Module 18 SHAP Explainability Scientific Report](outputs/reports/module18_shap_explainability_report.md)
- [Module 18 Prerequisite Audit Report](outputs/reports/module18_prerequisite_audit.md)
- [Step-by-Step SHAP Reading and Verification Guide](docs/module18_how_to_read_shap.md)

### Numerical Datasets (`outputs/explainability/`)
- [Global Feature Importance Ranking Table (CSV)](outputs/explainability/global_feature_importance.csv)
- [Individual Patient Attributions Wide-Format (CSV)](outputs/explainability/individual_explanations.csv)
- [Complete SHAP Numerical Values Table (CSV)](outputs/explainability/shap_values.csv)

### Evaluation Figures (`outputs/figures/`)
- [Clinical Baseline ROC Curve](outputs/figures/evaluation/clinical_test_roc_curve.png)
- [Clinical Baseline PR Curve](outputs/figures/evaluation/clinical_test_pr_curve.png)
- [Clinical Test Confusion Matrix](outputs/figures/evaluation/clinical_test_confusion_matrix.png)
- [SHAP Global Feature Importance Bar Chart](outputs/figures/explainability/shap_global_importance.png)
- [SHAP Beeswarm Summary Plot](outputs/figures/explainability/shap_summary.png)
- [SHAP Individual Patient Waterfall Attribution](outputs/figures/explainability/shap_individual_waterfall.png)
- [Missing Modality Performance Degradation](outputs/figures/missing_modality/performance_degradation_chart.png)
- [Fallback Strategy Routing Flowchart](outputs/figures/missing_modality/fallback_strategy_routing_diagram.png)

---

## 18. Research Limitations

1. **Unresolved Image-to-Record Linkage (`ISSUE-01`):** The public Figshare repository does not contain an explicit identifier lookup table connecting individual clinical patients to the 270 Doppler images. Supervised multimodal training on real pairings is ethically and methodologically blocked until hospital DICOM linkage is resolved.
2. **Single-Center Cohort:** Data was collected within a single hospital oncology registry; external multicenter validation is required before clinical deployment.
3. **Modest Baseline Performance:** Pre-treatment clinical tabular features provide limited predictive power ($\text{ROC-AUC} = 0.575$), emphasizing that clinical variables alone are insufficient for reliable cardiotoxicity prediction.
4. **Patient Independence Tracking:** Anonymization obscures repeat patient visits, meaning split manifests cannot strictly audit cross-record patient independence.
5. **Statistical Nature of SHAP:** Attributions describe how the mathematical model relies on variables within its training distribution; they do not prove clinical cause-and-effect.

---

## 19. Current Project Status

| Project Dimension | Implementation Status | Evidence & Notes |
|:---|:---:|:---|
| **Software Architecture** | ✅ **100% Complete** | Modules 1–18 fully implemented and verified. |
| **Automated Test Suite** | ✅ **283 Passed · 0 Failed** | 1 CUDA skip; passes on standard CPU environment. |
| **Interactive Dashboard** | ✅ **13 Active Pages** | Full scientific workflow accessible locally at `localhost:8501`. |
| **Clinical Baseline Model** | ✅ **Trained & Evaluated** | Checkpoint saved; single-pass evaluation on test set ($N=80$). |
| **SHAP Explainability** | ✅ **Fully Computed** | Exact additivity verified ($0.000000$ error) on 80 test records. |
| **Missing-Modality Handling**| ✅ **Implemented & Verified** | Masked fusion, modality dropout, and fallback router verified. |
| **Multimodal Real Training**| ⚠️ **Methodologically Blocked**| Blocked by unmapped image linkage (`ISSUE-01`); dummy pairings strictly avoided. |

---

## 20. Future Work

1. **Hospital DICOM Key Re-identification:** Coordinate with data custodians to obtain authentic DICOM accession keys linking echocardiograms to Cohort A patient records.
2. **Supervised Multimodal Training:** Execute end-to-end training of the `MultimodalCTRCDClassifier` using verified clinical-image pairings once linkage is established.
3. **External Cohort Validation:** Validate the framework on external international cardio-oncology registries to test generalizability across diverse chemotherapeutic regimens.
4. **Time-to-Event Survival Analysis:** Extend binary classification into dynamic survival models (e.g., Cox proportional hazards or DeepSurv) using follow-up day metadata.
5. **Prospective Clinical Decision Support:** Transition the Streamlit dashboard into a secure, FHIR-compliant clinical decision support interface for oncology teams.

---

## License

This project is licensed under the MIT License.

## Citation

If you use this framework or research methodology in your academic work, please cite:

```bibtex
@article{pineiro2023cardiotoxicity,
  title={A cardiotoxicity dataset of breast cancer patients treated with anthracyclines and anti-HER2 therapies},
  author={Pi{\~n}eiro-Lamas, Mar{\'\i}a and others},
  journal={Scientific Data},
  volume={10},
  year={2023},
  publisher={Nature Publishing Group}
}
```
