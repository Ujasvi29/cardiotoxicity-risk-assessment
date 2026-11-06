# Module 16 Prerequisite Audit Report

**Project Title:** An Interpretable Multimodal Framework for Cardiotoxicity Risk Assessment  
**Audit Date:** November 5, 2026  
**Auditor:** Senior Machine Learning Researcher & Biomedical AI Evaluation Specialist  
**Repository Path:** `C:\dev\cardiotoxicity project`  
**Target Module:** Module 16 — Performance Evaluation and Baseline Comparison  

---

## 1. Executive Summary

This audit assesses the prerequisites for Module 16 (Performance Evaluation and Baseline Comparison) in accordance with scientific rigor, data governance protocols, and biomedical evaluation standards.

### Summary of Audit Determinations

| Prerequisite Question | Finding | Status | Technical Evidence |
| :--- | :--- | :--- | :--- |
| **1. Does a genuinely trained model checkpoint exist?** | **NO** | ❌ Missing | Workspace recursive scan (`*.pt`, `*.pth`, `*.ckpt`) found zero model checkpoints. Only `distutils-precedence.pth` exists in Python site-packages. |
| **2. Was any checkpoint produced using valid training data?** | **N/A** | ❌ None | No checkpoint exists; therefore no checkpoint has been trained on real or synthetic patient data. |
| **3. Is an associated validation history available?** | **NO** | ❌ None | No serialized training logs (`history.json`, TensorBoard logs, or training dictionaries) exist on disk. |
| **4. Has the independent test partition been used previously?** | **NO** | ✅ Preserved | Test splits (`cohort_a_test_features.csv`, `cohort_b_test_features.csv`) remain completely untouched and isolated. |
| **5. Do model architecture and checkpoint metadata match?** | **N/A** | ❌ None | No checkpoint exists to verify against `MultimodalCTRCDClassifier` or `ClinicalMLPEncoder`. |
| **6. Is the image-to-clinical-record mapping verified?** | **NO** | 🔴 BLOCKED | Confirmed unverified (`ISSUE-01` in `record_linkage_audit.csv`). Generic filenames `image (1).png`–`image (270).png` have no published lookup table to patient records. |
| **7. Can a valid clinical-only model be trained and evaluated independently?** | **YES** | 🟢 READY | Cohort A ($N=531$) has 25 baseline clinical predictors, confirmed binary CTRCD targets, and pre-existing stratified train/val/test splits ($371 / 80 / 80$). |

---

## 2. Detailed Findings by Prerequisite

### 2.1 Checkpoint Availability & Provenance Audit
- **Filesystem Scan:**
  A comprehensive search across `outputs/`, `src/`, `data/`, and root directories for `.pt`, `.pth`, and `.ckpt` files confirmed that no model weights or checkpoints have been saved to disk.
- **Module 15 Inspection:**
  `src/evaluation/validation_analysis.py` defines `evaluate_selected_checkpoint(checkpoint_path, ...)` and `analyze_training_history(history, ...)`. However, these are evaluation helper routines designed to ingest external checkpoints and histories; they do not construct or contain trained models.
- **Conclusion:** No prior model checkpoint exists. Any claim that a trained multimodal model was already evaluated would be fraudulent.

### 2.2 Independent Test Partition Integrity
- **Cohort A Splits (`data/splits/cohort_a_clinical_splits.json`):**
  - **Train:** $N=371$ records (38 CTRCD positive, 333 negative; prevalence 10.24%)
  - **Validation:** $N=80$ records (8 CTRCD positive, 72 negative; prevalence 10.00%)
  - **Test:** $N=80$ records (8 CTRCD positive, 72 negative; prevalence 10.00%)
- **Cohort B Splits (`data/splits/cohort_b_multimodal_splits.json`):**
  - **Train:** $N=189$ records (19 positive, 170 negative; prevalence 10.05%)
  - **Validation:** $N=40$ records (4 positive, 36 negative; prevalence 10.00%)
  - **Test:** $N=41$ records (4 positive, 37 negative; prevalence 9.76%)
- **Data Leakage Check:**
  - Index sets for train, validation, and test in both Cohort A and Cohort B are pairwise mutually disjoint ($\text{Train} \cap \text{Val} = \emptyset$, $\text{Train} \cap \text{Test} = \emptyset$, $\text{Val} \cap \text{Test} = \emptyset$).
  - Target variable `CTRCD` and survival duration `time` are strictly quarantined from input feature matrices.
  - Test sets have never been loaded for hyperparameter tuning or feature selection.

### 2.3 Image-to-Clinical Record Linkage Status
- **Audit Artifact:** `data/processed/mapping/record_linkage_audit.csv` and `unresolved_mappings.csv` (`ISSUE-01`).
- **Core Problem:** The dataset contains 270 Tissue Doppler Imaging (TDI) echocardiograms (`image (1).png` through `image (270).png`) and 270 Cohort B records. However:
  1. No patient identification numbers (MRNs, hashes, or study IDs) exist in any raw CSV or image metadata.
  2. The scientific data release paper (PMC10409791) does not document that `image (k).png` corresponds to row $k$ or $k-1$ of the CSV.
  3. Treating sequential file naming as patient alignment would violate biomedical research integrity principles.
- **Scientific Impact on Module 16:**
  - **Image-Only Baseline (EfficientNet-B0):** **BLOCKED**. Cannot associate image features with CTRCD ground-truth labels without assuming unverified sequential alignment.
  - **Multimodal Model (Fusion Classifier):** **BLOCKED**. Cannot construct genuine paired tuples $(x_{\text{image}}, x_{\text{clinical}}, y)$ on real patient data.

### 2.4 Viability of Clinical-Only Model Evaluation
- **Data Readiness:**
  - `data/processed/splits/cohort_a_train_features.csv` ($371 \times 25$)
  - `data/processed/splits/cohort_a_train_targets.csv` ($371 \times 2$)
  - `data/processed/splits/cohort_a_val_features.csv` ($80 \times 25$)
  - `data/processed/splits/cohort_a_val_targets.csv` ($80 \times 2$)
  - `data/processed/splits/cohort_a_test_features.csv` ($80 \times 25$)
  - `data/processed/splits/cohort_a_test_targets.csv` ($80 \times 2$)
- **Architecture Readiness:**
  - `ClinicalMLPEncoder` (`src/models/clinical_encoder.py`) is fully implemented with 25 input features $\to$ 128 $\to$ 64 $\to$ 32 clinical embedding.
  - Adding a linear classification head ($32 \to 2$) yields a complete Clinical-Only MLP classifier.
  - Class imbalance handling (`compute_class_weights` in `src/training/class_imbalance.py`) yields verified inverse-frequency weights: $w_0 = 0.557, w_1 = 4.917$.
- **Action Plan:**
  - Train the Clinical-Only MLP on `cohort_a_train`.
  - Perform hyperparameter tuning and threshold selection strictly on `cohort_a_val`.
  - Evaluate exactly once on `cohort_a_test`.
  - Calculate 95% bootstrap confidence intervals ($B=1000$).

---

## 3. Protocol for Module 16 Execution

1. **Implement Robust Evaluation & Threshold Framework:**
   - Create `src/evaluation/metrics.py` supporting comprehensive discrimination and calibration metrics, explicit handling of undefined cases, validation-only threshold tuning, and bootstrap uncertainty estimation.
2. **Implement and Train Clinical-Only Baseline:**
   - Create `src/models/clinical_classifier.py` incorporating `ClinicalMLPEncoder`.
   - Train on `cohort_a_train` with class-weighted cross-entropy loss and validation-based early stopping.
3. **Execute Threshold Selection on Validation Set:**
   - Search thresholds $\tau \in [0.05, 0.95]$ on validation probabilities to optimize clinically meaningful criteria (Youden's $J$, F1-score, sensitivity target $\ge 0.80$).
4. **Single-Pass Evaluation on Test Split:**
   - Evaluate the selected model and chosen threshold once on `cohort_a_test`.
   - Compute point estimates and 95% bootstrap confidence intervals.
5. **Formally Document Blocked Baselines:**
   - Record Image-Only and Multimodal experiments as scientifically blocked due to unresolved image-to-record linkage (`ISSUE-01`).
   - Prevent any fabrication of multimodal test results.
6. **Generate Visualizations and Comprehensive Report:**
   - ROC, PR curve, Confusion Matrix, Threshold Analysis, and Performance Comparison plots.
   - Compile findings into `outputs/reports/module16_performance_evaluation_report.md`.

---
*Report certified by Biomedical AI Evaluation Specialist. All findings verified against actual workspace filesystem state.*

