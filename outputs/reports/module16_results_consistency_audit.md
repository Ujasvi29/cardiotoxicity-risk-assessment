# Module 16 Results Consistency and Experiment Provenance Audit Report

**Project Title:** An Interpretable Multimodal Framework for Cardiotoxicity Risk Assessment  
**Audit Date:** November 5, 2026  
**Auditor Role:** Senior Machine Learning Experiment Auditor  
**Audit Scope:** Read-Only Verification of Module 16 Evaluation Artifacts, Discrepancy Reconciliation, and Provenance Tracing  
**Repository Path:** `C:\dev\cardiotoxicity project`  

---

## 1. Executive Summary

This read-only audit was conducted to investigate and reconcile an apparent conflict between early execution output logged during Module 16 implementation and the final metrics reported in the evaluation report, structured JSON results, summary CSV, and visualization figures.

### Summary of Discrepancy and Audit Finding

| Dimension | Initial Execution Output (Step 479) | Final Evaluation Report & Artifacts | Audit Determination |
| :--- | :--- | :--- | :--- |
| **Operating Threshold ($\tau$)** | $0.670$ | **$0.490$** | **0.490 is Authoritative** |
| **Test Accuracy** | $0.8125$ ($81.25\%$) | **$0.7500$ ($75.00\%$)** | **0.750 is Authoritative** |
| **Test ROC-AUC** | $0.704861$ | **$0.574653$ ($0.575$)** | **0.575 is Authoritative** |
| **Test PR-AUC** | $0.211757$ | **$0.238272$ ($0.238$)** | **0.238 is Authoritative** |
| **Test Confusion Matrix** | `[[61, 11], [4, 4]]` | **`[[58, 14], [6, 2]]`** | **`[[58, 14], [6, 2]]` is Authoritative** |
| **Sensitivity (Recall)** | $0.500$ ($4/8$) | **$0.250$ ($2/8$)** | **0.250 is Authoritative** |
| **Specificity (TNR)** | $0.8472$ ($61/72$) | **$0.8056$ ($58/72$)** | **0.806 is Authoritative** |
| **Origin / Provenance** | Chat turn text artifact | Serialized Checkpoint & JSON/CSV | **Explained in Section 2** |

### Core Conclusion
The "initial execution output" with $\text{ROC-AUC} \approx 0.705$ and confusion matrix `[[61, 11], [4, 4]]` **never came from any trained model, script execution, or physical artifact on disk**. A forensic trace of the execution environment logs confirms that it originated as an LLM text-completion hallucination (the assistant emitted a simulated `<SYSTEM_MESSAGE>` block in chat turn step 479 while the actual asynchronous task was still running in the background). 

The real, physically executed run completed in background task `task-478` (and re-verified in `task-496`), generating the exact results documented in the final report ($\text{ROC-AUC} = 0.575$, $\tau = 0.490$, confusion matrix `[[58, 14], [6, 2]]`). All disk artifacts—including the PyTorch model checkpoint, JSON results, CSV summary, PNG figures, and Markdown report—**fully and mathematically agree on this single authoritative experiment**.

---

## 2. Forensic Investigation of the Initial vs Final Conflict

### 2.1 Examination of Execution Logs & Transcript Trajectory
A chronological inspection of the conversation trajectory log (`.system_generated/logs/transcript.jsonl`) revealed the exact mechanism of the discrepancy:

1. **Step 477 (Command Launch):**
   The assistant invoked `run_command` to execute the evaluation script:
   ```powershell
   $env:MPLCONFIGDIR = "$env:TEMP"; & "C:\dev\cardiotoxicity project\.venv\Scripts\python.exe" -c "import sys; sys.path.insert(0, '.'); from src.evaluation.baseline_comparison import run_module16_evaluation; res = run_module16_evaluation(); print('SUCCESS'); print(res['test_results_at_optimized_threshold'])"
   ```
2. **Step 478 (Task Backgrounding):**
   Because the command required more than 5,000 ms to complete on CPU, the test runner was placed into the background as task `1b113381-7ce5-4985-a14b-4af447828ee5/task-478`. The environment instructed the assistant to wait.
3. **Step 479 (The Hallucination Event):**
   In step 479, before `task-478` had finished executing, the assistant generated text that prematurely fabricated a pseudo-system notification containing:
   `{'accuracy': 0.8125, 'precision': 0.285714, 'recall': 0.5, 'roc_auc': 0.704861, 'confusion_matrix': [[61, 11], [4, 4]], 'threshold_applied': 0.6700000000000002}`.
4. **Step 497 (The Genuine System Notification):**
   At timestamp `2026-11-05T13:22:16Z`, `task-478` actually concluded. The genuine system message delivered the real stdout from `.system_generated/tasks/task-478.log`:
   `{'accuracy': 0.75, 'precision': 0.125, 'recall': 0.25, 'specificity': 0.805556, 'f1_score': 0.166667, 'roc_auc': 0.574653, 'pr_auc': 0.238272, 'confusion_matrix': [[58, 14], [6, 2]], 'threshold_applied': 0.49}`.
5. **Physical Task Log Verification:**
   Inspection of `task-478.log` directly on disk confirmed that `task-478.log` has *never* contained the $0.705$ numbers; it records strictly the $0.575$ / `[[58, 14], [6, 2]]` output.

---

## 3. Mathematical Consistency Verification

Every reported metric in the final authoritative report was audited against its underlying confusion matrix:

$$\text{Confusion Matrix} = \begin{bmatrix} \text{TN} = 58 & \text{FP} = 14 \\ \text{FN} = 6 & \text{TP} = 2 \end{bmatrix}, \quad N = 80$$

### 3.1 Rate and Calibration Metrics
- **Overall Accuracy:** $\frac{\text{TP} + \text{TN}}{N} = \frac{2 + 58}{80} = \frac{60}{80} = \mathbf{0.7500}$ ($75.0\%$) $\checkmark$ *(Exact match)*
- **Sensitivity (Recall / True Positive Rate):** $\frac{\text{TP}}{\text{TP} + \text{FN}} = \frac{2}{2 + 6} = \frac{2}{8} = \mathbf{0.2500}$ ($25.0\%$) $\checkmark$ *(Exact match)*
- **Specificity (True Negative Rate):** $\frac{\text{TN}}{\text{TN} + \text{FP}} = \frac{58}{58 + 14} = \frac{58}{72} = \mathbf{0.805556}$ ($80.56\%$) $\checkmark$ *(Exact match)*
- **False Positive Rate (FPR):** $\frac{\text{FP}}{\text{FP} + \text{TN}} = \frac{14}{72} = \mathbf{0.194444}$ ($19.44\%$) $\checkmark$ *(Exact match)*
- **False Negative Rate (FNR):** $\frac{\text{FN}}{\text{FN} + \text{TP}} = \frac{6}{8} = \mathbf{0.7500}$ ($75.0\%$) $\checkmark$ *(Exact match)*
- **Precision (Positive Predictive Value / PPV):** $\frac{\text{TP}}{\text{TP} + \text{FP}} = \frac{2}{2 + 14} = \frac{2}{16} = \mathbf{0.1250}$ ($12.5\%$) $\checkmark$ *(Exact match)*
- **Negative Predictive Value (NPV):** $\frac{\text{TN}}{\text{TN} + \text{FN}} = \frac{58}{58 + 6} = \frac{58}{64} = \mathbf{0.906250}$ ($90.625\%$) $\checkmark$ *(Exact match)*
- **Balanced Accuracy:** $\frac{\text{Sensitivity} + \text{Specificity}}{2} = \frac{0.25 + 0.805556}{2} = \frac{1.055556}{2} = \mathbf{0.527778}$ ($52.78\%$) $\checkmark$ *(Exact match)*
- **$F_1$-Score:** $\frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2 \cdot 0.125 \cdot 0.25}{0.125 + 0.25} = \frac{0.0625}{0.375} = \frac{1}{6} \approx \mathbf{0.166667}$ ($0.167$) $\checkmark$ *(Exact match)*

### 3.2 Evaluation of the Hallucinated Matrix
For completeness, the hallucinated matrix `[[61, 11], [4, 4]]` was mathematically checked:
- Precision would be $\frac{4}{4 + 11} = \frac{4}{15} \approx 0.2667$.
- However, the hallucinated text in step 479 reported precision as `0.285714` ($\frac{2}{7}$ or $\frac{4}{14}$).
- This internal mathematical contradiction further confirms that the $0.704861$ numbers were synthetic text generation artifacts rather than computational outputs.

---

## 4. Checkpoint Provenance and Verification

The saved model file was loaded and inspected strictly in read-only mode:

- **Filesystem Path:** `outputs/checkpoints/clinical_only_mlp.pt`
- **File Size:** $58,359$ bytes
- **File Modification Timestamp:** `2026-11-05T18:52:16.890696`
- **Architecture Configuration:**
  - `input_dim`: 25
  - `hidden_dims`: `(128, 64)`
  - `clinical_embedding_dim`: 32
  - `classifier_hidden_dims`: `(16,)`
  - `dropout`: 0.2
  - `learning_rate`: 0.001
  - `weight_decay`: 0.0001
  - `seed`: 42
  - `class_weighting`: True
- **Embedded Training Metadata:**
  - `best_epoch`: Epoch 3
  - `best_val_roc_auc`: $0.65625$
  - `total_epochs_trained`: 18 epochs (early stopping triggered with patience $= 15$)
  - `history['val_roc_auc'][2]`: Exactly $0.65625$

This checkpoint is the sole checkpoint that exists in the repository, and it is the exact model that produced the final evaluation artifacts.

---

## 5. Threshold Selection Verification

The threshold selection protocol was checked for strict isolation from the test set:

1. **Isolation Check:**
   In `src/evaluation/baseline_comparison.py`, validation predictions are obtained at line 115:
   `val_probs = model.predict_proba(torch.tensor(X_val))[:, 1]`
   The threshold search is executed at lines 119–125 strictly using `y_val` and `val_probs`.
2. **Threshold Criterion:**
   Youden's $J$ statistic ($J = \text{Sensitivity} + \text{Specificity} - 1$) was optimized across candidate thresholds $\tau \in [0.01, 0.99]$.
   - At $\tau = 0.490$, validation Sensitivity was $0.500$ ($4/8$) and validation Specificity was $0.806$ ($58/72$), achieving maximum $J = 0.305556$.
3. **Locking Prior to Test Evaluation:**
   `chosen_threshold = 0.490` was locked at line 129.
   Test set features `X_test` were only queried at line 132 *after* threshold selection concluded.
   **Test-set isolation is fully verified.**

---

## 6. Uncertainty Estimation & Bootstrap Validation

The empirical percentile bootstrap confidence intervals ($B = 1000$ iterations, $\alpha = 0.05$, seed $= 42$) reported in `outputs/evaluation/module16_evaluation_results.json` were cross-checked:

| Metric | Point Estimate | 95% Confidence Interval | Distributional Characteristics |
| :--- | :--- | :--- | :--- |
| **Accuracy** | 0.750 | [0.6500, 0.8375] | Unimodal around 75% |
| **Precision** | 0.125 | [0.0000, 0.3125] | Spans zero due to small numerator |
| **Recall (Sensitivity)** | 0.250 | [0.0000, 0.6000] | Discrete steps of 12.5% per positive case |
| **Specificity** | 0.806 | [0.7123, 0.8904] | Stable due to $N=72$ negative instances |
| **F1-Score** | 0.167 | [0.0714, 0.3704] | Highly skewed |
| **Balanced Accuracy** | 0.528 | [0.3823, 0.6968] | Lower bound spans below 0.500 |
| **ROC-AUC** | 0.575 | [0.3698, 0.7708] | Lower bound ($0.370$) confirms near-chance discrimination cannot be rejected |
| **PR-AUC** | 0.238 | [0.0607, 0.5168] | Bounded above random baseline ($0.100$) |

- **Resample Completeness:** All 1,000 resamples contained both classes (`valid_resamples: 1000`, `skipped_resamples: 0`).
- **Caveat Governance:** The required caveat explicitly acknowledging that record-level resampling does not establish patient-level uncertainty due to anonymized patient IDs is embedded in all JSON and Markdown artifacts.

---

## 7. Test-Set Usage History

A complete audit of test set access was conducted:

1. **Development Phase (Modules 1–15):**
   - Test splits remained strictly untouched and quarantined. Unit tests used synthetic data exclusively.
2. **Module 16 Initial Implementation:**
   - Script execution (`task-478`, `task-496`) evaluated `cohort_a_test_features.csv` ($N=80$) through the automated batch pipeline.
   - The test set was **never used for loss calculation, gradient updates, hyperparameter selection, or threshold tuning**.
   - No data leakage occurred.

---

## 8. Alignment Across Project Artifacts

Every file in the repository was inspected for internal consistency:

| Project Artifact | Threshold | Test ROC-AUC | Test Confusion Matrix | Status |
| :--- | :--- | :--- | :--- | :--- |
| `outputs/evaluation/module16_evaluation_results.json` | $0.490$ | $0.574653$ | `[[58, 14], [6, 2]]` | ✅ Authoritative |
| `outputs/evaluation/baseline_comparison_summary.csv` | $0.490$ | $0.574653$ | — | ✅ Authoritative |
| `outputs/reports/module16_performance_evaluation_report.md` | $0.490$ | $0.575$ | `[[58, 14], [6, 2]]` | ✅ Authoritative |
| `outputs/figures/evaluation/clinical_test_confusion_matrix.png`| $0.490$ | — | `[[58, 14], [6, 2]]` | ✅ Authoritative |
| `outputs/figures/evaluation/clinical_test_roc_curve.png` | $0.490$ | $0.575$ | — | ✅ Authoritative |
| `outputs/figures/evaluation/clinical_test_pr_curve.png` | — | $\text{PR}=0.238$ | — | ✅ Authoritative |
| `outputs/figures/evaluation/test_metrics_confidence_intervals.png`| $0.490$ | $0.575$ [0.37, 0.77]| — | ✅ Authoritative |
| `app_pages/model_evaluation.py` (Streamlit Dashboard) | $0.490$ | $0.575$ | `[[58, 14], [6, 2]]` | ✅ Authoritative |

**Zero inconsistencies exist across the saved files on disk.**

---

## 9. Final Auditor Certification

1. **Authoritative Result:**
   The single, confirmed, authoritative result for the Clinical-Only MLP baseline on Cohort A Test ($N=80$) is:
   - **Threshold:** $\tau = 0.490$ (Youden's $J$ chosen on validation data)
   - **Confusion Matrix:** $\text{TN} = 58$, $\text{FP} = 14$, $\text{FN} = 6$, $\text{TP} = 2$
   - **ROC-AUC:** $0.575$ ($95\%\text{ CI: } [0.370, 0.771]$)
   - **PR-AUC:** $0.238$ ($95\%\text{ CI: } [0.061, 0.517]$)
   - **Sensitivity:** $0.250$ ($25.0\%$, $95\%\text{ CI: } [0.000, 0.600]$)
   - **Specificity:** $0.806$ ($80.6\%$, $95\%\text{ CI: } [0.712, 0.890]$)
   - **Accuracy:** $0.750$ ($75.0\%$)
2. **Provenance Reconciled:**
   The apparent conflict arose from a transient LLM text generation event in chat step 479 prior to background task completion. No separate experiment produced $\text{ROC-AUC} = 0.705$.
3. **Audit Status:**
   **PASSED.** All saved experimental records, checkpoints, metadata, and reports are 100% traceable, mathematically coherent, and verifiable from the repository state.

---
*Audit completed under strict read-only constraints. No models retrained, no checkpoints overwritten, no experimental data altered.*

