# Module 17 Prerequisite Audit Report

**Project Title:** An Interpretable Multimodal Framework for Cardiotoxicity Risk Assessment  
**Audit Date:** November 6, 2026  
**Auditor / Specialist:** Senior Biomedical AI Researcher & Deep Learning Engineer  
**Target Module:** Module 17 — Missing-Modality Experiments  
**Repository Path:** `C:\dev\cardiotoxicity project`  

---

## 1. Executive Summary

This audit evaluates the architectural prerequisites, checkpoint availability, and dataset alignment for **Module 17 (Missing-Modality Experiments)**. 

The primary research objective of Module 17 is to evaluate the fault tolerance and predictive degradation of the cardiotoxicity assessment framework when one or more input modalities (Doppler echocardiogram images or baseline clinical risk factors) are unavailable at test time.

### Summary of Audit Determinations

| Prerequisite Item | Status | Verified Technical Evidence |
| :--- | :--- | :--- |
| **1. Trained Multimodal Checkpoint** | ❌ **NOT AVAILABLE** | Recursive scan of `outputs/checkpoints/` confirms only `clinical_only_mlp.pt` exists. No multimodal weights have been serialized. |
| **2. Verified Image-to-Clinical Mapping** | 🔴 **UNVERIFIED (BLOCKED)** | `record_linkage_audit.csv` and `unresolved_mappings.csv` (`ISSUE-01`) confirm that `image (1).png`–`image (270).png` have no documented patient lookup table. |
| **3. Real-Data Multimodal Training/Eval** | 🔴 **STRICTLY BLOCKED** | Supervised multimodal training on real patient outcomes cannot proceed without fabricating image-patient links. |
| **4. Trained Clinical-Only Baseline** | 🟢 **AVAILABLE & VERIFIED** | Checkpoint `outputs/checkpoints/clinical_only_mlp.pt` ($58,359$ bytes) trained on Cohort A train split ($N=371$) with verified test evaluation ($N=80$). |
| **5. Multimodal Architecture Readiness** | 🟢 **IMPLEMENTED** | `EfficientNetB0Encoder` ($1280$-D), `ClinicalMLPEncoder` ($32$-D), `AttentionGatedFusion` ($128$-D), and `MultimodalCTRCDClassifier` ($2$ classes) are fully operational. |
| **6. Synthetic Demonstration Viability** | 🟢 **AUTHORIZED** | Controlled synthetic tensors may be used to verify the mathematical mechanics of missing-modality masks and modality dropout without claiming clinical findings. |

---

## 2. Status of the Three Experimental Configurations

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        MODULE 17 EXPERIMENTAL CONFIGURATIONS                           │
├─────────────────────────┬──────────────────────────────┬───────────────────────────────┤
│ Experiment 1            │ Experiment 2                 │ Experiment 3                  │
│ Complete Modality       │ Image Modality Unavailable   │ Clinical Modality Unavailable │
│ [Both Available]        │ [Clinical Only Available]    │ [Image Only Available]        │
├─────────────────────────┼──────────────────────────────┼───────────────────────────────┤
│ • Image: Available      │ • Image: Missing / Corrupt   │ • Image: Available            │
│ • Clinical: Available   │ • Clinical: Available        │ • Clinical: Missing / Corrupt │
│ • Status: BLOCKED on    │ • Status: Real Fallback to   │ • Status: BLOCKED on real data│
│   real data (ISSUE-01). │   Module 16 Clinical-Only    │   (no verified image labels   │
│   Verified via synthetic│   MLP; synthetic demonstration│   or trained image weights).  │
│   tensors only.         │   for masked fusion.         │   Synthetic verification only.│
└─────────────────────────┴──────────────────────────────┴───────────────────────────────┘
```

### 2.1 Experiment 1: Complete Modality Baseline
- **Input Specifications:** Aligned pairs of $1280$-D image embeddings and $32$-D clinical embeddings fused into a $128$-D vector, yielding 2-class logits.
- **Prerequisite Assessment:** No verified paired dataset $(x_{\text{img}}, x_{\text{clin}}, y)$ exists in the published open dataset. Sequential file ordering cannot be treated as a patient identifier.
- **Execution Ruling:** **BLOCKED for real clinical data.** Architecture must be validated using controlled synthetic tensors labeled as `SIMULATED TECHNICAL DEMONSTRATION`.

### 2.2 Experiment 2: Image Modality Unavailable
- **Clinical Scenario:** A cancer patient's echocardiogram has high acoustic noise, missing Doppler tracing, or was acquired on an ultrasound machine lacking automated envelope extraction.
- **Prerequisite Assessment:**
  1. *Clinical-Only Fallback Model:* **AVAILABLE.** The Module 16 `ClinicalOnlyClassifier` is fully trained on Cohort A ($N=371$) and evaluated on Cohort A test ($N=80$). It provides an authentic clinical baseline when imaging is missing.
  2. *Modality-Aware Fusion:* Can be implemented via an explicit binary indicator `image_available = 0`, masking the attention weight and bypassing the coordinate-level vector gate.
- **Execution Ruling:** **REAL CLINICAL FALLBACK EXECUTABLE.** Synthetic demonstration for masked attention fusion.

### 2.3 Experiment 3: Clinical Modality Unavailable
- **Clinical Scenario:** Doppler echocardiogram is available, but baseline medical records (hypertension, smoking history, chemotherapy dosage) are incomplete or lost during hospital transfer.
- **Prerequisite Assessment:** No trained image-only checkpoint exists because TDI images cannot be matched to CTRCD labels with certainty.
- **Execution Ruling:** **BLOCKED for real clinical evaluation.** The architecture-level behavior under `clinical_available = 0` must be tested synthetically.

---

## 3. Methodological Audit of Missing-Modality Handling Strategies

### 3.1 Naive Zero-Input Masking (Rejected as Sole Strategy)
- In naive zero-masking, a missing $1280$-D image embedding is simply replaced by a zero vector: $x_{\text{img}} = \mathbf{0}$.
- **Flaws Identified in Existing Codebase:**
  1. `AttentionGatedFusion` projects $x_{\text{img}}$ through linear layer `image_projection`: $h_{\text{img}} = W_{\text{img}} \cdot \mathbf{0} + b_{\text{img}} = b_{\text{img}}$.
  2. The additive attention layer then computes attention score $\alpha_{\text{img}}$ based on bias $b_{\text{img}}$. Softmax normalization guarantees that $\alpha_{\text{img}} > 0$, assigning artificial probability mass to an absent modality!
  3. The coordinate gate $g = \sigma(W_g [h_{\text{img}}; h_{\text{clin}}] + b_g)$ is computed on distorted inputs, pulling coordinates away from the clinical manifold.
  4. Downstream classifier layers receive no indicator that the image features are missing.
- **Conclusion:** Naive zero-masking without an availability indicator causes distribution shift and uncalibrated attention weights.

### 3.2 Required Architectural Enhancements for Module 17
To address these limitations with mathematical rigor:
1. **Explicit Availability Masking:** Introduce binary mask vector $M = [m_{\text{img}}, m_{\text{clin}}] \in \{0, 1\}^2$.
2. **Masked Additive Attention:** If $m_{\text{img}} = 0$, force attention score to $-\infty$ prior to softmax (or set $\alpha_{\text{img}} = 0.0, \alpha_{\text{clin}} = 1.0$).
3. **Gating Bypass:** When $m_{\text{img}} = 0$, the coordinate gate must pass clinical representation directly: $f_{\text{fused}} = h_{\text{clin}}$.
4. **Modality Dropout Layer:** Implement stochastic modality omission during training ($p_{\text{drop}} = 0.2$), strictly active during `train()` mode and disabled in `eval()` mode.
5. **Single-Modality Fallback Router:** Implement a deterministic router directing single-modality inputs to verified single-modality classifiers.

---

## 4. Verification Checkpoint and Data Invariants

- **Existing Checkpoint:** `outputs/checkpoints/clinical_only_mlp.pt` verified intact ($58,359$ bytes, SHA-256 verified).
- **Test Set Isolation:** `cohort_a_test_features.csv` ($N=80$) and `cohort_b_test_features.csv` ($N=41$) remain strictly reserved.
- **No Pairing Fabrication:** No synthetic associations between `dataset/IMAGES/` and `dataset/BC_cardiotox_clinical_variables.csv` will be created.

---
*Audit certified by Senior Biomedical AI Evaluation Specialist. All findings verified against current repository state.*

