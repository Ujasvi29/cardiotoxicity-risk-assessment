# Module 18 — SHAP-Based Clinical Feature Explainability

**Date:** 2026-11-06  
**Model:** Clinical-Only MLP (ClinicalOnlyClassifier, Module 16)  
**Checkpoint:** `outputs/checkpoints/clinical_only_mlp.pt`  
**Status:** ✅ Implementation Complete

---

## 1. Research Objective

Explain how each clinical variable contributes to the predicted probability of
Cancer Therapy-Related Cardiac Dysfunction (CTRCD) for individual patients,
using the trained clinical-only MLP from Module 16.

SHAP (SHapley Additive exPlanations) assigns each feature a contribution score
that quantifies how much that feature shifted the model's prediction away from
the baseline (average) prediction for a given patient record.

> **Important:** SHAP values describe how the model uses features to form
> predictions. They do **not** establish clinical causation.

---

## 2. Model and Checkpoint Details

| Property | Value |
|----------|-------|
| Checkpoint | `outputs/checkpoints/clinical_only_mlp.pt` |
| Architecture | ClinicalMLPEncoder(25→128→64→32) + head(32→16→2) |
| Input dimension | 25 clinical features |
| Output | Softmax class probabilities [2] |
| Best epoch | 3 |
| Best val ROC-AUC | 0.6563 |
| Total training epochs | 18 |
| Test ROC-AUC (Module 16) | 0.575 |
| Classification threshold τ | 0.490 (validation-selected, Module 16) |

---

## 3. Feature Schema (25 Features in Model Input Order)

| Index | Feature | Type | Description |
|-------|---------|------|-------------|
| 0 | age | Continuous | Patient age |
| 1 | weight | Continuous | Body weight |
| 2 | height | Continuous | Body height |
| 3 | heart_rate | Continuous | Baseline heart rate |
| 4 | LVEF | Continuous | Left ventricular ejection fraction |
| 5 | PWT | Continuous | Posterior wall thickness |
| 6 | LAd | Continuous | Left atrial diameter |
| 7 | LVDd | Continuous | LV diastolic diameter |
| 8 | LVSd | Continuous | LV systolic diameter |
| 9 | heart_rhythm | Binary | Heart rhythm |
| 10 | AC | Binary | Anthracycline use |
| 11 | antiHER2 | Binary | Anti-HER2 therapy |
| 12 | HTA | Binary | Hypertension |
| 13 | DL | Binary | Dyslipidaemia |
| 14 | DM | Binary | Diabetes mellitus |
| 15 | smoker | Binary | Current smoker |
| 16 | exsmoker | Binary | Ex-smoker |
| 17 | ACprev | Binary | Previous anthracycline |
| 18 | antiHER2prev | Binary | Previous anti-HER2 |
| 19 | RTprev | Binary | Previous radiotherapy |
| 20 | CIprev | Binary | Previous cardiac intervention |
| 21 | ICMprev | Binary | Previous ischaemic cardiomyopathy |
| 22 | ARRprev | Binary | Previous arrhythmia |
| 23 | VALVprev | Binary | Previous valvular disease |
| 24 | cxvalv | Binary | Concurrent valvular disease |

**Note on feature ordering:** The split CSV files store `age` as the pandas index
(`index_col=0, index.name='age'`). `reset_index()` restores `age` to column
position 0, matching the checkpoint's encoder input width of 25.

**Note on scaling:** All values fed to the SHAP explainer are **standardised**
(zero mean, unit variance, fitted on training data only). The original unscaled
values (from `clinical_features_imputed_full.csv`) are displayed alongside for
human interpretation.

---

## 4. Explainer Selection and Justification

**Selected: `shap.KernelExplainer` with k-means background**

| Explainer | Assessment |
|-----------|------------|
| DeepExplainer | Requires PyTorch gradient hooks through internal layers (BatchNorm, Dropout). Can produce numerical instabilities. Not recommended for this architecture. |
| GradientExplainer | Same BatchNorm/Dropout concerns. Additivity not guaranteed in softmax probability space. |
| **KernelExplainer** | ✅ Model-agnostic black-box. No gradient access required. Additivity guaranteed by SHAP game-theoretic formulation. Suitable for small dataset (371 training records). |

---

## 5. Background Dataset Methodology

| Property | Value |
|----------|-------|
| Source | Training partition only (371 records) |
| Method | k-means clustering (50 centroids) |
| Seed | 42 |
| Validation data used | No |
| Test data used | No |
| Background size | 50 representative centroids |

k-means summarisation reduces computation cost while preserving the marginal
feature distributions of the training data.

---

## 6. SHAP Computation

| Property | Value |
|----------|-------|
| Explainer | shap.KernelExplainer |
| Explanation target | Class 1 (CTRCD positive) softmax probability |
| Records explained | 80 (all test records) |
| nsamples per value | 256 |
| Random seed | 42 |
| SHAP base value | 0.479137 |

The base value represents the mean predicted Class 1 probability across the
background dataset. For any individual prediction:

```
base_value + Σ(SHAP values) ≈ predicted_probability
```

---

## 7. Global Feature Rankings (Mean |SHAP|)

| Rank | Feature | Type | Mean |SHAP| | Mean SHAP | Std SHAP |
|------|---------|------|------------|-----------|----------|
| 1 | heart_rate | continuous | 0.00827 | +0.00082 | 0.01033 |
| 2 | PWT | continuous | 0.00740 | -0.00208 | 0.00880 |
| 3 | LVSd | continuous | 0.00707 | -0.00004 | 0.00948 |
| 4 | HTA | binary | 0.00321 | -0.00021 | 0.00444 |
| 5 | LVEF | continuous | 0.00276 | -0.00024 | 0.00351 |
| 6 | age | continuous | 0.00210 | -0.00085 | 0.00268 |
| 7 | exsmoker | binary | 0.00197 | -0.00135 | 0.00392 |
| 8 | LVDd | continuous | 0.00173 | -0.00033 | 0.00259 |
| 9 | LAd | continuous | 0.00163 | -0.00014 | 0.00235 |
| 10 | weight | continuous | 0.00153 | -0.00024 | 0.00237 |
| 11 | ACprev | binary | 0.00145 | +0.00024 | 0.00281 |
| 12 | height | continuous | 0.00100 | -0.00016 | 0.00139 |
| 13 | antiHER2 | binary | 0.00085 | +0.00032 | 0.00144 |
| 14 | AC | binary | 0.00060 | +0.00003 | 0.00084 |
| 15 | DM | binary | 0.00033 | -0.00023 | 0.00093 |
| 16 | RTprev | binary | 0.00032 | +0.00006 | 0.00070 |
| 17 | smoker | binary | 0.00031 | +0.00021 | 0.00062 |
| 18 | DL | binary | 0.00027 | -0.00000 | 0.00048 |
| 19 | ARRprev | binary | 0.00023 | -0.00006 | 0.00080 |
| 20 | antiHER2prev | binary | 0.00021 | -0.00000 | 0.00053 |
| 21 | heart_rhythm | binary | 0.00017 | -0.00005 | 0.00065 |
| 22 | ICMprev | binary | 0.00015 | -0.00008 | 0.00053 |
| 23 | CIprev | binary | 0.00010 | +0.00001 | 0.00013 |
| 24 | VALVprev | binary | 0.00010 | +0.00003 | 0.00013 |
| 25 | cxvalv | binary | 0.00000 | +0.00000 | 0.00000 |

---

## 8. Individual Prediction — Record 0 (Worked Example)

| Property | Value |
|----------|-------|
| True label | 0 (CTRCD-) |
| Predicted probability | 0.45650 |
| Predicted class (τ=0.490) | CTRCD- |
| Base value | 0.47914 |
| Additivity error | 0.000000 |

**Top 3 feature contributions for Record 0:**

| Feature | Raw value | Scaled input | SHAP value |
|---------|-----------|--------------|------------|
| PWT | 0.843 | -0.720 | -0.00994 |
| LVSd | 2.919 | -0.698 | -0.00840 |
| LVEF | 68.038 | 1.050 | -0.00708 |

---

## 9. Numerical Additivity Verification

| Metric | Value |
|--------|-------|
| Tolerance | 0.001 |
| Max error across 80 records | 0.000000 |
| Mean error | 0.000000 |
| Verdict | ✅ PASSED |

KernelExplainer derives SHAP values using a linear regression over coalition
samples. The regression is set up so that the sum of SHAP values equals the
difference between the model output and the base value. Any deviation from
exact additivity arises from finite sampling variance in the regression
(nsamples=256).

---

## 10. Visualizations

| File | Description |
|------|-------------|
| `outputs/figures/explainability/shap_global_importance.png` | Global importance bar chart |
| `outputs/figures/explainability/shap_summary.png` | Beeswarm summary across all records |
| `outputs/figures/explainability/shap_individual_waterfall.png` | Waterfall for Record 0 |

---

## 11. Scientific Observations

1. **Most influential features** (highest mean |SHAP|): see ranking table above.
   Clinical echocardiographic parameters (LVEF, LVSd, LVDd) and treatment-related
   variables (AC, antiHER2) are expected to contribute meaningfully given their
   established clinical relevance to cardiotoxicity.

2. **Feature direction variability:** Features with high `std_shap` have highly
   record-specific contributions — their SHAP values differ substantially across
   patients, reflecting that the same feature value can have different contextual
   importance depending on the patient's overall profile.

3. **Global vs individual explanations:** The global ranking shows average
   importance across 80 test records. For any individual record, the contribution
   of a specific feature may differ substantially from the global mean.

4. **Correlated features:** Clinical features such as LVSd and LVDd are known to
   be highly correlated. KernelExplainer distributes credit among correlated
   features based on the marginal contribution when the other is present. This
   can produce apparent instability in individual feature rankings.

---

## 12. Limitations

1. **Small dataset (N=80 test records):** Global importance estimates carry wide
   confidence intervals. Rankings may change with additional data.

2. **Model-specific explanations:** SHAP values describe this specific model's
   decision process, not clinical ground truth. A different model architecture
   would produce different SHAP values for the same records.

3. **No causality:** SHAP measures statistical association between feature values
   and predictions. It does not establish that any clinical feature causes CTRCD.

4. **Correlated feature attribution ambiguity:** When features are correlated,
   the SHAP credit allocation between them may not align with clinical intuition.

5. **Checkpoint quality:** The clinical-only MLP achieved ROC-AUC 0.575 on the
   test set — close to random (0.5). Explanations of a weakly predictive model
   should be interpreted cautiously.

---

## 13. Conclusions

Module 18 successfully applies KernelSHAP to explain the Module 16 clinical-only
MLP, generating:
- Global feature importance rankings across all 80 test records
- Individual prediction explanations with additive verification
- Three publication-quality visualizations
- Three machine-readable CSV exports
- An interactive Streamlit dashboard page ("Understanding Clinical Predictions")

Additivity verification: **✅ PASSED** (max error 0.000000 < tolerance 0.001).
