# Module 18 — SHAP Explainability: Prerequisite Audit

**Date:** 2026-11-06  
**Auditor:** Module 18 prerequisite check (automated inspection)

---

## 1. Checkpoint Verification

| Property | Finding |
|----------|---------|
| File | `outputs/checkpoints/clinical_only_mlp.pt` |
| Keys | `model_state_dict`, `config`, `metadata` |
| Input dimension | **25** (confirmed from `encoder.network.0.weight` shape `[128, 25]`) |
| Architecture | `ClinicalMLPEncoder(25→128→64→32)` + `head(32→16→2)` |
| Best epoch | 3 |
| Best val ROC-AUC | 0.6563 |
| Total training epochs | 18 |
| Test threshold (Module 16) | τ = 0.490 (validation-selected) |
| Test ROC-AUC (Module 16) | 0.575 |
| **Status** | ✅ Genuine trained checkpoint exists. Not randomly initialised. |

### Full state dict

| Layer | Shape |
|-------|-------|
| encoder.network.0.weight | (128, 25) |
| encoder.network.0.bias | (128,) |
| encoder.network.3.weight | (64, 128) |
| encoder.network.3.bias | (64,) |
| encoder.network.6.weight | (32, 64) |
| encoder.network.6.bias | (32,) |
| head.0.weight | (16, 32) |
| head.0.bias | (16,) |
| head.3.weight | (2, 16) |
| head.3.bias | (2,) |

---

## 2. Feature Schema (25 Features)

| Index | Feature Name | Type | Description |
|-------|-------------|------|-------------|
| 0 | age | Continuous | Patient age (standardised, stored as CSV index) |
| 1 | weight | Continuous | Body weight (standardised) |
| 2 | height | Continuous | Body height (standardised) |
| 3 | heart_rate | Continuous | Baseline heart rate (standardised) |
| 4 | LVEF | Continuous | Left ventricular ejection fraction (standardised) |
| 5 | PWT | Continuous | Posterior wall thickness (standardised) |
| 6 | LAd | Continuous | Left atrial diameter (standardised) |
| 7 | LVDd | Continuous | LV diastolic diameter (standardised) |
| 8 | LVSd | Continuous | LV systolic diameter (standardised) |
| 9 | heart_rhythm | Binary | Heart rhythm (0=sinus, 1=other) |
| 10 | AC | Binary | Anthracycline use (current) |
| 11 | antiHER2 | Binary | Anti-HER2 therapy (current) |
| 12 | HTA | Binary | Hypertension |
| 13 | DL | Binary | Dyslipidaemia |
| 14 | DM | Binary | Diabetes mellitus |
| 15 | smoker | Binary | Current smoker |
| 16 | exsmoker | Binary | Ex-smoker |
| 17 | ACprev | Binary | Previous anthracycline use |
| 18 | antiHER2prev | Binary | Previous anti-HER2 therapy |
| 19 | RTprev | Binary | Previous radiotherapy |
| 20 | CIprev | Binary | Previous cardiac intervention |
| 21 | ICMprev | Binary | Previous ischaemic cardiomyopathy |
| 22 | ARRprev | Binary | Previous arrhythmia |
| 23 | VALVprev | Binary | Previous valvular disease |
| 24 | cxvalv | Binary | Concurrent valvular disease |

---

## 3. Feature Ordering Discovery — Critical Finding

**Finding:** The split CSV files (`cohort_a_*_features.csv`) save `age` as the **pandas index column** (`index_col=0`, `index.name='age'`). The 24 remaining features appear as DataFrame columns.

**Resolution:** `df.reset_index()` places `age` at column position 0, restoring the full 25-feature ordering that matches `encoder.network.0.weight` shape `[128, 25]`.

The `load_data_splits()` function in `src/evaluation/shap_explainer.py` applies this transformation and asserts column order equality against `FEATURE_NAMES` before returning.

Similarly, the target CSV files store `CTRCD` as the index and `time` as the only column. The binary label is recovered via `reset_index()['CTRCD']`.

---

## 4. Data Partition Sizes

| Partition | Records | CTRCD+ | CTRCD- | Imbalance |
|-----------|---------|--------|--------|-----------|
| Train (Cohort A) | 371 | 38 | 333 | 1 : 8.76 |
| Validation | 80 | — | — | — |
| Test | 80 | 8 | 72 | 1 : 9.0 |

---

## 5. Preprocessing State

- All split CSV values are **already StandardScaler-transformed** (fitted on training partition only during Module 6).
- Raw/original (imputed but unscaled) values: `data/processed/clinical_features_imputed_full.csv`.
- **Module 18 applies no additional preprocessing.** SHAP receives the same scaled inputs as the model.
- Scaler parameters are reflected in the trained model weights — no scaler object needs to be re-applied for inference.

---

## 6. SHAP Explainer Selection

### Candidates evaluated

| Explainer | Compatibility | Assessment |
|-----------|--------------|-----------|
| `shap.DeepExplainer` | Requires direct access to PyTorch internal layer outputs; known instability with BatchNorm and Dropout layers | ❌ Not recommended |
| `shap.GradientExplainer` | Requires gradient computation through BatchNorm/Dropout; additivity not guaranteed in softmax probability space | ❌ Not recommended |
| **`shap.KernelExplainer`** | Model-agnostic black-box function; no internal access required; additivity guaranteed by SHAP game-theoretic formulation | ✅ Selected |

### Decision rationale

KernelExplainer treats the model as a black box and estimates SHAP values using a weighted linear regression over feature coalitions. This approach:
1. Is fully compatible with any PyTorch model regardless of internal architecture.
2. Avoids all BatchNorm/Dropout gradient issues.
3. Provides theoretical additivity guarantees.
4. Is computationally feasible for the small dataset size (~370 training records).

---

## 7. Background Dataset Plan

| Property | Decision |
|----------|----------|
| Source | Training partition only (371 records) |
| Method | k-means clustering with 50 centroids |
| Library | `shap.kmeans()` |
| Seed | 42 |
| Validation data | ❌ Excluded |
| Test data | ❌ Excluded |

---

## 8. Additivity Space

KernelExplainer with a Class-1 probability wrapper operates in softmax probability space. The additivity relationship is:

```
base_value + Σ_i(shap_value_i) ≈ predicted_probability
```

Verification tolerance: `1e-3` (absolute difference). Small deviations arise from finite sampling variance in the linear regression (nsamples=256). If the tolerance is exceeded, the report will note this explicitly.

---

## 9. Conclusions

All prerequisites are satisfied:

- ✅ Genuine trained checkpoint exists
- ✅ 25-feature ordering confirmed and documented
- ✅ Feature loading procedure verified (age-as-index pattern)
- ✅ Preprocessing state confirmed (pre-scaled inputs)
- ✅ SHAP explainer selected with documented justification
- ✅ Background dataset restricted to training data only
- ✅ Module 16 threshold (τ=0.490) preserved

**Module 18 implementation is authorised to proceed.**

