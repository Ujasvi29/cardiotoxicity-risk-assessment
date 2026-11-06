# How to Read SHAP Values — Module 18 Guide

**Project:** An Interpretable Multimodal Framework for Cardiotoxicity Risk Assessment  
**Audience:** CSE students, university faculty, clinical collaborators  
**Purpose:** Step-by-step guide to interpreting the SHAP outputs produced by Module 18

---

## 1. What is SHAP? (Plain English)

Imagine a model that predicts whether a patient will develop cardiotoxicity (CTRCD). The model looks at 25 clinical measurements for each patient and outputs a probability — say, 0.72 (72% chance of CTRCD).

**SHAP answers the question:** "Which of the 25 measurements pushed this patient's prediction up or down from the average?"

The name stands for **SH**apley **A**dditive ex**P**lanations. The key idea is:

- Every prediction starts at a **base value** — the average prediction across the background dataset.
- Each feature then **adds to** or **subtracts from** that base value.
- The sum of all 25 feature contributions plus the base value equals the final predicted probability.

This is called the **additive property**:

```
base_value + SHAP(age) + SHAP(weight) + ... + SHAP(cxvalv) = predicted_probability
```

---

## 2. Opening the Global Importance CSV

**File:** `outputs/explainability/global_feature_importance.csv`

```powershell
# From the project root
Get-Content outputs\explainability\global_feature_importance.csv | Select-Object -First 10
```

Or open in Excel / any spreadsheet app.

**Columns:**

| Column | Meaning |
|--------|---------|
| `rank` | Rank by importance (1 = most important) |
| `feature_name` | Clinical feature name |
| `mean_abs_shap` | Average absolute SHAP value across all 80 test records |
| `mean_shap` | Average signed SHAP value (positive = feature generally pushes prediction up) |
| `std_shap` | Standard deviation of SHAP values across records |
| `feature_type` | continuous or binary |

---

## 3. Opening the Individual Explanations CSV

**File:** `outputs/explainability/individual_explanations.csv`

Each row is **one test patient**. It shows:
- Their true CTRCD label (0 or 1)
- The model's predicted probability
- The base value
- One `shap_<feature_name>` column per feature with that feature's SHAP value

---

## 4. Opening the Full SHAP Values CSV

**File:** `outputs/explainability/shap_values.csv`

This is the most detailed file. Each row is **one patient × one feature** combination.
For 80 patients × 25 features = **2,000 rows**.

**Key columns:**

| Column | Meaning |
|--------|---------|
| `record_index` | Which patient (0–79) |
| `feature_name` | Which clinical feature |
| `original_feature_value` | The raw/unscaled clinical measurement |
| `model_input_value` | The standardised value the model actually received |
| `shap_value` | The SHAP contribution for this feature for this patient |
| `absolute_shap_value` | `abs(shap_value)` — size of contribution regardless of direction |
| `contribution_direction` | "positive" or "negative" |
| `base_value` | The explainer's baseline (same for all rows) |
| `predicted_probability` | The model's Class-1 probability for this patient |

---

## 5. How to Find a Specific Feature

To see SHAP values for `LVEF` across all patients:

```python
import pandas as pd
df = pd.read_csv("outputs/explainability/shap_values.csv")
lvef_rows = df[df["feature_name"] == "LVEF"]
print(lvef_rows[["record_index", "original_feature_value", "shap_value"]].to_string())
```

---

## 6. Interpreting a Positive SHAP Value

A **positive SHAP value** means: "For this patient, this feature **increased** the predicted CTRCD probability relative to the base value."

**Example:** If `SHAP(LVEF) = +0.08` for Patient 5:  
→ This patient's LVEF value pushed the model's prediction **8 percentage points higher** than average.

This might happen if the patient has an unusually low LVEF (which is clinically associated with higher cardiac risk), and the model has learned this association.

---

## 7. Interpreting a Negative SHAP Value

A **negative SHAP value** means: "For this patient, this feature **decreased** the predicted CTRCD probability relative to the base value."

**Example:** If `SHAP(age) = -0.03` for Patient 5:  
→ This patient's age value pushed the prediction **3 percentage points lower** than average.

---

## 8. Comparing Absolute SHAP Values

The **absolute SHAP value** (`|SHAP|`) tells you the **magnitude** of a feature's influence, regardless of direction.

| Feature | SHAP value | Absolute SHAP | Interpretation |
|---------|-----------|---------------|----------------|
| LVEF | +0.08 | 0.08 | Strong positive influence |
| age | -0.03 | 0.03 | Moderate negative influence |
| DM | +0.01 | 0.01 | Weak influence |
| RTprev | -0.001 | 0.001 | Almost no influence for this patient |

The **global ranking** (`global_feature_importance.csv`) averages `|SHAP|` across all 80 patients to find which features matter most on average.

---

## 9. Finding the Strongest Contributing Features

**Globally** (across all patients):
```python
import pandas as pd
gdf = pd.read_csv("outputs/explainability/global_feature_importance.csv")
print(gdf[["rank", "feature_name", "mean_abs_shap"]].head(10).to_string())
```

**For a specific patient** (Patient 7):
```python
df = pd.read_csv("outputs/explainability/shap_values.csv")
p7 = df[df["record_index"] == 7].sort_values("absolute_shap_value", ascending=False)
print(p7[["feature_name", "original_feature_value", "shap_value"]].head(5).to_string())
```

---

## 10. Verifying the Additive Relationship

For any single patient, you can verify that:

```
base_value + sum(all 25 SHAP values) ≈ predicted_probability
```

```python
import pandas as pd
df = pd.read_csv("outputs/explainability/shap_values.csv")

# Select Patient 0
p0 = df[df["record_index"] == 0]

base    = p0["base_value"].iloc[0]
shap_sum = p0["shap_value"].sum()
pred     = p0["predicted_probability"].iloc[0]
error    = abs(base + shap_sum - pred)

print(f"Base value:    {base:.6f}")
print(f"Sum of SHAPs:  {shap_sum:.6f}")
print(f"Reconstructed: {base + shap_sum:.6f}")
print(f"Predicted:     {pred:.6f}")
print(f"Error:         {error:.6f}  (should be < 0.001)")
```

---

## 11. Original Value vs Scaled Model Input

The model was trained on **standardised** features (zero mean, unit variance). The SHAP values are computed in this scaled space.

| Column | Meaning |
|--------|---------|
| `original_feature_value` | The raw clinical measurement (e.g., LVEF = 55%) |
| `model_input_value` | The standardised value fed to the model (e.g., LVEF = -0.42) |

Both columns appear in `shap_values.csv`. Use `original_feature_value` to understand clinical context; use `model_input_value` to verify what the model actually received.

---

## 12. Inspecting Values in the Streamlit Dashboard

1. Launch the app:
   ```powershell
   cd "C:\dev\cardiotoxicity project"
   $env:MPLCONFIGDIR = "$env:TEMP"
   .venv\Scripts\streamlit run app.py
   ```
2. Open `http://localhost:8501` in your browser.
3. Select **"Understanding Clinical Predictions"** from the left sidebar.
4. Use the **Global Feature Importance** tab to see the ranked bar chart.
5. Use the **Individual Record Explorer** tab to pick a specific patient.
6. Use the **Numerical SHAP Inspector** tab to search and filter the full table.
7. Download any record's explanation as CSV using the download button.

---

## 13. Worked Numerical Example

> **Source:** Record 0 from the test set (`cohort_a_test_features.csv`).
> **Model:** Trained Clinical-Only MLP from `outputs/checkpoints/clinical_only_mlp.pt`.
> **Privacy:** No patient-identifying information is used. The index (0) is a positional evaluation row number.

Actual values generated for Record 0:

| Property | Exact Value | Clinical Interpretation |
|----------|-------------|-------------------------|
| Record Index | `0` | First evaluation subject in test partition |
| True Label | `0` | CTRCD negative (cardiotoxicity did not occur) |
| Predicted Probability | `0.456499` (45.65%) | Below risk threshold |
| Classification Threshold | `0.490000` | Module 16 validation-selected decision threshold |
| Predicted Class | `0` (Negative) | Model correctly predicts negative risk |
| Base Value (Expected) | `0.479137` (47.91%) | Mean prediction across training background |

Top 5 feature contributions for Record 0:

| Feature | Raw (Original) Value | Scaled Model Input | SHAP Value | Contribution Direction | Interpretation |
|---------|---------------------|--------------------|------------|------------------------|----------------|
| **PWT** | 0.843 cm | -0.720 | `-0.009938` | Negative (↓ risk) | Thinner posterior wall pushed probability down by 0.99% |
| **LVSd** | 2.919 cm | -0.698 | `-0.008396` | Negative (↓ risk) | Normal/low systolic diameter pushed probability down by 0.84% |
| **LVEF** | 68.038% | +1.050 | `-0.007075` | Negative (↓ risk) | Preserved baseline ejection fraction pushed probability down by 0.71% |
| **HTA** | 0.0 (No) | 0.000 | `+0.001953` | Positive (↑ risk) | Minor positive attribution relative to background |
| **weight** | 100.000 kg | -0.471 | `+0.000783` | Positive (↑ risk) | Weight offset minor positive attribution |

**Exact Additive Verification for Record 0:**

```
  Base Value:             0.479137
+ Sum of all 25 SHAPs:  - 0.022638
----------------------------------
= Reconstructed Output:   0.456499
= Model Predicted Prob:   0.456499
= Absolute Error:         0.00000000  (Exact agreement within floating-point tolerance)
```

---

## 14. What SHAP Does NOT Tell You

> [!CAUTION]
> **SHAP values describe the model's decision process, not clinical ground truth.**

1. **SHAP ≠ Causation.** A feature with a large positive SHAP does not mean that feature *causes* CTRCD. It means the model associated that feature value with higher CTRCD probability in its training data.

2. **SHAP ≠ Feature importance in nature.** The ranking reflects how *this specific model* uses features, not how clinically important a feature objectively is.

3. **Model quality matters.** The clinical-only MLP achieved ROC-AUC 0.575 — close to random. Explanations of a weakly predictive model carry inherent uncertainty.

4. **Correlated features.** When two features are correlated (e.g., LVSd and LVDd), SHAP distributes credit between them in ways that may not align with clinical intuition.

5. **Small dataset.** With only 80 test records, global rankings carry wide statistical uncertainty.

---

*This document is part of Module 18 — SHAP-Based Clinical Feature Explainability.*  
*For the full scientific report, see: `outputs/reports/module18_shap_explainability_report.md`*

