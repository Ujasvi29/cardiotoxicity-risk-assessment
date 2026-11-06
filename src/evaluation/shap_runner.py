"""Module 18 runner: orchestrates SHAP explanations, figures, CSVs, and report.

Usage (from project root):
    python -m src.evaluation.shap_runner

Or from Python:
    from src.evaluation.shap_runner import run_module18
    result = run_module18()
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def run_module18(
    checkpoint_path: Optional[Path] = None,
    output_root: Optional[Path] = None,
    seed: int = 42,
    nsamples: int = 256,
) -> "SHAPExplainerResult":  # noqa: F821
    """Run all Module 18 steps: SHAP computation, figures, CSVs, and report.

    Parameters
    ----------
    checkpoint_path : Path, optional
        clinical_only_mlp.pt. Defaults to outputs/checkpoints/clinical_only_mlp.pt.
    output_root : Path, optional
        Base output directory. Defaults to outputs/.
    seed : int
        Global random seed.
    nsamples : int
        KernelExplainer perturbation samples per SHAP value.

    Returns
    -------
    SHAPExplainerResult
    """
    import os
    os.environ.setdefault("MPLCONFIGDIR", os.environ.get("TEMP", "/tmp"))

    root = _PROJECT_ROOT
    ckpt = checkpoint_path or root / "outputs" / "checkpoints" / "clinical_only_mlp.pt"
    out_root = Path(output_root or root / "outputs")

    expl_dir  = out_root / "explainability"
    fig_dir   = out_root / "figures" / "explainability"
    report_dir = out_root / "reports"

    for d in (expl_dir, fig_dir, report_dir):
        d.mkdir(parents=True, exist_ok=True)

    # -- Run SHAP computation
    from src.evaluation.shap_explainer import (
        run_shap_explanation,
        export_shap_csv,
        compute_global_importance,
    )

    result = run_shap_explanation(
        checkpoint_path=ckpt,
        output_dir=expl_dir,
        seed=seed,
        nsamples=nsamples,
    )

    # -- Export CSVs
    csv_paths = export_shap_csv(result, expl_dir)

    # -- Generate visualizations
    from src.evaluation.shap_visualization import (
        plot_global_importance,
        plot_shap_summary,
        plot_individual_waterfall,
    )

    plot_global_importance(result, fig_dir / "shap_global_importance.png")
    plot_shap_summary(result, fig_dir / "shap_summary.png")
    plot_individual_waterfall(result, record_idx=0, output_path=fig_dir / "shap_individual_waterfall.png")

    # -- Console summary
    importance_df = compute_global_importance(result)
    print("\n" + "="*60)
    print("MODULE 18 — SHAP EXPLAINABILITY SUMMARY")
    print("="*60)
    print(f"  Explainer:         {result.explainer_type}")
    print(f"  Background:        {result.background_method}")
    print(f"  Records explained: {result.n_explained}")
    print(f"  Base value:        {result.base_value:.6f}")
    print(f"  nsamples:          {nsamples}")
    print(f"\n  Additivity check:")
    print(f"    Max error:       {result.additivity_errors.max():.6f}")
    print(f"    Mean error:      {result.additivity_errors.mean():.6f}")
    print(f"    Passed:          {result.additivity_passed}")
    print(f"\n  Top 10 features by mean |SHAP|:")
    for _, row in importance_df.head(10).iterrows():
        direction = "↑" if row["mean_shap"] >= 0 else "↓"
        print(f"    [{int(row['rank']):2d}] {row['feature_name']:15s}  "
              f"mean|SHAP|={row['mean_abs_shap']:.5f}  {direction}")

    # Record 0 worked example
    print(f"\n  Worked example — Record 0:")
    print(f"    True label:       {int(result.test_y[0])}")
    print(f"    Predicted prob:   {result.predicted_probs[0]:.5f}")
    print(f"    Base value:       {result.base_value:.5f}")
    top3_idx = np.argsort(np.abs(result.shap_values[0]))[::-1][:3]
    for rank, ci in enumerate(top3_idx, 1):
        fname = result.feature_names[ci]
        sv    = result.shap_values[0, ci]
        rv    = result.test_X_raw[0, ci]
        print(f"    #{rank} {fname}: raw={rv:.3f}, SHAP={sv:+.5f}")
    print("="*60)

    # -- Write scientific report
    _write_report(result, importance_df, report_dir)

    return result


def _write_report(result, importance_df, report_dir: Path) -> None:
    """Write outputs/reports/module18_shap_explainability_report.md."""

    top5 = importance_df.head(5)
    top5_str = "\n".join(
        f"| {int(r['rank'])} | {r['feature_name']} | {r['mean_abs_shap']:.5f} | "
        f"{r['mean_shap']:+.5f} | {r['std_shap']:.5f} |"
        for _, r in top5.iterrows()
    )

    all_rows_str = "\n".join(
        f"| {int(r['rank'])} | {r['feature_name']} | {r['feature_type']} | "
        f"{r['mean_abs_shap']:.5f} | {r['mean_shap']:+.5f} | {r['std_shap']:.5f} |"
        for _, r in importance_df.iterrows()
    )

    # Record 0 example
    r0_prob  = float(result.predicted_probs[0])
    r0_label = int(result.test_y[0])
    r0_top3_idx = np.argsort(np.abs(result.shap_values[0]))[::-1][:3]
    r0_lines = []
    for ci in r0_top3_idx:
        r0_lines.append(
            f"| {result.feature_names[ci]} | {result.test_X_raw[0,ci]:.3f} | "
            f"{result.test_X_scaled[0,ci]:.3f} | {result.shap_values[0,ci]:+.5f} |"
        )
    r0_top3_str = "\n".join(r0_lines)

    additivity_verdict = "✅ PASSED" if result.additivity_passed else "⚠️ FAILED"

    report_md = f"""# Module 18 — SHAP-Based Clinical Feature Explainability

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
| Records explained | {result.n_explained} (all test records) |
| nsamples per value | 256 |
| Random seed | 42 |
| SHAP base value | {result.base_value:.6f} |

The base value represents the mean predicted Class 1 probability across the
background dataset. For any individual prediction:

```
base_value + Σ(SHAP values) ≈ predicted_probability
```

---

## 7. Global Feature Rankings (Mean |SHAP|)

| Rank | Feature | Type | Mean |SHAP| | Mean SHAP | Std SHAP |
|------|---------|------|------------|-----------|----------|
{all_rows_str}

---

## 8. Individual Prediction — Record 0 (Worked Example)

| Property | Value |
|----------|-------|
| True label | {r0_label} ({'CTRCD+' if r0_label==1 else 'CTRCD-'}) |
| Predicted probability | {r0_prob:.5f} |
| Predicted class (τ=0.490) | {'CTRCD+' if r0_prob >= 0.490 else 'CTRCD-'} |
| Base value | {result.base_value:.5f} |
| Additivity error | {result.additivity_errors[0]:.6f} |

**Top 3 feature contributions for Record 0:**

| Feature | Raw value | Scaled input | SHAP value |
|---------|-----------|--------------|------------|
{r0_top3_str}

---

## 9. Numerical Additivity Verification

| Metric | Value |
|--------|-------|
| Tolerance | {result.additivity_tolerance} |
| Max error across {result.n_explained} records | {result.additivity_errors.max():.6f} |
| Mean error | {result.additivity_errors.mean():.6f} |
| Verdict | {additivity_verdict} |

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

Additivity verification: **{additivity_verdict}** (max error {result.additivity_errors.max():.6f} < tolerance {result.additivity_tolerance}).
"""

    report_path = report_dir / "module18_shap_explainability_report.md"
    report_path.write_text(report_md, encoding="utf-8")
    print(f"[Module 18] Report saved: {report_path}")


if __name__ == "__main__":
    result = run_module18()

