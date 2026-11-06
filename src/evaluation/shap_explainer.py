"""SHAP-Based Clinical Feature Explainability for the Clinical-Only MLP (Module 18).

Wraps the trained ClinicalOnlyClassifier with a KernelExplainer to generate
SHAP values for each clinical feature's contribution to Class 1 (CTRCD positive)
probability predictions.

Design decisions
----------------
KernelExplainer is selected over DeepExplainer and GradientExplainer because:
  - It is model-agnostic and requires no access to internal gradients or layer hooks.
  - It is compatible with any black-box prediction function, including PyTorch models
    with BatchNorm and Dropout layers.
  - It provides theoretical additivity guarantees (by construction from the SHAP
    game-theoretic formulation).
  - For the small dataset size (~370 training records) KernelExplainer is
    computationally feasible.

Background dataset: 50 k-means centroids summarised from the 371 training records.
  - k-means provides a compact, representative background that preserves the
    marginal feature distributions without using any validation or test records.

Explanation target: Class 1 (CTRCD positive) softmax probability.

Additivity: base_value + sum(shap_values[i]) ≈ predicted_probability[i]
  Tolerance: 1e-3 (absolute). KernelExplainer uses finite sampling, so small
  deviations are expected but should be well within this tolerance.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

# ---------------------------------------------------------------------------
# Feature schema — exact order matching encoder.network.0.weight input dim 25
# ---------------------------------------------------------------------------

FEATURE_NAMES: List[str] = [
    "age",           # 0  — continuous (standardised)
    "weight",        # 1  — continuous (standardised)
    "height",        # 2  — continuous (standardised)
    "heart_rate",    # 3  — continuous (standardised)
    "LVEF",          # 4  — continuous (standardised)
    "PWT",           # 5  — continuous (standardised)
    "LAd",           # 6  — continuous (standardised)
    "LVDd",          # 7  — continuous (standardised)
    "LVSd",          # 8  — continuous (standardised)
    "heart_rhythm",  # 9  — binary
    "AC",            # 10 — binary
    "antiHER2",      # 11 — binary
    "HTA",           # 12 — binary
    "DL",            # 13 — binary
    "DM",            # 14 — binary
    "smoker",        # 15 — binary
    "exsmoker",      # 16 — binary
    "ACprev",        # 17 — binary
    "antiHER2prev",  # 18 — binary
    "RTprev",        # 19 — binary
    "CIprev",        # 20 — binary
    "ICMprev",       # 21 — binary
    "ARRprev",       # 22 — binary
    "VALVprev",      # 23 — binary
    "cxvalv",        # 24 — binary
]

CONTINUOUS_FEATURES: List[str] = [
    "age", "weight", "height", "heart_rate", "LVEF", "PWT", "LAd", "LVDd", "LVSd"
]

BINARY_FEATURES: List[str] = [
    "heart_rhythm", "AC", "antiHER2", "HTA", "DL", "DM", "smoker", "exsmoker",
    "ACprev", "antiHER2prev", "RTprev", "CIprev", "ICMprev", "ARRprev",
    "VALVprev", "cxvalv"
]

# Module 16 validation-selected threshold (must NOT be changed)
MODULE16_THRESHOLD: float = 0.490

# Project root (two levels up from this file)
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data_splits(project_root: Optional[Path] = None) -> Dict:
    """Load all Cohort A train/val/test splits.

    Returns a dict with keys:
        train_X_scaled  : np.ndarray [371, 25]  — standardised model inputs
        train_y         : np.ndarray [371]       — binary labels
        val_X_scaled    : np.ndarray [80, 25]
        val_y           : np.ndarray [80]
        test_X_scaled   : np.ndarray [80, 25]
        test_y          : np.ndarray [80]
        train_X_raw     : np.ndarray [371, 25]  — imputed but NOT scaled
        test_X_raw      : np.ndarray [80, 25]   — imputed but NOT scaled
        train_df        : pd.DataFrame           — train features (scaled) with column names
        test_df         : pd.DataFrame           — test features (scaled) with column names

    Notes
    -----
    Feature CSVs store 'age' as the pandas index (index_col=0, index.name='age').
    Calling reset_index() places 'age' at column position 0, restoring the full
    25-feature ordering required by the model.

    Target CSVs store 'CTRCD' as the pandas index and 'time' as the only column.
    The binary label is recovered by reset_index()['CTRCD'].

    All scaled values are pre-computed by StandardScaler fitted on the training
    partition only. No re-fitting is performed here.
    """
    root = project_root or _PROJECT_ROOT
    splits_dir = root / "data" / "processed" / "splits"
    processed_dir = root / "data" / "processed"

    def _load_features(csv_path: Path) -> pd.DataFrame:
        df = pd.read_csv(csv_path, index_col=0)
        # 'age' is stored as the index — reset to column position 0
        df = df.reset_index()
        assert list(df.columns) == FEATURE_NAMES, (
            f"Column mismatch in {csv_path.name}.\n"
            f"  Expected: {FEATURE_NAMES}\n"
            f"  Got:      {list(df.columns)}"
        )
        return df

    def _load_targets(csv_path: Path) -> np.ndarray:
        df = pd.read_csv(csv_path, index_col=0)
        # 'CTRCD' is stored as the index
        labels = df.reset_index()["CTRCD"].values.astype(np.int64)
        return labels

    # Load scaled split data
    train_df = _load_features(splits_dir / "cohort_a_train_features.csv")
    val_df   = _load_features(splits_dir / "cohort_a_val_features.csv")
    test_df  = _load_features(splits_dir / "cohort_a_test_features.csv")

    train_y = _load_targets(splits_dir / "cohort_a_train_targets.csv")
    val_y   = _load_targets(splits_dir / "cohort_a_val_targets.csv")
    test_y  = _load_targets(splits_dir / "cohort_a_test_targets.csv")

    # Load raw (imputed, unscaled) values for the full cohort, then slice to test rows
    raw_full = pd.read_csv(processed_dir / "clinical_features_imputed_full.csv", index_col=0)
    raw_full = raw_full.reset_index()  # brings 'age' to col 0
    # Align feature names (may have same 25 columns)
    # The raw file uses the same 25-column schema
    raw_cols = [c for c in FEATURE_NAMES if c in raw_full.columns]
    if set(raw_cols) == set(FEATURE_NAMES):
        raw_full = raw_full[FEATURE_NAMES]
    else:
        # fallback: return zeros if raw file lacks some columns
        raw_full = raw_full.reindex(columns=FEATURE_NAMES, fill_value=0.0)

    # Match rows by position (splits were created by positional slicing)
    # Train/test/val sizes are known: 371 / 80 / 80 = 531 total
    n_train = len(train_df)
    n_val   = len(val_df)
    n_test  = len(test_df)

    # Load target file to get the original row ordering for raw data
    target_full = pd.read_csv(processed_dir / "clinical_targets_full.csv", index_col=0)
    target_full = target_full.reset_index()
    n_full = len(raw_full)

    # Use the same positional assumption as the split creation script
    train_X_raw = raw_full.iloc[:n_train].values.astype(np.float32)
    # val comes next, then test
    val_X_raw   = raw_full.iloc[n_train : n_train + n_val].values.astype(np.float32)
    test_X_raw  = raw_full.iloc[n_train + n_val : n_train + n_val + n_test].values.astype(np.float32)

    # Safety: sizes should sum correctly
    assert len(train_X_raw) == n_train, "Train raw size mismatch"

    return {
        "train_X_scaled": train_df.values.astype(np.float32),
        "train_y":        train_y,
        "val_X_scaled":   val_df.values.astype(np.float32),
        "val_y":          val_y,
        "test_X_scaled":  test_df.values.astype(np.float32),
        "test_y":         test_y,
        "train_X_raw":    train_X_raw,
        "test_X_raw":     test_X_raw,
        "train_df":       train_df,
        "test_df":        test_df,
    }


# ---------------------------------------------------------------------------
# Model wrapper
# ---------------------------------------------------------------------------

def build_model_wrapper(model):
    """Return a predict function compatible with shap.KernelExplainer.

    Parameters
    ----------
    model : ClinicalOnlyClassifier  (already in eval mode)

    Returns
    -------
    predict_fn : callable
        Accepts np.ndarray [N, 25] or torch.Tensor [N, 25], returns
        np.ndarray of shape [N] with Class 1 (CTRCD positive) probabilities.
    """
    model.eval()

    def predict_fn(X: np.ndarray) -> np.ndarray:
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                x_tensor = torch.as_tensor(
                    np.array(X, dtype=np.float32)
                )
                probs = model.predict_proba(x_tensor)  # [N, 2]
                return probs[:, 1].cpu().numpy().astype(np.float64)
        finally:
            model.train(was_training)

    return predict_fn


# ---------------------------------------------------------------------------
# Background dataset
# ---------------------------------------------------------------------------

def build_background(train_X_scaled: np.ndarray, n_clusters: int = 50, seed: int = 42):
    """Summarise the training data into k-means centroids for SHAP background.

    Parameters
    ----------
    train_X_scaled : np.ndarray [N_train, 25]
        Scaled training features. Must NOT include any validation or test records.
    n_clusters : int
        Number of k-means centroids. 50 provides a compact yet representative
        background for the 371-record training set.
    seed : int
        Random seed for k-means reproducibility.

    Returns
    -------
    shap.kmeans DenseData object with n_clusters data points.
    """
    import shap
    np.random.seed(seed)
    background = shap.kmeans(train_X_scaled, n_clusters)
    return background


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class SHAPExplainerResult:
    """Container for all Module 18 SHAP outputs."""
    shap_values: np.ndarray          # [N_test, 25]
    base_value: float                 # expected value from KernelExplainer
    test_X_scaled: np.ndarray        # [N_test, 25] model inputs (scaled)
    test_X_raw: np.ndarray           # [N_test, 25] original unscaled values
    test_y: np.ndarray               # [N_test] true labels (0/1)
    predicted_probs: np.ndarray      # [N_test] model's class-1 probabilities
    feature_names: List[str]
    additivity_errors: np.ndarray    # [N_test] |base + sum(shap) - predicted_prob|
    additivity_passed: bool          # True if max error < 1e-3
    additivity_tolerance: float
    n_explained: int
    n_background: int
    background_method: str
    explainer_type: str
    threshold: float                  # 0.490 from Module 16


# ---------------------------------------------------------------------------
# Main SHAP computation
# ---------------------------------------------------------------------------

def run_shap_explanation(
    checkpoint_path: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    seed: int = 42,
    nsamples: int = 256,
) -> SHAPExplainerResult:
    """Run the full SHAP explanation pipeline on the Module 16 checkpoint.

    Steps
    -----
    1. Load model from checkpoint.
    2. Load train/test splits.
    3. Build predict wrapper (Class 1 probability).
    4. Build k-means background (50 centroids from training data only).
    5. Create KernelExplainer.
    6. Compute SHAP values for all 80 test records.
    7. Verify additivity.
    8. Build and return SHAPExplainerResult.

    Parameters
    ----------
    checkpoint_path : Path, optional
        Path to clinical_only_mlp.pt. Defaults to outputs/checkpoints/clinical_only_mlp.pt.
    output_dir : Path, optional
        Root for output artefacts. Defaults to outputs/explainability/.
    seed : int
        Random seed (affects k-means and KernelExplainer sampling).
    nsamples : int
        Number of perturbation samples per SHAP value computation.
        256 gives good accuracy; increase for publication-quality results.

    Returns
    -------
    SHAPExplainerResult
    """
    import shap

    np.random.seed(seed)
    torch.manual_seed(seed)

    # Resolve paths
    root = _PROJECT_ROOT
    ckpt_path = checkpoint_path or root / "outputs" / "checkpoints" / "clinical_only_mlp.pt"
    out_dir = output_dir or root / "outputs" / "explainability"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # -- Step 1: Load model
    from src.models.clinical_classifier import ClinicalOnlyClassifier
    model, metadata = ClinicalOnlyClassifier.load_checkpoint(str(ckpt_path), device="cpu")
    model.eval()

    # Confirm input dimension matches feature schema
    expected_input_dim = len(FEATURE_NAMES)
    actual_input_dim = model.config.input_dim
    if actual_input_dim != expected_input_dim:
        raise ValueError(
            f"Checkpoint input_dim={actual_input_dim} does not match "
            f"FEATURE_NAMES count={expected_input_dim}."
        )

    # -- Step 2: Load data
    splits = load_data_splits(root)
    train_X_scaled = splits["train_X_scaled"]   # [371, 25]
    test_X_scaled  = splits["test_X_scaled"]    # [80, 25]
    test_X_raw     = splits["test_X_raw"]       # [80, 25]
    test_y         = splits["test_y"]           # [80]

    # -- Step 3: Build predict wrapper
    predict_fn = build_model_wrapper(model)

    # Compute predicted probabilities on test set
    predicted_probs = predict_fn(test_X_scaled)  # [80]

    # -- Step 4: Build background
    background = build_background(train_X_scaled, n_clusters=50, seed=seed)

    # -- Step 5: Create KernelExplainer
    # predict_fn returns [N] (1D) so shap_values will be [N, 25]
    explainer = shap.KernelExplainer(predict_fn, background)

    # -- Step 6: Compute SHAP values
    # nsamples controls accuracy vs speed trade-off; l1_reg=False ensures exact unpenalized Shapley values
    print(f"[Module 18] Computing SHAP values for {len(test_X_scaled)} test records "
          f"with nsamples={nsamples}...")
    shap_values = explainer.shap_values(test_X_scaled, nsamples=nsamples, l1_reg=False)

    # Handle possible list return (when multiple outputs)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]  # take first (and only) output
    shap_values = np.array(shap_values)  # [N_test, 25]

    base_value = float(explainer.expected_value)
    if isinstance(base_value, (list, np.ndarray)):
        base_value = float(base_value[0] if hasattr(base_value, '__len__') else base_value)

    print(f"[Module 18] SHAP base value: {base_value:.6f}")
    print(f"[Module 18] SHAP values shape: {shap_values.shape}")

    # -- Step 7: Verify additivity
    additivity_tolerance = 1e-3
    reconstructed = base_value + shap_values.sum(axis=1)
    additivity_errors = np.abs(reconstructed - predicted_probs)
    max_error = additivity_errors.max()
    additivity_passed = bool(max_error < additivity_tolerance)
    print(f"[Module 18] Additivity check: max_error={max_error:.6f}, "
          f"passed={additivity_passed} (tolerance={additivity_tolerance})")

    result = SHAPExplainerResult(
        shap_values=shap_values,
        base_value=base_value,
        test_X_scaled=test_X_scaled,
        test_X_raw=test_X_raw,
        test_y=test_y,
        predicted_probs=predicted_probs,
        feature_names=FEATURE_NAMES,
        additivity_errors=additivity_errors,
        additivity_passed=additivity_passed,
        additivity_tolerance=additivity_tolerance,
        n_explained=len(test_X_scaled),
        n_background=50,
        background_method="k-means (50 centroids from 371 training records)",
        explainer_type="shap.KernelExplainer",
        threshold=MODULE16_THRESHOLD,
    )

    return result


# ---------------------------------------------------------------------------
# Global importance
# ---------------------------------------------------------------------------

def compute_global_importance(result: SHAPExplainerResult) -> pd.DataFrame:
    """Compute global feature importance from SHAP values.

    Global importance = mean absolute SHAP value across all explained records.

    Parameters
    ----------
    result : SHAPExplainerResult

    Returns
    -------
    pd.DataFrame with columns:
        rank, feature_name, mean_abs_shap, mean_shap, std_shap, feature_type
    Sorted by mean_abs_shap descending. Rank starts from 1.
    """
    shap_arr = result.shap_values  # [N, 25]
    mean_abs = np.abs(shap_arr).mean(axis=0)
    mean_val = shap_arr.mean(axis=0)
    std_val  = shap_arr.std(axis=0)

    rows = []
    for i, name in enumerate(result.feature_names):
        ftype = "continuous" if name in CONTINUOUS_FEATURES else "binary"
        rows.append({
            "feature_name":  name,
            "mean_abs_shap": float(mean_abs[i]),
            "mean_shap":     float(mean_val[i]),
            "std_shap":      float(std_val[i]),
            "feature_type":  ftype,
        })

    df = pd.DataFrame(rows)
    df = df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", range(1, len(df) + 1))
    return df


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------

def export_shap_csv(result: SHAPExplainerResult, output_dir: Optional[Path] = None) -> Dict[str, Path]:
    """Export SHAP values to three CSV files.

    Files created
    -------------
    1. shap_values.csv        — long format (one row per record × feature)
    2. global_feature_importance.csv — global importance table
    3. individual_explanations.csv   — wide format (one row per record)

    Returns
    -------
    Dict mapping {name: Path} of created files.
    """
    out_dir = Path(output_dir or _PROJECT_ROOT / "outputs" / "explainability")
    out_dir.mkdir(parents=True, exist_ok=True)

    shap_arr = result.shap_values          # [N, 25]
    n = len(result.predicted_probs)

    # -- File 1: Long format SHAP values
    rows = []
    for i in range(n):
        prob_i  = float(result.predicted_probs[i])
        base_i  = result.base_value
        label_i = int(result.test_y[i])
        for j, feat in enumerate(result.feature_names):
            sv = float(shap_arr[i, j])
            rows.append({
                "record_index":          i,
                "feature_name":          feat,
                "original_feature_value": float(result.test_X_raw[i, j]),
                "model_input_value":     float(result.test_X_scaled[i, j]),
                "shap_value":            sv,
                "absolute_shap_value":   abs(sv),
                "contribution_direction": "positive" if sv >= 0 else "negative",
                "base_value":            float(base_i),
                "predicted_probability": prob_i,
                "true_label":            label_i,
            })
    shap_long_df = pd.DataFrame(rows)
    p1 = out_dir / "shap_values.csv"
    shap_long_df.to_csv(p1, index=False)
    print(f"[Module 18] Saved {p1} ({len(shap_long_df)} rows)")

    # -- File 2: Global feature importance
    global_df = compute_global_importance(result)
    p2 = out_dir / "global_feature_importance.csv"
    global_df.to_csv(p2, index=False)
    print(f"[Module 18] Saved {p2} ({len(global_df)} rows)")

    # -- File 3: Wide format per-record explanations
    wide_rows = []
    for i in range(n):
        prob_i   = float(result.predicted_probs[i])
        label_i  = int(result.test_y[i])
        pred_cls = 1 if prob_i >= result.threshold else 0
        row = {
            "record_index":        i,
            "true_label":          label_i,
            "predicted_probability": prob_i,
            "predicted_class":     pred_cls,
            "threshold":           result.threshold,
            "base_value":          result.base_value,
            "additivity_error":    float(result.additivity_errors[i]),
        }
        for j, feat in enumerate(result.feature_names):
            row[f"shap_{feat}"] = float(shap_arr[i, j])
        wide_rows.append(row)
    wide_df = pd.DataFrame(wide_rows)
    p3 = out_dir / "individual_explanations.csv"
    wide_df.to_csv(p3, index=False)
    print(f"[Module 18] Saved {p3} ({len(wide_df)} rows)")

    return {"shap_values": p1, "global_importance": p2, "individual_explanations": p3}

