"""Publication-quality SHAP visualizations for Module 18.

All plots use matplotlib directly (no shap.plots) to ensure full compatibility
with headless servers and Streamlit environments.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation.shap_explainer import (
    CONTINUOUS_FEATURES,
    SHAPExplainerResult,
    compute_global_importance,
)

_FIG_DIR = Path(__file__).resolve().parents[2] / "outputs" / "figures" / "explainability"


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def plot_global_importance(
    result: SHAPExplainerResult,
    output_path: Optional[Path] = None,
) -> Path:
    """Horizontal bar chart of global feature importance (mean |SHAP|).

    Bars are colored by mean SHAP direction:
      - Positive mean SHAP → coral/red (feature generally increases CTRCD risk)
      - Negative mean SHAP → steelblue (feature generally decreases CTRCD risk)
    Error bars show ± 1 std of SHAP values across the explained records.
    """
    out_path = Path(output_path or _ensure_dir(_FIG_DIR) / "shap_global_importance.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    importance_df = compute_global_importance(result)
    # Sort ascending for horizontal bar chart (top feature at top of chart)
    importance_df = importance_df.sort_values("mean_abs_shap", ascending=True)

    n_features = len(importance_df)
    colors = [
        "#c0392b" if v >= 0 else "#2980b9"
        for v in importance_df["mean_shap"].values
    ]

    fig, ax = plt.subplots(figsize=(10, max(6, n_features * 0.38)))
    y_pos = np.arange(n_features)

    bars = ax.barh(
        y_pos,
        importance_df["mean_abs_shap"].values,
        xerr=importance_df["std_shap"].values,
        color=colors,
        edgecolor="white",
        linewidth=0.5,
        error_kw={"elinewidth": 1.0, "ecolor": "#555555", "capsize": 3},
        alpha=0.88,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(importance_df["feature_name"].values, fontsize=9)
    ax.set_xlabel("Mean |SHAP Value|  (Class 1 probability units)", fontsize=10)
    ax.set_title(
        "Clinical Feature Importance — Mean |SHAP|\n(CTRCD Risk — Clinical-Only MLP)",
        fontsize=12, fontweight="bold", pad=10,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend
    pos_patch = mpatches.Patch(color="#c0392b", alpha=0.88, label="Positive mean SHAP (↑ CTRCD probability)")
    neg_patch = mpatches.Patch(color="#2980b9", alpha=0.88, label="Negative mean SHAP (↓ CTRCD probability)")
    ax.legend(handles=[pos_patch, neg_patch], fontsize=8, loc="lower right")

    # Caption
    fig.text(
        0.01, 0.01,
        "Note: Higher value = stronger contribution to predictions. SHAP values do not establish causality.",
        fontsize=7, color="#555555", style="italic",
    )

    plt.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Module 18] Saved {out_path}")
    return out_path


def plot_shap_summary(
    result: SHAPExplainerResult,
    output_path: Optional[Path] = None,
) -> Path:
    """SHAP beeswarm-style summary plot (manual matplotlib implementation).

    - y-axis: features ranked by mean |SHAP| (highest at top)
    - x-axis: SHAP value for each test record
    - Color: scaled model input value for that feature (colormap)
    """
    out_path = Path(output_path or _ensure_dir(_FIG_DIR) / "shap_summary.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    importance_df = compute_global_importance(result)
    # Order: highest importance at top (last in list = top of plot)
    ordered_features = importance_df["feature_name"].values[::-1]  # top → bottom visually

    n_features = len(ordered_features)
    n_records  = result.shap_values.shape[0]

    # Map feature names to their column indices in the result arrays
    feat_to_idx = {f: i for i, f in enumerate(result.feature_names)}

    fig, ax = plt.subplots(figsize=(10, max(7, n_features * 0.42)))
    cmap = plt.get_cmap("coolwarm")

    all_scaled = result.test_X_scaled  # [N, 25]
    all_shap   = result.shap_values    # [N, 25]

    for y_rank, feat in enumerate(ordered_features):
        col_idx = feat_to_idx[feat]
        shap_vals   = all_shap[:, col_idx]
        scaled_vals = all_scaled[:, col_idx]

        # Normalize scaled values to [0,1] for coloring
        s_min, s_max = scaled_vals.min(), scaled_vals.max()
        if s_max > s_min:
            norm_vals = (scaled_vals - s_min) / (s_max - s_min)
        else:
            norm_vals = np.full_like(scaled_vals, 0.5)

        # Jitter on y-axis to avoid overlap (beeswarm approximation)
        rng = np.random.default_rng(42 + y_rank)
        jitter = rng.uniform(-0.3, 0.3, size=n_records)

        point_colors = [cmap(v) for v in norm_vals]
        ax.scatter(
            shap_vals,
            np.full(n_records, y_rank) + jitter,
            c=point_colors,
            alpha=0.7,
            s=18,
            linewidths=0,
        )

    ax.set_yticks(range(n_features))
    ax.set_yticklabels(ordered_features, fontsize=8)
    ax.axvline(0, color="#333333", linewidth=0.8, linestyle="--")
    ax.set_xlabel("SHAP Value  (impact on CTRCD probability)", fontsize=10)
    ax.set_title(
        "SHAP Summary Plot — Clinical Feature Contributions\n(CTRCD Risk — Clinical-Only MLP, N=80 test records)",
        fontsize=12, fontweight="bold", pad=10,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, orientation="vertical", fraction=0.03, pad=0.02)
    cbar.set_label("Feature Value (scaled: low → high)", fontsize=8)

    fig.text(
        0.01, 0.005,
        "Each dot = one test record. Color indicates the scaled feature value. x-axis shows SHAP contribution.",
        fontsize=7, color="#555555", style="italic",
    )

    plt.tight_layout(rect=[0, 0.02, 1, 1])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Module 18] Saved {out_path}")
    return out_path


def plot_individual_waterfall(
    result: SHAPExplainerResult,
    record_idx: int = 0,
    output_path: Optional[Path] = None,
) -> Path:
    """Waterfall / contribution bar chart for a single test record.

    Features sorted by absolute SHAP value (largest at top).
    Positive SHAP → red/coral bar. Negative SHAP → blue bar.
    Shows base value and final predicted probability.
    """
    out_path = Path(
        output_path or _ensure_dir(_FIG_DIR) / f"shap_individual_waterfall.png"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    shap_i   = result.shap_values[record_idx]  # [25]
    prob_i   = float(result.predicted_probs[record_idx])
    label_i  = int(result.test_y[record_idx])
    base_val = result.base_value
    threshold = result.threshold

    # Sort by absolute value
    order = np.argsort(np.abs(shap_i))[::-1]  # largest first
    feat_names_sorted = [result.feature_names[i] for i in order]
    shap_sorted       = shap_i[order]
    scaled_sorted     = result.test_X_scaled[record_idx, order]
    raw_sorted        = result.test_X_raw[record_idx, order]

    n = len(feat_names_sorted)
    colors = ["#c0392b" if v >= 0 else "#2980b9" for v in shap_sorted]

    fig, ax = plt.subplots(figsize=(10, max(6, n * 0.38)))
    y_pos = np.arange(n)

    ax.barh(y_pos, shap_sorted, color=colors, edgecolor="white", linewidth=0.5, alpha=0.88)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(
        [f"{fn}  (raw={rv:.3f}, scaled={sv:.3f})"
         for fn, rv, sv in zip(feat_names_sorted, raw_sorted, scaled_sorted)],
        fontsize=8,
    )
    ax.axvline(0, color="#333333", linewidth=0.8, linestyle="--")
    ax.set_xlabel("SHAP Value  (impact on CTRCD probability)", fontsize=10)

    pred_cls = "CTRCD+" if prob_i >= threshold else "CTRCD-"
    true_cls = "CTRCD+" if label_i == 1 else "CTRCD-"
    ax.set_title(
        f"SHAP Explanation — Test Record {record_idx}\n"
        f"Predicted: {prob_i:.4f} ({pred_cls}, τ={threshold})  |  True: {true_cls}  |  Base: {base_val:.4f}",
        fontsize=11, fontweight="bold", pad=10,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    pos_patch = mpatches.Patch(color="#c0392b", alpha=0.88, label="Positive contribution (↑ risk)")
    neg_patch = mpatches.Patch(color="#2980b9", alpha=0.88, label="Negative contribution (↓ risk)")
    ax.legend(handles=[pos_patch, neg_patch], fontsize=8, loc="lower right")

    fig.text(
        0.01, 0.005,
        "SHAP contributions are relative to the explainer base value. They do not establish causation.",
        fontsize=7, color="#555555", style="italic",
    )

    plt.tight_layout(rect=[0, 0.02, 1, 1])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Module 18] Saved {out_path}")
    return out_path

