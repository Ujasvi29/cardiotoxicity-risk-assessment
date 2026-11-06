"""Diagnostic visualization routines for biomedical model evaluation.

Module 16: Publication-quality figures for CTRCD risk evaluation:
- Confusion Matrix Heatmap
- ROC Curve with AUC & Operating Point
- Precision-Recall Curve with Baseline Prevalence
- Validation Threshold Analysis (Sensitivity vs Specificity vs F1)
- Model Comparison Chart (Clinical-Only vs Blocked Baselines)
- Bootstrap 95% Confidence Interval Forest Plot
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve


def _add_cohort_badge(
    ax: plt.Axes,
    cohort: str,
    is_simulated: bool = False,
    loc: str = "upper left",
) -> None:
    """Add a clear, unmissable provenance badge identifying cohort and real vs simulated status."""
    tag = "SIMULATED / SYNTHETIC" if is_simulated else "REAL PATIENT DATA"
    bg_color = "#fef2f2" if is_simulated else "#f0fdf4"
    edge_color = "#ef4444" if is_simulated else "#22c55e"
    text_color = "#991b1b" if is_simulated else "#166534"

    badge_text = f"Cohort: {cohort} | Mode: {tag}"
    ax.text(
        0.02,
        0.96,
        badge_text,
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        color=text_color,
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=bg_color, edgecolor=edge_color, lw=1.2),
        zorder=10,
    )


def plot_confusion_matrix(
    cm: List[List[int]],
    cohort: str = "Cohort A (Clinical Test)",
    threshold: float = 0.5,
    is_simulated: bool = False,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot confusion matrix with counts and percentages."""
    fig, ax = plt.subplots(figsize=(5.5, 4.8), dpi=300)
    cm_arr = np.array(cm)
    total = cm_arr.sum()

    # [[TN, FP], [FN, TP]]
    im = ax.imshow(cm_arr, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    classes = ["CTRCD Negative (0)", "CTRCD Positive (1)"]
    ax.set(
        xticks=np.arange(cm_arr.shape[1]),
        yticks=np.arange(cm_arr.shape[0]),
        xticklabels=classes,
        yticklabels=classes,
        ylabel="True Label (Gold Standard)",
        xlabel="Predicted Label",
    )
    ax.set_title(f"Confusion Matrix (Threshold = {threshold:.3f})", fontsize=11, fontweight="bold", pad=14)

    thresh_val = cm_arr.max() / 2.0
    cell_names = [["TN", "FP"], ["FN", "TP"]]
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            val = cm_arr[i, j]
            pct = (val / total) * 100.0 if total > 0 else 0.0
            name = cell_names[i][j]
            color = "white" if val > thresh_val else "black"
            ax.text(
                j,
                i,
                f"{name}\n{val:,}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontweight="bold",
                fontsize=10,
            )

    _add_cohort_badge(ax, cohort, is_simulated)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")

    return fig


def plot_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    roc_auc: Optional[float] = None,
    operating_threshold: Optional[float] = None,
    cohort: str = "Cohort A (Clinical Test)",
    is_simulated: bool = False,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot Receiver Operating Characteristic (ROC) curve."""
    fig, ax = plt.subplots(figsize=(6.0, 5.0), dpi=300)
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)

    auc_str = f"ROC-AUC = {roc_auc:.3f}" if roc_auc is not None else "ROC-AUC Undefined"
    ax.plot(fpr, tpr, color="#2563eb", lw=2.2, label=f"Clinical-Only MLP ({auc_str})")
    ax.plot([0, 1], [0, 1], color="#94a3b8", lw=1.5, linestyle="--", label="Random Classifier (AUC = 0.500)")

    # Mark the chosen operating threshold if provided
    if operating_threshold is not None:
        idx = np.argmin(np.abs(thresholds - operating_threshold))
        ax.scatter(
            [fpr[idx]],
            [tpr[idx]],
            color="#dc2626",
            s=80,
            zorder=5,
            label=f"Operating Point (τ = {operating_threshold:.3f})",
        )
        ax.annotate(
            f"  τ = {operating_threshold:.3f}\n  Sens={tpr[idx]:.2f}, Spec={1-fpr[idx]:.2f}",
            (fpr[idx], tpr[idx]),
            fontsize=8.5,
            color="#991b1b",
            fontweight="bold",
        )

    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=10)
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=10)
    ax.set_title("Receiver Operating Characteristic (ROC)", fontsize=11, fontweight="bold", pad=14)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", fontsize=8.5)

    _add_cohort_badge(ax, cohort, is_simulated)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")

    return fig


def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    pr_auc: Optional[float] = None,
    cohort: str = "Cohort A (Clinical Test)",
    is_simulated: bool = False,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot Precision-Recall curve with random baseline prevalence."""
    fig, ax = plt.subplots(figsize=(6.0, 5.0), dpi=300)
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    prevalence = float(np.mean(y_true == 1))

    auc_str = f"PR-AUC = {pr_auc:.3f}" if pr_auc is not None else "PR-AUC Undefined"
    ax.plot(recall, precision, color="#059669", lw=2.2, label=f"Clinical-Only MLP ({auc_str})")
    ax.axhline(
        y=prevalence,
        color="#94a3b8",
        linestyle="--",
        lw=1.5,
        label=f"Baseline Prevalence ({prevalence:.1%})",
    )

    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    ax.set_xlabel("Recall (Sensitivity)", fontsize=10)
    ax.set_ylabel("Precision (Positive Predictive Value)", fontsize=10)
    ax.set_title("Precision-Recall Curve (PR-AUC)", fontsize=11, fontweight="bold", pad=14)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=8.5)

    _add_cohort_badge(ax, cohort, is_simulated)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")

    return fig


def plot_threshold_analysis(
    threshold_metrics: List[Dict[str, Any]],
    selected_threshold: float,
    criterion: str = "youden",
    cohort: str = "Cohort A (Validation Split)",
    is_simulated: bool = False,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot metric behavior across decision thresholds on validation data."""
    fig, ax = plt.subplots(figsize=(6.8, 4.8), dpi=300)

    threshs = [r["threshold"] for r in threshold_metrics]
    sens = [r["sensitivity"] for r in threshold_metrics]
    spec = [r["specificity"] for r in threshold_metrics]
    f1 = [r["f1"] for r in threshold_metrics]
    bal_acc = [r["balanced_accuracy"] for r in threshold_metrics]

    ax.plot(threshs, sens, label="Sensitivity (Recall)", color="#dc2626", lw=2.0)
    ax.plot(threshs, spec, label="Specificity (TNR)", color="#2563eb", lw=2.0)
    ax.plot(threshs, f1, label="F1 Score", color="#059669", lw=1.8, linestyle="-.")
    ax.plot(threshs, bal_acc, label="Balanced Accuracy", color="#7c3aed", lw=1.8, linestyle=":")

    ax.axvline(
        x=selected_threshold,
        color="#ea580c",
        linestyle="--",
        lw=2.0,
        label=f"Selected τ = {selected_threshold:.3f} ({criterion})",
    )

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([-0.02, 1.05])
    ax.set_xlabel("Decision Threshold (τ)", fontsize=10)
    ax.set_ylabel("Metric Value", fontsize=10)
    ax.set_title("Validation Threshold Operating Characteristic Analysis", fontsize=11, fontweight="bold", pad=14)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="center left", fontsize=8.5)

    _add_cohort_badge(ax, cohort, is_simulated)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")

    return fig


def plot_model_comparison(
    models: List[str],
    statuses: List[str],
    roc_aucs: List[Optional[float]],
    sensitivities: List[Optional[float]],
    specificities: List[Optional[float]],
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot multi-model baseline comparison clearly indicating blocked modalities."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=300)

    y_pos = np.arange(len(models))
    bar_height = 0.25

    # Safe float values for plotting (or 0 for blocked)
    v_roc = [v if v is not None else 0.0 for v in roc_aucs]
    v_sens = [v if v is not None else 0.0 for v in sensitivities]
    v_spec = [v if v is not None else 0.0 for v in specificities]

    rects1 = ax.barh(y_pos - bar_height, v_roc, bar_height, label="ROC-AUC", color="#2563eb")
    rects2 = ax.barh(y_pos, v_sens, bar_height, label="Sensitivity", color="#dc2626")
    rects3 = ax.barh(y_pos + bar_height, v_spec, bar_height, label="Specificity", color="#059669")

    ax.set_yticks(y_pos)
    ylabels = [f"{m}\n[{s}]" for m, s in zip(models, statuses)]
    ax.set_yticklabels(ylabels, fontsize=9.5)
    ax.set_xlim([0.0, 1.15])
    ax.set_xlabel("Score", fontsize=10)
    ax.set_title("Model Architecture Baseline Comparison", fontsize=11, fontweight="bold", pad=12)
    ax.grid(True, axis="x", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=8.5)

    # Annotate blocked experiments explicitly
    for i, status in enumerate(statuses):
        if "BLOCKED" in status.upper():
            ax.text(
                0.03,
                i,
                "BLOCKED (Missing Image-to-Patient Linkage)",
                va="center",
                ha="left",
                color="#b91c1c",
                fontsize=9.0,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#fee2e2", edgecolor="#ef4444", lw=0.8),
            )

    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")

    return fig


def plot_confidence_intervals(
    point_estimates: Dict[str, Optional[float]],
    confidence_intervals: Dict[str, Tuple[Optional[float], Optional[float]]],
    cohort: str = "Cohort A (Clinical Test, N=80)",
    is_simulated: bool = False,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot forest plot showing 95% bootstrap confidence intervals for all test metrics."""
    fig, ax = plt.subplots(figsize=(7.0, 4.6), dpi=300)

    metric_names = [
        ("roc_auc", "ROC-AUC"),
        ("pr_auc", "PR-AUC"),
        ("balanced_accuracy", "Balanced Accuracy"),
        ("recall", "Sensitivity (Recall)"),
        ("specificity", "Specificity (TNR)"),
        ("precision", "Precision (PPV)"),
        ("f1_score", "F1 Score"),
        ("accuracy", "Overall Accuracy"),
    ]

    labels = []
    points = []
    errors_low = []
    errors_high = []

    for key, display_name in reversed(metric_names):
        pe = point_estimates.get(key)
        ci = confidence_intervals.get(key, (None, None))
        if pe is not None and ci[0] is not None and ci[1] is not None:
            labels.append(display_name)
            points.append(pe)
            errors_low.append(pe - ci[0])
            errors_high.append(ci[1] - pe)

    y_pos = np.arange(len(labels))
    xerr = [errors_low, errors_high]

    ax.errorbar(
        points,
        y_pos,
        xerr=xerr,
        fmt="o",
        color="#1e3a8a",
        ecolor="#3b82f6",
        elinewidth=2.2,
        capsize=4.5,
        capthick=1.8,
        markersize=6,
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_xlim([-0.05, 1.05])
    ax.set_xlabel("Metric Value (95% Bootstrap Confidence Interval)", fontsize=10)
    ax.set_title("Independent Test Set Performance & Uncertainty", fontsize=11, fontweight="bold", pad=14)
    ax.grid(True, linestyle=":", alpha=0.6)

    # Annotate values beside points
    for i, (p, el, eh) in enumerate(zip(points, errors_low, errors_high)):
        low = p - el
        high = p + eh
        ax.text(
            min(1.02, high + 0.03),
            i,
            f"{p:.2f} [{low:.2f}, {high:.2f}]",
            va="center",
            fontsize=8.0,
            color="#1e293b",
        )

    _add_cohort_badge(ax, cohort, is_simulated)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")

    return fig

