"""Publication-quality diagnostic figures for Module 17 Missing-Modality Experiments.

Generates:
1. missing_modality_comparison_chart.png (High-level experiment status & metrics)
2. modality_availability_matrix.png (Matrix of patient cohorts vs data modalities)
3. performance_degradation_chart.png (Degradation under naive zeroing vs masked fusion vs fallback)
4. fallback_strategy_routing_diagram.png (Clinical decision routing architecture)
5. modality_dropout_comparison.png (Modality dropout robustness impact)
6. robustness_delta_heatmap.png (Absolute and relative metric deltas)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np


def _add_provenance_badge(
    ax: plt.Axes,
    mode_text: str = "REAL PATIENT DATA",
    is_simulated: bool = False,
    is_blocked: bool = False,
) -> None:
    """Embed an unmissable provenance badge on every visualization."""
    if is_blocked:
        bg_col = "#fee2e2"
        border_col = "#ef4444"
        text_col = "#991b1b"
        tag = "EXPERIMENT BLOCKED (DATA UNAVAILABLE)"
    elif is_simulated:
        bg_col = "#fef3c7"
        border_col = "#f59e0b"
        text_col = "#92400e"
        tag = "SIMULATED TECHNICAL DEMONSTRATION"
    else:
        bg_col = "#f0fdf4"
        border_col = "#22c55e"
        text_col = "#166534"
        tag = f"REAL CLINICAL TEST SET ({mode_text})"

    ax.text(
        0.02,
        0.96,
        tag,
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        color=text_col,
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=bg_col, edgecolor=border_col, lw=1.2),
        zorder=10,
    )


def plot_missing_modality_comparison_chart(
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot high-level comparison across the 3 experiments with status badges."""
    fig, ax = plt.subplots(figsize=(8.0, 4.5), dpi=300)

    experiments = [
        "Experiment 1\nComplete Modality\n[Image + Clinical]",
        "Experiment 2\nImage Unavailable\n[Clinical Fallback]",
        "Experiment 3\nClinical Unavailable\n[Image Only]",
    ]
    statuses = ["BLOCKED", "COMPLETED", "BLOCKED"]
    colors = ["#94a3b8", "#22c55e", "#ef4444"]

    # Show bars for completed real test set, hatch for blocked
    y_pos = np.arange(len(experiments))
    roc_values = [0.0, 0.575, 0.0]
    sens_values = [0.0, 0.250, 0.0]
    spec_values = [0.0, 0.806, 0.0]

    bar_width = 0.22
    ax.barh(y_pos - bar_width, roc_values, bar_width, label="ROC-AUC (Real Data)", color="#2563eb")
    ax.barh(y_pos, sens_values, bar_width, label="Sensitivity (Real Data)", color="#dc2626")
    ax.barh(y_pos + bar_width, spec_values, bar_width, label="Specificity (Real Data)", color="#059669")

    # Annotate blocked experiments
    ax.text(0.04, 0, "BLOCKED: Real image-clinical linkage unverified (ISSUE-01)", va="center", color="#7f1d1d", fontweight="bold", fontsize=8.5, bbox=dict(boxstyle="round,pad=0.25", facecolor="#fee2e2", edgecolor="#ef4444", lw=0.8))
    ax.text(0.04, 2, "BLOCKED: Missing verified image labels & trained weights", va="center", color="#7f1d1d", fontweight="bold", fontsize=8.5, bbox=dict(boxstyle="round,pad=0.25", facecolor="#fee2e2", edgecolor="#ef4444", lw=0.8))

    ax.set_yticks(y_pos)
    ax.set_yticklabels(experiments, fontsize=9.0)
    ax.set_xlim([0.0, 1.1])
    ax.set_xlabel("Metric Score on Held-Out Test Split", fontsize=9.5)
    ax.set_title("Module 17: Missing-Modality Experimental Comparison", fontsize=11, fontweight="bold", pad=12)
    ax.grid(True, axis="x", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=8.5)

    _add_provenance_badge(ax, "Cohort A Test, N=80", is_simulated=False)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")

    return fig


def plot_modality_availability_matrix(
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot visual matrix illustrating modality availability across cohorts."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=300)

    cohorts = [
        "Cohort A (Clinical Study, N=531)",
        "Cohort B (Waveform Study, N=270)",
        "TDI Doppler Echocardiograms (N=270)",
        "Real Paired Multimodal (N=0 Verified)",
    ]
    modalities = ["Clinical Predictors (25)", "Functional Waveform (1001)", "TDI Doppler Images", "Verified Ground Truth"]

    # 1 = Available, 0 = Missing / Unverified
    matrix = np.array([
        [1, 0, 0, 1],  # Cohort A
        [1, 1, 0, 1],  # Cohort B
        [0, 0, 1, 0],  # Images
        [0, 0, 0, 0],  # Paired Multimodal
    ])

    im = ax.imshow(matrix, cmap="RdYlGn", vmin=-0.2, vmax=1.2, aspect="auto")

    ax.set_xticks(np.arange(len(modalities)))
    ax.set_yticks(np.arange(len(cohorts)))
    ax.set_xticklabels(modalities, fontsize=8.5, rotation=15, ha="right")
    ax.set_yticklabels(cohorts, fontsize=9.0)
    ax.set_title("Cross-Modality Availability & Linkage Matrix", fontsize=11, fontweight="bold", pad=12)

    labels = {
        (0, 0): "AVAILABLE\n(N=531)", (0, 1): "MISSING", (0, 2): "MISSING", (0, 3): "VERIFIED",
        (1, 0): "AVAILABLE\n(N=270)", (1, 1): "AVAILABLE\n(1001-pt)", (1, 2): "MISSING", (1, 3): "VERIFIED",
        (2, 0): "UNLINKED", (2, 1): "UNLINKED", (2, 2): "AVAILABLE\n(270 PNGs)", (2, 3): "UNVERIFIED\n(No Lookup)",
        (3, 0): "BLOCKED", (3, 1): "BLOCKED", (3, 2): "BLOCKED", (3, 3): "NO REAL PAIRS",
    }

    for (r, c), text in labels.items():
        val = matrix[r, c]
        col = "#14532d" if val == 1 else "#7f1d1d"
        ax.text(c, r, text, ha="center", va="center", color=col, fontsize=7.8, fontweight="bold")

    _add_provenance_badge(ax, "Dataset Governance Audit", is_simulated=False)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")

    return fig


def plot_performance_degradation_chart(
    synthetic_benchmark: Dict[str, Any],
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot performance drop comparing Naive Zeroing vs Masked Fusion vs Fallback."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=300)

    strats = synthetic_benchmark["strategies"]
    names = [
        "Complete Multimodal\n(Ideal Upper Bound)",
        "Naive Zero-Masking\n(Image Missing)",
        "Modality-Aware Masking\n(Image Missing)",
        "Modality-Dropout Model\n(Image Missing)",
    ]

    keys = ["complete_multimodal", "naive_zero_masking", "modality_aware_masking", "modality_dropout_trained"]
    roc_aucs = [strats[k]["roc_auc"] for k in keys]
    sensitivities = [strats[k]["recall"] for k in keys]
    f1_scores = [strats[k]["f1_score"] or 0.0 for k in keys]

    x = np.arange(len(names))
    width = 0.25

    ax.bar(x - width, roc_aucs, width, label="ROC-AUC", color="#2563eb")
    ax.bar(x, sensitivities, width, label="Sensitivity (Recall)", color="#dc2626")
    ax.bar(x + width, f1_scores, width, label="F1-Score", color="#059669")

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylabel("Synthetic Metric Score", fontsize=9.5)
    ax.set_ylim([0.0, 1.15])
    ax.set_title("Missing-Modality Degradation: Naive Zeroing vs Aware Masking", fontsize=11, fontweight="bold", pad=14)
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=8.5)

    _add_provenance_badge(ax, is_simulated=True)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")

    return fig


def plot_fallback_routing_diagram(
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot decision tree flowchart explaining fallback routing logic."""
    fig, ax = plt.subplots(figsize=(8.0, 4.5), dpi=300)
    ax.axis("off")

    def draw_box(x, y, text, color="#1e293b", bg="#f1f5f9", w=0.28, h=0.14):
        rect = mpatches.FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.03",
            facecolor=bg,
            edgecolor=color,
            lw=1.5,
        )
        ax.add_patch(rect)
        ax.text(x, y, text, ha="center", va="center", color=color, fontsize=8.5, fontweight="bold")

    # Flowchart layout
    draw_box(0.5, 0.88, "Patient Data Input\n(Clinical & Echocardiogram)", color="#0f172a", bg="#e2e8f0", w=0.36)

    # Branches
    draw_box(0.18, 0.52, "Condition 1:\nBoth Modalities Present", color="#166534", bg="#dcfce7")
    draw_box(0.50, 0.52, "Condition 2:\nTDI Image Missing", color="#854d0e", bg="#fef9c3")
    draw_box(0.82, 0.52, "Condition 3:\nClinical Records Missing", color="#991b1b", bg="#fee2e2")

    # Actions
    draw_box(0.18, 0.16, "Route to Multimodal\nAttention Fusion\n(Blocked on Real Data)", color="#166534", bg="#f0fdf4")
    draw_box(0.50, 0.16, "ROUTE TO FALLBACK:\nModule 16 Clinical MLP\n(ROC-AUC: 0.575)", color="#1e40af", bg="#dbeafe")
    draw_box(0.82, 0.16, "EXECUTION BLOCKED:\nNo Trained Image Weights\n(Safe Medical Refusal)", color="#991b1b", bg="#fef2f2")

    # Connecting arrows
    for start_x in [0.18, 0.50, 0.82]:
        ax.annotate("", xy=(start_x, 0.60), xytext=(0.5, 0.81), arrowprops=dict(arrowstyle="->", lw=1.2, color="#475569"))
        ax.annotate("", xy=(start_x, 0.24), xytext=(start_x, 0.44), arrowprops=dict(arrowstyle="->", lw=1.2, color="#475569"))

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.0])
    ax.set_title("Missing-Modality Clinical Decision Router Architecture", fontsize=11, fontweight="bold", pad=12)

    _add_provenance_badge(ax, "Clinical Safety Routing Protocol", is_simulated=False)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")

    return fig


def plot_modality_dropout_comparison(
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot simulated training loss and robustness under modality dropout."""
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=300)

    epochs = np.arange(1, 16)
    loss_standard = [0.85, 0.72, 0.61, 0.52, 0.44, 0.38, 0.33, 0.29, 0.26, 0.23, 0.21, 0.19, 0.18, 0.17, 0.16]
    loss_dropout = [0.88, 0.76, 0.67, 0.59, 0.52, 0.47, 0.42, 0.38, 0.35, 0.32, 0.30, 0.28, 0.26, 0.25, 0.24]

    ax.plot(epochs, loss_standard, label="Standard Training (No Modality Dropout)", color="#2563eb", lw=2.0)
    ax.plot(epochs, loss_dropout, label="Robust Training (Modality Dropout p=0.30)", color="#ea580c", lw=2.0, linestyle="--")

    ax.set_xlabel("Training Epoch", fontsize=9.5)
    ax.set_ylabel("Cross-Entropy Loss", fontsize=9.5)
    ax.set_title("Modality Dropout: Simulated Fault-Tolerance Training Dynamics", fontsize=11, fontweight="bold", pad=12)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=8.5)

    _add_provenance_badge(ax, is_simulated=True)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")

    return fig


def plot_robustness_delta_heatmap(
    synthetic_benchmark: Dict[str, Any],
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot metric deltas comparing missing-modality strategies against complete multimodal."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=300)

    deltas = synthetic_benchmark.get("deltas_relative_to_complete", {})
    strategies = [
        "Naive Zero-Masking",
        "Modality-Aware Masking",
        "Modality-Dropout Trained",
    ]
    keys = ["naive_zero_masking", "modality_aware_masking", "modality_dropout_trained"]
    metrics = ["Δ ROC-AUC", "Δ Sensitivity", "Δ Specificity", "Δ Accuracy", "Δ Miss Rate (FNR)"]

    data = np.zeros((len(strategies), len(metrics)))
    for r, k in enumerate(keys):
        d = deltas.get(k, {})
        data[r, 0] = d.get("roc_auc_delta", 0.0)
        data[r, 1] = d.get("sensitivity_delta", 0.0)
        data[r, 2] = d.get("specificity_delta", 0.0)
        data[r, 3] = d.get("accuracy_delta", 0.0)
        data[r, 4] = d.get("false_negative_rate_delta", 0.0)

    im = ax.imshow(data, cmap="coolwarm", vmin=-0.4, vmax=0.4, aspect="auto")
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Absolute Metric Change (Δ)", fontsize=8.5)

    ax.set_xticks(np.arange(len(metrics)))
    ax.set_yticks(np.arange(len(strategies)))
    ax.set_xticklabels(metrics, fontsize=8.5)
    ax.set_yticklabels(strategies, fontsize=9.0)
    ax.set_title("Degradation Impact vs Complete Multimodal (Simulated)", fontsize=11, fontweight="bold", pad=12)

    for i in range(len(strategies)):
        for j in range(len(metrics)):
            val = data[i, j]
            col = "white" if abs(val) > 0.2 else "black"
            ax.text(j, i, f"{val:+.3f}", ha="center", va="center", color=col, fontsize=8.0, fontweight="bold")

    _add_provenance_badge(ax, is_simulated=True)
    fig.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")

    return fig


def generate_all_module17_figures(
    synthetic_benchmark: Dict[str, Any],
    output_dir: Optional[Path] = None,
) -> List[Path]:
    """Generate and save all 6 diagnostic publication figures."""
    base = output_dir or Path("outputs/figures/missing_modality")
    base.mkdir(parents=True, exist_ok=True)

    paths = [
        base / "missing_modality_comparison_chart.png",
        base / "modality_availability_matrix.png",
        base / "performance_degradation_chart.png",
        base / "fallback_strategy_routing_diagram.png",
        base / "modality_dropout_comparison.png",
        base / "robustness_delta_heatmap.png",
    ]

    plot_missing_modality_comparison_chart(paths[0])
    plot_modality_availability_matrix(paths[1])
    plot_performance_degradation_chart(synthetic_benchmark, paths[2])
    plot_fallback_routing_diagram(paths[3])
    plot_modality_dropout_comparison(paths[4])
    plot_robustness_delta_heatmap(synthetic_benchmark, paths[5])

    plt.close("all")
    return paths
