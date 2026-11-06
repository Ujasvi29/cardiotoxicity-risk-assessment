"""Plotting and visualization helpers using Matplotlib and Streamlit."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st


def set_plot_style():
    """Apply clean medical dashboard styling to matplotlib."""
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.size"] = 9
    plt.rcParams["axes.titlesize"] = 10
    plt.rcParams["axes.labelsize"] = 9
    plt.rcParams["axes.edgecolor"] = "#cbd5e1"
    plt.rcParams["grid.color"] = "#e2e8f0"
    plt.rcParams["grid.linestyle"] = "--"
    plt.rcParams["grid.alpha"] = 0.6


def plot_waveforms(waveforms: np.ndarray, labels: list[str], title: str = "TDI Velocity Cycles"):
    """Plot discretized tissue Doppler imaging waveforms."""
    set_plot_style()
    fig, ax = plt.subplots(figsize=(8.5, 3.8), dpi=140)
    time_grid = np.linspace(0, 1, waveforms.shape[1])
    colors = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2"]

    for i, wf in enumerate(waveforms):
        color = colors[i % len(colors)]
        label = labels[i] if i < len(labels) else f"Record {i}"
        ax.plot(time_grid, wf, label=label, color=color, linewidth=1.7, alpha=0.9)

    ax.axhline(0, color="#64748b", linestyle=":", linewidth=1.0)
    ax.set_title(title, fontweight="bold", pad=10)
    ax.set_xlabel("Normalized Cardiac Cycle Time [0, 1]", fontweight="600")
    ax.set_ylabel("Velocity (cm/s)", fontweight="600")
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8)
    fig.tight_layout()
    return fig


def plot_attention_and_gate(attention_weights: np.ndarray, gate: np.ndarray):
    """Plot modality attention allocation and coordinate gate values."""
    set_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.5), dpi=140)

    # 1. Modality Attention Weights
    modalities = ["Image Stream\n(EfficientNet-B0)", "Clinical Stream\n(Baseline MLP)"]
    weights = [float(attention_weights[0]), float(attention_weights[1])]
    bars = ax1.bar(modalities, weights, color=["#3b82f6", "#10b981"], width=0.42)
    ax1.set_ylim(0, 1.0)
    ax1.set_ylabel("Attention Score (Softmax)", fontweight="600")
    ax1.set_title("Modality-Axis Attention Allocation", fontweight="bold", pad=8)
    for bar in bars:
        h = bar.get_height()
        ax1.annotate(f"{h:.1%}", xy=(bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                     fontweight="bold", color="#1e293b", fontsize=9)

    # 2. Coordinate Gate Histogram
    ax2.hist(gate.ravel(), bins=16, range=(0, 1), color="#8b5cf6", edgecolor="#ffffff", alpha=0.85)
    ax2.axvline(0.5, color="#ef4444", linestyle="--", linewidth=1.2, label="Neutral Threshold (0.5)")
    ax2.set_xlabel("Gate Value g (0 = Clinical, 1 = Image)", fontweight="600")
    ax2.set_ylabel("Coordinate Count (out of 128)", fontweight="600")
    ax2.set_title("128-Dim Vector Gate Distribution", fontweight="bold", pad=8)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    return fig


def plot_embedding_heatmap(embedding: np.ndarray, title: str = "Fused Representation (128 Dimensions)"):
    """Plot 1D embedding as an organized 8x16 coordinate map."""
    set_plot_style()
    fig, ax = plt.subplots(figsize=(9.5, 2.6), dpi=140)
    reshaped = embedding.reshape(8, 16)
    vmax = max(abs(float(np.min(embedding))), abs(float(np.max(embedding))), 1e-4)
    im = ax.imshow(reshaped, cmap="coolwarm", vmin=-vmax, vmax=vmax, aspect="auto")
    plt.colorbar(im, ax=ax, orientation="horizontal", pad=0.25, shrink=0.55, label="Activation Value")
    ax.set_title(title, fontweight="bold", pad=8)
    ax.set_xticks(range(16))
    ax.set_yticks(range(8))
    ax.set_xticklabels([f"+{i}" for i in range(16)], fontsize=7.5)
    ax.set_yticklabels([f"D{i*16}" for i in range(8)], fontsize=7.5)
    fig.tight_layout()
    return fig


def plot_class_distribution(counts: dict[str, int], title: str = "CTRCD Class Balance"):
    """Plot binary class balance."""
    set_plot_style()
    fig, ax = plt.subplots(figsize=(5.5, 3.4), dpi=140)
    classes = ["CTRCD = 0\n(Negative / Event-Free)", "CTRCD = 1\n(Positive / Cardiotoxic)"]
    vals = [counts.get("0", 0), counts.get("1", 0)]
    total = sum(vals) or 1
    bars = ax.bar(classes, vals, color=["#3b82f6", "#ef4444"], width=0.42)
    ax.set_ylabel("Number of Records", fontweight="600")
    ax.set_title(title, fontweight="bold", pad=8)
    for bar in bars:
        h = bar.get_height()
        pct = (h / total) * 100
        ax.annotate(f"{h:,}\n({pct:.1f}%)", xy=(bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                     fontweight="bold", fontsize=8.5)
    ax.set_ylim(0, max(vals) * 1.25)
    fig.tight_layout()
    return fig


def plot_training_history(history: dict[str, list[float]]):
    """Plot loss and ROC-AUC convergence over epochs."""
    set_plot_style()
    epochs = range(1, len(history.get("train_loss", [])) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.5), dpi=140)

    # Losses
    if "train_loss" in history:
        ax1.plot(epochs, history["train_loss"], "o-", color="#2563eb", label="Train Loss", linewidth=1.7, markersize=4)
    if "validation_loss" in history:
        ax1.plot(epochs, history["validation_loss"], "s--", color="#dc2626", label="Val Loss", linewidth=1.7, markersize=4)
    ax1.set_title("Training vs Validation Loss", fontweight="bold")
    ax1.set_xlabel("Epoch", fontweight="600")
    ax1.set_ylabel("Cross-Entropy Loss", fontweight="600")
    ax1.legend(fontsize=8)

    # Metrics
    if "validation_roc_auc" in history:
        ax2.plot(epochs, history["validation_roc_auc"], "^-", color="#059669", label="Val ROC-AUC", linewidth=1.8, markersize=4.5)
    if "validation_accuracy" in history:
        ax2.plot(epochs, history["validation_accuracy"], "d:", color="#d97706", label="Val Accuracy", linewidth=1.4, markersize=3.5)
    ax2.set_title("Validation Discriminative Performance", fontweight="bold")
    ax2.set_xlabel("Epoch", fontweight="600")
    ax2.set_ylabel("Metric Value [0, 1]", fontweight="600")
    ax2.set_ylim(0, 1.05)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    return fig


def plot_confusion_matrix(matrix: list[list[int]]):
    """Plot confusion matrix heatmap with clinical sensitivity/specificity."""
    set_plot_style()
    fig, ax = plt.subplots(figsize=(4.8, 3.8), dpi=140)
    mat = np.array(matrix)
    im = ax.imshow(mat, cmap="Blues", interpolation="nearest")
    plt.colorbar(im, ax=ax, shrink=0.7)
    classes = ["No CTRCD (0)", "CTRCD (1)"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(classes, fontweight="600")
    ax.set_yticklabels(classes, fontweight="600")
    ax.set_xlabel("Predicted Class", fontweight="600", labelpad=6)
    ax.set_ylabel("Actual Class (Ground Truth)", fontweight="600", labelpad=6)
    ax.set_title("CTRCD Confusion Matrix", fontweight="bold", pad=10)

    tn, fp = mat[0]
    fn, tp = mat[1]
    labels_desc = [
        [f"TN: {tn}\n(True Neg)", f"FP: {fp}\n(False Pos)"],
        [f"FN: {fn}\n(Missed)", f"TP: {tp}\n(True Pos)"],
    ]
    for i in range(2):
        for j in range(2):
            color = "white" if mat[i, j] > (mat.max() / 2) else "#0f172a"
            ax.text(j, i, labels_desc[i][j], ha="center", va="center", color=color, fontweight="bold", fontsize=8.5)

    fig.tight_layout()
    return fig
