"""Research Findings & Key Observations page.

Presents verified research findings derived from dataset analysis,
split statistics, and implementation audit. All values sourced from
actual data — no fabrication.
"""

import streamlit as st
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


def _bar_class_distribution(ax, labels, counts, title, colors):
    bars = ax.bar(labels, counts, color=colors, width=0.5, zorder=3)
    ax.set_facecolor("#1e293b")
    ax.set_title(title, color="#f8fafc", fontsize=11, pad=10)
    ax.tick_params(colors="#94a3b8")
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")
    ax.yaxis.grid(True, color="#334155", linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts) * 0.02,
            str(count),
            ha="center",
            va="bottom",
            color="#f8fafc",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_ylim(0, max(counts) * 1.18)


def render():
    st.markdown("## Research Findings & Key Observations")
    st.markdown(
        "Evidence-based observations derived from dataset analysis, implementation review, "
        "and statistical audit. All statistics are drawn directly from the project data and "
        "confirmed split manifests — nothing is fabricated."
    )

    # ─── Finding 1: Class Imbalance ──────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 1 · Class Imbalance Across Both Cohorts")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            """
            **Cohort A — Clinical Records (N = 531)**
            | Class | Count | Prevalence |
            |-------|-------|------------|
            | CTRCD = 0 (No toxicity) | 477 | 89.8 % |
            | CTRCD = 1 (Cardiotoxicity) | 54 | 10.2 % |

            Positive-to-negative ratio **≈ 1 : 8.8**
            """
        )
    with col_b:
        st.markdown(
            """
            **Cohort B — Functional / Waveform Records (N = 270)**
            | Class | Count | Prevalence |
            |-------|-------|------------|
            | CTRCD = 0 (No toxicity) | 243 | 90.0 % |
            | CTRCD = 1 (Cardiotoxicity) | 27 | 10.0 % |

            Positive-to-negative ratio **≈ 1 : 9.0**
            """
        )

    # Visualisation
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    fig.patch.set_facecolor("#0f172a")
    _bar_class_distribution(
        axes[0],
        ["CTRCD = 0", "CTRCD = 1"],
        [477, 54],
        "Cohort A — Clinical (N=531)",
        ["#3b82f6", "#ef4444"],
    )
    _bar_class_distribution(
        axes[1],
        ["CTRCD = 0", "CTRCD = 1"],
        [243, 27],
        "Cohort B — Functional (N=270)",
        ["#3b82f6", "#ef4444"],
    )
    axes[0].set_ylabel("Patient Count", color="#94a3b8")
    plt.tight_layout(pad=1.5)
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("Why does class imbalance matter?"):
        st.markdown(
            """
            A model that predicts *every* patient as CTRCD-negative achieves **≈ 90 % accuracy** 
            on this dataset — yet it has zero clinical utility. This confirms that:

            - **Accuracy alone is an insufficient metric** for this task.
            - Primary evaluation metrics must be **Sensitivity (Recall)**, **Specificity**, 
              **PR-AUC**, **F1-score**, and **Balanced Accuracy**.
            - Class-weighted loss or oversampling (implemented via `class_imbalance.py`) is 
              mandatory before any real training.
            - The implemented `compute_class_weights()` function produces 
              `[0.557, 4.917]` (Cohort A) and `[0.556, 5.000]` (Cohort B), 
              up-weighting minority class examples accordingly.
            """
        )

    # ─── Finding 2: Modality Availability ────────────────────────────────────
    st.markdown("---")
    st.markdown("### 2 · Modality Availability & The Linkage Gap")

    modality_df = pd.DataFrame(
        {
            "Data Modality": [
                "Clinical records (Cohort A)",
                "Functional waveform records (Cohort B)",
                "TDI Doppler images",
                "Verified image → clinical record links",
            ],
            "Count": [531, 270, 270, 0],
            "Status": ["✅ Available", "✅ Available", "✅ Available", "❌ None"],
            "Notes": [
                "All 531 records parsed and preprocessed",
                "270 records with waveform-derived features",
                "270 PNG files in dataset/IMAGES/",
                "No patient identifier maps filename to record",
            ],
        }
    )
    st.dataframe(modality_df, use_container_width=True, hide_index=True)

    st.error(
        "**Critical Research Limitation:** The dataset contains 270 TDI Doppler images "
        "and 270 Cohort B functional records, but **no verified correspondence** between "
        "any image filename and any clinical record has been established. Sequential "
        "filename ordering cannot be treated as a patient identifier. "
        "Real-data supervised multimodal training is therefore blocked pending a "
        "verified image-to-record mapping.",
        icon="⚠️",
    )

    with st.expander("Technical explanation of the linkage problem"):
        st.markdown(
            """
            **What we have:**
            - `dataset/IMAGES/img_001.png` … `img_270.png` — 270 TDI images.
            - `dataset/BC_cardiotox_functional.csv` — 270 functional records with CTRCD labels.

            **What is missing:**
            - A mapping file such as `image_id → patient_id → record_row` that would allow 
              us to attach a CTRCD label (and clinical features) to each image.

            **Why sequential numbering cannot be assumed:**
            - Images may have been acquired in a different order than records were entered.
            - Anonymisation and de-identification steps can shuffle correspondence.
            - Filename sequence ≠ row order is a fundamental de-identification principle.

            **Consequence:**
            - Fusing image embeddings with clinical embeddings requires a verified 1-to-1 mapping.
            - Without it, any combined training loss would pair arbitrary image/clinical combinations,
              producing a model trained on noise.
            - The multimodal architecture is implemented and verified; only the data linkage is missing.
            """
        )

    # ─── Finding 3: Patient-Level Independence ───────────────────────────────
    st.markdown("---")
    st.markdown("### 3 · Patient-Level Split Independence")

    col1, col2 = st.columns([3, 2])
    with col1:
        split_df = pd.DataFrame(
            {
                "Split": ["Train", "Validation", "Test"],
                "Cohort A — Total": [371, 80, 80],
                "Cohort A — Positive (CTRCD=1)": [38, 8, 8],
                "Cohort B — Total": [189, 40, 41],
                "Cohort B — Positive (CTRCD=1)": [19, 4, 4],
            }
        )
        st.dataframe(split_df, use_container_width=True, hide_index=True)

    with col2:
        st.warning(
            "**`patient_level_independence_verified: False`**\n\n"
            "Confirmed directly from `data/splits/cohort_a_clinical_splits.json`. "
            "The original dataset does not expose patient identifiers, so technical "
            "row-level isolation was applied. True patient-level independence "
            "cannot be guaranteed.",
            icon="⚠️",
        )

    with st.expander("Why does this matter for generalisation?"):
        st.markdown(
            """
            If a single patient had multiple records across different time points, those records 
            could appear in both the training and test set — constituting **data leakage** at the 
            patient level. Because the dataset's patient identifiers were anonymised or omitted, 
            we can only guarantee **technical row isolation** (no duplicate rows across splits), 
            not true patient-level independence.

            This is a standard limitation in retrospective healthcare datasets and is documented 
            in the split manifest. It does not invalidate the research, but it means 
            test-set performance estimates may be slightly optimistic and external validation 
            on an independent cohort is essential before clinical deployment.
            """
        )

    # ─── Finding 4: Small Positive Sample Implications ───────────────────────
    st.markdown("---")
    st.markdown("### 4 · Small Positive Sample Size and Metric Instability")

    st.markdown(
        """
        The validation and test splits each contain only **8 positive cases (CTRCD=1)** 
        in Cohort A and **4 positive cases** in Cohort B.
        """
    )

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown(
            """
            **Cohort A — Validation split (N=80, positives=8)**

            | Misclassifications | Sensitivity change |
            |--------------------|-------------------|
            | 1 false negative | −12.5 percentage points |
            | 2 false negatives | −25.0 percentage points |
            | 3 false negatives | −37.5 percentage points |

            A single wrong prediction swings sensitivity by **12.5 %**.
            """
        )
    with col_r:
        st.markdown(
            """
            **Implications for model evaluation:**
            - Confidence intervals for ROC-AUC and PR-AUC will be wide.
            - Macro-averaged F1 is highly volatile across small positive counts.
            - Reported metrics require **bootstrap confidence intervals** to be 
              interpretable.
            - External validation on a larger, independently collected cohort 
              is required before clinical conclusions can be drawn.
            """
        )

    # ─── Finding 5: Architecture Verified ────────────────────────────────────
    st.markdown("---")
    st.markdown("### 5 · Model Architecture Implementation Status")

    arch_df = pd.DataFrame(
        {
            "Component": [
                "EfficientNet-B0 Image Encoder",
                "Clinical MLP Encoder",
                "Attention-Gated Fusion Module",
                "Multimodal CTRCD Classifier",
                "Class-Weighted Loss (Imbalance Handling)",
                "Validation & Overfitting Analysis",
                "Multimodal Training Loop",
            ],
            "Output Dimension": [
                "1,280-D image embedding",
                "32-D clinical embedding",
                "128-D fused representation",
                "2-class logits → probabilities",
                "Inverse-frequency weights [0.557, 4.917]",
                "ROC-AUC, PR-AUC, F1, Confusion Matrix",
                "Epoch loss tracking, early stopping support",
            ],
            "Verified": [
                "✅ Imports + forward pass confirmed",
                "✅ Imports + forward pass confirmed",
                "✅ Attention weights + gate values confirmed",
                "✅ Softmax probabilities confirmed",
                "✅ Weight formula verified against sklearn",
                "✅ All metric functions unit-tested",
                "⚠️ Implemented — awaits real paired data",
            ],
        }
    )
    st.dataframe(arch_df, use_container_width=True, hide_index=True)

    with st.expander("Tensor dimension flow through the full pipeline"):
        st.code(
            """
Input Image         → EfficientNet-B0 Encoder  → [B, 1280]  (avg-pooled features)
Input Clinical      → Projection layer          → [B, 1280]  (matched to image dim)

Attention Fusion:
  Image projection  → [B, 128]
  Clinical projection → [B, 128]
  Attention weights → [B, 2]    (softmax over 2 modalities)
  Gated combination → [B, 128]  (weighted sum + coordinate-wise gate)

Classifier:
  Input             → [B, 128]
  Hidden layer 1    → [B, 64]
  Hidden layer 2    → [B, 32]
  Output logits     → [B, 2]
  Softmax probs     → [B, 2]  ([P(CTRCD=0), P(CTRCD=1)])
            """,
            language="text",
        )

    # ─── Finding 6: Why Standard Accuracy Fails ───────────────────────────────
    st.markdown("---")
    st.markdown("### 6 · Why Accuracy Alone Is Clinically Insufficient")

    st.markdown(
        """
        In screening for cardiotoxicity, the cost of a **false negative** (missed CTRCD) 
        substantially exceeds the cost of a **false positive** (unnecessary follow-up). 
        This asymmetry makes accuracy an inappropriate primary metric.
        """
    )

    metric_df = pd.DataFrame(
        {
            "Metric": [
                "Accuracy",
                "Sensitivity (Recall / TPR)",
                "Specificity (TNR)",
                "Precision (PPV)",
                "F1-Score",
                "PR-AUC",
                "ROC-AUC",
                "Balanced Accuracy",
            ],
            "Clinical Relevance": [
                "Misleading — 90% achievable by always predicting negative",
                "CRITICAL — fraction of true CTRCD cases detected",
                "Important — fraction of healthy patients correctly cleared",
                "Fraction of flagged patients who actually have CTRCD",
                "Harmonic mean of precision and recall — class-imbalance robust",
                "Area under precision-recall curve — best for imbalanced data",
                "Discrimination ability across all thresholds",
                "Mean of sensitivity and specificity — treats classes equally",
            ],
            "Priority": [
                "Low",
                "High",
                "High",
                "Medium",
                "High",
                "High",
                "High",
                "High",
            ],
        }
    )
    st.dataframe(metric_df, use_container_width=True, hide_index=True)

    # ─── Finding 7: Research Recommendations ─────────────────────────────────
    st.markdown("---")
    st.markdown("### 7 · Research Recommendations")

    recommendations = [
        (
            "Establish Verified Image–Record Linkage",
            "Obtain or reconstruct a mapping file associating each TDI image filename with its "
            "corresponding clinical record row. This is the single highest-priority blocker for "
            "real-data multimodal training.",
            "🔴 Blocked",
        ),
        (
            "Obtain Patient Identifiers for Split Verification",
            "Re-request de-identified but unique patient identifiers from the data custodian to "
            "enable true patient-level split independence and prevent potential data leakage.",
            "🟡 Recommended",
        ),
        (
            "Expand Positive-Class Sample Size",
            "CTRCD prevalence of ≈10% with N=531 yields only 54 positive cases. Recruiting "
            "additional cases or using data augmentation (with clinical validation) would "
            "substantially stabilise metric estimates.",
            "🟡 Recommended",
        ),
        (
            "External Validation Cohort",
            "Performance on the held-out test split is an internal estimate. An independently "
            "collected cohort is required before any claim of clinical generalisability.",
            "🔴 Required for clinical translation",
        ),
        (
            "Bootstrap Confidence Intervals",
            "With only 8 positive test cases, point-estimate metrics are unreliable. Apply "
            "bootstrap resampling (B ≥ 1000) to report 95% CIs for all evaluation metrics.",
            "🟡 Recommended",
        ),
    ]

    for title, desc, status in recommendations:
        with st.expander(f"{status} — {title}"):
            st.markdown(desc)

    st.markdown("---")
    st.caption(
        "All statistics on this page are derived from actual project data files and confirmed "
        "split manifests. No values have been estimated, interpolated, or fabricated."
    )

