"""Page 2: Dataset Overview (Faculty Presentation Mode).

Concise, verified dataset statistics, class balance analysis, and cohort descriptions.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from app_components.header import render_header
from app_components.metrics_cards import render_metric_card


def render():
    render_header(
        title="Dataset & Cohort Overview",
        subtitle="Verified Statistics and Data Governance for Breast Cancer Chemotherapy Cohorts (Piñeiro-Lamas et al., 2023)",
        category="Data Architecture",
    )

    # ─── Six Primary Verified Metric Cards ─────────────────────────────────────────
    c1, c2, c3 = st.columns(3)
    with c1:
        render_metric_card("Total Clinical Patients", "531", "Cohort A (Tabular Predictors)")
    with c2:
        render_metric_card("Clinical Predictors", "25", "9 Continuous + 16 Binary Features")
    with c3:
        render_metric_card("Class Balance (Cohort A)", "54 Pos / 477 Neg", "10.17% CTRCD Incidence")

    c4, c5, c6 = st.columns(3)
    with c4:
        render_metric_card("Functional Waveform Records", "270", "Cohort B (1,001 Velocity Points)")
    with c5:
        render_metric_card("Tissue Doppler Images (TDI)", "270", "224 × 224 Color Ultrasound PNGs")
    with c6:
        render_metric_card("Class Balance (Cohort B)", "27 Pos / 243 Neg", "10.00% CTRCD Incidence")

    # ─── Note on the "27" Number (Verified Meaning) ───────────────────────────────
    st.markdown(
        """
        <div style="background:#0f172a; border-left:4px solid #06b6d4; padding:10px 14px; border-radius:4px; margin: 10px 0 16px 0;">
            <div style="color:#38bdf8; font-weight:700; font-size:0.85rem; margin-bottom:2px;">
                ℹ️ Dataset Audit Verification: Clarification on the Number "27"
            </div>
            <div style="color:#94a3b8; font-size:0.83rem; line-height:1.45;">
                In the benchmark dataset, <b>"27"</b> specifically represents two exact quantities:
                (1) The <b>27 CTRCD-positive patients</b> in Cohort B (exactly 10.0% of the 270 waveform records, alongside 243 negative records); and 
                (2) The <b>27 total columns</b> in the raw clinical file (25 input predictors + 1 binary CTRCD target + 1 follow-up time column). 
                For the full clinical cohort (Cohort A, <i>N=531</i>), the ground truth is exactly <b>54 positive</b> and <b>477 negative</b> records.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ─── Cohort Breakdown & Class Distribution ────────────────────────────────────
    col_chart, col_desc = st.columns([1.1, 1.0])

    with col_chart:
        st.markdown("#### Severe Class Imbalance Distribution")
        fig, ax = plt.subplots(figsize=(6.5, 3.2), dpi=140)
        fig.patch.set_facecolor("#0f172a")
        ax.set_facecolor("#0f172a")

        cohorts = ["Cohort A (Clinical, N=531)", "Cohort B (Waveform, N=270)"]
        negatives = [477, 243]
        positives = [54, 27]
        y_pos = np.arange(len(cohorts))

        b1 = ax.barh(y_pos, negatives, color="#3b82f6", edgecolor="none", height=0.45, label="CTRCD Negative (Non-toxic)")
        b2 = ax.barh(y_pos, positives, left=negatives, color="#ef4444", edgecolor="none", height=0.45, label="CTRCD Positive (Cardiotoxic)")

        ax.set_yticks(y_pos)
        ax.set_yticklabels(cohorts, color="#f8fafc", fontsize=9, fontweight="bold")
        ax.set_xlabel("Number of Patients", color="#cbd5e1", fontsize=9)
        ax.tick_params(colors="#94a3b8")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#334155")
        ax.spines["bottom"].set_color("#334155")
        ax.grid(axis="x", color="#1e293b", linestyle="--", alpha=0.7)

        # Annotations
        ax.text(238, 0, "477 (89.8%)", va="center", ha="center", color="#ffffff", fontweight="bold", fontsize=8)
        ax.text(505, 0, "54 (10.2%)", va="center", ha="center", color="#ffffff", fontweight="bold", fontsize=8)
        ax.text(121, 1, "243 (90.0%)", va="center", ha="center", color="#ffffff", fontweight="bold", fontsize=8)
        ax.text(256, 1, "27 (10.0%)", va="center", ha="center", color="#ffffff", fontweight="bold", fontsize=8)

        ax.legend(loc="lower right", facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_desc:
        st.markdown("#### Cohort Data Streams")
        st.markdown(
            """
            <div style="background:#1e293b; border-radius:6px; padding:12px 16px; margin-bottom:10px;">
                <div style="color:#60a5fa; font-weight:700; font-size:0.9rem;">1. Cohort A — Tabular Clinical Predictors</div>
                <div style="color:#cbd5e1; font-size:0.83rem; line-height:1.45; margin-top:3px;">
                    531 records capturing age, body mass, baseline LVEF, ventricular wall thickness (PWT), chamber diameters (LVDd, LVSd, LAd), chemotherapy regimens (Anthracyclines, Anti-HER2), and cardiovascular comorbidities (hypertension, diabetes, dyslipidemia).
                </div>
            </div>
            <div style="background:#1e293b; border-radius:6px; padding:12px 16px; margin-bottom:10px;">
                <div style="color:#34d399; font-weight:700; font-size:0.9rem;">2. Cohort B — Myocardial Functional Waveforms</div>
                <div style="color:#cbd5e1; font-size:0.83rem; line-height:1.45; margin-top:3px;">
                    270 standardized velocity curves discretized into 1,001 normalized timepoints over a cardiac cycle, measuring myocardial wall motion velocities across systolic ($s'$) and diastolic ($e', a'$) phases.
                </div>
            </div>
            <div style="background:#1e293b; border-radius:6px; padding:12px 16px;">
                <div style="color:#f472b6; font-weight:700; font-size:0.9rem;">3. Tissue Doppler Echocardiograms (TDI)</div>
                <div style="color:#cbd5e1; font-size:0.83rem; line-height:1.45; margin-top:3px;">
                    270 single-frame ultrasound captures visualizing subclinical myocardial contraction and relaxation velocities via color-Doppler spectrograms.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ─── Ethical Data Governance Note ─────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.warning(
        "⚖️ **Data Governance & Research Integrity:** "
        "The public dataset stores images with sequential labels (`image (1).png` to `image (270).png`) without a patient cross-reference key (`ISSUE-01`). "
        "We maintain zero data fabrication: supervised evaluation is restricted to genuinely verified patient records.",
        icon="⚖️",
    )

    # ─── Optional Sample Preview (Collapsed) ──────────────────────────────────────
    with st.expander("🔍 Optional: Sample Clinical Data Preview (First 5 Records)"):
        sample_path = Path("data/processed/splits/cohort_a_train_features.csv")
        if sample_path.exists():
            df_sample = pd.read_csv(sample_path, index_col=0).reset_index().head(5)
            st.dataframe(df_sample, use_container_width=True, hide_index=True)
            st.caption("Standardized model input features (first 5 training rows). Raw measurements are kept in local storage.")
        else:
            st.info("Sample split file available in local directory.")
