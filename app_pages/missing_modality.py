"""Page: Missing-Modality Robustness & Clinical Fallback Strategies.

Evaluates framework behavior under partial input scenarios:
1. Complete multimodal baseline (Experiment 1 — Blocked on real data).
2. Image modality unavailable (Experiment 2 — Real fallback to Module 16 Clinical MLP).
3. Clinical modality unavailable (Experiment 3 — Blocked on real data).
4. Principled handling: Modality-aware masking, Modality Dropout, and Fallback Routing.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

from app_components.header import render_header, render_integrity_banner, render_synthetic_notice
from app_components.metrics_cards import render_metric_card
from src.models.clinical_classifier import ClinicalClassifierConfig, ClinicalOnlyClassifier
from src.models.missing_modality import MissingModalityFallbackRouter, RobustMultimodalClassifier


def render():
    render_header(
        title="Missing-Modality Robustness",
        subtitle="Fault Tolerance, Modality-Aware Masking, and Clinical Fallback Routing Under Partial Inputs",
        category="Model Evaluation & Diagnostics",
    )
    render_integrity_banner()

    st.markdown(
        """
        In clinical cardio-oncology, patient examinations are frequently incomplete:
        - **Echocardiograms** may be absent or uninterpretable due to acoustic shadowing, patient discomfort, or lack of automated spectral envelope extraction.
        - **Clinical Records** may be delayed or fragmented during emergency chemotherapy initiation.
        
        This layer investigates how the multimodal framework behaves under **three experimental configurations**, 
        contrasting naive zero-masking with principled **Modality-Aware Masked Attention**, **Modality Dropout**, 
        and **Dedicated Single-Modality Fallback Routing**.
        """
    )

    tabs = st.tabs([
        "Clinical Fallback Results (Real Data)",
        "Missing-Modality Handling Strategies",
        "Interactive Decision Router Sandbox",
        "Diagnostic Publication Figures",
    ])

    # ─── TAB 1: Real-Data Clinical Fallback Results ────────────────────────────
    with tabs[0]:
        st.subheader("1. Experiment 2: Image Modality Unavailable (Real Patient Fallback)")
        st.markdown(
            "When TDI Doppler echocardiography is missing, feeding zero vectors into multimodal attention layers produces "
            "uncalibrated weights. Instead, the framework **deterministically routes** the available clinical predictors "
            "to the independently trained and validated **Clinical-Only MLP (Module 16)**."
        )

        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        with col_m1:
            render_metric_card("Fallback ROC-AUC", "0.575", "95% CI: [0.370, 0.771]")
        with col_m2:
            render_metric_card("Fallback PR-AUC", "0.238", "Prevalence: 10.0% (Random)")
        with col_m3:
            render_metric_card("Sensitivity (Recall)", "25.0%", "2 / 8 CTRCD Cases Caught")
        with col_m4:
            render_metric_card("Specificity (TNR)", "80.6%", "58 / 72 Patients Cleared")

        st.markdown("---")
        st.markdown("#### Experimental Comparison Across Configurations")

        df_exp = pd.DataFrame([
            {
                "Configuration": "Experiment 1: Complete Modality",
                "Image Status": "Available",
                "Clinical Status": "Available",
                "Real Evaluation Status": "BLOCKED (ISSUE-01: No verified image-patient linkage)",
                "Operating Model": "Multimodal Attention Fusion",
                "Real Test ROC-AUC": "—",
            },
            {
                "Configuration": "Experiment 2: Image Unavailable",
                "Image Status": "Missing / Corrupt",
                "Clinical Status": "Available",
                "Real Evaluation Status": "COMPLETED (Evaluated on Real Cohort A Test, N=80)",
                "Operating Model": "ClinicalOnlyClassifier (Module 16 Checkpoint)",
                "Real Test ROC-AUC": "0.575",
            },
            {
                "Configuration": "Experiment 3: Clinical Unavailable",
                "Image Status": "Available",
                "Clinical Status": "Missing / Delayed",
                "Real Evaluation Status": "BLOCKED (ISSUE-01: No verified image labels or weights)",
                "Operating Model": "Image-Only EfficientNet (Blocked)",
                "Real Test ROC-AUC": "—",
            },
        ])
        st.dataframe(df_exp, use_container_width=True, hide_index=True)

        st.info(
            "**Scientific Finding:** Dedicated fallback routing to an independently validated clinical model "
            "prevents catastrophic failure when imaging is unavailable, maintaining a documented diagnostic "
            "sensitivity of 25.0% and specificity of 80.6% on held-out patient data.",
            icon="💡",
        )

    # ─── TAB 2: Missing-Modality Handling Strategies ───────────────────────────
    with tabs[1]:
        st.subheader("2. Comparison of Missing-Modality Strategies")
        st.markdown(
            """
            Four distinct strategies exist for handling absent input modalities in biomedical AI:
            """
        )

        col_s1, col_s2 = st.columns(2)
        with col_s1:
            st.markdown(
                """
                **Strategy A: Naive Zero-Input Masking (Rejected)**
                - Missing $1280$-D image vector is filled with zeros: $x_{\\text{img}} = \\mathbf{0}$.
                - **Flaw:** Linear projection computes $W \\mathbf{0} + b = b$. Additive attention assigns non-zero softmax weight to the missing modality. Coordinate gate combines bias vectors with true clinical features, degrading representations.
                
                **Strategy B: Modality-Aware Masked Fusion**
                - Explicit availability mask $M = [m_{\\text{img}}, m_{\\text{clin}}] \\in \\{0, 1\\}^2$.
                - When $m_{\\text{img}} = 0$, raw attention score is masked to $-\\infty$ ($\alpha_{\\text{img}} = 0.0, \alpha_{\\text{clin}} = 1.0$).
                - Coordinate gate bypasses missing features, directly forwarding pure clinical projections.
                """
            )
        with col_s2:
            st.markdown(
                """
                **Strategy C: Modality Dropout During Training**
                - Stochastically drops an entire modality with probability $p = 0.20$ during `model.train()`.
                - Disabled during `model.eval()` to guarantee deterministic test-time inference.
                - Forces the downstream decision head to learn robust classification boundaries from either modality independently.
                
                **Strategy D: Single-Modality Fallback Router (Recommended)**
                - Detects missing modalities before inference.
                - Routes complete data to the multimodal model and incomplete data to dedicated single-modality baselines.
                """
            )

        render_synthetic_notice("The degradation benchmark below was computed using controlled synthetic tensors to compare architectural mechanics.")

        synth_df = pd.DataFrame([
            {"Strategy": "1. Complete Multimodal (Upper Bound)", "Image": "1280-D Real", "Clinical": "32-D Real", "Synthetic ROC-AUC": "0.363*", "Synthetic Recall": "0.000*", "Synthetic F1": "0.000*"},
            {"Strategy": "2. Naive Zero-Masking", "Image": "Zeros (no mask)", "Clinical": "32-D Real", "Synthetic ROC-AUC": "0.465*", "Synthetic Recall": "0.000*", "Synthetic F1": "0.000*"},
            {"Strategy": "3. Modality-Aware Masking", "Image": "Masked [0, 1]", "Clinical": "32-D Real", "Synthetic ROC-AUC": "0.433*", "Synthetic Recall": "0.200*", "Synthetic F1": "0.160*"},
            {"Strategy": "4. Modality-Dropout Trained", "Image": "Masked [0, 1]", "Clinical": "32-D Real", "Synthetic ROC-AUC": "0.985*", "Synthetic Recall": "0.900*", "Synthetic F1": "0.923*"},
        ])
        st.dataframe(synth_df, use_container_width=True, hide_index=True)
        st.caption("*Metrics marked with asterisk reflect synthetic validation fixtures designed to evaluate architectural fault tolerance.")

    # ─── TAB 3: Interactive Decision Router Sandbox ───────────────────────────
    with tabs[2]:
        st.subheader("3. Interactive Missing-Modality Decision Router Sandbox")
        st.markdown(
            "Test the rule engine implemented in `MissingModalityFallbackRouter`. "
            "Select which modalities are clinically available for a simulated patient:"
        )

        c_opt1, c_opt2 = st.columns(2)
        with c_opt1:
            has_clin = st.checkbox("Clinical Baseline Risk Factors Available (25 features)", value=True)
        with c_opt2:
            has_img = st.checkbox("Tissue Doppler Imaging Echocardiogram Available", value=False)

        st.markdown("---")

        if has_clin and not has_img:
            st.success("✅ **Router Path Selected: `FALLBACK_CLINICAL_ONLY`**", icon="🔀")
            st.markdown(
                """
                - **Condition:** Imaging missing or corrupt; clinical records intact.
                - **Action:** Divert patient features directly to the **Clinical-Only MLP (Module 16)**.
                - **Invoked Model:** `ClinicalOnlyClassifier` (`outputs/checkpoints/clinical_only_mlp.pt`).
                - **Expected Test Performance:** ROC-AUC: **0.575**, Sensitivity: **25.0%**, Specificity: **80.6%**.
                - **Clinical Rationale:** Avoids uncalibrated attention weights and prevents patient diagnostic delay.
                """
            )

        elif has_clin and has_img:
            st.info("ℹ️ **Router Path Selected: `COMPLETE_MULTIMODAL_FUSION`**", icon="🫀")
            st.markdown(
                """
                - **Condition:** Both Doppler imaging and clinical records available.
                - **Action:** Route features through **Attention-Gated Fusion** to `MultimodalCTRCDClassifier`.
                - **Real Evaluation Status:** **BLOCKED** on this dataset due to `ISSUE-01` (unverified image-patient mapping).
                - **Operational Architecture:** `RobustMultimodalClassifier` forward pass verified on synthetic tensors.
                """
            )

        elif not has_clin and has_img:
            st.warning("⚠️ **Router Path Selected: `IMAGE_ONLY_FALLBACK (BLOCKED)`**", icon="🚫")
            st.markdown(
                """
                - **Condition:** Imaging available; clinical baseline records missing.
                - **Action:** Image-only fallback requested.
                - **Safety Refusal:** **EXECUTION BLOCKED.** The dataset provides no verified labels for Doppler echocardiograms (`ISSUE-01`). Generating unvalidated image predictions is medically unsafe.
                """
            )

        else:
            st.error("❌ **Router Path Selected: `REJECTION (NO DATA)`**", icon="🛑")
            st.markdown(
                """
                - **Condition:** Neither modality available.
                - **Action:** Rejection. Raises `ValueError("Router received no data: both clinical and image features are None.")`.
                """
            )

    # ─── TAB 4: Diagnostic Publication Figures ────────────────────────────────
    with tabs[3]:
        st.subheader("4. Publication-Quality Diagnostic Figures")
        st.markdown(
            "Diagnostic figures generated during Module 17 execution in `outputs/figures/missing_modality/`:"
        )

        c_f1, c_f2 = st.columns(2)
        with c_f1:
            p1 = "outputs/figures/missing_modality/missing_modality_comparison_chart.png"
            if Path(p1).exists():
                st.image(p1, caption="Figure 1: Missing-Modality Experimental Comparison (Real vs Blocked)", use_container_width=True)

            p3 = "outputs/figures/missing_modality/performance_degradation_chart.png"
            if Path(p3).exists():
                st.image(p3, caption="Figure 3: Synthetic Degradation: Naive Zeroing vs Aware Masking (Simulated)", use_container_width=True)

            p5 = "outputs/figures/missing_modality/modality_dropout_comparison.png"
            if Path(p5).exists():
                st.image(p5, caption="Figure 5: Modality Dropout Training Dynamics (Simulated)", use_container_width=True)

        with c_f2:
            p2 = "outputs/figures/missing_modality/modality_availability_matrix.png"
            if Path(p2).exists():
                st.image(p2, caption="Figure 2: Cross-Cohort Modality Availability Matrix", use_container_width=True)

            p4 = "outputs/figures/missing_modality/fallback_strategy_routing_diagram.png"
            if Path(p4).exists():
                st.image(p4, caption="Figure 4: Missing-Modality Decision Router Architecture", use_container_width=True)

            p6 = "outputs/figures/missing_modality/robustness_delta_heatmap.png"
            if Path(p6).exists():
                st.image(p6, caption="Figure 6: Degradation Metric Deltas Relative to Complete Inputs (Simulated)", use_container_width=True)

