"""Page 6: Research Status & Future Scope (Faculty Presentation Mode).

Honest, evidence-based status of completed milestones, research bottlenecks,
and future development roadmap.
"""

from __future__ import annotations

import streamlit as st
from app_components.header import render_header
from app_components.metrics_cards import render_metric_card


def render():
    render_header(
        title="Research Status & Future Scope",
        subtitle="Completed Milestones, Ethical Data Constraints, and Future Research Roadmap",
        category="Project Deliverables",
    )

    # ─── Top-Level Verification Metrics ───────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Development Status", "18 Modules", "All Proposed Modules Implemented")
    with c2:
        render_metric_card("Automated Test Suite", "283 Passed", "0 Failures · 1 Skipped (CUDA)")
    with c3:
        render_metric_card("Clinical Baseline", "Evaluated", "Single-Pass Test Set (N=80)")
    with c4:
        render_metric_card("Real Multimodal", "Blocked", "Pending Hospital DICOM Mapping")

    st.markdown("<br>", unsafe_allow_html=True)

    # ─── Two-Column: Completed vs Future Scope ─────────────────────────────────────
    col_comp, col_scope = st.columns([1.1, 1.0])

    with col_comp:
        st.markdown("### ✅ Completed Research Milestones")
        st.markdown(
            """
            <div style="background:#0f172a; border:1px solid #334155; border-radius:8px; padding:16px;">
                <ol style="color:#cbd5e1; font-size:0.86rem; line-height:1.65; margin:0; padding-left:20px;">
                    <li><b>Dataset Exploration & Audit:</b> Verified Cohort A (531), Cohort B (270), and 270 TDI images.</li>
                    <li><b>Data Cleaning & Preprocessing:</b> Median imputation, IQR outlier clipping, leak-free standard scaling.</li>
                    <li><b>Stratified Partitioning:</b> 70% Train ($N=371$), 15% Val ($N=80$), 15% Test ($N=80$) splits.</li>
                    <li><b>Image Preprocessing Pipeline:</b> Aspect-preserving resize ($224 \times 224$), ImageNet tensor normalization.</li>
                    <li><b>Deep Learning Encoders:</b> Pretrained EfficientNet-B0 (1,280-D) and Clinical MLP (32-D).</li>
                    <li><b>Attention Fusion Architecture:</b> Dynamic attention weighting and coordinate vector gating (128-D).</li>
                    <li><b>Classification Head:</b> Dual-branch decision architecture with calibrated softmax probabilities.</li>
                    <li><b>Imbalance-Aware Training:</b> Inverse-frequency class weighting ($[0.557, 4.917]$) & early stopping.</li>
                    <li><b>Evaluation Framework:</b> Single-pass evaluation on test set ($N=80$) with 95% bootstrap CIs.</li>
                    <li><b>Missing-Modality Robustness:</b> Pre-softmax masked attention, modality dropout, & fallback routing.</li>
                    <li><b>Explainable AI (SHAP):</b> KernelSHAP attributions with exact additivity verification ($0.000$ error).</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_scope:
        st.markdown("### 🎯 Future Research Scope")
        st.markdown(
            """
            <div style="background:#0f172a; border:1px solid #334155; border-radius:8px; padding:16px; margin-bottom:14px;">
                <ol style="color:#cbd5e1; font-size:0.86rem; line-height:1.65; margin:0; padding-left:20px;">
                    <li><b>Obtain Verified Image-Clinical Key:</b> Coordinate with data custodians to acquire authentic hospital DICOM accession numbers connecting Doppler images to clinical rows.</li>
                    <li><b>Supervised Multimodal Training:</b> Train and evaluate the complete end-to-end framework on verified multimodal patient pairings.</li>
                    <li><b>Multicenter External Validation:</b> Validate generalizability on international cardio-oncology cohorts across diverse chemotherapeutic regimens.</li>
                    <li><b>Longitudinal Survival Modeling:</b> Extend binary prediction into dynamic time-to-event survival models using follow-up day metadata.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### 🧪 Automated Testing Rigor")
        st.markdown(
            """
            <div style="background:#1e293b; border-left:4px solid #10b981; border-radius:6px; padding:12px 16px;">
                <div style="color:#34d399; font-weight:700; font-size:0.9rem;">283 Unit Tests Pass on CPU</div>
                <div style="color:#94a3b8; font-size:0.82rem; line-height:1.45; margin-top:4px;">
                    All preprocessing transforms, neural network layers, attention gates, fallback routers, metric computations, and SHAP aggregations are verified by automated tests.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ─── Prominent Research Limitation Banner ─────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### Primary Research Limitation")
    st.error(
        "🚫 **External Data Linkage Constraint (`ISSUE-01`):**\n\n"
        "The available open-access dataset does not provide verified links between Doppler images and individual clinical patient records. "
        "Therefore, real-data supervised multimodal training and evaluation have not yet been completed. "
        "In compliance with medical AI research ethics, **no synthetic or sequential patient pairings were fabricated**.\n\n"
        "*Patient-level clinical readiness cannot be asserted until authentic DICOM correspondence is established.*",
        icon="🚫",
    )
