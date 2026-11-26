"""Page 1: Research Overview (Faculty Presentation Mode).

High-level introduction to the cardiotoxicity research project, the clinical problem,
objectives, and the proposed multimodal framework.
"""

from __future__ import annotations

import streamlit as st
from app_components.header import render_header


def render():
    render_header(
        title="An Interpretable Multimodal Framework for Cardiotoxicity Risk Assessment",
        subtitle="Early Risk Stratification in Breast Cancer Chemotherapy using Clinical Predictors, Myocardial Waveforms, and Tissue Doppler Imaging",
        category="Faculty Project Review",
    )

    # ─── Executive Summary ────────────────────────────────────────────────────────
    st.markdown(
        """
        <div style="background:#1e293b; border-left:4px solid #3b82f6; padding:14px 18px; border-radius:6px; margin-bottom:18px;">
            <p style="color:#f8fafc; font-size:1.02rem; margin:0; line-height:1.55;">
                This major research project develops an <b>interpretable multimodal deep learning framework</b> 
                to stratify the risk of <b>Cancer Therapeutics-Related Cardiac Dysfunction (CTRCD)</b> in breast cancer 
                patients undergoing chemotherapy (anthracyclines and anti-HER2 therapies) prior to irreversible myocardial injury.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ─── Two-Column Problem & Objectives ──────────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            <div style="background:#0f172a; border:1px solid #334155; border-radius:8px; padding:18px; height:100%;">
                <div style="color:#ef4444; font-weight:700; font-size:1.05rem; margin-bottom:8px;">
                    ⚠️ The Clinical Problem
                </div>
                <ul style="color:#cbd5e1; font-size:0.92rem; line-height:1.6; margin:0; padding-left:18px;">
                    <li><b>High Mortality in Survivorship:</b> Chemotherapy-induced cardiotoxicity is a leading cause of non-cancer morbidity and mortality among breast cancer survivors.</li>
                    <li><b>Late Diagnosis:</b> Conventional monitoring relies on detecting late drops in Left Ventricular Ejection Fraction (LVEF), after subclinical damage has already occurred.</li>
                    <li><b>Severe Imbalance:</b> Only ~10% of patients develop clinical CTRCD, making standard models biased toward false negatives.</li>
                    <li><b>Need for Pre-Treatment Stratification:</b> Identifying at-risk patients early allows preventive cardioprotective therapy (ACE inhibitors, beta-blockers).</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div style="background:#0f172a; border:1px solid #334155; border-radius:8px; padding:18px; height:100%;">
                <div style="color:#22c55e; font-weight:700; font-size:1.05rem; margin-bottom:8px;">
                    🎯 Main Research Objectives
                </div>
                <ul style="color:#cbd5e1; font-size:0.92rem; line-height:1.6; margin:0; padding-left:18px;">
                    <li><b>Multimodal Integration:</b> Combine systemic clinical predictors with localized Tissue Doppler Imaging (TDI) echocardiograms.</li>
                    <li><b>Attention-Guided Fusion:</b> Adaptively weigh modality contributions through coordinate-wise vector gating and attention scores.</li>
                    <li><b>Imbalance-Aware Learning:</b> Implement inverse-frequency class weighting to protect sensitivity on minority cardiotoxic outcomes.</li>
                    <li><b>Explainable AI:</b> Provide exact, verified SHAP attributions so clinicians understand <i>why</i> a patient is classified as high-risk.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ─── Proposed Workflow ────────────────────────────────────────────────────────
    st.markdown("### Proposed Research Workflow")
    st.markdown(
        """
        <div style="background:#0f172a; border:1px solid #334155; border-radius:8px; padding:16px 20px; margin-bottom:14px;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                <div style="text-align:center; flex:1; min-width:110px; background:#1e293b; padding:10px 8px; border-radius:6px; border-top:3px solid #3b82f6;">
                    <div style="font-weight:700; color:#f8fafc; font-size:0.88rem;">1. Dataset</div>
                    <div style="color:#94a3b8; font-size:0.75rem;">Clinical + TDI Images</div>
                </div>
                <div style="color:#64748b; font-size:1.1rem; font-weight:bold;">→</div>
                <div style="text-align:center; flex:1; min-width:110px; background:#1e293b; padding:10px 8px; border-radius:6px; border-top:3px solid #06b6d4;">
                    <div style="font-weight:700; color:#f8fafc; font-size:0.88rem;">2. Preprocessing</div>
                    <div style="color:#94a3b8; font-size:0.75rem;">Median Imp. + Scaling</div>
                </div>
                <div style="color:#64748b; font-size:1.1rem; font-weight:bold;">→</div>
                <div style="text-align:center; flex:1; min-width:110px; background:#1e293b; padding:10px 8px; border-radius:6px; border-top:3px solid #10b981;">
                    <div style="font-weight:700; color:#f8fafc; font-size:0.88rem;">3. Feature Extr.</div>
                    <div style="color:#94a3b8; font-size:0.75rem;">EfficientNet + MLP</div>
                </div>
                <div style="color:#64748b; font-size:1.1rem; font-weight:bold;">→</div>
                <div style="text-align:center; flex:1; min-width:110px; background:#1e293b; padding:10px 8px; border-radius:6px; border-top:3px solid #8b5cf6;">
                    <div style="font-weight:700; color:#f8fafc; font-size:0.88rem;">4. Fusion Bottleneck</div>
                    <div style="color:#94a3b8; font-size:0.75rem;">Attention & Gating</div>
                </div>
                <div style="color:#64748b; font-size:1.1rem; font-weight:bold;">→</div>
                <div style="text-align:center; flex:1; min-width:110px; background:#1e293b; padding:10px 8px; border-radius:6px; border-top:3px solid #f59e0b;">
                    <div style="font-weight:700; color:#f8fafc; font-size:0.88rem;">5. Classification</div>
                    <div style="color:#94a3b8; font-size:0.75rem;">CTRCD Risk Probability</div>
                </div>
                <div style="color:#64748b; font-size:1.1rem; font-weight:bold;">→</div>
                <div style="text-align:center; flex:1; min-width:110px; background:#1e293b; padding:10px 8px; border-radius:6px; border-top:3px solid #ec4899;">
                    <div style="font-weight:700; color:#f8fafc; font-size:0.88rem;">6. Explainability</div>
                    <div style="color:#94a3b8; font-size:0.75rem;">KernelSHAP Attributions</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ─── Scientific Distinction Banner ────────────────────────────────────────────
    st.info(
        "🔬 **Important Scientific Distinction:** "
        "The complete multimodal architecture (EfficientNet-B0 + Clinical MLP + Attention Fusion) is fully implemented "
        "and verified in code. However, the public benchmark dataset lacks verified patient-to-image identifier mappings (`ISSUE-01`). "
        "To uphold medical research ethics, **no unverified patient pairings have been fabricated**. Real-data supervised training "
        "and evaluation are reported on the **Clinical-Only baseline model**, while multimodal fusion is mathematically verified.",
        icon="ℹ️",
    )
