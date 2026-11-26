"""Page 3: Proposed Methodology (Faculty Presentation Mode).

Clear visual presentation of the multimodal architecture, encoders, attention-gated
fusion bottleneck, and classification mechanism.
"""

from __future__ import annotations

import streamlit as st
from app_components.header import render_header


def render():
    render_header(
        title="Proposed Multimodal Methodology",
        subtitle="End-to-End Deep Learning Architecture Integrating Clinical Predictors and Doppler Echocardiograms",
        category="Research Methodology",
    )

    # ─── Prominent Scientific Distinction Banner ──────────────────────────────────
    st.info(
        "🔬 **Implementation Notice:** "
        "The architecture below represents the **implemented and software-verified multimodal pipeline**. "
        "All neural network layers, encoders, attention mechanisms, and decision heads are fully coded and pass forward-pass tests. "
        "However, because the public dataset does not yet provide verified patient-to-image linkage (`ISSUE-01`), "
        "this architecture is presented as the **proposed multimodal framework**, not as an evaluated multimodal model on real patient pairings.",
        icon="ℹ️",
    )

    # ─── Visual Architecture Diagram ──────────────────────────────────────────────
    st.markdown("### Multimodal Deep Learning Framework Architecture")
    st.markdown(
        """
        <div style="background:#0f172a; border:1px solid #334155; border-radius:10px; padding:20px; margin-bottom:20px;">
            <div style="display:flex; justify-content:space-around; align-items:stretch; gap:16px; flex-wrap:wrap;">
                <!-- Column 1: Clinical Stream -->
                <div style="flex:1; min-width:280px; background:#1e293b; border-radius:8px; padding:16px; border-left:4px solid #10b981;">
                    <div style="color:#10b981; font-weight:700; font-size:1.0rem; margin-bottom:8px;">
                        Stream A: Clinical Predictors
                    </div>
                    <div style="color:#f8fafc; font-size:0.88rem; font-weight:600;">25 Pre-Treatment Variables</div>
                    <div style="color:#94a3b8; font-size:0.8rem; margin-bottom:10px;">Demographics, regimen, LVEF, wall thickness</div>
                    <div style="background:#0f172a; padding:8px 10px; border-radius:4px; font-size:0.78rem; color:#cbd5e1; margin-bottom:8px;">
                        <b>Step 1:</b> Median Imputation + IQR Capping
                    </div>
                    <div style="background:#0f172a; padding:8px 10px; border-radius:4px; font-size:0.78rem; color:#cbd5e1; margin-bottom:8px;">
                        <b>Step 2:</b> Leakage-Free Standard Scaling
                    </div>
                    <div style="background:#0f172a; padding:8px 10px; border-radius:4px; font-size:0.78rem; color:#cbd5e1;">
                        <b>Step 3:</b> 3-Layer Clinical MLP Encoder (25 → 128 → 64 → 32)<br>
                        <span style="color:#10b981; font-weight:bold;">Output: 32-D Clinical Embedding</span>
                    </div>
                </div>

                <!-- Column 2: Image Stream -->
                <div style="flex:1; min-width:280px; background:#1e293b; border-radius:8px; padding:16px; border-left:4px solid #3b82f6;">
                    <div style="color:#3b82f6; font-weight:700; font-size:1.0rem; margin-bottom:8px;">
                        Stream B: Tissue Doppler Imaging
                    </div>
                    <div style="color:#f8fafc; font-size:0.88rem; font-weight:600;">Color Ultrasound Spectrograms</div>
                    <div style="color:#94a3b8; font-size:0.8rem; margin-bottom:10px;">Myocardial contraction ($s'$) & relaxation ($e', a'$)</div>
                    <div style="background:#0f172a; padding:8px 10px; border-radius:4px; font-size:0.78rem; color:#cbd5e1; margin-bottom:8px;">
                        <b>Step 1:</b> Aspect-Preserving Resize to 224 × 224
                    </div>
                    <div style="background:#0f172a; padding:8px 10px; border-radius:4px; font-size:0.78rem; color:#cbd5e1; margin-bottom:8px;">
                        <b>Step 2:</b> ImageNet Tensor Normalization
                    </div>
                    <div style="background:#0f172a; padding:8px 10px; border-radius:4px; font-size:0.78rem; color:#cbd5e1;">
                        <b>Step 3:</b> EfficientNet-B0 Convolutional Backbone<br>
                        <span style="color:#3b82f6; font-weight:bold;">Output: 1,280-D Spatial Embedding</span>
                    </div>
                </div>
            </div>

            <!-- Fusion Bottleneck -->
            <div style="margin-top:16px; background:#1e293b; border-radius:8px; padding:14px 18px; border-left:4px solid #8b5cf6;">
                <div style="color:#a78bfa; font-weight:700; font-size:0.95rem; margin-bottom:6px;">
                    Attention-Gated Fusion Bottleneck (128-D)
                </div>
                <div style="color:#cbd5e1; font-size:0.83rem; line-height:1.5;">
                    • <b>Projection:</b> Linear projections map clinical (32-D) and image (1,280-D) vectors to a shared 128-D latent space.<br>
                    • <b>Modality Attention:</b> Normalized softmax weights evaluate whether the clinical or imaging stream is more informative.<br>
                    • <b>Coordinate-Wise Gating:</b> A sigmoid vector gate dynamically scales coordinate contributions to filter uninformative noise.
                </div>
            </div>

            <!-- Decision Head -->
            <div style="margin-top:16px; background:#1e293b; border-radius:8px; padding:14px 18px; border-left:4px solid #f59e0b;">
                <div style="color:#fbbf24; font-weight:700; font-size:0.95rem; margin-bottom:6px;">
                    CTRCD Risk Classification Head & Explainability
                </div>
                <div style="color:#cbd5e1; font-size:0.83rem; line-height:1.5;">
                    • <b>Decision Head:</b> Fully connected layers (128 → 16 → 2) with class-weighted cross-entropy loss produce calibrated risk probabilities.<br>
                    • <b>Explainability:</b> Game-theoretic KernelSHAP attributions identify exact feature contributions pushing risk above or below baseline.
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ─── Methodology Key Strengths ────────────────────────────────────────────────
    st.markdown("### Methodological Rigor & Clinical Safeguards")

    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown(
            """
            <div style="background:#1e293b; border-radius:6px; padding:12px; height:100%;">
                <div style="color:#38bdf8; font-weight:700; font-size:0.88rem;">🔒 Zero Data Leakage</div>
                <div style="color:#94a3b8; font-size:0.8rem; line-height:1.4; margin-top:4px;">
                    Imputation medians, IQR boundaries, and StandardScaler statistics are fitted strictly on the 70% training split.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            """
            <div style="background:#1e293b; border-radius:6px; padding:12px; height:100%;">
                <div style="color:#38bdf8; font-weight:700; font-size:0.88rem;">⚖️ Class Imbalance Handling</div>
                <div style="color:#94a3b8; font-size:0.8rem; line-height:1.4; margin-top:4px;">
                    Inverse-frequency loss weights (4.917 for positive cases vs 0.557 for negative cases) prevent majority class bias.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            """
            <div style="background:#1e293b; border-radius:6px; padding:12px; height:100%;">
                <div style="color:#38bdf8; font-weight:700; font-size:0.88rem;">🛡️ Fault-Tolerant Routing</div>
                <div style="color:#94a3b8; font-size:0.8rem; line-height:1.4; margin-top:4px;">
                    Patients without Doppler images are automatically routed to the validated single-modality clinical classifier.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
