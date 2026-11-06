"""Page 7: CTRCD Risk Classification Decision Head.

Binary classification head mapping 128D fused representations to calibrated
cardiotoxicity logits and probabilities.
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
import streamlit as st

from app_components.header import (
    render_header,
    render_integrity_banner,
    render_synthetic_notice,
)
from app_components.metrics_cards import render_metric_card
from src.models.attention_gated_fusion import AttentionGatedFusion, AttentionGatedFusionConfig
from src.models.multimodal_classifier import MultimodalClassifierConfig, MultimodalCTRCDClassifier


@st.cache_resource
def get_classifier(seed: int = 200):
    fusion = AttentionGatedFusion(AttentionGatedFusionConfig(
        image_dim=1280, clinical_dim=32, fusion_dim=128, output_dim=128, seed=seed, device="cpu"
    ))
    config = MultimodalClassifierConfig(
        hidden_dims=(64,),
        dropout=0.1,
        seed=seed + 1,
    )
    return MultimodalCTRCDClassifier(fusion=fusion, config=config)


def render():
    render_header(
        title="CTRCD Risk Classification Head",
        subtitle="Binary Decision Head Producing Calibrated Cardiotoxicity Logits and Softmax Risk Probabilities",
        category="Risk Classification Head",
    )
    render_integrity_banner()
    render_synthetic_notice()

    st.markdown(
        """
        The multimodal classifier processes the fused $128$-dimensional latent representation through an MLP decision head:
        $$\\mathbf{z}_{\\text{fused}} [B, 128] \\xrightarrow{\\text{Linear}(128, 64)} \\text{ReLU} \\xrightarrow{\\text{Dropout}(0.1)} \\text{Linear}(64, 2) \\xrightarrow{} \\text{Logits } [B, 2]$$

        The two output nodes represent:
        - **Class 0:** Event-Free / Low Cardiotoxicity Risk ($P(\\text{CTRCD} = 0)$)
        - **Class 1:** High Cardiotoxicity Risk / Myocardial Dysfunction ($P(\\text{CTRCD} = 1)$)
        """
    )

    st.markdown("### 1. Classification Input Configuration")

    has_fused = "cached_fused_rep" in st.session_state
    sim_mode = st.radio(
        "Simulation Input Mode:",
        options=[
            "Architectural Validation with Controlled Synthetic Fixture (Recommended)",
            "Run on Prior Fused Session Representation (Demonstration Only)",
        ],
        index=0,
    )

    classifier = get_classifier()

    if "Synthetic" in sim_mode or not has_fused:
        st.caption("Using controlled mathematical tensor fixtures ([1, 1280] and [1, 32]).")
        sim_seed = st.slider("Simulation Seed:", 1, 500, 105)
        rng = torch.Generator().manual_seed(sim_seed)
        img_input = torch.randn(1, 1280, generator=rng)
        clin_input = torch.randn(1, 32, generator=rng)
        sample_desc = f"Synthetic Fixture (Seed {sim_seed})"
    else:
        img_input = torch.tensor(st.session_state.get("cached_img_feat", np.zeros(1280)), dtype=torch.float32).unsqueeze(0)
        clin_input = torch.tensor(st.session_state.get("cached_clin_feat", np.zeros(32)), dtype=torch.float32).unsqueeze(0)
        sample_desc = "Session Embeddings from Feature Extraction Pages"
        st.warning("⚠️ **Notice:** This demonstration verifies mathematical data flow only. It must NOT be interpreted as a clinical patient prediction.")

    st.markdown("### 2. Forward Pass Execution")
    btn_classify = st.button("Compute CTRCD Logits & Risk Probabilities", type="primary")

    if btn_classify or "cached_logits" in st.session_state:
        with st.spinner("Computing classifier forward pass..."):
            diagnostics = classifier(img_input, clin_input, return_diagnostics=True)
            logits = diagnostics["logits"].detach().squeeze(0).numpy()
            probs = torch.softmax(diagnostics["logits"], dim=1).detach().squeeze(0).numpy()
            attn = diagnostics["attention_weights"].detach().squeeze(0).numpy()
            gate = diagnostics["gate"].detach().squeeze(0).numpy()

            st.session_state["cached_logits"] = logits
            st.session_state["cached_probs"] = probs
            st.session_state["cached_class_pred"] = int(np.argmax(probs))

        logits = st.session_state["cached_logits"]
        probs = st.session_state["cached_probs"]
        pred_class = st.session_state["cached_class_pred"]

        st.success(f"Classification completed successfully for: {sample_desc}")

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            pred_text = "CTRCD Positive (1)" if pred_class == 1 else "Event-Free (0)"
            render_metric_card("Predicted Class", pred_text, "Argmax of Output Probabilities")
        with c2:
            render_metric_card("P(Event-Free)", f"{probs[0]:.2%}", f"Raw Logit: {logits[0]:.3f}")
        with c3:
            render_metric_card("P(CTRCD Risk)", f"{probs[1]:.2%}", f"Raw Logit: {logits[1]:.3f}")
        with c4:
            render_metric_card("Decision Margin", f"{abs(probs[1] - probs[0]):.2%}", "Probability Separation")

        st.markdown("---")

        # Probability distribution bar
        st.markdown("### 3. Calibrated Output Probabilities")
        fig_p, ax_p = plt.subplots(figsize=(7.5, 2.2), dpi=140)
        classes = ["Class 0: Event-Free (Safe)", "Class 1: High CTRCD Risk"]
        colors = ["#3b82f6", "#ef4444"]
        bars = ax_p.barh(classes, probs, color=colors, height=0.4)
        ax_p.set_xlim(0, 1.0)
        ax_p.set_xlabel("Predicted Softmax Probability")
        ax_p.set_title("Cardiotoxicity Decision Head Output Distribution", fontweight="bold")
        for bar in bars:
            w = bar.get_width()
            ax_p.annotate(f"{w:.1%}", xy=(w, bar.get_y() + bar.get_height() / 2),
                          xytext=(8, 0), textcoords="offset points", va="center",
                          fontweight="bold")
        fig_p.tight_layout()
        st.pyplot(fig_p)
        plt.close(fig_p)

        st.markdown("### 4. Attention & Feature Gating Diagnostics")
        col_diag1, col_diag2 = st.columns(2)
        with col_diag1:
            st.markdown(
                f"""
                - **Image Modality Attention (Alpha Img):** `{attn[0]:.3f}` ({attn[0]:.1%})
                - **Clinical Modality Attention (Alpha Clin):** `{attn[1]:.3f}` ({attn[1]:.1%})
                - **Image Gated Coordinates ($g > 0.5$):** `{(gate > 0.5).sum()} / 128`
                - **Clinical Gated Coordinates ($g \\le 0.5$):** `{(gate <= 0.5).sum()} / 128`
                """
            )
        with col_diag2:
            st.info(
                "**Interpretability Mechanism:** The attention scores provide clinical teams with transparent insight "
                "into whether the risk prediction was driven primarily by myocardial tissue Doppler velocity patterns "
                "or by systemic baseline clinical risk factors."
            )

