"""Page 6: Attention-Guided Multimodal Fusion.

Deep-dive into the two-tier fusion bottleneck: additive modality attention
and per-coordinate vector gating into a 128-dimensional shared representation.
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
import streamlit as st

from app_components.header import (
    render_header,
    render_integrity_banner,
    render_synthetic_notice,
    render_tech_badge,
)
from app_components.metrics_cards import render_metric_card
from app_components.visualizers import plot_attention_and_gate, plot_embedding_heatmap
from src.models.attention_gated_fusion import AttentionGatedFusion, AttentionGatedFusionConfig


@st.cache_resource
def get_fusion_module(seed: int = 100):
    config = AttentionGatedFusionConfig(
        image_dim=1280, clinical_dim=32, fusion_dim=128, output_dim=128, seed=seed, device="cpu"
    )
    return AttentionGatedFusion(config)


def render():
    render_header(
        title="Attention-Guided Multimodal Fusion",
        subtitle="Dynamic Two-Modality Integration Combining Additive Modality Attention with Coordinate-Wise Vector Gating",
        category="Multimodal Fusion Architecture",
    )
    render_integrity_banner()
    render_synthetic_notice()

    st.markdown(
        """
        The fusion layer integrates the $1,280$-dimensional Doppler image representation and the $32$-dimensional clinical embedding 
        into a unified **128-dimensional multimodal latent vector**.
        
        #### Two-Tier Fusion Mechanism:
        1. **Shared Space Projections:** Both inputs are projected to $\\mathbb{R}^{128}$:
           $$\\mathbf{h}_{\\text{img}} = \\mathbf{W}_{\\text{img}} \\mathbf{x}_{\\text{img}}, \\quad \\mathbf{h}_{\\text{clin}} = \\mathbf{W}_{\\text{clin}} \\mathbf{x}_{\\text{clin}}$$
        2. **Modality Additive Attention:** Learns scalar importance scores across the two modalities:
           $$\\alpha = \\text{softmax}\\left(\\mathbf{v}^T \\tanh(\\mathbf{W}_a [\\mathbf{h}_{\\text{img}}, \\mathbf{h}_{\\text{clin}}])\\right) \\in [0, 1]^2, \\quad \\alpha_{\\text{img}} + \\alpha_{\\text{clin}} = 1.0$$
        3. **Coordinate-Wise Vector Gate:** Controls feature-level contributions across each of the 128 coordinates:
           $$\\mathbf{g} = \\sigma\\left(\\mathbf{W}_g [\\mathbf{h}_{\\text{img}} \\mathbin{\\Vert} \\mathbf{h}_{\\text{clin}}]\\right) \\in (0, 1)^{128}$$
        4. **Fused Multimodal Representation:**
           $$\\mathbf{z}_{\\text{fused}} = \\alpha_{\\text{img}} \\odot \\mathbf{g} \\odot \\mathbf{h}_{\\text{img}} + \\alpha_{\\text{clin}} \\odot (1 - \\mathbf{g}) \\odot \\mathbf{h}_{\\text{clin}}$$
        """
    )

    st.markdown("### 1. Multimodal Input Configuration")

    has_cached_img = "cached_img_feat" in st.session_state
    has_cached_clin = "cached_clin_feat" in st.session_state

    input_source = st.radio(
        "Select Demonstration Input Source:",
        options=[
            "Controlled Synthetic Tensors (Recommended for Verification)",
            "Extracted Embeddings from Feature Extraction Page (Illustration Only — Unverified Pairing)",
        ],
        index=0,
    )

    if "Synthetic" in input_source or not (has_cached_img and has_cached_clin):
        st.caption("Using controlled mathematical tensor fixtures ([1, 1280] and [1, 32]).")
        synth_seed = st.slider("Simulation Random Seed:", 1, 999, 42)
        rng = torch.Generator().manual_seed(synth_seed)
        img_tensor = torch.randn(1, 1280, generator=rng)
        clin_tensor = torch.randn(1, 32, generator=rng)
        label_text = f"Controlled Synthetic Fixture (Seed {synth_seed})"
    else:
        img_tensor = torch.tensor(st.session_state["cached_img_feat"], dtype=torch.float32).unsqueeze(0)
        clin_tensor = torch.tensor(st.session_state["cached_clin_feat"], dtype=torch.float32).unsqueeze(0)
        label_text = f"Extracted Features ({st.session_state.get('cached_img_name', 'Image')} + Record #{st.session_state.get('cached_clin_idx', 0)})"
        st.warning("⚠️ **Notice:** This pairing is demonstrated purely to show architectural data flow. The image and clinical row do NOT belong to the same patient.")

    st.markdown("### 2. Execute Attention-Gated Fusion")
    btn_fuse = st.button("Execute Multimodal Fusion", type="primary")

    if btn_fuse or "cached_fused_rep" in st.session_state:
        fusion_module = get_fusion_module()
        with st.spinner("Computing attention weights and coordinate gate vector..."):
            details = fusion_module(img_tensor, clin_tensor, return_details=True)
            fused_rep = details["fused"].detach().squeeze(0).numpy()
            attn_w = details["attention_weights"].detach().squeeze(0).numpy()
            gate_v = details["gate"].detach().squeeze(0).numpy()

            st.session_state["cached_fused_rep"] = fused_rep
            st.session_state["cached_attn_w"] = attn_w
            st.session_state["cached_gate_v"] = gate_v

        fused_rep = st.session_state["cached_fused_rep"]
        attn_w = st.session_state["cached_attn_w"]
        gate_v = st.session_state["cached_gate_v"]

        st.success(f"Fusion complete for: {label_text}")

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_metric_card("Image Attention", f"{attn_w[0]:.1%}", "Modality Score α (Image)")
        with m2:
            render_metric_card("Clinical Attention", f"{attn_w[1]:.1%}", "Modality Score α (Clinical)")
        with m3:
            img_dominant = int((gate_v > 0.5).sum())
            render_metric_card("Gated Dominance", f"{img_dominant} / 128", "Coordinates Favoring Image")
        with m4:
            render_metric_card("Fused Dimension", f"{len(fused_rep)}", "Multimodal Latent Space")

        st.markdown("---")

        st.markdown("### 3. Modality Attention Allocation & Vector Gate Distribution")
        fig_ag = plot_attention_and_gate(attn_w, gate_v)
        st.pyplot(fig_ag)
        plt.close(fig_ag)

        st.markdown("### 4. 128-Dimensional Fused Latent Representation Map")
        fig_map = plot_embedding_heatmap(fused_rep, title=f"Fused Multimodal Vector Coordinates ({label_text})")
        st.pyplot(fig_map)
        plt.close(fig_map)

        with st.expander("Technical Fusion Parameters & Layer Details"):
            st.json(fusion_module.configuration())

