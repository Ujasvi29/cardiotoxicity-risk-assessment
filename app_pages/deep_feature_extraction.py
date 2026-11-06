"""Page 5: Deep Learning Feature Extraction (Image & Clinical Representations).

Direct integration of the EfficientNet-B0 convolutional feature extractor (1,280D)
and the Clinical MLP representation encoder (32D).
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import streamlit as st

from app_components.header import render_header, render_integrity_banner, render_tech_badge
from app_components.metrics_cards import render_metric_card
from src.data.image_features import load_image_tensor
from src.models.clinical_encoder import ClinicalEncoderConfig, ClinicalMLPEncoder
from src.models.efficientnet_encoder import EfficientNetB0Encoder, EncoderConfig


@st.cache_resource
def get_image_encoder(pretrained: bool = False):
    config = EncoderConfig(pretrained=pretrained, allow_untrained_fallback=True, device="cpu")
    return EfficientNetB0Encoder(config)


@st.cache_resource
def get_clinical_encoder(seed: int = 42):
    config = ClinicalEncoderConfig(input_dim=25, hidden_dims=(128, 64), clinical_embedding_dim=32, seed=seed, device="cpu")
    return ClinicalMLPEncoder(config)


def render():
    render_header(
        title="Deep Learning Feature Extraction",
        subtitle="Asymmetric Latent Embeddings: 1,280-Dimensional Image Representation & 32-Dimensional Clinical Representation",
        category="Deep Feature Extraction",
    )
    render_integrity_banner()

    st.markdown(
        """
        The architecture extracts continuous, fixed-dimensional representations across both modalities:
        1. **Doppler Image Stream:** EfficientNet-B0 convolutional neural network without a classification head ($[B, 3, 224, 224] \\to [B, 1280]$).
        2. **Clinical Profile Stream:** 3-layer Multilayer Perceptron mapping 25 scaled baseline features ($[B, 25] \\to [B, 32]$).
        """
    )

    tab_img, tab_clin = st.tabs(["Doppler Image Feature Extraction (1,280D)", "Clinical MLP Latent Encoding (32D)"])

    # STREAM 1: Image Feature Extraction
    with tab_img:
        st.subheader("1. EfficientNet-B0 Doppler Representation Extraction")
        image_dir = Path("dataset/IMAGES")
        if image_dir.exists():
            image_files = sorted(list(image_dir.glob("*.png")), key=lambda p: p.name)
            c1, c2 = st.columns([1.5, 1.5])
            with c1:
                sel_img_name = st.selectbox("Select Echocardiogram for Inference:", [p.name for p in image_files], index=0)
                sel_img_path = image_dir / sel_img_name
            with c2:
                use_pretrained = st.checkbox("Load ImageNet Pretrained Weights", value=False)
                crop_roi = st.checkbox("Enable Doppler ROI Crop", value=True, key="crop_extract")

            if st.button("Extract 1,280-Dimensional Doppler Features", type="primary"):
                with st.spinner("Executing EfficientNet-B0 forward pass..."):
                    encoder = get_image_encoder(pretrained=use_pretrained)
                    img_tensor = load_image_tensor(sel_img_path, crop_roi=crop_roi, image_size=224).unsqueeze(0)
                    feat_img = encoder.extract(img_tensor).squeeze(0).numpy()
                    st.session_state["cached_img_feat"] = feat_img
                    st.session_state["cached_img_name"] = sel_img_name
                    st.session_state["cached_weights_status"] = encoder.weights_status

            if "cached_img_feat" in st.session_state:
                feat_img = st.session_state["cached_img_feat"]
                weights_st = st.session_state["cached_weights_status"]
                st.success(f"Feature vector extracted for `{st.session_state.get('cached_img_name', '')}`!")

                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    render_metric_card("Input Tensor", "[1, 3, 224, 224]", "PyTorch RGB Tensor")
                with m2:
                    render_metric_card("Output Dimension", f"{len(feat_img):,}", "1,280 Latent Coords")
                with m3:
                    render_metric_card("Weights Status", weights_st, "Backbone Weights")
                with m4:
                    render_metric_card("L2 Vector Norm", f"{np.linalg.norm(feat_img):.2f}", "Representation Norm")

                fig_h, ax_h = plt.subplots(figsize=(8, 2.8), dpi=140)
                ax_h.hist(feat_img, bins=45, color="#3b82f6", edgecolor="#ffffff", alpha=0.85)
                ax_h.set_title("Coordinate Activation Distribution across 1,280 Features", fontweight="bold")
                ax_h.set_xlabel("Activation Magnitude")
                ax_h.set_ylabel("Coordinate Count")
                fig_h.tight_layout()
                st.pyplot(fig_h)
                plt.close(fig_h)
        else:
            st.error("dataset/IMAGES directory not found.")

    # STREAM 2: Clinical Feature Encoding
    with tab_clin:
        st.subheader("2. Clinical MLP Representation Encoder (25 to 32 Dimensions)")
        clin_path = Path("data/processed/splits/cohort_b_train_features.csv")
        targets_path = Path("data/processed/splits/cohort_b_train_targets.csv")

        if clin_path.exists() and targets_path.exists():
            df_feat = pd.read_csv(clin_path)
            df_tar = pd.read_csv(targets_path)

            c_sel1, c_sel2 = st.columns([1.5, 1.5])
            with c_sel1:
                sel_record_idx = st.selectbox(
                    "Select Clinical Patient Record:",
                    options=list(range(len(df_feat))),
                    index=0,
                    format_func=lambda i: f"Record #{i} (CTRCD = {int(df_tar.iloc[i]['CTRCD'])})",
                )
                patient_row = df_feat.iloc[sel_record_idx]

            with c_sel2:
                st.write("")
                st.write("")
                target_num = int(df_tar.iloc[sel_record_idx]["CTRCD"])
                st.caption(f"Ground Truth Label: **{'CTRCD Positive (1)' if target_num == 1 else 'Event-Free (0)'}**")

            if st.button("Encode into 32-Dimensional Latent Vector", type="primary"):
                with st.spinner("Executing ClinicalMLPEncoder forward pass..."):
                    clin_enc = get_clinical_encoder()
                    x_clin = torch.tensor(patient_row.to_numpy(), dtype=torch.float32).unsqueeze(0)
                    feat_clin = clin_enc.extract(x_clin).squeeze(0).numpy()
                    st.session_state["cached_clin_feat"] = feat_clin
                    st.session_state["cached_clin_idx"] = sel_record_idx

            if "cached_clin_feat" in st.session_state:
                feat_clin = st.session_state["cached_clin_feat"]
                st.success(f"Generated 32D clinical embedding for Record #{st.session_state.get('cached_clin_idx', 0)}!")

                mc1, mc2, mc3, mc4 = st.columns(4)
                with mc1:
                    render_metric_card("Input Dimension", "25 Features", "Scaled Baseline Features")
                with mc2:
                    render_metric_card("Output Dimension", "32 Dimensions", "Latent MLP Space")
                with mc3:
                    render_metric_card("Layers", "Linear(25,128,64,32)", "ReLU + Dropout(0.1)")
                with mc4:
                    render_metric_card("L2 Vector Norm", f"{np.linalg.norm(feat_clin):.2f}", "Representation Norm")

                fig_c, ax_c = plt.subplots(figsize=(8.5, 2.8), dpi=140)
                coords = np.arange(1, 33)
                ax_c.bar(coords, feat_clin, color="#10b981", edgecolor="#059669", width=0.6)
                ax_c.axhline(0, color="#64748b", linestyle=":", linewidth=0.8)
                ax_c.set_xlabel("Clinical Latent Coordinate Index (1 to 32)", fontweight="600")
                ax_c.set_ylabel("Activation", fontweight="600")
                ax_c.set_title("32-Dimensional Clinical Latent Vector", fontweight="bold")
                ax_c.set_xticks(coords[::2])
                fig_c.tight_layout()
                st.pyplot(fig_c)
                plt.close(fig_c)
        else:
            st.error("Cohort B clinical split files not found.")

