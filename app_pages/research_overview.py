"""Page 1: Research Overview & Multimodal Framework Architecture."""

import streamlit as st
from app_components.header import render_header, render_integrity_banner, render_tech_badge
from app_components.metrics_cards import render_metric_card


def render():
    render_header(
        title="Cardiotoxicity Risk Assessment Research Platform",
        subtitle="An Interpretable Multimodal Deep Learning Framework for Cancer Therapeutics-Related Cardiac Dysfunction (CTRCD)",
        category="Research Overview",
    )
    render_integrity_banner()

    # Core high-level research summary cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric_card("Clinical Cohort", "531 Patients", "Cohort A (Baseline Risk)")
    with col2:
        render_metric_card("Functional Cohort", "270 Records", "Cohort B (Velocity Curves)")
    with col3:
        render_metric_card("Doppler Echocardiograms", "270 Images", "TDI Spectral Tracings")
    with col4:
        render_metric_card("Software Test Suite", "227 / 228 Passed", "1 Skipped (CUDA/CPU)")

    st.markdown("---")

    # Section 1: Clinical Context & Objectives
    col_left, col_right = st.columns([1.2, 1.0])
    with col_left:
        st.subheader("Clinical Context & Problem Statement")
        st.markdown(
            """
            **Cancer Therapeutics-Related Cardiac Dysfunction (CTRCD)** is an adverse cardiovascular complication 
            arising from chemotherapy regimens in breast cancer patients. Anthracyclines (such as doxorubicin) 
            and targeted anti-HER2 therapies (such as trastuzumab) carry documented risks of myocardial strain, 
            ejection fraction reduction, and congestive heart failure.
            
            Early risk stratifications allow multidisciplinary cardio-oncology teams to:
            - Administer preventative cardioprotective medications (e.g., ACE inhibitors, beta-blockers).
            - Adjust chemotherapeutic dosages or timing before irreversible structural cardiomyopathy occurs.
            - Optimize longitudinal echocardiographic surveillance schedules.
            """
        )

    with col_right:
        st.subheader("Framework Design Principles")
        st.markdown(
            f"""
            - **Multimodal Integration:** Combining baseline tabular parameters with functional echocardiography.
            - **Asymmetric Encoders:** {render_tech_badge('EfficientNet-B0', '#3b82f6')} for visual Doppler velocity spectra and {render_tech_badge('3-Layer MLP', '#10b981')} for tabular risk markers.
            - **Interpretable Attention Gating:** {render_tech_badge('Additive Modality Attention', '#8b5cf6')} and coordinate-wise vector gating.
            - **Imbalance-Aware Learning:** {render_tech_badge('Inverse-Frequency Weighting', '#f59e0b')} addressing natural clinical skew (~10% CTRCD incidence).
            - **Ethical Data Governance:** Strict technical separation of unlinked open-access image files from supervised patient outcomes.
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # Section 2: End-to-End System Architecture
    st.subheader("End-to-End System Architecture")
    st.markdown(
        """
        The architecture processes high-dimensional cardiac Doppler imaging and structured clinical profiles 
        through dedicated feature encoders before fusing representations in an interpretable bottleneck:
        """
    )

    st.markdown(
        """
        ```
        ┌────────────────────────────────────────────────────────┐       ┌───────────────────────────────────────────────────────┐
        │                 TDI ECHOCARDIOGRAM STREAM              │       │                CLINICAL TABULAR STREAM                │
        │  Tissue Doppler Imaging Tracings (270 PNGs)            │       │  Baseline Patient Profiles (531 Records, 25 Features) │
        │              │                                         │       │              │                                        │
        │              ▼                                         │       │              ▼                                        │
        │  Spectral ROI Cropping + ImageNet Normalization        │       │  Median Imputation + Robust Scaling Pipeline          │
        │              │                                         │       │              │                                        │
        │              ▼                                         │       │              ▼                                        │
        │  EfficientNet-B0 Backbone (Classifier = Identity)      │       │  Clinical MLP Encoder (25 -> 128 -> 64 -> 32)         │
        │              │                                         │       │              │                                        │
        │              ▼                                         │       │              ▼                                        │
        │  Image Latent Embedding [B, 1280]                      │       │  Clinical Latent Embedding [B, 32]                    │
        └──────────────────────────────┬─────────────────────────┘       └──────────────────────────┬────────────────────────────┘
                                       │                                                            │
                                       └──────────────────────────┬─────────────────────────────────┘
                                                                  │
                                                                  ▼
                                       ┌────────────────────────────────────────────────────────────┐
                                       │              ATTENTION-GATED MULTIMODAL FUSION             │
                                       │  • Projections to shared 128D space: Linear(1280, 128) &   │
                                       │    Linear(32, 128)                                         │
                                       │  • Modality Additive Attention -> [B, 2] Normalized Weights│
                                       │  • Coordinate-Wise Vector Gate -> [B, 128] Sigmoid Weights │
                                       │  • Coordinate-Weighted Combination -> [B, 128] Fused Vector│
                                       └──────────────────────────┬─────────────────────────────────┘
                                                                  │
                                                                  ▼
                                       ┌────────────────────────────────────────────────────────────┐
                                       │                 CTRCD CLASSIFICATION HEAD                  │
                                       │  • Linear(128, 64) -> ReLU -> Dropout(0.1) -> Linear(64, 2)│
                                       │  • Outputs: Binary Logits [B, 2]                           │
                                       │    [P(CTRCD = 0: Low Risk), P(CTRCD = 1: High Risk)]       │
                                       └────────────────────────────────────────────────────────────┘
        ```
        """
    )

    st.markdown("---")

    # Section 3: Research Workflow Stages
    st.subheader("Research Workflow & Investigation Stages")

    stages = [
        {"Stage": "1. Dataset & Cohort Analysis", "Description": "Ingestion and validation of clinical records, discretized functional waveforms, and Doppler echocardiograms.", "Artifacts": "531 clinical rows, 270 waveform rows, 270 PNGs"},
        {"Stage": "2. Clinical Data Processing", "Description": "Deterministic imputation, robust scaling, schema enforcement, and exclusion of leakage columns.", "Artifacts": "clinical_features_scaled_full.csv (25 features)"},
        {"Stage": "3. Doppler Image Processing", "Description": "Extraction of Doppler spectral envelopes, bounding box cropping, and ImageNet standardization.", "Artifacts": "224x224 RGB Doppler tensors"},
        {"Stage": "4. Deep Feature Extraction", "Description": "Extraction of 1,280D visual features via EfficientNet-B0 and 32D clinical representations via MLP.", "Artifacts": "Fixed-dimensional continuous embeddings"},
        {"Stage": "5. Attention-Guided Fusion", "Description": "Modality-axis additive attention scoring and per-coordinate vector gating into a 128D shared latent space.", "Artifacts": "128D fused representation vector"},
        {"Stage": "6. CTRCD Risk Classification", "Description": "Two-class classification head mapping fused representations to calibrated cardiotoxicity probabilities.", "Artifacts": "Binary class logits & probabilities"},
        {"Stage": "7. Model Training & Class Imbalance", "Description": "Inverse-frequency loss weighting, AdamW optimization, and validation ROC-AUC early stopping.", "Artifacts": "Training loop & atomic checkpoint serialization"},
        {"Stage": "8. Model Evaluation & Diagnostics", "Description": "Overfitting pattern heuristics, multi-epoch loss divergence checks, and multi-metric validation schema.", "Artifacts": "Validation analysis diagnostics"},
        {"Stage": "9. Research Findings & Key Observations", "Description": "Evidence-supported clinical observations on class imbalance, small-sample variability, and data linkage.", "Artifacts": "Empirical audit & research implications"},
    ]

    st.dataframe(stages, use_container_width=True, hide_index=True)

