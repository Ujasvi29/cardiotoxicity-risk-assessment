"""Main Streamlit Application Entry Point.

An Interpretable Multimodal Framework for Cardiotoxicity Risk Assessment.
Interactive research demonstration dashboard.
"""

import os
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Silence matplotlib permission warning in restricted environments
os.environ.setdefault("MPLCONFIGDIR", os.environ.get("TEMP", "/tmp"))

import streamlit as st
import torch

from app_pages import (
    research_overview,
    dataset_cohort_analysis,
    clinical_processing,
    image_processing,
    deep_feature_extraction,
    multimodal_fusion,
    risk_classification,
    training_pipeline,
    model_evaluation,
    missing_modality,
    shap_explainability,
    research_findings,
    project_status,
    review_overview,
    review_dataset,
    review_methodology,
    review_evaluation,
    review_explainability,
    review_status,
)

# ─── Page configuration ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="Cardiotoxicity AI — Multimodal CTRCD Assessment",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Global CSS ──────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
        /* Base layout */
        .main .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1280px;
        }
        h1, h2, h3, h4 {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            color: #f8fafc;
        }

        /* Sidebar */
        [data-testid="stSidebar"] {
            background-color: #0f172a;
            border-right: 1px solid #1e293b;
        }
        [data-testid="stSidebar"] .stRadio label {
            color: #cbd5e1 !important;
            font-size: 0.9rem;
            padding: 4px 0;
        }
        [data-testid="stSidebar"] .stRadio label:hover {
            color: #f8fafc !important;
        }

        /* Metric cards */
        [data-testid="metric-container"] {
            background-color: #1e293b;
            border: 1px solid #334155;
            border-radius: 8px;
            padding: 12px 16px;
        }
        [data-testid="metric-container"] label {
            color: #94a3b8 !important;
            font-size: 0.8rem !important;
        }
        [data-testid="metric-container"] [data-testid="stMetricValue"] {
            color: #f8fafc !important;
            font-size: 1.6rem !important;
            font-weight: 700 !important;
        }

        /* Data tables */
        .stDataFrame {
            border: 1px solid #334155;
            border-radius: 6px;
        }

        /* Divider */
        hr {
            border-color: #1e293b;
        }

        /* Tab styling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 4px;
            background-color: #0f172a;
            border-bottom: 1px solid #1e293b;
        }
        .stTabs [data-baseweb="tab"] {
            color: #94a3b8;
            border-radius: 6px 6px 0 0;
            padding: 6px 16px;
        }
        .stTabs [aria-selected="true"] {
            background-color: #1e293b;
            color: #f8fafc !important;
        }

        /* Code blocks */
        .stCodeBlock {
            background-color: #1e293b !important;
        }

        /* Expander */
        .streamlit-expanderHeader {
            background-color: #1e293b !important;
            border-radius: 6px !important;
            color: #cbd5e1 !important;
        }

        /* Scrollbar */
        ::-webkit-scrollbar { width: 6px; height: 6px; }
        ::-webkit-scrollbar-track { background: #0f172a; }
        ::-webkit-scrollbar-thumb { background: #334155; border-radius: 3px; }
        ::-webkit-scrollbar-thumb:hover { background: #475569; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─── Navigation maps ──────────────────────────────────────────────────────────
# 1. Primary Faculty Review Mode (6 clean, high-impact presentation sections)
REVIEW_PAGES = {
    "Research Overview": review_overview.render,
    "Dataset Overview": review_dataset.render,
    "Proposed Methodology": review_methodology.render,
    "Model Evaluation": review_evaluation.render,
    "Explainable AI": review_explainability.render,
    "Research Status & Future Scope": review_status.render,
}

# 2. Advanced Technical Mode (All 13 modular system stages for deep technical inspection)
TECHNICAL_PAGES = {
    "Research Overview (Full)": research_overview.render,
    "Dataset & Cohort Analysis": dataset_cohort_analysis.render,
    "Clinical Data Processing": clinical_processing.render,
    "Doppler Image Processing": image_processing.render,
    "Deep Learning Feature Extraction": deep_feature_extraction.render,
    "Attention-Guided Multimodal Fusion": multimodal_fusion.render,
    "CTRCD Risk Classification": risk_classification.render,
    "Model Training & Class Imbalance": training_pipeline.render,
    "Model Evaluation & Diagnostics": model_evaluation.render,
    "Missing-Modality Robustness": missing_modality.render,
    "Understanding Clinical Predictions": shap_explainability.render,
    "Research Findings & Key Observations": research_findings.render,
    "Project Completion Status": project_status.render,
}

# Default page map exposed to module namespace for backward compatibility and test stability
PAGES = REVIEW_PAGES

# Group labels for sidebar visual separation (Technical mode)
SECTION_BREAKS = {
    "Deep Learning Feature Extraction": "─── Deep Learning Pipeline ───",
    "Research Findings & Key Observations": "─── Findings & Status ───",
}

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        """
        <div style="padding: 12px 0 8px 0;">
            <span style="font-size: 1.5rem;">🫀</span>
            <span style="font-size: 1.05rem; font-weight: 700; color: #f8fafc;
                         margin-left: 6px;">Cardiotoxicity AI</span>
            <div style="font-size: 0.72rem; color: #64748b; margin-top: 2px;">
                Multimodal CTRCD Risk Assessment
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    # Presentation Mode Switcher
    st.markdown(
        '<div style="font-size:0.7rem;color:#475569;font-weight:600;letter-spacing:0.06em;'
        'text-transform:uppercase;margin-bottom:6px;">Dashboard Mode</div>',
        unsafe_allow_html=True,
    )
    mode = st.radio(
        "Dashboard Mode",
        options=["🎓 Faculty Review (6 Sections)", "🔬 Technical Modules (All 13)"],
        index=0,
        label_visibility="collapsed",
    )
    
    current_pages = REVIEW_PAGES if "Faculty Review" in mode else TECHNICAL_PAGES
    PAGES = current_pages

    st.divider()

    # System health info
    cuda_ok = torch.cuda.is_available()
    pt_version = torch.__version__
    st.markdown(
        f"""
        <div style="font-size: 0.75rem; color: #64748b; margin-bottom: 8px;">
            PyTorch {pt_version}<br>
            {'🟢 CUDA available' if cuda_ok else '🟡 CPU-only mode'}
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    # Navigation
    st.markdown(
        '<div style="font-size:0.7rem;color:#475569;font-weight:600;letter-spacing:0.06em;'
        'text-transform:uppercase;margin-bottom:6px;">Navigation</div>',
        unsafe_allow_html=True,
    )

    selected = st.radio(
        "Go to",
        list(current_pages.keys()),
        index=0,
        label_visibility="collapsed",
    )

    st.divider()

    # Session cache controls
    st.markdown(
        '<div style="font-size:0.7rem;color:#475569;font-weight:600;letter-spacing:0.06em;'
        'text-transform:uppercase;margin-bottom:6px;">Session</div>',
        unsafe_allow_html=True,
    )

    session_keys = [
        "cached_img_feat", "cached_img_name", "cached_weights_status",
        "cached_clin_feat", "cached_clin_idx",
        "cached_fused_rep", "cached_attn_w", "cached_gate_v",
        "cached_logits", "cached_probs", "cached_class_pred",
        "cached_train_res",
    ]

    active_keys = [k for k in session_keys if k in st.session_state]
    if active_keys:
        st.markdown(
            f'<div style="font-size:0.75rem;color:#94a3b8;margin-bottom:6px;">'
            f'{len(active_keys)} cached result(s)</div>',
            unsafe_allow_html=True,
        )
        if st.button("🗑️ Clear Session Cache", use_container_width=True):
            for k in session_keys:
                st.session_state.pop(k, None)
            st.rerun()
    else:
        st.markdown(
            '<div style="font-size:0.75rem;color:#475569;">No cached results</div>',
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown(
        '<div style="font-size:0.68rem;color:#334155;text-align:center;">'
        'University Major Project — 2025<br>'
        'Python 3.12 · PyTorch 2.15 · Streamlit'
        '</div>',
        unsafe_allow_html=True,
    )

# ─── Render selected page ─────────────────────────────────────────────────────
try:
    render_fn = PAGES[selected]
    render_fn()
except Exception as exc:  # noqa: BLE001
    st.error(f"**Page error:** {exc}")
    st.markdown(
        "Please report this error. The other pages remain fully functional.",
    )
    with st.expander("Full traceback"):
        import traceback
        st.code(traceback.format_exc(), language="python")
