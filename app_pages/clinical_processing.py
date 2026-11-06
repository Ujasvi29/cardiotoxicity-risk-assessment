"""Page 3: Clinical Data Processing & Leakage Prevention.

Inspection of the clinical preprocessing pipeline: deterministic imputation,
robust scaling, schema validation, and training-only transformation fitting.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from app_components.header import render_header, render_integrity_banner, render_tech_badge
from app_components.metrics_cards import render_metric_card
from src.data.preprocessing import (
    BINARY_COLS,
    CONTINUOUS_COLS,
    FEATURE_COLS,
    TARGET_COL,
    TIME_COL,
)


@st.cache_data
def load_clinical_processing_data():
    """Load raw, imputed, and scaled clinical data."""
    raw_path = Path("dataset/BC_cardiotox_clinical_variables.csv")
    imputed_path = Path("data/processed/clinical_features_imputed_full.csv")
    scaled_path = Path("data/processed/clinical_features_scaled_full.csv")
    targets_path = Path("data/processed/clinical_targets_full.csv")

    df_raw = pd.read_csv(raw_path, sep=";", decimal=",") if raw_path.exists() else None
    df_imp = pd.read_csv(imputed_path) if imputed_path.exists() else None
    df_scl = pd.read_csv(scaled_path) if scaled_path.exists() else None
    df_tar = pd.read_csv(targets_path) if targets_path.exists() else None

    return df_raw, df_imp, df_scl, df_tar


def render():
    render_header(
        title="Clinical Data Processing & Leakage Prevention",
        subtitle="Deterministic Imputation, Robust Scaling, and Partition-Isolated Transformation Fitting",
        category="Clinical Feature Engineering",
    )
    render_integrity_banner()

    df_raw, df_imp, df_scl, df_tar = load_clinical_processing_data()

    if df_raw is None or df_scl is None:
        st.error("Clinical dataset or preprocessed features could not be loaded.")
        return

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric_card("Predictor Features", f"{len(FEATURE_COLS)}", "10 Continuous, 15 Binary")
    with col2:
        render_metric_card("Excluded Columns", "2 Columns", "CTRCD (Label), time (Metadata)")
    with col3:
        render_metric_card("Continuous Scaling", "Robust Scaler", "Median & Interquartile Range")
    with col4:
        render_metric_card("Fit Scope", "Training-Only", "Zero Validation/Test Snooping")

    st.markdown("---")

    # Section 1: Preprocessing Pipeline Architecture
    st.subheader("1. Clinical Transformation Pipeline Architecture")
    st.markdown(
        """
        The clinical tabular pipeline enforces strict clinical and machine learning governance:
        1. **Feature Separation:** The outcome target (`CTRCD`) and follow-up duration (`time`) are strictly isolated to prevent data leakage.
        2. **Continuous Feature Imputation & Scaling:** Continuous parameters (e.g., LVEF, age, cardiac dimensions) are imputed using median values and normalized using **RobustScaler** ($z = (x - Q_{50}) / (Q_{75} - Q_{25})$) to mitigate extreme clinical outlier skew.
        3. **Binary Feature Imputation:** Comorbidities and chemotherapeutic regimens are verified to contain exclusively binary flags ($\\{0, 1\\}$) and imputed with most-frequent mode values.
        4. **Partition-Isolated Fitting:** All imputation medians and scaling parameters are **fit strictly on training folds** and subsequently applied to validation and test splits without refitting.
        """
    )

    st.markdown("---")

    # Section 2: Interactive Feature Comparator
    st.subheader("2. Interactive Raw vs Preprocessed Feature Comparator")
    st.markdown("Select a patient record to compare its raw clinical values against the imputed and scaled representation:")

    col_sel, col_stats = st.columns([1.5, 2.0])
    with col_sel:
        patient_idx = st.selectbox(
            "Select Patient Record Index (0 to 530):",
            options=list(range(len(df_raw))),
            index=0,
            format_func=lambda i: f"Patient Record #{i} (CTRCD = {int(df_raw.iloc[i]['CTRCD'])})",
        )
        raw_row = df_raw.iloc[patient_idx]
        scaled_row = df_scl.iloc[patient_idx]
        ctrcd_val = int(df_raw.iloc[patient_idx]["CTRCD"])
        outcome_str = "CTRCD Positive (1)" if ctrcd_val == 1 else "Event-Free (0)"

    with col_stats:
        c_a, c_b = st.columns(2)
        with c_a:
            render_metric_card("Patient Outcome", outcome_str, f"Follow-up: {raw_row['time']:.0f} days")
        with c_b:
            render_metric_card("LVEF Baseline", f"{raw_row['LVEF']:.1f}%", f"Scaled: {scaled_row['LVEF']:.3f}")

    # Side-by-side comparison table
    st.markdown("#### Feature Values: Raw vs Scaled Representation")
    comp_data = []
    for col in FEATURE_COLS:
        comp_data.append({
            "Feature Column": col,
            "Type": "Continuous" if col in CONTINUOUS_COLS else "Binary Flag",
            "Raw Value": f"{raw_row[col]:.2f}" if isinstance(raw_row[col], (int, float)) and not np.isnan(raw_row[col]) else str(raw_row[col]),
            "Processed (Scaled)": f"{scaled_row[col]:.4f}",
        })

    st.dataframe(pd.DataFrame(comp_data), use_container_width=True, hide_index=True)

    st.markdown("---")

    # Section 3: Feature Schema & Distribution Summary
    st.subheader("3. Feature Schema & Column Classifications")
    c_cont, c_bin = st.columns(2)
    with c_cont:
        st.markdown(
            f"""
            <div style="background-color: #1e293b; padding: 14px; border-radius: 8px; border-left: 4px solid #3b82f6;">
                <h5 style="color: #60a5fa; margin-top: 0;">Continuous Risk Variables ({len(CONTINUOUS_COLS)})</h5>
                <p style="color: #cbd5e1; font-size: 0.85rem; line-height: 1.6;">
                    {', '.join(CONTINUOUS_COLS)}
                </p>
                <small style="color: #94a3b8;">Imputation: Median • Scaling: RobustScaler (IQR)</small>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_bin:
        st.markdown(
            f"""
            <div style="background-color: #1e293b; padding: 14px; border-radius: 8px; border-left: 4px solid #10b981;">
                <h5 style="color: #34d399; margin-top: 0;">Binary Comorbidity & Treatment Flags ({len(BINARY_COLS)})</h5>
                <p style="color: #cbd5e1; font-size: 0.85rem; line-height: 1.6;">
                    {', '.join(BINARY_COLS)}
                </p>
                <small style="color: #94a3b8;">Imputation: Most Frequent Mode • Scaling: Pass-through (0/1)</small>
            </div>
            """,
            unsafe_allow_html=True,
        )

