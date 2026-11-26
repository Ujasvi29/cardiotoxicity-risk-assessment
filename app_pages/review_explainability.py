"""Page 5: Explainable AI (Faculty Presentation Mode).

Clear, accessible presentation of SHAP-based feature attributions for the Clinical-Only
MLP baseline model (Module 18).
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import streamlit as st

from app_components.header import render_header
from app_components.metrics_cards import render_metric_card


def render():
    render_header(
        title="Explainable AI & Feature Attributions",
        subtitle="Game-Theoretic SHAP Analysis of the Trained Cardiotoxicity Model (Module 18)",
        category="Model Interpretability",
    )

    # ─── High-Level Summary Cards ─────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("SHAP Explainer", "KernelSHAP", "Model-Agnostic Probability Space")
    with c2:
        render_metric_card("Background Dataset", "50 Centroids", "k-means from 371 Train Records")
    with c3:
        render_metric_card("Explained Patients", "80 Records", "Complete Independent Test Set")
    with c4:
        render_metric_card("Additivity Check", "Error = 0.000", "Base + Σ(SHAP) = P(CTRCD)")

    # ─── Simple Explanatory Banner ────────────────────────────────────────────────
    st.markdown(
        """
        <div style="background:#0f172a; border-left:4px solid #8b5cf6; padding:12px 16px; border-radius:6px; margin: 14px 0 18px 0;">
            <div style="color:#f8fafc; font-size:0.92rem; line-height:1.55;">
                <b>How to Read SHAP Attributions:</b> Every prediction begins at the baseline probability (<b>Base Value = 47.91%</b>). 
                <span style="color:#ef4444; font-weight:600;">Positive SHAP values (Red)</span> push the predicted risk <b>higher</b>, 
                while <span style="color:#3b82f6; font-weight:600;">Negative SHAP values (Blue)</span> push the predicted risk <b>lower</b>. 
                The sum of all feature contributions exactly reconstructs the model's final risk probability.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ─── Top 5 Features Table & Global Importance Plot ────────────────────────────
    col_table, col_fig = st.columns([1.0, 1.3])

    with col_table:
        st.markdown("#### Top 5 Clinical Features by Global Impact")
        st.markdown(
            r"""
            | Rank | Feature | Mean |SHAP| | Primary Direction | Clinical Context |
            |:---:|:---|:---:|:---:|:---|
            | **1** | `heart_rate` | **0.008268** | 🔴 ↑ Risk | Resting tachycardia / chronotropic strain |
            | **2** | `PWT` | **0.007396** | 🔵 ↓ Risk | Posterior wall thickness (remodeling) |
            | **3** | `LVSd` | **0.007072** | 🔵 ↓ Risk | Left ventricular systolic diameter |
            | **4** | `HTA` | **0.003212** | 🔵 ↓ Risk | Baseline hypertension history |
            | **5** | `LVEF` | **0.002755** | 🔵 ↓ Risk | Left ventricular ejection fraction |
            """
        )
        st.caption("Mean |SHAP| measures average contribution magnitude across all 80 evaluation subjects.")

    with col_fig:
        st.markdown("#### Global Importance Summary")
        fig_global = Path("outputs/figures/explainability/shap_global_importance.png")
        if fig_global.exists():
            st.image(str(fig_global), use_container_width=True)
        else:
            st.info("Global importance figure available in outputs/figures/explainability/")

    st.markdown("<br>", unsafe_allow_html=True)

    # ─── Individual Patient Waterfall Explanation ─────────────────────────────────
    st.markdown("### Patient-Level Prediction Attribution (Test Record 0)")
    st.markdown(
        "Demonstration of local interpretability for a single test subject "
        "(True Label: **CTRCD Negative**, Predicted Risk: **45.65%**, Below Threshold **τ = 0.490**):"
    )

    fig_waterfall = Path("outputs/figures/explainability/shap_individual_waterfall.png")
    if fig_waterfall.exists():
        st.image(str(fig_waterfall), use_container_width=True)
    else:
        st.info("Individual waterfall figure available in outputs/figures/explainability/")

    # ─── Causality Disclaimer ─────────────────────────────────────────────────────
    st.warning(
        "⚠️ **Clinical Causality Disclaimer:** "
        "SHAP attributions describe the mathematical contribution of features within the trained model's decision function. "
        "They reflect statistical associations present in the training cohort and **do not establish biological causation or etiology**.",
        icon="⚠️",
    )

    # ─── Optional Advanced Section (Collapsed) ────────────────────────────────────
    with st.expander("🔬 Optional: Explore Numerical SHAP Values & CSV Download"):
        shap_csv_path = Path("outputs/explainability/shap_values.csv")
        if shap_csv_path.exists():
            df_shap = pd.read_csv(shap_csv_path)
            st.markdown(f"**Total Attributions:** {len(df_shap)} values (80 patients × 25 features)")
            feat_filter = st.selectbox(
                "Filter by feature",
                ["All Features"] + sorted(df_shap["feature_name"].unique().tolist()),
            )
            df_display = df_shap if feat_filter == "All Features" else df_shap[df_shap["feature_name"] == feat_filter]
            st.dataframe(
                df_display[["record_index", "feature_name", "original_feature_value", "shap_value", "contribution_direction"]].head(15),
                use_container_width=True,
                hide_index=True,
            )
            csv_bytes = df_shap.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download Full SHAP Values Dataset (CSV)",
                data=csv_bytes,
                file_name="shap_values_full.csv",
                mime="text/csv",
            )
        else:
            st.info("SHAP numerical values saved in outputs/explainability/")
