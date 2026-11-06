"""Streamlit page: Understanding Clinical Predictions (SHAP explainability).

Presents Module 18 SHAP outputs through four interactive tabs:
  A. Global Feature Importance
  B. Individual Record Explorer
  C. Numerical SHAP Inspector
  D. How to Interpret SHAP
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_EXPL_DIR = _PROJECT_ROOT / "outputs" / "explainability"
_FIG_DIR  = _PROJECT_ROOT / "outputs" / "figures" / "explainability"
_DOCS_DIR = _PROJECT_ROOT / "docs"

MODULE16_THRESHOLD = 0.490


def _load_csv(path: Path, label: str) -> pd.DataFrame | None:
    """Load a CSV file gracefully, returning None if missing."""
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception as exc:
        st.error(f"Error loading {label}: {exc}")
        return None


def _not_ready_banner():
    st.info(
        "⚙️ **SHAP outputs have not been generated yet.**\n\n"
        "Run the SHAP engine first:\n\n"
        "```powershell\n"
        '$env:MPLCONFIGDIR = "$env:TEMP"\n'
        ".venv\\Scripts\\python.exe -m src.evaluation.shap_runner\n"
        "```",
        icon="ℹ️",
    )


def _style_shap_df(df: pd.DataFrame) -> pd.io.formats.style.Styler:
    """Apply green/red background to SHAP value and direction columns."""
    def color_direction(val):
        if isinstance(val, str):
            if val == "positive":
                return "background-color: #d4edda; color: #155724;"
            elif val == "negative":
                return "background-color: #f8d7da; color: #721c24;"
        return ""

    def color_shap(val):
        try:
            v = float(val)
            if v > 0:
                return "background-color: #d4edda; color: #155724;"
            elif v < 0:
                return "background-color: #f8d7da; color: #721c24;"
        except (TypeError, ValueError):
            pass
        return ""

    styler = df.style
    map_fn = getattr(styler, "map", getattr(styler, "applymap", None))
    if map_fn is not None:
        if "contribution_direction" in df.columns:
            styler = map_fn(color_direction, subset=["contribution_direction"])
        if "shap_value" in df.columns:
            styler = map_fn(color_shap, subset=["shap_value"])
    return styler


# ─── Tab A ────────────────────────────────────────────────────────────────────

def _tab_global_importance():
    st.markdown("### Global Feature Importance")
    st.markdown(
        "Each feature's **mean absolute SHAP value** across all 80 explained test records. "
        "Higher = stronger average contribution to the model's predictions. "
        "This does **not** measure clinical causal importance."
    )

    global_df = _load_csv(_EXPL_DIR / "global_feature_importance.csv", "global importance")
    if global_df is None:
        _not_ready_banner()
        return

    # Metrics row
    c1, c2, c3 = st.columns(3)
    c1.metric("Features Explained", "25")
    c2.metric("Records Explained", "80")
    c3.metric("Explainer", "KernelSHAP")

    st.markdown("---")

    # Sortable dataframe
    sort_col = st.selectbox(
        "Sort by", ["mean_abs_shap", "mean_shap", "std_shap", "rank", "feature_name"],
        index=0,
    )
    ascending = st.checkbox("Ascending", value=False)
    display_df = global_df.sort_values(sort_col, ascending=ascending).reset_index(drop=True)
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # Figures
    fig_importance = _FIG_DIR / "shap_global_importance.png"
    if fig_importance.exists():
        st.image(str(fig_importance), caption="Global Feature Importance — Mean |SHAP|", use_container_width=True)
    else:
        st.warning("Global importance figure not found. Run the SHAP engine to generate it.")

    fig_summary = _FIG_DIR / "shap_summary.png"
    if fig_summary.exists():
        st.image(str(fig_summary), caption="SHAP Summary Beeswarm Plot", use_container_width=True)
    else:
        st.warning("Summary figure not found. Run the SHAP engine to generate it.")

    st.info(
        "**Reading this chart:** Features at the top have the strongest average influence "
        "on predictions. The colour indicates the typical direction: red features generally "
        "increase the predicted CTRCD probability; blue features generally decrease it.",
        icon="ℹ️",
    )


# ─── Tab B ────────────────────────────────────────────────────────────────────

def _tab_individual_explorer():
    st.markdown("### Individual Record Explorer")
    st.markdown(
        "Select a test record to inspect its prediction and feature-level SHAP contributions."
    )

    indiv_df = _load_csv(_EXPL_DIR / "individual_explanations.csv", "individual explanations")
    shap_df  = _load_csv(_EXPL_DIR / "shap_values.csv", "SHAP values")

    if indiv_df is None or shap_df is None:
        _not_ready_banner()
        return

    record_ids = sorted(indiv_df["record_index"].unique().tolist())
    selected = st.selectbox("Select test record", record_ids, index=0)

    row = indiv_df[indiv_df["record_index"] == selected].iloc[0]

    # Prediction summary
    pred_prob = float(row["predicted_probability"])
    true_lbl  = int(row["true_label"])
    pred_cls  = "CTRCD Positive 🔴" if pred_prob >= MODULE16_THRESHOLD else "CTRCD Negative 🟢"
    true_cls  = "CTRCD Positive 🔴" if true_lbl == 1 else "CTRCD Negative 🟢"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("True Label", true_cls)
    c2.metric("Predicted Probability", f"{pred_prob:.4f}")
    c3.metric("Predicted Class", pred_cls)
    c4.metric("Base Value", f"{float(row['base_value']):.4f}")

    st.caption(f"Classification threshold: τ = {MODULE16_THRESHOLD} (Module 16, validation-selected)")

    # Additivity check
    err = float(row.get("additivity_error", 0))
    if err < 1e-3:
        st.success(f"✅ Additivity check: base + Σ(SHAP) = {float(row['base_value']) + float(shap_df[shap_df['record_index'] == selected]['shap_value'].sum()):.4f} vs predicted {pred_prob:.4f} (error={err:.6f})")
    else:
        st.warning(f"⚠️ Additivity check: error={err:.6f} (> tolerance 0.001)")

    # Feature SHAP table for this record
    record_shap = shap_df[shap_df["record_index"] == selected].copy()
    record_shap = record_shap.sort_values("absolute_shap_value", ascending=False).reset_index(drop=True)
    display_cols = [
        "feature_name", "original_feature_value", "model_input_value",
        "shap_value", "absolute_shap_value", "contribution_direction",
    ]
    st.markdown("#### Feature-Level SHAP Contributions")
    st.dataframe(
        _style_shap_df(record_shap[display_cols]),
        use_container_width=True,
        hide_index=True,
    )

    # Waterfall image
    waterfall_fig = _FIG_DIR / "shap_individual_waterfall.png"
    if waterfall_fig.exists():
        st.image(str(waterfall_fig), caption=f"SHAP Waterfall — Record {selected}", use_container_width=True)

    # Download button
    csv_bytes = record_shap[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"⬇️ Download Record {selected} Explanation (CSV)",
        data=csv_bytes,
        file_name=f"shap_record_{selected}.csv",
        mime="text/csv",
    )


# ─── Tab C ────────────────────────────────────────────────────────────────────

def _tab_numerical_inspector():
    st.markdown("### Numerical SHAP Inspector")
    st.markdown(
        "Full searchable, sortable table of all SHAP values. "
        "Filter by feature or sort by SHAP magnitude."
    )

    shap_df = _load_csv(_EXPL_DIR / "shap_values.csv", "SHAP values")
    if shap_df is None:
        _not_ready_banner()
        return

    # Additivity status
    global_df = _load_csv(_EXPL_DIR / "global_feature_importance.csv", "global importance")

    col1, col2 = st.columns([2, 1])
    with col1:
        # Feature filter
        all_features = sorted(shap_df["feature_name"].unique().tolist())
        selected_features = st.multiselect(
            "Filter by feature (leave empty for all)", all_features, default=[]
        )
    with col2:
        sort_by = st.selectbox(
            "Sort by", ["absolute_shap_value", "shap_value", "record_index"], index=0
        )
        asc = st.checkbox("Ascending order", value=False)

    filtered = shap_df.copy()
    if selected_features:
        filtered = filtered[filtered["feature_name"].isin(selected_features)]

    filtered = filtered.sort_values(sort_by, ascending=asc).reset_index(drop=True)

    display_cols = [
        "record_index", "feature_name", "original_feature_value", "model_input_value",
        "shap_value", "absolute_shap_value", "contribution_direction",
        "predicted_probability", "true_label",
    ]
    st.dataframe(
        _style_shap_df(filtered[display_cols]),
        use_container_width=True,
        hide_index=True,
        height=450,
    )

    st.caption(f"Showing {len(filtered)} of {len(shap_df)} rows")

    # Download full CSV
    full_csv = shap_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Full SHAP Values CSV",
        data=full_csv,
        file_name="shap_values_full.csv",
        mime="text/csv",
    )


# ─── Tab D ────────────────────────────────────────────────────────────────────

def _tab_interpretation_guide():
    st.markdown("### How to Interpret SHAP Values")

    st.info(
        "**What is SHAP?**  "
        "SHAP (SHapley Additive exPlanations) assigns each clinical feature a contribution score "
        "for each individual prediction. It answers: *'Which features pushed this patient's "
        "prediction up or down from the baseline?'*",
        icon="ℹ️",
    )

    st.markdown("#### The Additive Property")
    st.latex(r"\text{base\_value} + \sum_{i=1}^{25} \phi_i = \hat{p}(\text{CTRCD})")
    st.markdown(
        "Where $\\phi_i$ is the SHAP value for feature $i$ and $\\hat{p}$ is the "
        "predicted CTRCD positive probability."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            <div style="background:#d4edda;padding:12px;border-radius:6px;border-left:4px solid #28a745">
            <b>🟢 Positive SHAP Value</b><br>
            This feature <b>increased</b> the predicted CTRCD probability relative to the baseline.<br>
            <i>Example: SHAP(LVEF) = +0.08 → LVEF value pushed prediction 8pp higher</i>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div style="background:#f8d7da;padding:12px;border-radius:6px;border-left:4px solid #dc3545">
            <b>🔴 Negative SHAP Value</b><br>
            This feature <b>decreased</b> the predicted CTRCD probability relative to the baseline.<br>
            <i>Example: SHAP(age) = −0.03 → age value pushed prediction 3pp lower</i>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    st.markdown(
        """
        **Absolute SHAP value** = size of contribution regardless of direction.  
        Larger absolute SHAP = stronger influence on that specific prediction.

        **Global importance** = average absolute SHAP across all 80 test records.  
        It tells you which features the model relied on most on average.
        """
    )

    st.warning(
        "⚠️ **SHAP values do not establish causality.**  "
        "A feature with a large SHAP contribution does not *cause* CTRCD — "
        "it describes how the model uses that feature to form predictions based on "
        "patterns in its training data.",
        icon="⚠️",
    )

    # Link to full guide
    st.markdown("---")
    st.markdown(
        "📄 **Full step-by-step guide:**  "
        "`docs/module18_how_to_read_shap.md`  \n"
        "Includes worked numerical examples, verification formulas, and CSV navigation tips."
    )

    # Show guide inline if file exists
    guide_path = _DOCS_DIR / "module18_how_to_read_shap.md"
    if guide_path.exists():
        with st.expander("View full SHAP interpretation guide"):
            st.markdown(guide_path.read_text(encoding="utf-8"))


# ─── Main render ──────────────────────────────────────────────────────────────

def render():
    st.markdown("## Understanding Clinical Predictions")
    st.markdown(
        "This page presents **SHAP-based explanations** of the Clinical-Only MLP predictions. "
        "SHAP values quantify how each of the 25 clinical features contributed to the "
        "predicted CTRCD probability for each patient."
    )
    st.caption(
        "Model: Clinical-Only MLP (Module 16) | Checkpoint: outputs/checkpoints/clinical_only_mlp.pt | "
        f"Threshold: τ={MODULE16_THRESHOLD} | Explainer: KernelSHAP (k-means background, 50 centroids)"
    )

    st.markdown("---")

    tab_a, tab_b, tab_c, tab_d = st.tabs([
        "🏆 Global Feature Importance",
        "🔍 Individual Record Explorer",
        "🔢 Numerical SHAP Inspector",
        "📖 How to Interpret",
    ])

    with tab_a:
        _tab_global_importance()
    with tab_b:
        _tab_individual_explorer()
    with tab_c:
        _tab_numerical_inspector()
    with tab_d:
        _tab_interpretation_guide()

