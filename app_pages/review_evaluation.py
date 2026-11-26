"""Page 4: Model Evaluation (Faculty Presentation Mode).

Honest, evidence-based performance evaluation of the Clinical-Only MLP baseline on
the independent test partition (Module 16).
"""

from __future__ import annotations

from pathlib import Path
import streamlit as st

from app_components.header import render_header
from app_components.metrics_cards import render_metric_card


def render():
    render_header(
        title="Model Performance & Baseline Evaluation",
        subtitle="Single-Pass Test Set Evaluation of the Trained Clinical-Only Baseline (Module 16)",
        category="Experimental Results",
    )

    # ─── Evaluation Partition & Decision Threshold ────────────────────────────────
    st.markdown(
        """
        <div style="background:#0f172a; border-left:4px solid #3b82f6; padding:12px 16px; border-radius:6px; margin-bottom:18px;">
            <div style="color:#f8fafc; font-size:0.92rem; line-height:1.5;">
                <b>Evaluation Protocol:</b> The <b>Clinical-Only MLP</b> was trained on the 70% training split (<i>N=371</i>) 
                using class weighting. The decision threshold (<b>τ = 0.490</b>) was tuned exclusively on the validation split. 
                The model was evaluated <b>exactly once</b> on the locked, independent test partition (<i>N=80</i>: 8 CTRCD+, 72 CTRCD−).
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ─── Metric Cards ─────────────────────────────────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_metric_card("Test Accuracy", "75.00%", "TN=58, TP=2 (60/80 correct)")
    with m2:
        render_metric_card("Sensitivity (Recall)", "25.00%", "2 of 8 cardiotoxic cases caught")
    with m3:
        render_metric_card("Specificity (TNR)", "80.56%", "58 of 72 non-toxic cases cleared")
    with m4:
        render_metric_card("Test ROC-AUC", "0.575", "95% CI: [0.363, 0.782]")

    m5, m6, m7, m8 = st.columns(4)
    with m5:
        render_metric_card("PR-AUC (Avg Precision)", "0.238", "Random baseline: 0.100 (10%)")
    with m6:
        render_metric_card("Balanced Accuracy", "52.78%", "(Sensitivity + Specificity) / 2")
    with m7:
        render_metric_card("F1-Score (Positive)", "0.167", "Harmonic mean of Prec & Recall")
    with m8:
        render_metric_card("Decision Threshold", "τ = 0.490", "Validation-selected (Youden's J)")

    st.markdown("<br>", unsafe_allow_html=True)

    # ─── Confusion Matrix and Curves ──────────────────────────────────────────────
    st.markdown("### Test Set Diagnostic Visualizations")

    fig_dir = Path("outputs/figures/evaluation")
    cm_path = fig_dir / "clinical_test_confusion_matrix.png"
    roc_path = fig_dir / "clinical_test_roc_curve.png"
    pr_path = fig_dir / "clinical_test_pr_curve.png"

    v1, v2, v3 = st.columns(3)

    with v1:
        st.markdown("#### 1. Confusion Matrix ($N=80$)")
        if cm_path.exists():
            st.image(str(cm_path), use_container_width=True)
        else:
            st.markdown(
                """
                | | Predicted Neg (0) | Predicted Pos (1) |
                |---|:---:|:---:|
                | **True Neg (0)** | **TN = 58** | FP = 14 |
                | **True Pos (1)** | FN = 6 | **TP = 2** |
                """
            )

    with v2:
        st.markdown("#### 2. ROC Curve (AUC = 0.575)")
        if roc_path.exists():
            st.image(str(roc_path), use_container_width=True)
        else:
            st.info("ROC Curve generated in outputs/figures/evaluation/")

    with v3:
        st.markdown("#### 3. PR Curve (AUC = 0.238)")
        if pr_path.exists():
            st.image(str(pr_path), use_container_width=True)
        else:
            st.info("PR Curve generated in outputs/figures/evaluation/")

    # ─── Honest Scientific Interpretation ─────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### Critical Scientific Assessment")

    st.warning(
        "📢 **Faculty Review Insight — Why Accuracy (75%) Alone is Misleading:**\n\n"
        "In imbalanced clinical cohorts (here, 10% cardiotoxicity prevalence), a naive majority-class model "
        "that blindly predicts 'negative' for every single patient would achieve **90.0% accuracy** while missing **100% of CTRCD cases** (0% sensitivity).\n\n"
        "Our trained Clinical-Only baseline achieves a balanced trade-off (80.56% specificity, 25.0% sensitivity). However, its **ROC-AUC of 0.575** "
        "demonstrates that pre-treatment tabular clinical variables alone possess limited discriminative capacity. "
        "This rigorously demonstrates why multimodal integration with cardiac imaging (Tissue Doppler waveforms) is essential for clinically actionable risk assessment.",
        icon="📢",
    )

    st.info(
        "🔬 **Ethical Benchmarking Notice:** "
        "We do not claim multimodal performance gains over this baseline because valid real-data multimodal training "
        "is paused pending verified hospital DICOM linkage (`ISSUE-01`). No unmapped image pairings have been evaluated.",
        icon="ℹ️",
    )
