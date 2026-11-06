"""Page 9: Model Evaluation & Diagnostic Heuristics.

Implementation of validation analysis, overfitting trend heuristics,
loss scale comparability, and multi-metric clinical evaluation.
"""

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from app_components.header import render_header, render_integrity_banner
from app_components.metrics_cards import render_metric_card
from app_components.visualizers import plot_confusion_matrix, plot_training_history
from src.evaluation.validation_analysis import analyze_training_history


def render():
    render_header(
        title="Model Evaluation & Diagnostic Heuristics",
        subtitle="Automated Overfitting Detection, Multi-Epoch Loss Divergence Analysis, and Clinical Decision Metrics",
        category="Model Evaluation & Diagnostics",
    )
    render_integrity_banner()

    st.markdown(
        """
        The evaluation layer provides principled diagnostic analysis of model training trajectories:
        1. **Overfitting Heuristics:** Detects whether recent training loss fell while validation loss rose and validation ROC-AUC failed to improve over a moving window.
        2. **Loss Scale Comparability:** Intelligently checks whether training used weighted loss and warns that weighted training loss cannot be numerically subtracted from unweighted validation loss.
        3. **Multi-Metric Clinical Decision Metrics:** Computes balanced accuracy, Brier score, ROC-AUC, PR-AUC, sensitivity, specificity, and positive/negative predictive values.
        """
    )

    tab1, tab2, tab3 = st.tabs([
        "Clinical-Only Baseline Evaluation (Real Test Set)",
        "Overfitting Trend Diagnostic Analyzer",
        "Clinical Performance Metrics Schema & Sandbox",
    ])

    # TAB 1: Real Baseline Evaluation & Benchmark
    with tab1:
        st.subheader("1. Clinical-Only MLP Baseline — Independent Test Evaluation")
        st.markdown(
            "Evaluation of the genuinely trained Clinical-Only MLP on the locked, untouched **Cohort A Test Split ($N=80$)**. "
            "Decision threshold was selected strictly on the **Validation Split** using Youden's $J$ statistic ($\tau = 0.490$)."
        )

        col_t1, col_t2, col_t3, col_t4 = st.columns(4)
        with col_t1:
            render_metric_card("Test ROC-AUC", "0.575", "95% CI: [0.370, 0.771]")
        with col_t2:
            render_metric_card("Test PR-AUC", "0.238", "Prevalence: 10.0% (Random)")
        with col_t3:
            render_metric_card("Sensitivity (Recall)", "25.0%", "2 / 8 CTRCD Cases Caught")
        with col_t4:
            render_metric_card("Specificity (TNR)", "80.6%", "58 / 72 Patients Cleared")

        st.markdown("---")
        st.markdown("#### Test-Set Visualizations & Multi-Model Benchmark")

        c_v1, c_v2 = st.columns(2)
        with c_v1:
            cm_path = "outputs/figures/evaluation/clinical_test_confusion_matrix.png"
            if Path(cm_path).exists():
                st.image(cm_path, caption="Confusion Matrix on Held-Out Test Set (N=80, Threshold = 0.490)", use_container_width=True)
            else:
                st.info("Confusion matrix image pending generation.")

            pr_path = "outputs/figures/evaluation/clinical_test_pr_curve.png"
            if Path(pr_path).exists():
                st.image(pr_path, caption="Precision-Recall Curve (PR-AUC = 0.238 vs 10% Baseline)", use_container_width=True)

        with c_v2:
            roc_path = "outputs/figures/evaluation/clinical_test_roc_curve.png"
            if Path(roc_path).exists():
                st.image(roc_path, caption="Receiver Operating Characteristic (ROC-AUC = 0.575)", use_container_width=True)

            ci_path = "outputs/figures/evaluation/test_metrics_confidence_intervals.png"
            if Path(ci_path).exists():
                st.image(ci_path, caption="Empirical 95% Bootstrap Confidence Intervals (B=1000 iterations)", use_container_width=True)

        st.markdown("---")
        st.markdown("#### Baseline Model Comparative Benchmark")
        comp_path = "outputs/figures/evaluation/model_baseline_comparison.png"
        if Path(comp_path).exists():
            st.image(comp_path, caption="Model Baseline Comparison (Clinical vs Blocked Baselines)", use_container_width=True)

        st.markdown(
            """
            | Model Architecture | Input Data Modality | Status | Test ROC-AUC | Test Sensitivity | Test Specificity |
            | :--- | :--- | :--- | :--- | :--- | :--- |
            | **Clinical-Only MLP** | 25 Baseline Clinical Features | **EVALUATED** | **0.575** | **0.250** (25.0%) | **0.806** (80.6%) |
            | **Image-Only EfficientNet-B0** | 270 TDI Doppler Images | **BLOCKED** | — | — | — |
            | **Multimodal Attention Fusion** | Paired Clinical + TDI Images | **BLOCKED** | — | — | — |

            *Scientific Note on Blocked Baselines:* The open-access dataset lacks an author linkage table mapping sequential image filenames (`image (1).png` .. `image (270).png`) to patient clinical rows (`ISSUE-01`). In accordance with research integrity standards, image-only and multimodal baselines are formally recorded as blocked rather than evaluated with fabricated pairings.
            """
        )

    # TAB 2: Overfitting Trend Simulator
    with tab2:
        st.subheader("1. Interactive Overfitting Heuristic Diagnostic")
        st.markdown(
            "Select an empirical training trajectory scenario below to test the automated diagnostic algorithm in `validation_analysis.py`:"
        )

        scenario = st.selectbox(
            "Select Training Trajectory Scenario:",
            options=[
                "Scenario A: Classic Overfitting Pattern (Train Loss Drops, Val Loss Escalates, AUC Drops)",
                "Scenario B: Stable Generalization (Both Losses Fall, ROC-AUC Rises)",
                "Scenario C: Plateau / Optimization Stall (Flat Loss Trends)",
                "Scenario D: Custom User-Defined History",
            ],
            index=0,
        )

        if "Scenario A" in scenario:
            train_loss = [1.20, 0.95, 0.72, 0.48, 0.32]
            val_loss = [1.15, 0.90, 0.88, 1.05, 1.28]
            val_auc = [0.62, 0.70, 0.72, 0.69, 0.64]
            val_acc = [0.65, 0.72, 0.74, 0.70, 0.66]
            class_weighted = False
        elif "Scenario B" in scenario:
            train_loss = [1.18, 0.92, 0.75, 0.60, 0.48]
            val_loss = [1.10, 0.89, 0.73, 0.62, 0.54]
            val_auc = [0.60, 0.68, 0.74, 0.80, 0.84]
            val_acc = [0.62, 0.70, 0.75, 0.81, 0.85]
            class_weighted = False
        elif "Scenario C" in scenario:
            train_loss = [0.95, 0.94, 0.94, 0.95, 0.94]
            val_loss = [0.96, 0.95, 0.95, 0.96, 0.95]
            val_auc = [0.52, 0.53, 0.52, 0.51, 0.52]
            val_acc = [0.55, 0.56, 0.55, 0.54, 0.55]
            class_weighted = False
        else:
            col_in1, col_in2 = st.columns(2)
            with col_in1:
                t_str = st.text_input("Train Loss Sequence (comma-separated):", "1.1, 0.8, 0.5, 0.3")
                v_str = st.text_input("Val Loss Sequence (comma-separated):", "1.0, 0.85, 0.95, 1.2")
            with col_in2:
                auc_str = st.text_input("Val ROC-AUC Sequence (comma-separated):", "0.6, 0.72, 0.70, 0.65")
                acc_str = st.text_input("Val Accuracy Sequence (comma-separated):", "0.6, 0.7, 0.68, 0.65")
            class_weighted = st.checkbox("Class Weighting Was Enabled in Training", value=False)
            try:
                train_loss = [float(x.strip()) for x in t_str.split(",")]
                val_loss = [float(x.strip()) for x in v_str.split(",")]
                val_auc = [float(x.strip()) for x in auc_str.split(",")]
                val_acc = [float(x.strip()) for x in acc_str.split(",")]
            except Exception as e:
                st.error(f"Input parsing error: {e}")
                return

        history_payload = {
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "validation_roc_auc": val_auc,
            "validation_accuracy": val_acc,
        }

        # Run validation_analysis.py algorithm
        analysis = analyze_training_history(
            history_payload,
            training_config={"class_weighting": class_weighted},
            best_epoch=int(np.argmax(val_auc)) + 1,
            selection_metric="validation_roc_auc",
            trend_window=3,
        )

        st.markdown("#### Trajectory Convergence Plots")
        fig_hist = plot_training_history(history_payload)
        st.pyplot(fig_hist)
        plt.close(fig_hist)

        st.markdown("#### Automated Diagnostic Findings")
        status_color = "#ef4444" if "overfitting" in analysis["status"] else "#10b981" if "no_clear" in analysis["status"] else "#f59e0b"

        c1, c2, c3 = st.columns([1.5, 1.0, 1.0])
        with c1:
            render_metric_card("Diagnostic Status", analysis["status"].upper(), "Trend Window: 3 epochs")
        with c2:
            render_metric_card("Optimal Epoch", f"Epoch {analysis['best_epoch']}", "Best Val ROC-AUC")
        with c3:
            gap_info = analysis["training_validation_loss_gap"]
            gap_val = f"{gap_info.get('final', 0):.4f}" if gap_info.get("final") is not None else "N/A"
            render_metric_card("Final Loss Gap", gap_val, gap_info.get("status", ""))

        st.markdown(
            f"""
            <div style="background-color: #1e293b; border-left: 5px solid {status_color}; 
                        padding: 14px 18px; border-radius: 8px; margin: 16px 0;">
                <strong style="color: #f8fafc; font-size: 1.0rem;">Diagnostic Assessment:</strong>
                <p style="color: #cbd5e1; font-size: 0.92rem; margin: 6px 0 0 0; line-height: 1.5;">
                    {analysis["assessment"]}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if analysis["warnings"]:
            for w in analysis["warnings"]:
                st.warning(f"Diagnostic Warning: {w}")

        if analysis["recommendations"]:
            st.markdown("**Actionable Recommendations:**")
            for r in analysis["recommendations"]:
                st.markdown(f"- {r}")

    # TAB 2: Confusion Matrix & Clinical Performance Metrics
    with tab2:
        st.subheader("2. Clinical Decision & Discrimination Metrics Schema")
        st.markdown(
            "In oncological cardiology, accuracy is secondary to **Sensitivity** (catching CTRCD cases) and **Specificity** (avoiding false alarms). "
            "Below is the complete multi-metric evaluation schema implemented in the project:"
        )

        col_m_left, col_m_right = st.columns([1.2, 1.5])
        with col_m_left:
            st.markdown("#### Clinical Confusion Matrix (Illustrative Balanced Cutoff)")
            tn = st.number_input("True Negatives (TN):", min_value=0, max_value=200, value=72)
            fp = st.number_input("False Positives (FP):", min_value=0, max_value=200, value=6)
            fn = st.number_input("False Negatives (FN - Missed CTRCD):", min_value=0, max_value=200, value=1)
            tp = st.number_input("True Positives (TP - Caught CTRCD):", min_value=0, max_value=200, value=7)

            fig_cm = plot_confusion_matrix([[tn, fp], [fn, tp]])
            st.pyplot(fig_cm)
            plt.close(fig_cm)

        with col_m_right:
            st.markdown("#### Derived Diagnostic Performance Metrics")
            tot = tn + fp + fn + tp or 1
            sens = tp / (tp + fn) if (tp + fn) else 0.0
            spec = tn / (tn + fp) if (tn + fp) else 0.0
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            npv = tn / (tn + fn) if (tn + fn) else 0.0
            f1 = 2 * prec * sens / (prec + sens) if (prec + sens) else 0.0
            acc = (tp + tn) / tot

            m1, m2 = st.columns(2)
            with m1:
                render_metric_card("Sensitivity (Recall)", f"{sens:.1%}", "TP / (TP + FN) - True CTRCD Caught")
                render_metric_card("Precision (PPV)", f"{prec:.1%}", "TP / (TP + FP) - True Positive Rate")
                render_metric_card("Balanced Accuracy", f"{((sens + spec)/2):.1%}", "Mean of Sens & Spec")
            with m2:
                render_metric_card("Specificity", f"{spec:.1%}", "TN / (TN + FP) - Healthy Patients Spared")
                render_metric_card("Neg. Predictive Val", f"{npv:.1%}", "TN / (TN + FN) - Confidence in Negative")
                render_metric_card("F1-Score (Class 1)", f"{f1:.3f}", "Harmonic Mean of Prec & Recall")

            st.caption(
                "Clinical Note: In oncological cardiology, Sensitivity >= 80% is prioritized "
                "to minimize missed CTRCD events (False Negatives), preventing premature chemotherapy discontinuation."
            )

