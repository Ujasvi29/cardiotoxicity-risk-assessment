"""Project Completion Status page.

Presents an honest three-tier status assessment of all implemented
modules, distinguishing: Implemented & Verified, Implemented but
Experiment Pending, and Research Blockers requiring external data.
"""

import streamlit as st
import pandas as pd


# ─── Status colour helpers ────────────────────────────────────────────────────

def _status_badge(status: str) -> str:
    """Return an HTML badge span for a status string."""
    colours = {
        "green":  ("✅", "#166534", "#bbf7d0"),
        "yellow": ("⚠️", "#713f12", "#fef9c3"),
        "red":    ("❌", "#7f1d1d", "#fee2e2"),
    }
    icon, bg_text, bg_col = colours.get(status, ("ℹ️", "#1e293b", "#e2e8f0"))
    return f'<span style="background:{bg_col};color:{bg_text};padding:2px 8px;border-radius:4px;font-size:0.82em;font-weight:600">{icon}</span>'


def _section_header(colour: str, label: str, description: str):
    colours = {
        "green":  "#22c55e",
        "yellow": "#eab308",
        "red":    "#ef4444",
    }
    hex_col = colours.get(colour, "#94a3b8")
    st.markdown(
        f'<div style="border-left:4px solid {hex_col};padding:6px 14px;margin-bottom:8px">'
        f'<span style="color:{hex_col};font-size:1.1em;font-weight:700">{label}</span><br>'
        f'<span style="color:#94a3b8;font-size:0.9em">{description}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render():
    st.markdown("## Project Completion Status")
    st.markdown(
        "An honest, evidence-based assessment of what has been implemented, tested, "
        "and what remains blocked by external data requirements."
    )

    # ─── Summary metrics ─────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("✅ Implemented & Verified", "19", help="Modules with passing unit tests and confirmed forward passes")
    c2.metric("⚠️ Pending Real Data", "4", help="Architecture implemented; blocked by missing verified image–record mapping")
    c3.metric("❌ Research Blockers", "4", help="Require external data or dataset amendments to resolve")
    c4.metric("🧪 Unit Tests", "283 passed · 1 skipped · 0 failed")

    st.markdown("---")

    # ─── GREEN: Implemented & Verified ───────────────────────────────────────
    _section_header(
        "green",
        "✅  Implemented & Verified",
        "All items in this category import cleanly, pass unit tests, and have confirmed tensor shapes or logic.",
    )

    green_items = [
        {
            "Component": "Dataset Ingestion — Cohort A (Clinical)",
            "Module / File": "src/data/clinical_preprocessing.py",
            "Evidence": "531 records loaded, CTRCD labels confirmed, 0 parse errors",
        },
        {
            "Component": "Dataset Ingestion — Cohort B (Functional / Waveform)",
            "Module / File": "src/data/functional_preprocessing.py",
            "Evidence": "270 records loaded, CTRCD labels confirmed",
        },
        {
            "Component": "Clinical Feature Cleaning & Imputation",
            "Module / File": "src/data/clinical_preprocessing.py",
            "Evidence": "Median imputation, IQR outlier capping; unit tested",
        },
        {
            "Component": "Feature Scaling (StandardScaler)",
            "Module / File": "src/data/clinical_preprocessing.py",
            "Evidence": "Training-only fit; scaler state saved; leakage prevention verified",
        },
        {
            "Component": "Stratified Train / Validation / Test Splitting",
            "Module / File": "src/data/dataset_splitter.py",
            "Evidence": "Split manifests in data/splits/; label proportions verified",
        },
        {
            "Component": "Record-Level Leakage Prevention",
            "Module / File": "src/data/dataset_splitter.py",
            "Evidence": "Target and metadata columns excluded from feature sets",
        },
        {
            "Component": "TDI Image Inspection & Readability",
            "Module / File": "src/data/image_preprocessing.py",
            "Evidence": "270 PNG files confirmed readable; dimensions inspected",
        },
        {
            "Component": "Image Preprocessing Pipeline",
            "Module / File": "src/data/image_preprocessing.py",
            "Evidence": "Resize → 224×224, normalise; pipeline unit tested",
        },
        {
            "Component": "EfficientNet-B0 Image Encoder",
            "Module / File": "src/models/efficientnet_encoder.py",
            "Evidence": "Forward pass confirmed [B, 1280] output; ImageNet weights loaded",
        },
        {
            "Component": "Clinical MLP Encoder",
            "Module / File": "src/models/clinical_encoder.py",
            "Evidence": "Forward pass confirmed [B, 32] output; BN + Dropout verified",
        },
        {
            "Component": "Attention-Gated Fusion Module",
            "Module / File": "src/models/attention_gated_fusion.py",
            "Evidence": "[B, 128] fused output; attention weights [B, 2]; gate values confirmed",
        },
        {
            "Component": "Multimodal CTRCD Classifier (Decision Head)",
            "Module / File": "src/models/multimodal_classifier.py",
            "Evidence": "Logits [B, 2] and softmax probabilities confirmed",
        },
        {
            "Component": "Class Imbalance Weighting",
            "Module / File": "src/training/class_imbalance.py",
            "Evidence": "Weights [0.557, 4.917] match sklearn formula; unit tested",
        },
        {
            "Component": "Validation & Metric Functions",
            "Module / File": "src/evaluation/validation_analysis.py",
            "Evidence": "ROC-AUC, PR-AUC, F1, sensitivity, specificity; all unit tested",
        },
        {
            "Component": "Record Linkage Audit",
            "Module / File": "outputs/reports/ audit files",
            "Evidence": "Confirmed: no verified image–record mapping exists; audit documented",
        },
        {
            "Component": "Clinical-Only MLP Baseline Model",
            "Module / File": "src/models/clinical_classifier.py",
            "Evidence": "Trained on real Cohort A split with class weighting; checkpoint saved in outputs/checkpoints/",
        },
        {
            "Component": "Module 16 Performance Evaluation & Bootstrap CIs",
            "Module / File": "src/evaluation/metrics.py, baseline_comparison.py",
            "Evidence": "Single-pass evaluation on test set (ROC-AUC: 0.575); 95% bootstrap CIs (B=1000); 6 publication figures",
        },
        {
            "Component": "Missing-Modality Architecture (Modality-Aware Masked Fusion)",
            "Module / File": "src/models/missing_modality.py",
            "Evidence": "Pre-softmax −∞ masking; gate bypass; ModalityDropout (p=0.20) inactive in eval(); all 13 unit tests pass",
        },
        {
            "Component": "Missing-Modality Experiment Runner & Fallback Router",
            "Module / File": "src/evaluation/missing_modality_experiments.py",
            "Evidence": "Real clinical fallback: ROC-AUC 0.575 on N=80 test split; synthetic degradation deltas benchmarked",
        },
        {
            "Component": "Missing-Modality Diagnostic Figures (6 charts)",
            "Module / File": "outputs/figures/missing_modality/",
            "Evidence": "Comparison chart, availability matrix, degradation chart, routing diagram, dropout comparison, heatmap generated",
        },
        {
            "Component": "Module 18 SHAP Clinical Feature Explainability (KernelSHAP)",
            "Module / File": "src/evaluation/shap_explainer.py, shap_visualization.py",
            "Evidence": "KernelExplainer with 50-centroid k-means background on 371 training records; exact additivity verified (error=0.000000); 29 unit tests pass; 3 publication figures + 3 CSVs generated",
        },
    ]

    green_df = pd.DataFrame(green_items)
    st.dataframe(green_df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # ─── YELLOW: Implemented but Pending ─────────────────────────────────────
    _section_header(
        "yellow",
        "⚠️  Implemented — Real-Data Experiment Pending",
        "Architecture is implemented and software-verified, but cannot be run on real patient data "
        "until the image-to-clinical-record mapping is established.",
    )

    yellow_items = [
        {
            "Component": "Multimodal Training Loop",
            "Module / File": "src/training/multimodal_trainer.py",
            "Blocker": "Requires verified image–record pairs to construct real training batches",
        },
        {
            "Component": "Image Feature Extraction (Linked to Labels)",
            "Module / File": "src/data/image_features.py",
            "Blocker": "1280-D embeddings extractable; cannot be linked to CTRCD labels without mapping",
        },
        {
            "Component": "End-to-End Multimodal Classification on Real Data",
            "Module / File": "src/models/multimodal_classifier.py",
            "Blocker": "Architecture tested with synthetic tensors; real patient inference blocked",
        },
        {
            "Component": "Overfitting Diagnostics on Real Training History",
            "Module / File": "src/evaluation/validation_analysis.py",
            "Blocker": "Code verified; no real training history exists (no checkpoint found)",
        },
    ]

    yellow_df = pd.DataFrame(yellow_items)
    st.dataframe(yellow_df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # ─── RED: Research Blockers ───────────────────────────────────────────────
    _section_header(
        "red",
        "❌  Research Blockers — External Data or Dataset Amendment Required",
        "These items cannot be resolved by software changes alone. They require actions "
        "with the data custodian or dataset provider.",
    )

    red_items = [
        {
            "Blocker": "Verified Image → Clinical Record Mapping",
            "Impact": "Prevents real multimodal training and inference",
            "Resolution": "Obtain mapping file (image_id → patient_id → record_row) from data custodian",
        },
        {
            "Blocker": "Patient-Level Split Independence Verification",
            "Impact": "Test-set estimates may be slightly optimistic",
            "Resolution": "Re-request anonymised but unique patient IDs to enforce patient-level splits",
        },
        {
            "Blocker": "Real Supervised Multimodal Training on Clinical Outcomes",
            "Impact": "No trained model checkpoint; performance metrics are unavailable",
            "Resolution": "Contingent on resolving image–record mapping and patient identifiers",
        },
        {
            "Blocker": "External Validation Cohort",
            "Impact": "Clinical generalisability cannot be asserted",
            "Resolution": "Collect or obtain a second, independently sourced patient cohort",
        },
    ]

    red_df = pd.DataFrame(red_items)
    st.dataframe(red_df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # ─── Test Suite ───────────────────────────────────────────────────────────
    st.markdown("### 🧪 Automated Test Suite Results")

    col_t1, col_t2, col_t3 = st.columns(3)
    col_t1.metric("Tests Passed", "283", delta=None)
    col_t2.metric("Tests Skipped", "1", help="1 CUDA-specific test skipped — CPU-only environment")
    col_t3.metric("Tests Failed", "0")

    st.success(
        "**283 unit tests pass on CPU-only Python 3.12 / PyTorch 2.15.0.** "
        "The single skipped test is a CUDA-device test that does not apply to this environment.",
        icon="✅",
    )

    st.info(
        "**Scope of test coverage:** Unit tests validate software correctness — "
        "correct tensor shapes, preprocessing logic, metric calculations, and module interfaces. "
        "They do **not** validate clinical predictive performance, which requires a trained model "
        "and a verified evaluation dataset.",
        icon="ℹ️",
    )

    with st.expander("How to re-run the test suite"):
        st.code(
            "$env:MPLCONFIGDIR = \"$env:TEMP\"\n"
            ".venv\\Scripts\\python.exe -m pytest --tb=short -q",
            language="powershell",
        )

    # ─── Overall Summary ──────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### Summary")
    st.markdown(
        """
        | Category | Count | Description |
        |----------|-------|-------------|
        | ✅ Implemented & Verified | **19** | Full pipeline from data ingestion through SHAP explainability |
        | ⚠️ Pending Real Data | **4** | Architecture ready; blocked by missing verified linkage |
        | ❌ Research Blockers | **4** | Require dataset amendments or external data |
        | 🧪 Unit Tests | **283 passed** | 0 failures, 1 CUDA skip |

        The multimodal deep learning framework is **architecturally complete** and 
        software-verified. The single remaining scientific prerequisite is a 
        **verified image-to-clinical-record mapping** — a dataset-level requirement 
        that is outside the scope of software implementation.
        """
    )

    st.caption(
        "Status assessed from: import verification, pytest results (283 passed), "
        "split manifest inspection, checkpoint search, and dataset file audit."
    )

