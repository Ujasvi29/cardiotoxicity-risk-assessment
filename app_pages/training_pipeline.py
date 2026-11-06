"""Page 8: Model Training Infrastructure & Class Imbalance Strategy.

Demonstration of the MultimodalTrainer pipeline, inverse-frequency cross-entropy
loss weighting, and early stopping checkpoint serialization.
"""

import tempfile
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import streamlit as st

from app_components.header import (
    render_header,
    render_integrity_banner,
    render_synthetic_notice,
)
from app_components.metrics_cards import render_metric_card
from app_components.visualizers import plot_training_history
from src.models.attention_gated_fusion import AttentionGatedFusion, AttentionGatedFusionConfig
from src.models.multimodal_classifier import MultimodalClassifierConfig, MultimodalCTRCDClassifier
from src.training.class_imbalance import compute_class_weights
from src.training.multimodal_trainer import MultimodalTrainer, TrainingConfig, make_paired_embedding_dataset


def render():
    render_header(
        title="Model Training & Class Imbalance Optimization",
        subtitle="Inverse-Frequency Loss Weighting, AdamW Optimization, and Validation ROC-AUC Checkpoint Selection",
        category="Training Architecture",
    )
    render_integrity_banner()

    # Strict truth in training status banner (Requirement from Part 5)
    st.markdown(
        """
        <div style="background-color: #0f2744; border: 1px solid #1d4ed8; padding: 14px 18px; 
                    border-radius: 8px; margin-bottom: 20px;">
            <strong style="color: #bfdbfe; font-size: 0.95rem;">Experimental Status Notice:</strong>
            <p style="color: #93c5fd; font-size: 0.88rem; margin: 4px 0 0 0; line-height: 1.5;">
                Model architecture and training infrastructure implemented and unit-tested. 
                Real-data supervised multimodal training remains pending verified image-to-record linkage.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2 = st.tabs(["Real Class Imbalance Weight Calculation", "Simulated Multimodal Training Loop"])

    # TAB 1: Real class weights calculation
    with tab1:
        st.subheader("1. Real Dataset Imbalance & Weight Derivation")
        st.markdown(
            """
            In natural cardio-oncology cohorts, only ~10% of breast cancer patients experience cardiotoxicity. 
            Standard unweighted cross-entropy loss causes gradient descent to minimize empirical risk by predicting the majority class (Event-Free). 
            
            To overcome this, the framework implements **training-only inverse-frequency class weighting**:
            $$w_c = \\frac{N_{\\text{train}}}{K \\cdot n_c}$$
            Where $N_{\\text{train}}$ is the total training observations, $K=2$ is the number of classes, and $n_c$ is the count of class $c$.
            """
        )

        targets_path = Path("data/processed/splits/cohort_a_train_targets.csv")
        if targets_path.exists():
            df_tar = pd.read_csv(targets_path)
            y_real = torch.tensor(df_tar["CTRCD"].to_numpy(), dtype=torch.long)
            weights = compute_class_weights(y_real)
            w0 = float(weights[0])
            w1 = float(weights[1])
            n0 = int((y_real == 0).sum())
            n1 = int((y_real == 1).sum())

            c1, c2, c3, c4 = st.columns(4)
            with c1:
                render_metric_card("Train Negative Records", f"{n0}", f"{(n0/len(y_real)):.2%} (Majority)")
            with c2:
                render_metric_card("Train Positive Records", f"{n1}", f"{(n1/len(y_real)):.2%} (CTRCD)")
            with c3:
                render_metric_card("Class 0 Loss Weight", f"{w0:.4f}", "Downweighted Negative")
            with c4:
                render_metric_card("Class 1 Loss Weight", f"{w1:.4f}", f"{w1/w0:.1f}x Minority Boost")

            st.markdown("#### Weight Balancing Formulation (Cohort A Training Split):")
            st.latex(
                f"""
                w_0 = \\frac{{{len(y_real)}}}{{2 \\times {n0}}} = {w0:.4f}, \\quad 
                w_1 = \\frac{{{len(y_real)}}}{{2 \\times {n1}}} = {w1:.4f}
                """
            )
            st.success(
                f"Minority cardiotoxicity cases receive a **{w1/w0:.1f}× higher penalty** per misclassified patient, "
                "compelling the optimizer to learn discriminative features for true positive events."
            )
        else:
            st.error("Cohort A training targets file not found.")

    # TAB 2: Interactive Training Demo
    with tab2:
        st.subheader("2. Multimodal Trainer Execution (Controlled Simulation)")
        render_synthetic_notice()
        st.markdown(
            "This interactive simulator executes the exact `MultimodalTrainer` class on a controlled synthetic dataset ($N=64$). "
            "It validates AdamW backpropagation, early stopping, and atomic checkpoint generation (`best_model.pt` + `history.json`)."
        )

        col_cfg1, col_cfg2, col_cfg3 = st.columns(3)
        with col_cfg1:
            epochs = st.slider("Maximum Epochs:", 2, 8, 4)
            patience = st.slider("Early Stopping Patience:", 1, 4, 2)
        with col_cfg2:
            lr = st.selectbox("Learning Rate:", [1e-4, 3e-4, 1e-3, 5e-3], index=1)
            batch_size = st.selectbox("Batch Size:", [8, 16, 32], index=0)
        with col_cfg3:
            enable_weighting = st.checkbox("Enable Inverse-Frequency Loss Weighting", value=True)
            trainer_seed = st.number_input("RNG Seed:", min_value=1, max_value=9999, value=42)

        btn_train = st.button("Execute Simulated Multimodal Training Cycle", type="primary")

        if btn_train:
            with st.spinner("Executing MultimodalTrainer on verified synthetic cohort..."):
                N_train, N_val = 48, 16
                y_tr = torch.tensor([0]*38 + [1]*10, dtype=torch.long)
                y_v = torch.tensor([0]*12 + [1]*4, dtype=torch.long)

                train_ds = make_paired_embedding_dataset(
                    torch.randn(N_train, 1280), torch.randn(N_train, 32), y_tr,
                    image_record_ids=[f"trn_{i}" for i in range(N_train)],
                    clinical_record_ids=[f"trn_{i}" for i in range(N_train)],
                    label_record_ids=[f"trn_{i}" for i in range(N_train)],
                    patient_group_ids=[f"pat_trn_{i}" for i in range(N_train)],
                )
                val_ds = make_paired_embedding_dataset(
                    torch.randn(N_val, 1280), torch.randn(N_val, 32), y_v,
                    image_record_ids=[f"val_{i}" for i in range(N_val)],
                    clinical_record_ids=[f"val_{i}" for i in range(N_val)],
                    label_record_ids=[f"val_{i}" for i in range(N_val)],
                    patient_group_ids=[f"pat_val_{i}" for i in range(N_val)],
                )

                fusion = AttentionGatedFusion(AttentionGatedFusionConfig(
                    image_dim=1280, clinical_dim=32, fusion_dim=128, output_dim=128, seed=trainer_seed, device="cpu"
                ))
                model = MultimodalCTRCDClassifier(fusion=fusion, config=MultimodalClassifierConfig(hidden_dims=(64,), seed=trainer_seed + 1))

                trainer_cfg = TrainingConfig(
                    max_epochs=epochs,
                    patience=patience,
                    batch_size=batch_size,
                    learning_rate=lr,
                    seed=trainer_seed,
                    device="cpu",
                    class_weighting=enable_weighting,
                )

                trainer = MultimodalTrainer(trainer_cfg)

                with tempfile.TemporaryDirectory() as tmp_dir:
                    res = trainer.fit(model, train_ds, val_ds, output_dir=Path(tmp_dir))
                    st.session_state["cached_train_res"] = res

            res = st.session_state["cached_train_res"]
            st.success(f"Simulated cycle complete. Best epoch: {res['best_epoch']} | Best Val ROC-AUC: {res['best_validation_roc_auc']:.4f}")

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                render_metric_card("Best Epoch", f"{res['best_epoch']} / {epochs}", "Restored State Dict")
            with m2:
                render_metric_card("Validation ROC-AUC", f"{res['best_validation_roc_auc']:.4f}", "Selection Metric")
            with m3:
                val_acc = res["best_validation_metrics"]["accuracy"]
                render_metric_card("Validation Accuracy", f"{val_acc:.1%}", "At Best Epoch")
            with m4:
                render_metric_card("Checkpoint Format", "Atomic .pt File", "format_version: 1")

            st.markdown("#### Simulated Convergence Histories")
            fig_hist = plot_training_history(res["history"])
            st.pyplot(fig_hist)
            plt.close(fig_hist)

            with st.expander("Technical Checkpoint Metadata & Serialization Schema"):
                st.json({k: v for k, v in res.items() if k != "history"})

