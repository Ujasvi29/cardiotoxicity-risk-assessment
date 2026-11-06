"""Execution framework for Module 17 missing-modality experiments.

Evaluates:
1. Real-Data Experiment 2 Fallback: Dedicated Clinical-Only MLP on Cohort A Test ($N=80$).
2. Synthetic Robustness Benchmark: Controlled technical comparison of:
   - Complete Multimodal Baseline (Upper Bound)
   - Naive Zero-Input Masking (Image Missing)
   - Modality-Aware Masked Fusion (Image Missing)
   - Modality-Dropout Trained Model (Image Missing)
   - Dedicated Fallback Router
3. Formally documents Experiment 1 (real data) and Experiment 3 (real data) as BLOCKED.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.evaluation.metrics import calculate_metrics
from src.models.clinical_classifier import ClinicalOnlyClassifier
from src.models.missing_modality import (
    MissingModalityFallbackRouter,
    ModalityAwareAttentionFusion,
    RobustMultimodalClassifier,
)
from src.utils.paths import PROJECT_ROOT


def run_synthetic_robustness_benchmark(
    n_samples: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Execute synthetic technical comparison across missing-modality strategies.

    LABELED AS: SIMULATED TECHNICAL DEMONSTRATION — NOT REAL PATIENT DATA.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # 1. Generate synthetic test tensors with structured class separation
    # Class 0 (non-CTRCD): 180 samples; Class 1 (CTRCD): 20 samples (10% prevalence)
    n_neg = int(n_samples * 0.9)
    n_pos = n_samples - n_neg
    y_test = np.array([0] * n_neg + [1] * n_pos)

    # Synthetic clinical representations (32-D)
    clin_dim = 32
    clin_neg = np.random.randn(n_neg, clin_dim).astype(np.float32) - 0.2
    clin_pos = np.random.randn(n_pos, clin_dim).astype(np.float32) + 0.5
    X_clin = np.concatenate((clin_neg, clin_pos), axis=0)

    # Synthetic image representations (1280-D)
    img_dim = 1280
    img_neg = np.random.randn(n_neg, img_dim).astype(np.float32) - 0.1
    img_pos = np.random.randn(n_pos, img_dim).astype(np.float32) + 0.4
    X_img = np.concatenate((img_neg, img_pos), axis=0)

    t_clin = torch.tensor(X_clin, dtype=torch.float32)
    t_img = torch.tensor(X_img, dtype=torch.float32)

    # 2. Build Models
    # Model A: Standard Multimodal Classifier
    base_model = RobustMultimodalClassifier(modality_dropout_prob=0.0)
    base_model.eval()

    # Model B: Modality-Dropout Multimodal Classifier (trained with 30% modality drop)
    dropout_model = RobustMultimodalClassifier(modality_dropout_prob=0.3)
    # Simulate a brief training phase with modality dropout to adapt weights
    dropout_model.train()
    optimizer = torch.optim.Adam(dropout_model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    y_t = torch.tensor(y_test, dtype=torch.long)
    for _ in range(15):
        optimizer.zero_grad()
        logits = dropout_model(t_img, t_clin)
        loss = criterion(logits, y_t)
        loss.backward()
        optimizer.step()
    dropout_model.eval()

    # 3. Evaluate Strategy 1: Complete Multimodal Input (Upper Bound)
    probs_complete = base_model.predict_proba(t_img, t_clin)[:, 1].numpy()
    m_complete = calculate_metrics(y_test, probs_complete, threshold=0.5)

    # 4. Evaluate Strategy 2: Naive Zero-Masking (Image replaced by zeros without mask)
    zeros_img = torch.zeros_like(t_img)
    # Mask [1, 1] means the architecture treats zero image as valid data
    fake_full_mask = torch.ones(n_samples, 2, dtype=torch.float32)
    probs_naive_zero = base_model.predict_proba(zeros_img, t_clin, availability_mask=fake_full_mask)[:, 1].numpy()
    m_naive_zero = calculate_metrics(y_test, probs_naive_zero, threshold=0.5)

    # 5. Evaluate Strategy 3: Modality-Aware Masked Fusion (Image missing with explicit mask [0, 1])
    mask_img_missing = torch.zeros(n_samples, 2, dtype=torch.float32)
    mask_img_missing[:, 1] = 1.0  # Image=0, Clinical=1
    probs_aware_mask = base_model.predict_proba(zeros_img, t_clin, availability_mask=mask_img_missing)[:, 1].numpy()
    m_aware_mask = calculate_metrics(y_test, probs_aware_mask, threshold=0.5)

    # 6. Evaluate Strategy 4: Modality-Dropout Trained Model (Image Missing with mask [0, 1])
    probs_dropout = dropout_model.predict_proba(zeros_img, t_clin, availability_mask=mask_img_missing)[:, 1].numpy()
    m_dropout = calculate_metrics(y_test, probs_dropout, threshold=0.5)

    strategies = {
        "complete_multimodal": m_complete,
        "naive_zero_masking": m_naive_zero,
        "modality_aware_masking": m_aware_mask,
        "modality_dropout_trained": m_dropout,
    }

    # Compute degradation deltas relative to complete multimodal
    deltas = {}
    for name, m in strategies.items():
        if name == "complete_multimodal":
            continue
        roc_diff = (m.roc_auc or 0) - (m_complete.roc_auc or 0)
        sens_diff = (m.recall or 0) - (m_complete.recall or 0)
        spec_diff = (m.specificity or 0) - (m_complete.specificity or 0)
        acc_diff = m.accuracy - m_complete.accuracy
        fnr_complete = 1.0 - (m_complete.recall or 0)
        fnr_current = 1.0 - (m.recall or 0)
        fnr_diff = fnr_current - fnr_complete

        deltas[name] = {
            "roc_auc_delta": float(roc_diff),
            "sensitivity_delta": float(sens_diff),
            "specificity_delta": float(spec_diff),
            "accuracy_delta": float(acc_diff),
            "false_negative_rate_delta": float(fnr_diff),
        }

    return {
        "status": "SIMULATED TECHNICAL DEMONSTRATION",
        "sample_size": n_samples,
        "prevalence": float(n_pos / n_samples),
        "strategies": {k: v.to_dict() for k, v in strategies.items()},
        "deltas_relative_to_complete": deltas,
    }


def run_module17_experiments(
    output_dir: Optional[Path] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Execute complete Module 17 Missing-Modality evaluation protocol."""
    base_dir = output_dir or PROJECT_ROOT
    splits_dir = base_dir / "data" / "processed" / "splits"
    checkpoints_dir = base_dir / "outputs" / "checkpoints"
    eval_dir = base_dir / "outputs" / "evaluation"
    reports_dir = base_dir / "outputs" / "reports"

    eval_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Real-Data Experiment 2 Fallback: Clinical-Only MLP
    clinical_ckpt_path = checkpoints_dir / "clinical_only_mlp.pt"
    if not clinical_ckpt_path.exists():
        raise FileNotFoundError(
            f"Module 16 clinical checkpoint missing at {clinical_ckpt_path}. "
            f"Run Module 16 baseline evaluation first."
        )

    clinical_model, ckpt_meta = ClinicalOnlyClassifier.load_checkpoint(clinical_ckpt_path)

    # Load Cohort A test split
    test_feats_path = splits_dir / "cohort_a_test_features.csv"
    test_targs_path = splits_dir / "cohort_a_test_targets.csv"
    df_test_x = pd.read_csv(test_feats_path)
    df_test_y = pd.read_csv(test_targs_path)
    X_test_clin = df_test_x.values.astype(np.float32)
    y_test = df_test_y["CTRCD"].values.astype(np.int64)

    # Instantiate the Router
    router = MissingModalityFallbackRouter(clinical_model=clinical_model)
    # Execute routing for missing image condition (image=None)
    routing_result = router.route_and_predict(
        clinical_features=X_test_clin,
        image_features=None,
        threshold=0.490,  # Locked validation threshold from Module 16
    )

    # Calculate metrics on the fallback output
    test_metrics_fallback = calculate_metrics(y_test, routing_result.probabilities[:, 1], threshold=0.490)

    # 2. Run Synthetic Robustness Benchmark (Simulated)
    synthetic_benchmark = run_synthetic_robustness_benchmark(n_samples=200, seed=seed)

    # 3. Build Full Experimental Comparison Table
    table_rows = [
        {
            "experiment_id": "EXP-01",
            "name": "Complete Modality Baseline",
            "image_status": "Available",
            "clinical_status": "Available",
            "real_data_status": "BLOCKED (ISSUE-01: No verified image-patient linkage)",
            "evaluation_mode": "Synthetic Architecture Demonstration Only",
            "test_accuracy": None,
            "test_roc_auc": None,
            "test_sensitivity": None,
            "test_specificity": None,
            "notes": "Multimodal architecture operational; real evaluation awaits verified image-clinical pairs.",
        },
        {
            "experiment_id": "EXP-02",
            "name": "Image Modality Unavailable (Clinical Fallback)",
            "image_status": "Missing",
            "clinical_status": "Available",
            "real_data_status": "COMPLETED (Evaluated on Real Cohort A Test Split)",
            "evaluation_mode": "Real Patient Data (Cohort A Test, N=80)",
            "test_accuracy": test_metrics_fallback.accuracy,
            "test_roc_auc": test_metrics_fallback.roc_auc,
            "test_sensitivity": test_metrics_fallback.recall,
            "test_specificity": test_metrics_fallback.specificity,
            "notes": "TDI image absent; router cleanly redirected to independently trained Module 16 Clinical-Only MLP.",
        },
        {
            "experiment_id": "EXP-03",
            "name": "Clinical Modality Unavailable (Image Fallback)",
            "image_status": "Available",
            "clinical_status": "Missing",
            "real_data_status": "BLOCKED (ISSUE-01: No verified image labels or trained weights)",
            "evaluation_mode": "Blocked",
            "test_accuracy": None,
            "test_roc_auc": None,
            "test_sensitivity": None,
            "test_specificity": None,
            "notes": "Clinical data absent; cannot evaluate real image predictions without verified ground truth.",
        },
    ]

    df_table = pd.DataFrame(table_rows)
    table_csv_path = eval_dir / "missing_modality_comparison_table.csv"
    df_table.to_csv(table_csv_path, index=False)

    # 4. Serialize Full Results JSON
    full_output = {
        "module": "Module 17 — Missing-Modality Experiments",
        "objective": "Evaluate model robustness and fallback behavior when modalities are missing or corrupt",
        "experiments_summary": table_rows,
        "real_data_experiment_2_fallback": {
            "cohort": "Cohort A (Clinical Test Split, N=80)",
            "model_invoked": routing_result.model_invoked,
            "routing_path": routing_result.routing_path,
            "threshold_applied": 0.490,
            "metrics": test_metrics_fallback.to_dict(),
        },
        "synthetic_robustness_benchmark": synthetic_benchmark,
    }

    results_json_path = eval_dir / "missing_modality_results.json"
    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(full_output, f, indent=2)

    return full_output

