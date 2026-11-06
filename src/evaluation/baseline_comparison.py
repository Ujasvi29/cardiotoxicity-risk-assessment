"""Complete performance evaluation and baseline comparison workflow.

Module 16:
- Trains the Clinical-Only MLP baseline on Cohort A train split.
- Performs threshold selection strictly on Cohort A validation split.
- Evaluates exactly once on the independent Cohort A test split.
- Computes empirical 95% bootstrap confidence intervals.
- Formally records Image-Only and Multimodal baselines as BLOCKED.
- Generates all diagnostic plots and exports structured evaluation artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from src.evaluation.metrics import (
    calculate_metrics,
    compute_bootstrap_confidence_intervals,
    select_threshold_on_validation,
)
from src.evaluation.visualization import (
    plot_confidence_intervals,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_precision_recall_curve,
    plot_roc_curve,
    plot_threshold_analysis,
)
from src.models.clinical_classifier import (
    ClinicalClassifierConfig,
    ClinicalOnlyClassifier,
    train_clinical_classifier,
)
from src.utils.paths import PROJECT_ROOT


def run_module16_evaluation(
    random_seed: int = 42,
    output_dir: Optional[Path] = None,
    sensitivity_target: float = 0.80,
    n_bootstraps: int = 1000,
) -> Dict[str, Any]:
    """Execute the complete Module 16 performance evaluation protocol."""
    base_dir = output_dir or PROJECT_ROOT
    splits_dir = base_dir / "data" / "processed" / "splits"
    checkpoints_dir = base_dir / "outputs" / "checkpoints"
    figures_dir = base_dir / "outputs" / "figures" / "evaluation"
    reports_dir = base_dir / "outputs" / "reports"
    eval_dir = base_dir / "outputs" / "evaluation"

    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Pre-Split Cohort A Clinical Data
    train_feats_path = splits_dir / "cohort_a_train_features.csv"
    train_targs_path = splits_dir / "cohort_a_train_targets.csv"
    val_feats_path = splits_dir / "cohort_a_val_features.csv"
    val_targs_path = splits_dir / "cohort_a_val_targets.csv"
    test_feats_path = splits_dir / "cohort_a_test_features.csv"
    test_targs_path = splits_dir / "cohort_a_test_targets.csv"

    for p in [train_feats_path, train_targs_path, val_feats_path, val_targs_path, test_feats_path, test_targs_path]:
        if not p.exists():
            raise FileNotFoundError(f"Required split file missing: {p}")

    df_train_x = pd.read_csv(train_feats_path)
    df_train_y = pd.read_csv(train_targs_path)
    df_val_x = pd.read_csv(val_feats_path)
    df_val_y = pd.read_csv(val_targs_path)
    df_test_x = pd.read_csv(test_feats_path)
    df_test_y = pd.read_csv(test_targs_path)

    X_train = df_train_x.values.astype(np.float32)
    y_train = df_train_y["CTRCD"].values.astype(np.int64)
    X_val = df_val_x.values.astype(np.float32)
    y_val = df_val_y["CTRCD"].values.astype(np.int64)
    X_test = df_test_x.values.astype(np.float32)
    y_test = df_test_y["CTRCD"].values.astype(np.int64)

    # 2. Train Clinical-Only MLP Baseline on Training Split
    config = ClinicalClassifierConfig(
        input_dim=X_train.shape[1],
        hidden_dims=(128, 64),
        clinical_embedding_dim=32,
        classifier_hidden_dims=(16,),
        dropout=0.2,
        learning_rate=1e-3,
        weight_decay=1e-4,
        batch_size=32,
        max_epochs=100,
        patience=15,
        seed=random_seed,
        device="cpu",
        class_weighting=True,
    )
    checkpoint_file = checkpoints_dir / "clinical_only_mlp.pt"
    model, train_summary = train_clinical_classifier(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        config=config,
        checkpoint_path=checkpoint_file,
    )

    # 3. Predict Validation Probabilities (Strictly for Threshold Tuning)
    val_probs_t = model.predict_proba(torch.tensor(X_val, dtype=torch.float32))
    val_probs = val_probs_t[:, 1].cpu().numpy()

    # Perform threshold search across multiple clinical strategies
    thresh_default = select_threshold_on_validation(y_val, val_probs, criterion="default")
    thresh_youden = select_threshold_on_validation(y_val, val_probs, criterion="youden")
    thresh_f1 = select_threshold_on_validation(y_val, val_probs, criterion="f1")
    thresh_bal_acc = select_threshold_on_validation(y_val, val_probs, criterion="balanced_accuracy")
    thresh_sens_target = select_threshold_on_validation(
        y_val, val_probs, criterion="sensitivity_target", sensitivity_target=sensitivity_target
    )

    # We select Youden's J as the primary operating threshold for fair trade-off
    primary_thresh_result = thresh_youden
    chosen_threshold = primary_thresh_result.selected_threshold

    # 4. Predict Independent Test Set EXACTLY ONCE
    test_probs_t = model.predict_proba(torch.tensor(X_test, dtype=torch.float32))
    test_probs = test_probs_t[:, 1].cpu().numpy()

    # Compute test metrics at standard (0.5) and optimized threshold
    test_metrics_default = calculate_metrics(y_test, test_probs, threshold=0.5)
    test_metrics_optimized = calculate_metrics(y_test, test_probs, threshold=chosen_threshold)

    # 5. Bootstrap Confidence Intervals on Test Set
    test_bootstrap_ci = compute_bootstrap_confidence_intervals(
        y_true=y_test,
        y_prob=test_probs,
        threshold=chosen_threshold,
        n_bootstraps=n_bootstraps,
        alpha=0.05,
        seed=random_seed,
    )

    # 6. Baseline Models Comparison Setup
    # Baseline A: Clinical-Only MLP (Executed)
    # Baseline B: Image-Only EfficientNet-B0 (BLOCKED)
    # Baseline C: Multimodal Fusion Classifier (BLOCKED)
    comparison_records = [
        {
            "model_name": "Clinical-Only MLP",
            "modality": "Clinical Predictors (25 features)",
            "status": "COMPLETED",
            "evaluated_cohort": "Cohort A (Clinical Test, N=80)",
            "threshold": chosen_threshold,
            "roc_auc": test_metrics_optimized.roc_auc,
            "pr_auc": test_metrics_optimized.pr_auc,
            "sensitivity": test_metrics_optimized.recall,
            "specificity": test_metrics_optimized.specificity,
            "f1_score": test_metrics_optimized.f1_score,
            "balanced_accuracy": test_metrics_optimized.balanced_accuracy,
            "accuracy": test_metrics_optimized.accuracy,
            "notes": f"Trained on Cohort A train split; threshold selected on validation split ({primary_thresh_result.criterion}).",
        },
        {
            "model_name": "Image-Only EfficientNet-B0",
            "modality": "TDI Echocardiogram Images (270 images)",
            "status": "BLOCKED",
            "evaluated_cohort": "N/A",
            "threshold": None,
            "roc_auc": None,
            "pr_auc": None,
            "sensitivity": None,
            "specificity": None,
            "f1_score": None,
            "balanced_accuracy": None,
            "accuracy": None,
            "notes": "BLOCKED: Dataset lacks verified mapping linking image filenames to CTRCD labels (ISSUE-01).",
        },
        {
            "model_name": "Multimodal Attention Fusion",
            "modality": "Paired Clinical + TDI Image Embeddings",
            "status": "BLOCKED",
            "evaluated_cohort": "N/A",
            "threshold": None,
            "roc_auc": None,
            "pr_auc": None,
            "sensitivity": None,
            "specificity": None,
            "f1_score": None,
            "balanced_accuracy": None,
            "accuracy": None,
            "notes": "BLOCKED: Cannot construct real paired multimodal training/evaluation tuples without verified mapping.",
        },
    ]
    df_comparison = pd.DataFrame(comparison_records)
    df_comparison.to_csv(eval_dir / "baseline_comparison_summary.csv", index=False)

    # 7. Generate Publication Visualizations
    cm_fig_path = figures_dir / "clinical_test_confusion_matrix.png"
    plot_confusion_matrix(
        cm=test_metrics_optimized.confusion_matrix,
        cohort="Cohort A (Clinical Test, N=80)",
        threshold=chosen_threshold,
        is_simulated=False,
        save_path=cm_fig_path,
    )

    roc_fig_path = figures_dir / "clinical_test_roc_curve.png"
    plot_roc_curve(
        y_true=y_test,
        y_prob=test_probs,
        roc_auc=test_metrics_optimized.roc_auc,
        operating_threshold=chosen_threshold,
        cohort="Cohort A (Clinical Test, N=80)",
        is_simulated=False,
        save_path=roc_fig_path,
    )

    pr_fig_path = figures_dir / "clinical_test_pr_curve.png"
    plot_precision_recall_curve(
        y_true=y_test,
        y_prob=test_probs,
        pr_auc=test_metrics_optimized.pr_auc,
        cohort="Cohort A (Clinical Test, N=80)",
        is_simulated=False,
        save_path=pr_fig_path,
    )

    thresh_fig_path = figures_dir / "validation_threshold_analysis.png"
    plot_threshold_analysis(
        threshold_metrics=primary_thresh_result.threshold_metrics,
        selected_threshold=chosen_threshold,
        criterion=primary_thresh_result.criterion,
        cohort="Cohort A (Validation Split, N=80)",
        is_simulated=False,
        save_path=thresh_fig_path,
    )

    comp_fig_path = figures_dir / "model_baseline_comparison.png"
    plot_model_comparison(
        models=[r["model_name"] for r in comparison_records],
        statuses=[r["status"] for r in comparison_records],
        roc_aucs=[r["roc_auc"] for r in comparison_records],
        sensitivities=[r["sensitivity"] for r in comparison_records],
        specificities=[r["specificity"] for r in comparison_records],
        save_path=comp_fig_path,
    )

    ci_fig_path = figures_dir / "test_metrics_confidence_intervals.png"
    plot_confidence_intervals(
        point_estimates=test_bootstrap_ci.point_estimates,
        confidence_intervals=test_bootstrap_ci.confidence_intervals,
        cohort="Cohort A (Clinical Test, N=80)",
        is_simulated=False,
        save_path=ci_fig_path,
    )

    # 8. Save Complete Evaluation Results Artifacts
    full_results = {
        "evaluation_objective": "Module 16 Performance Evaluation and Baseline Comparison",
        "random_seed": random_seed,
        "cohort": "Cohort A (Clinical)",
        "sample_sizes": {
            "train": len(X_train),
            "val": len(X_val),
            "test": len(X_test),
            "test_positives": int(np.sum(y_test == 1)),
            "test_negatives": int(np.sum(y_test == 0)),
        },
        "model_training": {
            "checkpoint_path": str(checkpoint_file.relative_to(base_dir)),
            "best_epoch": train_summary["best_epoch"],
            "best_val_roc_auc": train_summary["best_val_roc_auc"],
            "epochs_trained": train_summary["total_epochs_trained"],
        },
        "threshold_selection": {
            "selected_threshold": chosen_threshold,
            "criterion": primary_thresh_result.criterion,
            "explanation": primary_thresh_result.explanation,
            "val_sensitivity": primary_thresh_result.val_sensitivity,
            "val_specificity": primary_thresh_result.val_specificity,
            "val_balanced_accuracy": primary_thresh_result.val_balanced_accuracy,
            "alternative_thresholds": {
                "default_0_5": thresh_default.to_dict(),
                "youden": thresh_youden.to_dict(),
                "f1": thresh_f1.to_dict(),
                "balanced_accuracy": thresh_bal_acc.to_dict(),
                "sensitivity_target_80": thresh_sens_target.to_dict(),
            },
        },
        "test_results_at_optimized_threshold": test_metrics_optimized.to_dict(),
        "test_results_at_default_threshold": test_metrics_default.to_dict(),
        "bootstrap_95_confidence_intervals": test_bootstrap_ci.to_dict(),
        "baseline_comparison": comparison_records,
    }

    results_json_path = eval_dir / "module16_evaluation_results.json"
    with results_json_path.open("w", encoding="utf-8") as f:
        json.dump(full_results, f, indent=2)

    return full_results

