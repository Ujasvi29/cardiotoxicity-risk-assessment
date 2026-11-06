"""Performance evaluation, threshold selection, and uncertainty estimation.

Module 16: Comprehensive performance evaluation and baseline comparison for
CTRCD (Cancer Therapeutics-Related Cardiac Dysfunction) risk assessment.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
)


@dataclass(frozen=True)
class EvaluationMetrics:
    """Rigorous evaluation metrics for binary classification (Class 1 = CTRCD positive)."""

    accuracy: float
    precision: Optional[float]
    recall: Optional[float]
    specificity: Optional[float]
    f1_score: Optional[float]
    roc_auc: Optional[float]
    pr_auc: Optional[float]
    confusion_matrix: List[List[int]]  # [[TN, FP], [FN, TP]]
    true_negatives: int
    false_positives: int
    false_negatives: int
    true_positives: int
    false_positive_rate: Optional[float]
    false_negative_rate: Optional[float]
    positive_predictive_value: Optional[float]
    negative_predictive_value: Optional[float]
    balanced_accuracy: Optional[float]
    threshold_applied: float
    total_samples: int
    positive_samples: int
    negative_samples: int
    undefined_metrics: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def calculate_metrics(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    threshold: float = 0.5,
) -> EvaluationMetrics:
    """Calculate discrimination, calibration, and rate metrics for binary CTRCD detection.

    Args:
        y_true: Ground truth binary labels (0 = CTRCD negative, 1 = CTRCD positive).
        y_prob: Predicted probabilities for the positive class (Class 1).
        threshold: Decision threshold for converting probabilities to hard predictions.

    Returns:
        EvaluationMetrics dataclass populated with exact values or None for undefined metrics.
    """
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)

    if y_true_arr.ndim != 1 or y_prob_arr.ndim != 1:
        raise ValueError("y_true and y_prob must both be 1-dimensional arrays.")
    if len(y_true_arr) != len(y_prob_arr):
        raise ValueError(
            f"Length mismatch: y_true has length {len(y_true_arr)}, y_prob has length {len(y_prob_arr)}."
        )
    if len(y_true_arr) == 0:
        raise ValueError("Arrays must not be empty.")
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must be in [0.0, 1.0], got {threshold}.")
    if not np.all(np.isin(y_true_arr, [0, 1])):
        raise ValueError("y_true must contain only binary labels 0 and 1.")
    if not np.all(np.isfinite(y_prob_arr)):
        raise ValueError("y_prob contains NaN or infinite values.")
    if np.any(y_prob_arr < 0.0) or np.any(y_prob_arr > 1.0):
        raise ValueError("y_prob values must be probabilities bounded within [0.0, 1.0].")

    total_samples = len(y_true_arr)
    positive_samples = int(np.sum(y_true_arr == 1))
    negative_samples = int(np.sum(y_true_arr == 0))

    # Binary decisions based on the supplied threshold
    y_pred = (y_prob_arr >= threshold).astype(np.int64)

    # Confusion matrix: [[TN, FP], [FN, TP]]
    tn = int(np.sum((y_true_arr == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true_arr == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true_arr == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true_arr == 1) & (y_pred == 1)))
    cm = [[tn, fp], [fn, tp]]

    undefined: List[str] = []

    # Accuracy
    accuracy = float((tp + tn) / total_samples)

    # Precision / PPV: TP / (TP + FP)
    if (tp + fp) > 0:
        precision = float(tp / (tp + fp))
        ppv = precision
    else:
        precision = None
        ppv = None
        undefined.append("precision")
        undefined.append("positive_predictive_value")

    # Recall / Sensitivity: TP / (TP + FN)
    if positive_samples > 0:
        recall = float(tp / positive_samples)
        fnr = float(fn / positive_samples)
    else:
        recall = None
        fnr = None
        undefined.append("recall")
        undefined.append("false_negative_rate")

    # Specificity / TNR: TN / (TN + FP)
    if negative_samples > 0:
        specificity = float(tn / negative_samples)
        fpr = float(fp / negative_samples)
    else:
        specificity = None
        fpr = None
        undefined.append("specificity")
        undefined.append("false_positive_rate")

    # Negative Predictive Value (NPV): TN / (TN + FN)
    if (tn + fn) > 0:
        npv = float(tn / (tn + fn))
    else:
        npv = None
        undefined.append("negative_predictive_value")

    # F1 Score: 2 * Precision * Recall / (Precision + Recall)
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1_score = float(2 * precision * recall / (precision + recall))
    else:
        f1_score = None
        undefined.append("f1_score")

    # Balanced Accuracy: (Sensitivity + Specificity) / 2
    if recall is not None and specificity is not None:
        balanced_accuracy = float((recall + specificity) / 2.0)
    else:
        balanced_accuracy = None
        undefined.append("balanced_accuracy")

    # Area Under ROC & PR Curves (depend strictly on predicted probabilities)
    if positive_samples > 0 and negative_samples > 0:
        try:
            roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr))
        except Exception:
            roc_auc = None
            undefined.append("roc_auc")

        try:
            pr_auc = float(average_precision_score(y_true_arr, y_prob_arr))
        except Exception:
            pr_auc = None
            undefined.append("pr_auc")
    else:
        roc_auc = None
        pr_auc = None
        undefined.append("roc_auc")
        undefined.append("pr_auc")

    return EvaluationMetrics(
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        specificity=specificity,
        f1_score=f1_score,
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        confusion_matrix=cm,
        true_negatives=tn,
        false_positives=fp,
        false_negatives=fn,
        true_positives=tp,
        false_positive_rate=fpr,
        false_negative_rate=fnr,
        positive_predictive_value=ppv,
        negative_predictive_value=npv,
        balanced_accuracy=balanced_accuracy,
        threshold_applied=float(threshold),
        total_samples=total_samples,
        positive_samples=positive_samples,
        negative_samples=negative_samples,
        undefined_metrics=undefined,
    )


@dataclass(frozen=True)
class ThresholdSelectionResult:
    """Record of validation-only threshold tuning."""

    criterion: str
    selected_threshold: float
    criterion_score: float
    val_sensitivity: Optional[float]
    val_specificity: Optional[float]
    val_f1: Optional[float]
    val_balanced_accuracy: Optional[float]
    explanation: str
    search_grid: List[float]
    threshold_metrics: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def select_threshold_on_validation(
    y_val_true: np.ndarray | list[int],
    y_val_prob: np.ndarray | list[float],
    criterion: str = "youden",
    sensitivity_target: float = 0.80,
    search_grid: Optional[np.ndarray | list[float]] = None,
) -> ThresholdSelectionResult:
    """Tune classification threshold using validation data ONLY.

    Never pass test data to this function.

    Criteria available:
        - "default": Fixed threshold = 0.5.
        - "youden": Maximizes Youden's J statistic (Sensitivity + Specificity - 1).
        - "f1": Maximizes F1 score for positive class (CTRCD).
        - "balanced_accuracy": Maximizes (Sensitivity + Specificity) / 2.
        - "sensitivity_target": Seeks threshold satisfying Sensitivity >= sensitivity_target
                                with maximal Specificity. If target cannot be reached, selects
                                threshold giving highest Sensitivity.

    Args:
        y_val_true: Validation ground truth binary labels.
        y_val_prob: Validation predicted probabilities for Class 1.
        criterion: Strategy for selection.
        sensitivity_target: Minimum desired sensitivity for "sensitivity_target" strategy.
        search_grid: Candidate thresholds to evaluate (defaults to 101 points from 0.0 to 1.0).

    Returns:
        ThresholdSelectionResult containing the chosen threshold, explanation, and validation performance.
    """
    valid_criteria = {"default", "youden", "f1", "balanced_accuracy", "sensitivity_target"}
    if criterion not in valid_criteria:
        raise ValueError(f"Unknown criterion {criterion!r}. Choose from {sorted(valid_criteria)}.")

    if search_grid is None:
        grid = np.linspace(0.01, 0.99, 99).tolist()
    else:
        grid = [float(t) for t in search_grid]

    # If default, evaluation is straightforward
    if criterion == "default":
        m = calculate_metrics(y_val_true, y_val_prob, threshold=0.5)
        return ThresholdSelectionResult(
            criterion="default",
            selected_threshold=0.5,
            criterion_score=0.5,
            val_sensitivity=m.recall,
            val_specificity=m.specificity,
            val_f1=m.f1_score,
            val_balanced_accuracy=m.balanced_accuracy,
            explanation="Standard unadjusted decision threshold of 0.5 (neutral probability cutoff).",
            search_grid=[0.5],
            threshold_metrics=[m.to_dict()],
        )

    curve_records: List[Dict[str, Any]] = []
    best_threshold = 0.5
    best_score = -float("inf")
    best_metrics: Optional[EvaluationMetrics] = None
    explanation = ""

    # Evaluate candidate thresholds
    for t in grid:
        metrics = calculate_metrics(y_val_true, y_val_prob, threshold=t)
        sens = metrics.recall if metrics.recall is not None else 0.0
        spec = metrics.specificity if metrics.specificity is not None else 0.0
        f1 = metrics.f1_score if metrics.f1_score is not None else 0.0
        bal_acc = metrics.balanced_accuracy if metrics.balanced_accuracy is not None else 0.0
        youden = sens + spec - 1.0

        curve_records.append({
            "threshold": t,
            "sensitivity": sens,
            "specificity": spec,
            "f1": f1,
            "balanced_accuracy": bal_acc,
            "youden_j": youden,
            "precision": metrics.precision,
        })

    if criterion == "youden":
        for rec in curve_records:
            score = rec["youden_j"]
            if score > best_score:
                best_score = score
                best_threshold = rec["threshold"]
        explanation = (
            f"Youden's J statistic index optimization (J = Sensitivity + Specificity - 1). "
            f"Maximized at threshold {best_threshold:.3f} with J = {best_score:.3f}."
        )

    elif criterion == "f1":
        for rec in curve_records:
            score = rec["f1"]
            if score > best_score:
                best_score = score
                best_threshold = rec["threshold"]
        explanation = (
            f"Positive-class F1-score optimization. "
            f"Maximized at threshold {best_threshold:.3f} with F1 = {best_score:.3f}."
        )

    elif criterion == "balanced_accuracy":
        for rec in curve_records:
            score = rec["balanced_accuracy"]
            if score > best_score:
                best_score = score
                best_threshold = rec["threshold"]
        explanation = (
            f"Balanced accuracy optimization ((Sensitivity + Specificity) / 2). "
            f"Maximized at threshold {best_threshold:.3f} with Balanced Accuracy = {best_score:.3f}."
        )

    elif criterion == "sensitivity_target":
        # Candidates achieving sensitivity >= target
        qualifying = [r for r in curve_records if r["sensitivity"] >= sensitivity_target]
        if qualifying:
            # Among those, maximize specificity
            qualifying.sort(key=lambda r: (r["specificity"], r["sensitivity"]), reverse=True)
            chosen = qualifying[0]
            best_threshold = chosen["threshold"]
            best_score = chosen["specificity"]
            explanation = (
                f"Sensitivity-oriented clinical operating point: requires Validation Sensitivity >= {sensitivity_target:.0%}. "
                f"Selected threshold {best_threshold:.3f} achieving Sensitivity {chosen['sensitivity']:.1%} "
                f"with maximal Specificity of {chosen['specificity']:.1%}."
            )
        else:
            # Fallback: pick the threshold with maximum sensitivity
            curve_records.sort(key=lambda r: (r["sensitivity"], r["specificity"]), reverse=True)
            chosen = curve_records[0]
            best_threshold = chosen["threshold"]
            best_score = chosen["sensitivity"]
            explanation = (
                f"Sensitivity-oriented target ({sensitivity_target:.0%}) was not achievable on validation data. "
                f"Falling back to threshold {best_threshold:.3f} providing maximum achievable Sensitivity ({chosen['sensitivity']:.1%})."
            )

    chosen_metrics = calculate_metrics(y_val_true, y_val_prob, threshold=best_threshold)

    return ThresholdSelectionResult(
        criterion=criterion,
        selected_threshold=float(best_threshold),
        criterion_score=float(best_score),
        val_sensitivity=chosen_metrics.recall,
        val_specificity=chosen_metrics.specificity,
        val_f1=chosen_metrics.f1_score,
        val_balanced_accuracy=chosen_metrics.balanced_accuracy,
        explanation=explanation,
        search_grid=grid,
        threshold_metrics=curve_records,
    )


@dataclass(frozen=True)
class BootstrapConfidenceIntervals:
    """Empirical 95% bootstrap confidence intervals for independent test predictions."""

    n_bootstraps: int
    alpha: float
    seed: int
    point_estimates: Dict[str, Optional[float]]
    confidence_intervals: Dict[str, Tuple[Optional[float], Optional[float]]]
    valid_resamples: int
    skipped_resamples: int
    patient_level_uncertainty_caveat: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_bootstrap_confidence_intervals(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    threshold: float = 0.5,
    n_bootstraps: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapConfidenceIntervals:
    """Compute empirical percentile bootstrap confidence intervals on test set predictions.

    Args:
        y_true: Ground truth binary test labels.
        y_prob: Predicted test probabilities for Class 1.
        threshold: Locked threshold chosen on validation data.
        n_bootstraps: Number of bootstrap iterations (default 1000).
        alpha: Significance level (default 0.05 for 95% CI).
        seed: Random seed for deterministic reproducibility.

    Returns:
        BootstrapConfidenceIntervals containing lower and upper 95% percentiles.
    """
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)
    n = len(y_true_arr)

    base_metrics = calculate_metrics(y_true_arr, y_prob_arr, threshold=threshold)
    point_estimates = {
        "accuracy": base_metrics.accuracy,
        "precision": base_metrics.precision,
        "recall": base_metrics.recall,
        "specificity": base_metrics.specificity,
        "f1_score": base_metrics.f1_score,
        "balanced_accuracy": base_metrics.balanced_accuracy,
        "roc_auc": base_metrics.roc_auc,
        "pr_auc": base_metrics.pr_auc,
    }

    metric_keys = list(point_estimates.keys())
    resampled_distributions: Dict[str, List[float]] = {k: [] for k in metric_keys}

    rng = np.random.RandomState(seed)
    valid_count = 0
    skipped_count = 0

    lower_pct = 100.0 * (alpha / 2.0)
    upper_pct = 100.0 * (1.0 - alpha / 2.0)

    for _ in range(n_bootstraps):
        boot_idx = rng.randint(0, n, size=n)
        b_true = y_true_arr[boot_idx]
        b_prob = y_prob_arr[boot_idx]

        # Resample must contain both classes for valid discrimination metrics
        if np.unique(b_true).size < 2:
            skipped_count += 1
            continue

        try:
            bm = calculate_metrics(b_true, b_prob, threshold=threshold)
            valid_count += 1

            for k in metric_keys:
                val = getattr(bm, k)
                if val is not None and math.isfinite(val):
                    resampled_distributions[k].append(float(val))
        except Exception:
            skipped_count += 1

    ci_dict: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
    for k in metric_keys:
        dist = resampled_distributions[k]
        if len(dist) >= 10:
            low = float(np.percentile(dist, lower_pct))
            high = float(np.percentile(dist, upper_pct))
            ci_dict[k] = (low, high)
        else:
            ci_dict[k] = (None, None)

    caveat = (
        "CONFIDENCE INTERVAL CAVEAT: Bootstrap resampling was performed at the technical "
        "record level. Because patient identifiers were anonymized in the raw dataset, "
        "patient-level split independence cannot be formally proven; these confidence "
        "intervals reflect record-level sampling variability and do NOT account for "
        "potential repeat examinations or patient clustering."
    )

    return BootstrapConfidenceIntervals(
        n_bootstraps=n_bootstraps,
        alpha=alpha,
        seed=seed,
        point_estimates=point_estimates,
        confidence_intervals=ci_dict,
        valid_resamples=valid_count,
        skipped_resamples=skipped_count,
        patient_level_uncertainty_caveat=caveat,
    )

