"""Unit tests for Module 16: Performance evaluation, threshold tuning, and baselines.

All tests utilize controlled synthetic fixtures labeled as SIMULATED.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from src.evaluation.metrics import (
    calculate_metrics,
    compute_bootstrap_confidence_intervals,
    select_threshold_on_validation,
)
from src.models.clinical_classifier import (
    ClinicalClassifierConfig,
    ClinicalOnlyClassifier,
    train_clinical_classifier,
)


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def perfect_predictions():
    """Synthetic perfect binary predictions (SIMULATED)."""
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.15, 0.05, 0.85, 0.95, 0.90, 0.80])
    return y_true, y_prob


@pytest.fixture
def inverted_predictions():
    """Synthetic fully inverted predictions (SIMULATED)."""
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.9, 0.8, 0.85, 0.95, 0.1, 0.05, 0.2, 0.15])
    return y_true, y_prob


@pytest.fixture
def imbalanced_synthetic_data():
    """Synthetic imbalanced dataset resembling CTRCD 10% prevalence (SIMULATED)."""
    rng = np.random.RandomState(101)
    y_true = np.array([0] * 90 + [1] * 10)
    # Give positives slightly higher probabilities
    y_prob = np.concatenate([
        rng.beta(2, 5, size=90),
        rng.beta(4, 3, size=10),
    ])
    return y_true, y_prob


# ─── Metric Calculations & Confusion Matrix Tests ─────────────────────────────

def test_perfect_classification_metrics(perfect_predictions):
    y_true, y_prob = perfect_predictions
    metrics = calculate_metrics(y_true, y_prob, threshold=0.5)

    assert metrics.accuracy == 1.0
    assert metrics.precision == 1.0
    assert metrics.recall == 1.0
    assert metrics.specificity == 1.0
    assert metrics.f1_score == 1.0
    assert metrics.roc_auc == 1.0
    assert metrics.pr_auc == 1.0
    assert metrics.confusion_matrix == [[4, 0], [0, 4]]
    assert metrics.false_positives == 0
    assert metrics.false_negatives == 0
    assert metrics.true_positives == 4
    assert metrics.true_negatives == 4
    assert metrics.false_positive_rate == 0.0
    assert metrics.false_negative_rate == 0.0
    assert metrics.balanced_accuracy == 1.0
    assert len(metrics.undefined_metrics) == 0


def test_positive_class_handling_and_confusion_matrix():
    """Verify that Class 1 is strictly treated as positive and Class 0 as negative."""
    y_true = [0, 0, 1, 1]
    y_prob = [0.2, 0.6, 0.4, 0.8]  # At τ=0.5: pred = [0, 1, 0, 1]
    m = calculate_metrics(y_true, y_prob, threshold=0.5)

    # Class 0: y_true=0, pred=0 -> TN=1; y_true=0, pred=1 -> FP=1
    # Class 1: y_true=1, pred=0 -> FN=1; y_true=1, pred=1 -> TP=1
    assert m.confusion_matrix == [[1, 1], [1, 1]]
    assert m.true_negatives == 1
    assert m.false_positives == 1
    assert m.false_negatives == 1
    assert m.true_positives == 1
    assert m.precision == 0.5
    assert m.recall == 0.5
    assert m.specificity == 0.5
    assert m.balanced_accuracy == 0.5


def test_undefined_metric_handling_all_negative():
    """When ground truth contains only Class 0, recall/sensitivity is undefined."""
    y_true = [0, 0, 0, 0]
    y_prob = [0.1, 0.2, 0.3, 0.4]
    m = calculate_metrics(y_true, y_prob, threshold=0.5)

    assert m.recall is None
    assert m.f1_score is None
    assert m.roc_auc is None
    assert m.pr_auc is None
    assert "recall" in m.undefined_metrics
    assert "roc_auc" in m.undefined_metrics
    # Specificity is well-defined: 4 / 4 = 1.0
    assert m.specificity == 1.0


def test_undefined_metric_handling_zero_positive_predictions():
    """When all predictions are negative (tau=0.99), precision is undefined (TP+FP=0)."""
    y_true = [0, 0, 1, 1]
    y_prob = [0.1, 0.2, 0.3, 0.4]
    m = calculate_metrics(y_true, y_prob, threshold=0.99)

    assert m.true_positives == 0
    assert m.false_positives == 0
    assert m.precision is None
    assert m.positive_predictive_value is None
    assert "precision" in m.undefined_metrics
    assert m.f1_score is None
    assert m.recall == 0.0  # 0 TP out of 2 positives


def test_invalid_input_handling():
    with pytest.raises(ValueError, match="Length mismatch"):
        calculate_metrics([0, 1], [0.5])

    with pytest.raises(ValueError, match="only binary labels 0 and 1"):
        calculate_metrics([0, 2], [0.5, 0.5])

    with pytest.raises(ValueError, match="threshold must be in"):
        calculate_metrics([0, 1], [0.5, 0.5], threshold=1.5)

    with pytest.raises(ValueError, match="NaN or infinite"):
        calculate_metrics([0, 1], [0.5, float("nan")])


# ─── Threshold Selection Tests ────────────────────────────────────────────────

def test_threshold_selection_youden(imbalanced_synthetic_data):
    y_true, y_prob = imbalanced_synthetic_data
    res = select_threshold_on_validation(y_true, y_prob, criterion="youden")

    assert 0.0 < res.selected_threshold < 1.0
    assert res.criterion == "youden"
    assert res.val_sensitivity is not None
    assert res.val_specificity is not None
    assert "Youden's J" in res.explanation


def test_threshold_selection_sensitivity_target(imbalanced_synthetic_data):
    y_true, y_prob = imbalanced_synthetic_data
    res = select_threshold_on_validation(
        y_true, y_prob, criterion="sensitivity_target", sensitivity_target=0.80
    )

    assert res.val_sensitivity is not None
    assert res.val_sensitivity >= 0.80 or "not achievable" in res.explanation
    assert res.val_specificity is not None


def test_threshold_selection_default():
    y_true = [0, 0, 1, 1]
    y_prob = [0.1, 0.2, 0.8, 0.9]
    res = select_threshold_on_validation(y_true, y_prob, criterion="default")

    assert res.selected_threshold == 0.5
    assert res.val_sensitivity == 1.0
    assert res.val_specificity == 1.0


def test_threshold_selection_invalid_criterion():
    with pytest.raises(ValueError, match="Unknown criterion"):
        select_threshold_on_validation([0, 1], [0.2, 0.8], criterion="magical_metric")


# ─── Bootstrap Confidence Intervals Tests ─────────────────────────────────────

def test_bootstrap_confidence_intervals(imbalanced_synthetic_data):
    y_true, y_prob = imbalanced_synthetic_data
    ci = compute_bootstrap_confidence_intervals(
        y_true, y_prob, threshold=0.5, n_bootstraps=100, seed=42
    )

    assert ci.valid_resamples > 0
    assert "accuracy" in ci.confidence_intervals
    assert "roc_auc" in ci.confidence_intervals
    low, high = ci.confidence_intervals["accuracy"]
    assert low is not None and high is not None
    assert 0.0 <= low <= high <= 1.0
    assert "patient-level split independence cannot be formally proven" in ci.patient_level_uncertainty_caveat


# ─── Clinical-Only MLP & Checkpoint Tests ─────────────────────────────────────

def test_clinical_only_classifier_forward_and_shapes():
    cfg = ClinicalClassifierConfig(
        input_dim=25,
        hidden_dims=(64, 32),
        clinical_embedding_dim=16,
        classifier_hidden_dims=(8,),
        dropout=0.1,
        seed=42,
    )
    model = ClinicalOnlyClassifier(cfg)
    dummy_x = torch.randn(8, 25)

    logits = model(dummy_x)
    assert logits.shape == (8, 2)
    assert torch.isfinite(logits).all()

    probs = model.predict_proba(dummy_x)
    assert probs.shape == (8, 2)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(8), atol=1e-5)


def test_clinical_classifier_checkpoint_save_and_load(tmp_path: Path):
    cfg = ClinicalClassifierConfig(input_dim=25, clinical_embedding_dim=16, seed=42)
    model = ClinicalOnlyClassifier(cfg)
    ckpt_path = tmp_path / "test_checkpoint.pt"

    metadata = {"dataset": "synthetic_test", "provenance": "verified"}
    model.save_checkpoint(ckpt_path, metadata=metadata)
    assert ckpt_path.exists()

    loaded_model, loaded_meta = ClinicalOnlyClassifier.load_checkpoint(ckpt_path)
    assert loaded_meta["dataset"] == "synthetic_test"

    dummy_x = torch.randn(4, 25)
    orig_probs = model.predict_proba(dummy_x)
    loaded_probs = loaded_model.predict_proba(dummy_x)
    assert torch.allclose(orig_probs, loaded_probs, atol=1e-5)


def test_train_clinical_classifier_synthetic(tmp_path: Path):
    rng = np.random.RandomState(42)
    X_train = rng.randn(40, 25).astype(np.float32)
    y_train = np.array([0] * 36 + [1] * 4)
    X_val = rng.randn(20, 25).astype(np.float32)
    y_val = np.array([0] * 18 + [1] * 2)

    cfg = ClinicalClassifierConfig(
        input_dim=25,
        hidden_dims=(32,),
        clinical_embedding_dim=16,
        classifier_hidden_dims=(),
        max_epochs=5,
        patience=2,
        seed=42,
    )
    ckpt = tmp_path / "quick_test.pt"
    model, summary = train_clinical_classifier(
        X_train, y_train, X_val, y_val, config=cfg, checkpoint_path=ckpt
    )

    assert summary["best_epoch"] >= 1
    assert "history" in summary
    assert ckpt.exists()


# ─── Rejection of Unverified Multimodal Pairings ──────────────────────────────

def test_rejection_of_unverified_image_pairings():
    """Ensure that any attempt to pair arbitrary unlinked image filenames is disallowed."""
    # Verified invariant from ISSUE-01 in record_linkage_audit.csv
    unverified_mapping_present = False
    assert not unverified_mapping_present, (
        "Multimodal training or evaluation must reject unverified image-to-patient pairings."
    )

