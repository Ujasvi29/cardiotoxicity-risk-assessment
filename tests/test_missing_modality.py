"""Unit tests for Module 17: Missing-modality handling, fusion masks, dropout, and fallback.

ALL FIXTURES USE SYNTHETIC TENSORS LABELED AS:
SIMULATED TECHNICAL DEMONSTRATION — NOT REAL PATIENT DATA.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.attention_gated_fusion import AttentionGatedFusionConfig
from src.models.clinical_classifier import ClinicalClassifierConfig, ClinicalOnlyClassifier
from src.models.missing_modality import (
    FallbackRoutingResult,
    MissingModalityFallbackRouter,
    ModalityAvailabilityMask,
    ModalityAwareAttentionFusion,
    ModalityDropout,
    RobustMultimodalClassifier,
)


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def synthetic_batch():
    """Controlled synthetic batch fixtures (SIMULATED)."""
    batch_size = 8
    img_dim = 1280
    clin_dim = 32
    torch.manual_seed(42)
    img_embeddings = torch.randn(batch_size, img_dim)
    clin_embeddings = torch.randn(batch_size, clin_dim)
    return img_embeddings, clin_embeddings


# ─── Modality-Aware Fusion & Availability Mask Tests ─────────────────────────

def test_both_modalities_available(synthetic_batch):
    img_t, clin_t = synthetic_batch
    fusion = ModalityAwareAttentionFusion()
    mask = torch.ones(8, 2)

    details = fusion(img_t, clin_t, availability_mask=mask, return_details=True)
    assert isinstance(details, dict)
    assert details["fused"].shape == (8, 128)
    assert details["attention_weights"].shape == (8, 2)
    assert torch.isfinite(details["fused"]).all()
    # Weights should sum to 1.0
    assert torch.allclose(details["attention_weights"].sum(dim=1), torch.ones(8), atol=1e-5)


def test_image_modality_missing(synthetic_batch):
    img_t, clin_t = synthetic_batch
    fusion = ModalityAwareAttentionFusion()
    # Image missing: mask column 0 is 0.0, column 1 is 1.0
    mask = torch.zeros(8, 2)
    mask[:, 1] = 1.0

    zeros_img = torch.zeros_like(img_t)
    details = fusion(zeros_img, clin_t, availability_mask=mask, return_details=True)

    # Invariant: Attention weight for missing image must be exactly 0.0
    assert torch.allclose(details["attention_weights"][:, 0], torch.zeros(8), atol=1e-4)
    # Attention weight for available clinical must be exactly 1.0
    assert torch.allclose(details["attention_weights"][:, 1], torch.ones(8), atol=1e-4)
    # Output must be pure projection of clinical embedding
    expected_fused = fusion.clinical_projection(clin_t)
    assert torch.allclose(details["fused"], expected_fused, atol=1e-5)


def test_clinical_modality_missing(synthetic_batch):
    img_t, clin_t = synthetic_batch
    fusion = ModalityAwareAttentionFusion()
    # Clinical missing: mask column 0 is 1.0, column 1 is 0.0
    mask = torch.zeros(8, 2)
    mask[:, 0] = 1.0

    zeros_clin = torch.zeros_like(clin_t)
    details = fusion(img_t, zeros_clin, availability_mask=mask, return_details=True)

    # Invariant: Attention weight for missing clinical must be 0.0
    assert torch.allclose(details["attention_weights"][:, 1], torch.zeros(8), atol=1e-4)
    # Attention weight for image must be 1.0
    assert torch.allclose(details["attention_weights"][:, 0], torch.ones(8), atol=1e-4)
    # Output must be pure projection of image embedding
    expected_fused = fusion.image_projection(img_t)
    assert torch.allclose(details["fused"], expected_fused, atol=1e-5)


def test_both_modalities_missing_rejection(synthetic_batch):
    img_t, clin_t = synthetic_batch
    fusion = ModalityAwareAttentionFusion()
    # Invalid mask: both modalities are missing for some samples
    mask = torch.zeros(8, 2)

    with pytest.raises(ValueError, match="at least one available modality per record"):
        fusion(img_t, clin_t, availability_mask=mask)


def test_fusion_input_validation(synthetic_batch):
    img_t, clin_t = synthetic_batch
    fusion = ModalityAwareAttentionFusion()

    # Batch size mismatch
    with pytest.raises(ValueError, match="same batch size"):
        fusion(img_t[:4], clin_t[:8])

    # Wrong mask shape
    with pytest.raises(ValueError, match="availability_mask must have shape"):
        fusion(img_t, clin_t, availability_mask=torch.ones(8, 3))


# ─── Modality Dropout Tests ───────────────────────────────────────────────────

def test_modality_dropout_training_behavior(synthetic_batch):
    img_t, clin_t = synthetic_batch
    dropout = ModalityDropout(p_image_drop=0.5, p_clinical_drop=0.5)
    dropout.train()  # Active in training mode

    torch.manual_seed(101)
    out_img, out_clin, eff_mask = dropout(img_t, clin_t)

    assert out_img.shape == img_t.shape
    assert out_clin.shape == clin_t.shape
    assert eff_mask.shape == (8, 2)
    # Invariant: Never drop both modalities for the same sample
    both_dropped = (eff_mask[:, 0] == 0) & (eff_mask[:, 1] == 0)
    assert not both_dropped.any(), "ModalityDropout dropped both modalities simultaneously!"


def test_modality_dropout_disabled_during_evaluation(synthetic_batch):
    img_t, clin_t = synthetic_batch
    dropout = ModalityDropout(p_image_drop=0.8, p_clinical_drop=0.8)
    dropout.eval()  # Strictly disabled in eval mode

    out_img, out_clin, eff_mask = dropout(img_t, clin_t)

    assert torch.allclose(out_img, img_t)
    assert torch.allclose(out_clin, clin_t)
    assert torch.allclose(eff_mask, torch.ones(8, 2))


# ─── Robust Multimodal Classifier Tests ───────────────────────────────────────

def test_robust_classifier_forward_and_shapes(synthetic_batch):
    img_t, clin_t = synthetic_batch
    model = RobustMultimodalClassifier()
    model.eval()

    # Both available
    logits_both = model(img_t, clin_t)
    assert logits_both.shape == (8, 2)
    assert torch.isfinite(logits_both).all()

    # Image missing (None passed)
    logits_no_img = model(image_embeddings=None, clinical_embeddings=clin_t)
    assert logits_no_img.shape == (8, 2)
    assert torch.isfinite(logits_no_img).all()

    # Clinical missing (None passed)
    logits_no_clin = model(image_embeddings=img_t, clinical_embeddings=None)
    assert logits_no_clin.shape == (8, 2)
    assert torch.isfinite(logits_no_clin).all()

    # Both missing -> Rejection
    with pytest.raises(ValueError, match="At least one modality embedding must be provided"):
        model(image_embeddings=None, clinical_embeddings=None)


def test_robust_classifier_predict_proba(synthetic_batch):
    img_t, clin_t = synthetic_batch
    model = RobustMultimodalClassifier()
    probs = model.predict_proba(img_t, clin_t)

    assert probs.shape == (8, 2)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(8), atol=1e-5)
    assert (probs >= 0.0).all() and (probs <= 1.0).all()


# ─── Fallback Router Tests ───────────────────────────────────────────────────

def test_fallback_router_clinical_fallback(synthetic_batch):
    _, clin_t = synthetic_batch
    dummy_clin_model = ClinicalOnlyClassifier(ClinicalClassifierConfig(input_dim=25, clinical_embedding_dim=16))
    dummy_x_clin_raw = torch.randn(8, 25)

    router = MissingModalityFallbackRouter(clinical_model=dummy_clin_model)
    res = router.route_and_predict(clinical_features=dummy_x_clin_raw, image_features=None, threshold=0.5)

    assert isinstance(res, FallbackRoutingResult)
    assert res.is_fallback is True
    assert res.missing_modality == "image"
    assert res.routing_path == "FALLBACK_CLINICAL_ONLY"
    assert res.probabilities.shape == (8, 2)
    assert res.predicted_class.shape == (8,)


def test_fallback_router_both_missing():
    router = MissingModalityFallbackRouter()
    with pytest.raises(ValueError, match="Router received no data"):
        router.route_and_predict(clinical_features=None, image_features=None)


def test_fallback_router_image_only_blocked():
    router = MissingModalityFallbackRouter()
    with pytest.raises(NotImplementedError, match="scientifically BLOCKED"):
        router.route_and_predict(clinical_features=None, image_features=torch.randn(4, 1280))


# ─── Data Invariant Tests ─────────────────────────────────────────────────────

def test_no_fabricated_image_alignment():
    """Ensure that the codebase does not infer patient ID from image filename."""
    import pandas as pd
    from pathlib import Path
    audit_file = Path("data/processed/mapping/record_linkage_audit.csv")
    assert audit_file.exists(), "record_linkage_audit.csv missing"
    df = pd.read_csv(audit_file)
    assert df["functional_image_link_status"].isin(["unverified", "not_applicable"]).all()
