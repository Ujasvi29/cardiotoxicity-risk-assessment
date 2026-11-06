"""Architectural components and strategies for missing-modality robustness.

Module 17:
- Modality availability mask representations.
- Modality-Aware Attention Fusion with masked attention and gating bypass.
- Modality Dropout layer for training-time fault-tolerance.
- Robust Multimodal Classifier supporting partial inputs.
- Single-Modality Fallback Router directing requests to dedicated models.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from src.models.attention_gated_fusion import AttentionGatedFusion, AttentionGatedFusionConfig
from src.models.clinical_classifier import ClinicalOnlyClassifier
from src.models.multimodal_classifier import CTRCD_CLASS_LABELS, MultimodalClassifierConfig


@dataclass(frozen=True)
class ModalityAvailabilityMask:
    """Explicit indicator of modality presence across a batch."""

    image_available: torch.Tensor  # Boolean or float Tensor [B, 1] or [B]
    clinical_available: torch.Tensor  # Boolean or float Tensor [B, 1] or [B]

    def to_tensor(self) -> torch.Tensor:
        """Return combined mask tensor of shape [B, 2] where column 0=img, 1=clin."""
        img_m = self.image_available.view(-1, 1).to(torch.float32)
        clin_m = self.clinical_available.view(-1, 1).to(torch.float32)
        return torch.cat((img_m, clin_m), dim=1)


class ModalityAwareAttentionFusion(nn.Module):
    """Attention-gated fusion equipped with explicit modality-availability masking.

    Addresses the fatal flaws of naive zero-masking:
    1. If image is missing (mask [0, 1]), attention explicitly assigns weight 0 to image
       and 1 to clinical, preventing uncalibrated softmax probability mass assignment.
    2. The coordinate gate is bypassed so that the available modality is preserved
       without being degraded by projections of zero vectors.
    3. Guarantees that at least one modality is present for every record.
    """

    def __init__(self, config: AttentionGatedFusionConfig = AttentionGatedFusionConfig()) -> None:
        super().__init__()
        self.config = config
        self.device = torch.device(config.device)

        self.image_projection = nn.Identity() if config.image_dim == config.fusion_dim else nn.Linear(config.image_dim, config.fusion_dim)
        self.clinical_projection = nn.Identity() if config.clinical_dim == config.fusion_dim else nn.Linear(config.clinical_dim, config.fusion_dim)
        self.attention_hidden = nn.Linear(config.fusion_dim, config.fusion_dim)
        self.attention_score = nn.Linear(config.fusion_dim, 1, bias=False)
        self.gate = nn.Linear(2 * config.fusion_dim, config.fusion_dim)
        self.output_projection = nn.Identity() if config.output_dim == config.fusion_dim else nn.Linear(config.fusion_dim, config.output_dim)

        self.to(self.device)

    def forward(
        self,
        image_embeddings: torch.Tensor,
        clinical_embeddings: torch.Tensor,
        availability_mask: Optional[torch.Tensor] = None,
        *,
        return_details: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Fuse multimodal embeddings using explicit modality availability masks.

        Args:
            image_embeddings: Tensor of shape [B, image_dim].
            clinical_embeddings: Tensor of shape [B, clinical_dim].
            availability_mask: Optional Tensor of shape [B, 2] (col 0: image, col 1: clinical).
                               Values must be 1.0 (available) or 0.0 (missing).
                               If None, assumes both modalities are available for all samples.
            return_details: If True, returns attention weights, gate, and availability diagnostics.
        """
        batch_size = image_embeddings.shape[0]
        if clinical_embeddings.shape[0] != batch_size:
            raise ValueError("image and clinical embedding batches must have the same batch size.")

        # Default mask: both available
        if availability_mask is None:
            mask = torch.ones(batch_size, 2, dtype=torch.float32, device=self.device)
        else:
            mask = availability_mask.to(device=self.device, dtype=torch.float32)
            if mask.ndim != 2 or mask.shape != (batch_size, 2):
                raise ValueError(f"availability_mask must have shape [{batch_size}, 2], got {tuple(mask.shape)}")

        # Validation: Reject records where BOTH modalities are missing
        both_missing = (mask[:, 0] == 0) & (mask[:, 1] == 0)
        if both_missing.any():
            invalid_indices = torch.where(both_missing)[0].tolist()
            raise ValueError(
                f"Modality-aware fusion requires at least one available modality per record. "
                f"Found samples with both modalities missing at batch indices: {invalid_indices}"
            )

        img_proj = self.image_projection(image_embeddings.to(device=self.device, dtype=torch.float32))
        clin_proj = self.clinical_projection(clinical_embeddings.to(device=self.device, dtype=torch.float32))

        # Modality tokens [B, 2, D]
        tokens = torch.stack((img_proj, clin_proj), dim=1)
        raw_scores = self.attention_score(torch.tanh(self.attention_hidden(tokens))).squeeze(-1)  # [B, 2]

        # Apply availability masking to attention scores before softmax
        # If a modality is unavailable (mask == 0), set score to large negative value (-1e9)
        large_neg = -1e9
        masked_scores = raw_scores.clone()
        masked_scores[:, 0] = torch.where(mask[:, 0] > 0, raw_scores[:, 0], torch.tensor(large_neg, device=self.device))
        masked_scores[:, 1] = torch.where(mask[:, 1] > 0, raw_scores[:, 1], torch.tensor(large_neg, device=self.device))

        attention_weights = torch.softmax(masked_scores, dim=1)  # [B, 2]

        # Coordinate-wise gating
        raw_gate = torch.sigmoid(self.gate(torch.cat((img_proj, clin_proj), dim=1)))  # [B, D]

        # Fused vector computation based on availability conditions
        # Case 1: Both available -> Standard attention-gated fusion
        standard_fused = (
            attention_weights[:, 0:1] * raw_gate * img_proj +
            attention_weights[:, 1:2] * (1.0 - raw_gate) * clin_proj
        )

        # Case 2: Image missing, clinical available (mask [0, 1]) -> Pure clinical projection bypass
        # Case 3: Clinical missing, image available (mask [1, 0]) -> Pure image projection bypass
        is_both = (mask[:, 0] > 0) & (mask[:, 1] > 0)
        is_clin_only = (mask[:, 0] == 0) & (mask[:, 1] > 0)
        is_img_only = (mask[:, 0] > 0) & (mask[:, 1] == 0)

        fused_shared = torch.zeros_like(img_proj)
        if is_both.any():
            fused_shared[is_both] = standard_fused[is_both]
        if is_clin_only.any():
            fused_shared[is_clin_only] = clin_proj[is_clin_only]
        if is_img_only.any():
            fused_shared[is_img_only] = img_proj[is_img_only]

        fused = self.output_projection(fused_shared)

        if not torch.isfinite(fused).all():
            raise RuntimeError("ModalityAwareAttentionFusion produced non-finite values.")

        if return_details:
            return {
                "fused": fused,
                "attention_weights": attention_weights,
                "gate": raw_gate,
                "availability_mask": mask,
            }
        return fused


class ModalityDropout(nn.Module):
    """Randomly drop out an entire modality during training to promote fault tolerance.

    Invariants:
    1. Active strictly during model.train() mode.
    2. Disabled during model.eval() mode (deterministic test-time behavior).
    3. Never drops both modalities simultaneously to maintain supervision signal.
    """

    def __init__(self, p_image_drop: float = 0.2, p_clinical_drop: float = 0.2) -> None:
        super().__init__()
        if not (0.0 <= p_image_drop < 1.0) or not (0.0 <= p_clinical_drop < 1.0):
            raise ValueError("Modality dropout probabilities must be in [0.0, 1.0).")
        self.p_image_drop = p_image_drop
        self.p_clinical_drop = p_clinical_drop

    def forward(
        self,
        image_embeddings: torch.Tensor,
        clinical_embeddings: torch.Tensor,
        input_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply stochastic modality omission if training.

        Returns:
            (masked_image_embeddings, masked_clinical_embeddings, effective_mask)
        """
        batch_size = image_embeddings.shape[0]
        device = image_embeddings.device

        if input_mask is None:
            mask = torch.ones(batch_size, 2, dtype=torch.float32, device=device)
        else:
            mask = input_mask.clone().to(device=device, dtype=torch.float32)

        # In evaluation mode, pass through unchanged
        if not self.training:
            return image_embeddings, clinical_embeddings, mask

        # During training, sample Bernoulli drops per instance
        r_img = torch.rand(batch_size, device=device)
        r_clin = torch.rand(batch_size, device=device)

        drop_img = (r_img < self.p_image_drop) & (mask[:, 0] > 0)
        drop_clin = (r_clin < self.p_clinical_drop) & (mask[:, 1] > 0)

        # Invariant: If both were sampled to drop, randomly retain one
        both_drop = drop_img & drop_clin
        if both_drop.any():
            coin = torch.rand(batch_size, device=device) < 0.5
            drop_img = drop_img & ~(both_drop & coin)
            drop_clin = drop_clin & ~(both_drop & ~coin)

        effective_mask = mask.clone()
        effective_mask[drop_img, 0] = 0.0
        effective_mask[drop_clin, 1] = 0.0

        # Zero out the dropped embeddings for numerical safety
        out_img = image_embeddings.clone()
        out_clin = clinical_embeddings.clone()
        out_img[drop_img] = 0.0
        out_clin[drop_clin] = 0.0

        return out_img, out_clin, effective_mask


class RobustMultimodalClassifier(nn.Module):
    """End-to-end multimodal classifier equipped with missing-modality handling.

    Integrates ModalityAwareAttentionFusion and ModalityDropout.
    """

    num_classes: int = 2

    def __init__(
        self,
        fusion_config: AttentionGatedFusionConfig = AttentionGatedFusionConfig(),
        classifier_config: MultimodalClassifierConfig = MultimodalClassifierConfig(),
        modality_dropout_prob: float = 0.2,
    ) -> None:
        super().__init__()
        self.fusion = ModalityAwareAttentionFusion(fusion_config)
        self.modality_dropout = ModalityDropout(
            p_image_drop=modality_dropout_prob,
            p_clinical_drop=modality_dropout_prob,
        )

        in_dim = fusion_config.output_dim
        widths = (in_dim, *classifier_config.hidden_dims, self.num_classes)
        layers: List[nn.Module] = []
        for left, right in zip(widths[:-1], widths[1:]):
            layers.append(nn.Linear(left, right))
            if right != self.num_classes:
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(classifier_config.dropout))
        self.classifier = nn.Sequential(*layers)
        self.to(fusion_config.device)

    def forward(
        self,
        image_embeddings: Optional[torch.Tensor] = None,
        clinical_embeddings: Optional[torch.Tensor] = None,
        availability_mask: Optional[torch.Tensor] = None,
        *,
        return_diagnostics: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Compute logits [B, 2] under complete or partial modality inputs."""
        device = self.fusion.device

        # Infer mask and fill dummy zero tensors if input is None
        if image_embeddings is None and clinical_embeddings is None:
            raise ValueError("At least one modality embedding must be provided.")

        batch_size = (
            clinical_embeddings.shape[0] if clinical_embeddings is not None else image_embeddings.shape[0]
        )

        if image_embeddings is None:
            img_t = torch.zeros(batch_size, self.fusion.config.image_dim, device=device)
            mask_img = torch.zeros(batch_size, 1, device=device)
        else:
            img_t = image_embeddings.to(device)
            mask_img = torch.ones(batch_size, 1, device=device)

        if clinical_embeddings is None:
            clin_t = torch.zeros(batch_size, self.fusion.config.clinical_dim, device=device)
            mask_clin = torch.zeros(batch_size, 1, device=device)
        else:
            clin_t = clinical_embeddings.to(device)
            mask_clin = torch.ones(batch_size, 1, device=device)

        if availability_mask is None:
            mask = torch.cat((mask_img, mask_clin), dim=1)
        else:
            mask = availability_mask.to(device)

        # Apply modality dropout in training mode
        img_t, clin_t, eff_mask = self.modality_dropout(img_t, clin_t, mask)

        fused = self.fusion(img_t, clin_t, eff_mask, return_details=return_diagnostics)

        if return_diagnostics:
            assert isinstance(fused, dict)
            logits = self.classifier(fused["fused"])
            return {
                "logits": logits,
                "attention_weights": fused["attention_weights"],
                "gate": fused["gate"],
                "effective_mask": eff_mask,
            }

        assert isinstance(fused, torch.Tensor)
        return self.classifier(fused)

    def predict_proba(
        self,
        image_embeddings: Optional[torch.Tensor] = None,
        clinical_embeddings: Optional[torch.Tensor] = None,
        availability_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute softmax probabilities [B, 2] in inference mode."""
        was_training = self.training
        self.eval()
        try:
            with torch.inference_mode():
                logits = self(image_embeddings, clinical_embeddings, availability_mask)
                return torch.softmax(logits, dim=-1)
        finally:
            self.train(was_training)


@dataclass(frozen=True)
class FallbackRoutingResult:
    """Detailed record of the fallback router's decision and output."""

    probabilities: np.ndarray  # [B, 2]
    predicted_class: np.ndarray  # [B]
    model_invoked: str
    routing_path: str
    is_fallback: bool
    missing_modality: Optional[str]
    notes: str


class MissingModalityFallbackRouter:
    """Clinical decision router directing requests to appropriate models.

    Rule Engine:
    1. Both modalities available -> Routes to RobustMultimodalClassifier.
    2. Image missing, clinical available -> Routes to dedicated ClinicalOnlyClassifier (Module 16).
    3. Clinical missing, image available -> Routes to ImageOnly model if available, else reports BLOCKED.
    4. Both missing -> Raises ValueError.
    """

    def __init__(
        self,
        clinical_model: Optional[ClinicalOnlyClassifier] = None,
        multimodal_model: Optional[RobustMultimodalClassifier] = None,
    ) -> None:
        self.clinical_model = clinical_model
        self.multimodal_model = multimodal_model

    def route_and_predict(
        self,
        clinical_features: Optional[Union[np.ndarray, torch.Tensor]] = None,
        image_features: Optional[Union[np.ndarray, torch.Tensor]] = None,
        threshold: float = 0.5,
    ) -> FallbackRoutingResult:
        """Route input data to the appropriate model based on modality availability."""
        has_clinical = clinical_features is not None
        has_image = image_features is not None

        if not has_clinical and not has_image:
            raise ValueError("Router received no data: both clinical and image features are None.")

        # Path 1: Clinical Available, Image Missing -> Dedicated Clinical-Only Fallback
        if has_clinical and not has_image:
            if self.clinical_model is None:
                raise RuntimeError("Clinical fallback model requested but not configured in router.")

            c_t = torch.as_tensor(clinical_features, dtype=torch.float32)
            probs_t = self.clinical_model.predict_proba(c_t)
            probs = probs_t.cpu().numpy()
            preds = (probs[:, 1] >= threshold).astype(int)

            return FallbackRoutingResult(
                probabilities=probs,
                predicted_class=preds,
                model_invoked="ClinicalOnlyClassifier (Module 16 Checkpoint)",
                routing_path="FALLBACK_CLINICAL_ONLY",
                is_fallback=True,
                missing_modality="image",
                notes="TDI Doppler image missing; routed cleanly to separately trained and validated Clinical-Only MLP.",
            )

        # Path 2: Image Available, Clinical Missing -> Image-Only Fallback
        if has_image and not has_clinical:
            # Under dataset ISSUE-01, real image modeling is blocked
            raise NotImplementedError(
                "Image-only fallback is scientifically BLOCKED: "
                "No verified image-to-outcome mapping exists in the dataset (ISSUE-01)."
            )

        # Path 3: Both Modalities Available -> Multimodal Model
        assert has_clinical and has_image
        if self.multimodal_model is None:
            raise RuntimeError("Multimodal model requested but not configured in router.")

        c_t = torch.as_tensor(clinical_features, dtype=torch.float32)
        i_t = torch.as_tensor(image_features, dtype=torch.float32)
        probs_t = self.multimodal_model.predict_proba(i_t, c_t)
        probs = probs_t.cpu().numpy()
        preds = (probs[:, 1] >= threshold).astype(int)

        return FallbackRoutingResult(
            probabilities=probs,
            predicted_class=preds,
            model_invoked="RobustMultimodalClassifier",
            routing_path="COMPLETE_MULTIMODAL_FUSION",
            is_fallback=False,
            missing_modality=None,
            notes="Both modalities available; full multimodal attention-gated fusion executed.",
        )

