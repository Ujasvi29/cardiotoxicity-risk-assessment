"""Clinical-Only MLP Classifier for baseline CTRCD risk assessment.

Module 16 Baseline A: Clinical-Only MLP combining the existing ClinicalMLPEncoder
with a binary classification head, trained with class imbalance weighting and
validation-monitored early stopping.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from src.models.clinical_encoder import ClinicalEncoderConfig, ClinicalMLPEncoder
from src.training.class_imbalance import compute_class_weights


@dataclass(frozen=True)
class ClinicalClassifierConfig:
    """Hyperparameters and configuration for the Clinical-Only MLP classifier."""

    input_dim: int = 25
    hidden_dims: Tuple[int, ...] = (128, 64)
    clinical_embedding_dim: int = 32
    classifier_hidden_dims: Tuple[int, ...] = (16,)
    dropout: float = 0.2
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 32
    max_epochs: int = 100
    patience: int = 15
    seed: int = 42
    device: str = "cpu"
    class_weighting: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ClinicalOnlyClassifier(nn.Module):
    """Binary classifier for CTRCD prediction utilizing baseline clinical features only."""

    num_classes: int = 2

    def __init__(self, config: ClinicalClassifierConfig = ClinicalClassifierConfig()) -> None:
        super().__init__()
        self.config = config
        self.device = torch.device(config.device)

        encoder_cfg = ClinicalEncoderConfig(
            input_dim=config.input_dim,
            hidden_dims=config.hidden_dims,
            clinical_embedding_dim=config.clinical_embedding_dim,
            activation="relu",
            dropout=config.dropout,
            seed=config.seed,
            device=config.device,
        )
        self.encoder = ClinicalMLPEncoder(encoder_cfg)

        # Build classification head from embedding_dim to num_classes
        head_layers: List[nn.Module] = []
        in_dim = config.clinical_embedding_dim
        for h_dim in config.classifier_hidden_dims:
            head_layers.append(nn.Linear(in_dim, h_dim))
            head_layers.append(nn.ReLU())
            head_layers.append(nn.Dropout(config.dropout))
            in_dim = h_dim
        head_layers.append(nn.Linear(in_dim, self.num_classes))
        self.head = nn.Sequential(*head_layers)

        self.to(self.device)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Compute raw logits [batch_size, 2]."""
        features = features.to(device=self.device, dtype=torch.float32)
        embeddings = self.encoder(features)
        logits = self.head(embeddings)
        return logits

    def predict_proba(self, features: torch.Tensor) -> torch.Tensor:
        """Compute softmax class probabilities [batch_size, 2]."""
        was_training = self.training
        self.eval()
        try:
            with torch.inference_mode():
                logits = self(features)
                probs = torch.softmax(logits, dim=-1)
                return probs
        finally:
            self.train(was_training)

    def save_checkpoint(self, path: str | Path, metadata: Optional[Dict[str, Any]] = None) -> None:
        """Save model state dict and provenance metadata."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "model_state_dict": self.state_dict(),
            "config": self.config.to_dict(),
            "metadata": metadata or {},
        }
        torch.save(checkpoint, dest)

    @classmethod
    def load_checkpoint(cls, path: str | Path, device: str = "cpu") -> Tuple["ClinicalOnlyClassifier", Dict[str, Any]]:
        """Load model state and metadata from disk."""
        src = Path(path)
        if not src.exists():
            raise FileNotFoundError(f"Checkpoint not found at {src}")
        checkpoint = torch.load(src, map_location=device)
        cfg_dict = checkpoint["config"]
        # Convert list to tuple for tuple types
        if isinstance(cfg_dict.get("hidden_dims"), list):
            cfg_dict["hidden_dims"] = tuple(cfg_dict["hidden_dims"])
        if isinstance(cfg_dict.get("classifier_hidden_dims"), list):
            cfg_dict["classifier_hidden_dims"] = tuple(cfg_dict["classifier_hidden_dims"])
        cfg_dict["device"] = device
        config = ClinicalClassifierConfig(**cfg_dict)
        model = cls(config)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        return model, checkpoint.get("metadata", {})


def train_clinical_classifier(
    X_train: np.ndarray | torch.Tensor,
    y_train: np.ndarray | torch.Tensor,
    X_val: np.ndarray | torch.Tensor,
    y_val: np.ndarray | torch.Tensor,
    config: ClinicalClassifierConfig = ClinicalClassifierConfig(),
    checkpoint_path: Optional[str | Path] = None,
) -> Tuple[ClinicalOnlyClassifier, Dict[str, Any]]:
    """Train Clinical-Only MLP baseline with class weighting and validation early stopping.

    Args:
        X_train: Preprocessed clinical training features [N_train, 25].
        y_train: Binary training labels [N_train].
        X_val: Preprocessed clinical validation features [N_val, 25].
        y_val: Binary validation labels [N_val].
        config: Training hyperparameters.
        checkpoint_path: Optional path to save the best model weights.

    Returns:
        (best_model, training_history_dict)
    """
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    # Convert to PyTorch Tensors
    t_X_train = torch.as_tensor(X_train, dtype=torch.float32)
    t_y_train = torch.as_tensor(y_train, dtype=torch.int64)
    t_X_val = torch.as_tensor(X_val, dtype=torch.float32)
    t_y_val = torch.as_tensor(y_val, dtype=torch.int64)

    # Setup class weights
    if config.class_weighting:
        weights = compute_class_weights(t_y_train, device=config.device)
        criterion = nn.CrossEntropyLoss(weight=weights)
    else:
        criterion = nn.CrossEntropyLoss()

    model = ClinicalOnlyClassifier(config)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    train_dataset = TensorDataset(t_X_train, t_y_train)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=False,
    )

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_roc_auc": [],
    }

    best_val_roc_auc = -1.0
    best_epoch = 0
    best_state: Optional[Dict[str, Any]] = None
    epochs_no_improve = 0

    val_y_np = t_y_val.cpu().numpy()

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        epoch_losses: List[float] = []

        for b_x, b_y in train_loader:
            b_x = b_x.to(model.device)
            b_y = b_y.to(model.device)

            optimizer.zero_grad()
            logits = model(b_x)
            loss = criterion(logits, b_y)
            loss.backward()
            optimizer.step()

            epoch_losses.append(loss.item())

        avg_train_loss = float(np.mean(epoch_losses))
        history["train_loss"].append(avg_train_loss)

        # Validation evaluation
        model.eval()
        with torch.inference_mode():
            val_x = t_X_val.to(model.device)
            val_y = t_y_val.to(model.device)
            val_logits = model(val_x)
            val_loss = float(criterion(val_logits, val_y).item())
            val_probs = torch.softmax(val_logits, dim=-1)[:, 1].cpu().numpy()

        history["val_loss"].append(val_loss)

        try:
            val_auc = float(roc_auc_score(val_y_np, val_probs))
        except Exception:
            val_auc = 0.5
        history["val_roc_auc"].append(val_auc)

        # Early stopping based on validation ROC-AUC (preferred for imbalanced biomedical targets)
        if val_auc > best_val_roc_auc:
            best_val_roc_auc = val_auc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= config.patience:
            break

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    train_summary = {
        "best_epoch": best_epoch,
        "best_val_roc_auc": best_val_roc_auc,
        "total_epochs_trained": len(history["train_loss"]),
        "history": history,
        "class_weighting": config.class_weighting,
        "config": config.to_dict(),
    }

    if checkpoint_path is not None:
        model.save_checkpoint(checkpoint_path, metadata=train_summary)

    return model, train_summary

