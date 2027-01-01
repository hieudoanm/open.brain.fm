"""Checkpoint serialization helpers."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from .config import OpenBrainModelConfig
from .model import OpenBrainFoundationModel, parameter_summary


def save_checkpoint(
    path: str | Path,
    *,
    model: OpenBrainFoundationModel,
    optimizer: torch.optim.Optimizer | None = None,
    epoch: int = 0,
    step: int = 0,
    metrics: Mapping[str, Any] | None = None,
) -> Path:
    """Write a checkpoint containing model state and the exact model config."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "open-brain-fm-checkpoint-v1",
        "config": model.config.to_dict(),
        "model_state": model.state_dict(),
        "epoch": epoch,
        "step": step,
        "metrics": dict(metrics or {}),
        "summary": parameter_summary(model),
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    torch.save(payload, path)
    metadata = {
        key: value
        for key, value in payload.items()
        if key not in {"model_state", "optimizer_state"}
    }
    path.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    return path


def load_checkpoint(
    path: str | Path, *, map_location: str | torch.device = "cpu"
) -> tuple[OpenBrainFoundationModel, dict[str, Any]]:
    """Load a checkpoint into a new model instance."""
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    config_values = dict(payload["config"])
    # Pre-multimodal checkpoints did not serialize a modality set; they are fMRI checkpoints.
    config_values.setdefault("modalities", ["fmri"])
    config = OpenBrainModelConfig.from_dict(config_values)
    model = OpenBrainFoundationModel(config)
    state = dict(payload["model_state"])
    # Version-1 fMRI-only checkpoints used singular projection/head names. Remap them onto the
    # canonical fMRI entries in the multimodal module dictionaries.
    for old_prefix, new_prefix in (
        ("input_projection", "input_projections.fmri"),
        ("decoder_prediction", "decoder_predictions.fmri"),
    ):
        for suffix in ("weight", "bias"):
            old_key = f"{old_prefix}.{suffix}"
            if old_key in state:
                state[f"{new_prefix}.{suffix}"] = state.pop(old_key)
    current_state = model.state_dict()
    for key in (
        "modality_embeddings",
        "decoder_modality_embeddings",
    ):
        if key not in state and key in current_state:
            state[key] = current_state[key]
    model.load_state_dict(state)
    return model, payload
