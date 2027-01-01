"""Serializable model configuration and size presets."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from .modalities import DEFAULT_MODALITIES, normalize_modalities


@dataclass(frozen=True, slots=True)
class OpenBrainModelConfig:
    """Configuration of the masked spatiotemporal transformer.

    All supported modalities are enabled by default. The fMRI patch-grid fields target fsLR 91k
    grayordinates: ceil(91282 / 128) = 714 channels in each of 128 spatial patches, and two
    one-second volumes in each of eight temporal patches. Non-fMRI modalities use the canonical
    sensor-channel patch contracts in ``stroke_model.modalities``.
    """

    spatial_patch_size: int = 714
    time_patch_size: int = 2
    max_spatial_patches: int = 128
    max_time_patches: int = 8
    embed_dim: int = 768
    encoder_depth: int = 12
    encoder_heads: int = 12
    decoder_dim: int = 384
    decoder_depth: int = 4
    decoder_heads: int = 6
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    mask_ratio: float = 0.75
    mask_zero_targets: bool = True
    layer_norm_eps: float = 1e-6
    modalities: tuple[str, ...] = DEFAULT_MODALITIES
    coordinate_positions: bool = True
    coord_noise_std: float = 0.0
    spatially_ordered_patching: bool = True
    loss_type: str = "auto"
    frequency_loss_weight: float = 0.5
    logstd_loss_weight: float = 1.0
    secondary_loss_weight: float = 0.5
    symmetric_masking: bool = False
    position_frequencies: int = 3

    def __post_init__(self) -> None:
        object.__setattr__(self, "modalities", normalize_modalities(list(self.modalities)))

    @property
    def patch_dim(self) -> int:
        return self.spatial_patch_size * self.time_patch_size

    def validate(self) -> None:
        positive = {
            "spatial_patch_size": self.spatial_patch_size,
            "time_patch_size": self.time_patch_size,
            "max_spatial_patches": self.max_spatial_patches,
            "max_time_patches": self.max_time_patches,
            "embed_dim": self.embed_dim,
            "encoder_depth": self.encoder_depth,
            "encoder_heads": self.encoder_heads,
            "decoder_dim": self.decoder_dim,
            "decoder_depth": self.decoder_depth,
            "decoder_heads": self.decoder_heads,
        }
        invalid = [name for name, value in positive.items() if value <= 0]
        if invalid:
            raise ValueError(f"configuration values must be positive: {invalid}")
        if self.embed_dim % self.encoder_heads:
            raise ValueError("embed_dim must be divisible by encoder_heads")
        if self.decoder_dim % self.decoder_heads:
            raise ValueError("decoder_dim must be divisible by decoder_heads")
        if not 0 <= self.mask_ratio < 1:
            raise ValueError("mask_ratio must be in [0, 1)")
        if self.loss_type not in {"auto", "mse", "smooth_l1"}:
            raise ValueError("loss_type must be 'auto', 'mse', or 'smooth_l1'")
        for name in (
            "frequency_loss_weight",
            "logstd_loss_weight",
            "secondary_loss_weight",
            "coord_noise_std",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.position_frequencies <= 0:
            raise ValueError("position_frequencies must be positive")
        normalize_modalities(list(self.modalities))

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> OpenBrainModelConfig:
        names = {field.name for field in fields(cls)}
        unknown = sorted(set(values) - names)
        if unknown:
            raise ValueError(f"unknown OpenBrainModelConfig fields: {unknown}")
        config = cls(**dict(values))
        config.validate()
        return config

    @classmethod
    def from_json(cls, path: str | Path) -> OpenBrainModelConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


StrokeModelConfig = OpenBrainModelConfig


_PRESET_OVERRIDES: dict[str, dict[str, Any]] = {
    "smoke": {
        "spatial_patch_size": 16,
        "time_patch_size": 2,
        "max_spatial_patches": 8,
        "max_time_patches": 8,
        "embed_dim": 64,
        "encoder_depth": 2,
        "encoder_heads": 4,
        "decoder_dim": 32,
        "decoder_depth": 1,
        "decoder_heads": 4,
        "mask_ratio": 0.5,
        "dropout": 0.0,
    },
    "xtiny": {
        "embed_dim": 128,
        "encoder_depth": 6,
        "encoder_heads": 8,
        "decoder_dim": 96,
        "decoder_depth": 2,
        "decoder_heads": 4,
    },
    "tiny": {
        "embed_dim": 192,
        "encoder_depth": 12,
        "encoder_heads": 12,
        "decoder_dim": 128,
        "decoder_depth": 4,
        "decoder_heads": 4,
    },
    "small": {
        "embed_dim": 384,
        "encoder_depth": 12,
        "encoder_heads": 6,
        "decoder_dim": 192,
        "decoder_depth": 4,
        "decoder_heads": 6,
    },
    "base": {},
    "large": {
        "embed_dim": 1024,
        "encoder_depth": 24,
        "encoder_heads": 16,
        "decoder_dim": 512,
        "decoder_depth": 8,
        "decoder_heads": 8,
    },
}


def get_preset(name: str) -> OpenBrainModelConfig:
    """Return a named size preset."""
    if name not in _PRESET_OVERRIDES:
        raise ValueError(f"unknown preset {name!r}; choose one of {sorted(_PRESET_OVERRIDES)}")
    return OpenBrainModelConfig.from_dict(_PRESET_OVERRIDES[name])
