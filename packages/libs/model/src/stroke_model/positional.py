"""Coordinate-based positional encoding for montage-aware brain-signal tokens.

Implements the 4D Fourier position-encoding strategy described by REVE and used in
similar form by Universal Brain Model, LUNA, and BrainOmni: sensor coordinates
(x, y, z) plus a temporal patch index are encoded with multi-frequency sinusoidal
features and combined with a learnable linear adjustment, so the model can consume
arbitrary channel layouts and sequence lengths instead of fixed embedding tables.
"""

from __future__ import annotations

import math

import torch
from torch import nn


def fourier_features_4d(positions: torch.Tensor, n_freq: int = 3) -> torch.Tensor:
    """Encode ``(..., 4)`` coordinates as Cartesian-product Fourier features.

    Each of the four coordinates is scaled into a comparable range before encoding.
    The output dimension is ``2 * n_freq**4``: every combination of one frequency per
    dimension contributes one sine and one cosine feature, which produces a hierarchical
    periodic encoding where position differences translate into smooth phase shifts.
    """
    if positions.shape[-1] != 4:
        raise ValueError(f"positions must end in 4 coordinates, got shape {tuple(positions.shape)}")
    if n_freq <= 0:
        raise ValueError("n_freq must be positive")
    base = torch.arange(n_freq, device=positions.device, dtype=positions.dtype)
    scales = torch.pow(2.0, base)
    grids = torch.meshgrid(scales, scales, scales, scales, indexing="ij")
    freq = torch.stack([grid.reshape(-1) for grid in grids], dim=-1)  # (n_freq^4, 4)
    angles = positions.unsqueeze(-2) * freq * math.pi  # (..., n_freq^4, 4)
    angles = angles.sum(dim=-1)  # (..., n_freq^4)
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class FourierPositionEncoder(nn.Module):
    """Project 4D coordinates to transformer-width positional embeddings.

    Combines fixed Fourier features with a learnable adjustment branch, following
    REVE: ``LayerNorm(proj(F_fourier) + LN(GELU(linear(coords))))``. The Fourier
    branch carries the structured spatial inductive bias; the learnable branch
    compensates truncation of the Fourier basis and adapts to dataset geometry.
    """

    def __init__(
        self,
        embed_dim: int,
        *,
        n_freq: int = 3,
        layer_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if embed_dim <= 0:
            raise ValueError("embed_dim must be positive")
        self.n_freq = n_freq
        fourier_dim = 2 * n_freq**4
        self.fourier_projection = nn.Linear(fourier_dim, embed_dim, bias=False)
        self.linear_adjustment = nn.Linear(4, embed_dim, bias=False)
        self.adjustment_norm = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        self.output_norm = nn.LayerNorm(embed_dim, eps=layer_norm_eps)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """Encode ``(..., 4)`` coordinates to ``(..., embed_dim)`` embeddings."""
        features = fourier_features_4d(positions, self.n_freq)
        fourier = self.fourier_projection(features)
        adjusted = self.adjustment_norm(torch.nn.functional.gelu(self.linear_adjustment(positions)))
        return self.output_norm(fourier + adjusted)


def normalize_coordinates(positions: torch.Tensor) -> torch.Tensor:
    """Scale spatial coordinates to roughly unit range.

    Expects positions in millimetres in a head/brain-centred frame (e.g. MNI). The
    brain spans roughly +-100 mm along each axis, so dividing by 100 keeps the
    Fourier-encoded phase density in a useful regime. Already-normalized inputs
    (max abs <= 2) pass through unchanged.
    """
    if positions.numel() and positions.abs().amax() > 2.0:
        return positions / 100.0
    return positions
