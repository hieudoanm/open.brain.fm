"""Channel-unification modules for montage-agnostic brain-signal encoding.

LUNA and BrainOmni independently converge on the same solution to variable electrode
layouts: learned queries cross-attend to per-channel features and compress any channel
set into a fixed latent set before temporal modeling. This module implements that
compression plus the coordinate-keyed reconstruction queries needed for masked
pretraining: because tokens in this repository already carry 4D Fourier position
encodings, reconstruction queries are built from the target patch coordinates rather
than a fixed electrode table, keeping the whole path montage-agnostic.
"""

from __future__ import annotations

import torch
from torch import nn


class ChannelUnificationModule(nn.Module):
    """Compress ``(batch, channels, dim)`` channel features into ``queries`` latents.

    Orthogonally initialized learned queries cross-attend to channel features, so any
    channel count and ordering maps to the same fixed-size latent set. An optional
    specialization penalty (mean squared off-diagonal query/query affinity correlation,
    from LUNA) discourages queries from collapsing onto the same channels.
    """

    def __init__(self, dim: int, queries: int, *, heads: int = 4) -> None:
        super().__init__()
        if dim <= 0 or queries <= 0:
            raise ValueError("dim and queries must be positive")
        weight = torch.zeros(queries, dim)
        nn.init.orthogonal_(weight)
        self.queries = nn.Parameter(weight.unsqueeze(0))
        self.attention = nn.MultiheadAttention(dim, num_heads=heads, batch_first=True)
        self.feedforward = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(
        self, channel_features: torch.Tensor, *, return_affinity: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        batch, _, dim = channel_features.shape
        query = self.queries.expand(batch, -1, -1)
        attended, weights = self.attention(
            query, channel_features, channel_features, need_weights=True, average_attn_weights=True
        )
        output = self.norm(attended + self.feedforward(attended))
        if return_affinity:
            return output, weights
        return output

    def specialization_loss(self, affinity: torch.Tensor) -> torch.Tensor:
        """LUNA query-specialization penalty on ``(batch, queries, channels)`` affinities."""
        correlation = torch.bmm(affinity, affinity.transpose(1, 2))
        queries = correlation.shape[-1]
        if queries < 2:
            return correlation.sum() * 0.0
        off_diagonal = correlation.pow(2).sum() - correlation.diagonal(dim1=1, dim2=2).pow(2).sum()
        return off_diagonal / (affinity.shape[0] * queries * (queries - 1))


class CoordinateReconstructionDecoder(nn.Module):
    """Reconstruct per-channel patches by querying latents with coordinate embeddings.

    Each target patch is represented by the positional encoding of its coordinates
    (spatial mean, temporal index) at decoder width. Those queries cross-attend to the
    encoded latent set, so reconstruction does not depend on a fixed channel table:
    arbitrary, unseen montages decode through their coordinates alone.
    """

    def __init__(self, dim: int, patch_dim: int, *, heads: int = 4) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(dim, num_heads=heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.prediction = nn.Linear(dim, patch_dim)

    def forward(self, queries: torch.Tensor, latents: torch.Tensor) -> torch.Tensor:
        """Decode ``(batch, tokens, dim)`` queries against ``(batch, latents, dim)``."""
        attended, _ = self.attention(queries, latents, latents, need_weights=False)
        return self.prediction(self.norm(attended))
