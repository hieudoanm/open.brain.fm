"""Masked spatiotemporal transformer for multimodal brain-signal pretraining."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .config import OpenBrainModelConfig
from .modalities import NeuralModalitySpec, get_modality_spec
from .patchify import patchify
from .positional import FourierPositionEncoder, normalize_coordinates


def trunc_normal_(tensor: torch.Tensor, std: float = 0.02) -> torch.Tensor:
    with torch.no_grad():
        return tensor.normal_(0.0, std).clamp_(-2 * std, 2 * std)


def lexsort_permutation(keys: torch.Tensor) -> torch.Tensor:
    """Per-row argsort of ``(batch, channels, dims)`` coordinates, last dim most significant."""
    order = torch.arange(keys.shape[1], device=keys.device).expand(keys.shape[0], -1).contiguous()
    for dim in range(keys.shape[-1]):
        index = torch.argsort(keys[:, :, dim], dim=1, stable=True)
        order = torch.gather(order, 1, index)
        keys = torch.gather(keys, 1, index.unsqueeze(-1).expand(-1, -1, keys.shape[-1]))
    return order


class OpenBrainFoundationModel(nn.Module):
    """A masked autoencoder over modality-specific space-time patches.

    EEG, MEG, fMRI, fNIRS, iEEG, and OPM-MEG use modality-specific input projections and
    reconstruction heads because their sampling rates and patch widths differ. They share the
    transformer encoder/decoder trunk and receive learned modality embeddings. The encoder consumes
    only visible tokens during pretraining. ``encode`` runs without masking and returns contextual
    tokens for downstream probes; ``embed`` mean-pools those tokens.

    When ``channel_positions`` are supplied, tokens are encoded with 4D Fourier positional
    embeddings of their mean spatial coordinate and temporal index (REVE/Universal Brain Model
    style) instead of fixed learned grid embeddings, making the model aware of the recording
    montage. Without positions the model falls back to the learned grid embeddings.
    """

    def __init__(self, config: OpenBrainModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or OpenBrainModelConfig()
        self.config.validate()
        cfg = self.config
        self.modality_specs = self._build_modality_specs(cfg)
        self.modalities = tuple(self.modality_specs)
        self._modality_indices = {modality: index for index, modality in enumerate(self.modalities)}
        self.max_spatial_patches = max(
            spec.max_spatial_patches for spec in self.modality_specs.values()
        )
        self.max_time_patches = max(spec.max_time_patches for spec in self.modality_specs.values())

        self.input_projections = nn.ModuleDict(
            {
                modality: nn.Linear(spec.patch_dim, cfg.embed_dim)
                for modality, spec in self.modality_specs.items()
            }
        )
        self.modality_embeddings = nn.Parameter(torch.zeros(1, len(self.modalities), cfg.embed_dim))
        self.spatial_position = nn.Parameter(
            torch.zeros(1, self.max_spatial_patches, cfg.embed_dim)
        )
        self.temporal_position = nn.Parameter(torch.zeros(1, self.max_time_patches, cfg.embed_dim))
        self.encoder_position_encoder = FourierPositionEncoder(
            cfg.embed_dim, n_freq=cfg.position_frequencies, layer_norm_eps=cfg.layer_norm_eps
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.embed_dim,
            nhead=cfg.encoder_heads,
            dim_feedforward=int(cfg.embed_dim * cfg.mlp_ratio),
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
            layer_norm_eps=cfg.layer_norm_eps,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=cfg.encoder_depth,
            enable_nested_tensor=False,
        )
        self.encoder_norm = nn.LayerNorm(cfg.embed_dim, eps=cfg.layer_norm_eps)

        self.decoder_projection = (
            nn.Linear(cfg.embed_dim, cfg.decoder_dim)
            if cfg.embed_dim != cfg.decoder_dim
            else nn.Identity()
        )
        self.mask_token = nn.Parameter(torch.zeros(1, 1, cfg.decoder_dim))
        self.decoder_modality_embeddings = nn.Parameter(
            torch.zeros(1, len(self.modalities), cfg.decoder_dim)
        )
        self.decoder_spatial_position = nn.Parameter(
            torch.zeros(1, self.max_spatial_patches, cfg.decoder_dim)
        )
        self.decoder_temporal_position = nn.Parameter(
            torch.zeros(1, self.max_time_patches, cfg.decoder_dim)
        )
        self.decoder_position_encoder = FourierPositionEncoder(
            cfg.decoder_dim, n_freq=cfg.position_frequencies, layer_norm_eps=cfg.layer_norm_eps
        )
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.decoder_dim,
            nhead=cfg.decoder_heads,
            dim_feedforward=int(cfg.decoder_dim * cfg.mlp_ratio),
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
            layer_norm_eps=cfg.layer_norm_eps,
        )
        self.decoder = nn.TransformerEncoder(
            decoder_layer,
            num_layers=cfg.decoder_depth,
            enable_nested_tensor=False,
        )
        self.decoder_norm = nn.LayerNorm(cfg.decoder_dim, eps=cfg.layer_norm_eps)
        self.decoder_predictions = nn.ModuleDict(
            {
                modality: nn.Linear(cfg.decoder_dim, spec.patch_dim)
                for modality, spec in self.modality_specs.items()
            }
        )
        self.logstd_projection = nn.Linear(cfg.decoder_dim, 1)
        # REVE-style secondary pathway: attention-pool every encoder layer's tokens into one
        # global vector, then reconstruct masked patches from it. This discourages the final
        # encoder layer from over-specializing for reconstruction and improves linear probing.
        self.secondary_query = nn.Parameter(torch.zeros(1, 1, cfg.embed_dim))
        self.secondary_pool = nn.MultiheadAttention(cfg.embed_dim, num_heads=1, batch_first=True)
        self.secondary_projection = nn.Linear(cfg.embed_dim, cfg.decoder_dim)
        self.secondary_mlp = nn.Sequential(
            nn.Linear(cfg.decoder_dim, cfg.decoder_dim),
            nn.GELU(),
            nn.Linear(cfg.decoder_dim, cfg.decoder_dim),
        )
        self.reset_parameters()

    @staticmethod
    def _build_modality_specs(cfg: OpenBrainModelConfig) -> dict[str, NeuralModalitySpec]:
        specs: dict[str, NeuralModalitySpec] = {}
        for modality in cfg.modalities:
            spec = get_modality_spec(modality)
            if modality == "fmri":
                # Keep the historical fMRI configuration surface backwards-compatible: custom
                # configs can still control the fMRI patch grid through OpenBrainModelConfig.
                spec = replace(
                    spec,
                    spatial_patch_size=cfg.spatial_patch_size,
                    time_patch_size=cfg.time_patch_size,
                    max_spatial_patches=cfg.max_spatial_patches,
                    max_time_patches=cfg.max_time_patches,
                )
            specs[modality] = spec
        return specs

    def reset_parameters(self) -> None:
        trunc_normal_(self.spatial_position)
        trunc_normal_(self.temporal_position)
        trunc_normal_(self.decoder_spatial_position)
        trunc_normal_(self.decoder_temporal_position)
        trunc_normal_(self.mask_token)
        trunc_normal_(self.secondary_query)
        # Modality embeddings start at zero. This preserves the effective behavior of older
        # fMRI-only checkpoints while allowing multimodal training to learn modality offsets.
        with torch.no_grad():
            self.modality_embeddings.zero_()
            self.decoder_modality_embeddings.zero_()

    def modality_spec(self, modality: str) -> NeuralModalitySpec:
        key = get_modality_spec(modality).key
        try:
            return self.modality_specs[key]
        except KeyError as exc:
            enabled = ", ".join(self.modalities)
            raise ValueError(f"modality {modality!r} is not enabled; enabled: {enabled}") from exc

    def _modality_embedding(self, modality: str, embeddings: torch.Tensor) -> torch.Tensor:
        key = self.modality_spec(modality).key
        return embeddings[:, self._modality_indices[key]].unsqueeze(1)

    def _check_grid(self, grid: tuple[int, int], spec: NeuralModalitySpec) -> None:
        spatial_count, temporal_count = grid
        if spatial_count > spec.max_spatial_patches:
            raise ValueError(
                f"{spec.key} input has {spatial_count} spatial patches; maximum is "
                f"{spec.max_spatial_patches}"
            )
        if temporal_count > spec.max_time_patches:
            raise ValueError(
                f"{spec.key} input has {temporal_count} temporal patches; maximum is "
                f"{spec.max_time_patches}"
            )

    def _position_embedding(
        self,
        grid: tuple[int, int],
        *,
        spatial: torch.Tensor,
        temporal: torch.Tensor,
    ) -> torch.Tensor:
        spatial_count, temporal_count = grid
        if spatial_count > spatial.shape[1]:
            raise ValueError(
                f"input has {spatial_count} spatial patches; maximum is {spatial.shape[1]}"
            )
        if temporal_count > temporal.shape[1]:
            raise ValueError(
                f"input has {temporal_count} temporal patches; maximum is {temporal.shape[1]}"
            )
        width = spatial.shape[-1]
        spatial_embedding = spatial[:, :spatial_count].unsqueeze(2)
        temporal_embedding = temporal[:, :temporal_count].unsqueeze(1)
        embedding = spatial_embedding + temporal_embedding
        return embedding.reshape(1, spatial_count * temporal_count, width)

    def encoder_position_embedding(self, grid: tuple[int, int]) -> torch.Tensor:
        return self._position_embedding(
            grid, spatial=self.spatial_position, temporal=self.temporal_position
        )

    def decoder_position_embedding(self, grid: tuple[int, int]) -> torch.Tensor:
        return self._position_embedding(
            grid,
            spatial=self.decoder_spatial_position,
            temporal=self.decoder_temporal_position,
        )

    def token_positions(
        self,
        channel_positions: torch.Tensor,
        grid: tuple[int, int],
        spec: NeuralModalitySpec,
        *,
        noise_std: float = 0.0,
    ) -> torch.Tensor:
        """Build per-token ``(batch, tokens, 4)`` coordinates from channel positions.

        The spatial coordinate of a multi-channel patch is the mean of its member channel
        positions. The temporal coordinate is the patch index normalized to roughly the same
        range as normalized spatial coordinates. Token ordering matches ``patchify``:
        spatial-major, then time.
        """
        if channel_positions.ndim == 2:
            channel_positions = channel_positions.unsqueeze(0)
        if channel_positions.ndim != 3 or channel_positions.shape[-1] != 3:
            raise ValueError(
                "channel_positions must have shape (batch, channels, 3) or (channels, 3)"
            )
        spatial_count, temporal_count = grid
        patch = spec.spatial_patch_size
        required = spatial_count * patch
        positions = normalize_coordinates(channel_positions.float())
        if noise_std and self.training:
            positions = positions + torch.randn_like(positions) * noise_std
        if positions.shape[1] > required:
            raise ValueError(
                f"channel_positions has {positions.shape[1]} channels for at most {required}"
            )
        padding = required - positions.shape[1]
        if padding:
            positions = F.pad(positions, (0, 0, 0, padding))
        spatial = positions.reshape(positions.shape[0], spatial_count, patch, 3).mean(dim=2)
        time_index = torch.arange(temporal_count, device=positions.device, dtype=positions.dtype)
        time_normalized = (time_index + 0.5) / max(1, temporal_count) * 2.0 - 1.0
        spatial_expanded = spatial.unsqueeze(2).expand(-1, -1, temporal_count, -1)
        time_expanded = time_normalized.view(1, 1, temporal_count, 1).expand(
            positions.shape[0], spatial_count, -1, -1
        )
        coords = torch.cat([spatial_expanded, time_expanded], dim=-1)
        return coords.reshape(positions.shape[0], spatial_count * temporal_count, 4)

    def _encode_position_embedding(
        self,
        grid: tuple[int, int],
        token_positions: torch.Tensor | None,
    ) -> torch.Tensor:
        if token_positions is None or not self.config.coordinate_positions:
            return self.encoder_position_embedding(grid)
        return self.encoder_position_encoder(token_positions)

    def _decode_position_embedding(
        self,
        grid: tuple[int, int],
        token_positions: torch.Tensor | None,
    ) -> torch.Tensor:
        if token_positions is None or not self.config.coordinate_positions:
            return self.decoder_position_embedding(grid)
        return self.decoder_position_encoder(token_positions)

    @staticmethod
    def random_masking(
        tokens: torch.Tensor,
        mask_ratio: float,
        *,
        shuffle: torch.Tensor | None = None,
        keep_count: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per-batch random token subsetting, following the masked-autoencoder design."""
        batch, token_count, width = tokens.shape
        if keep_count is None:
            keep_count = max(1, int(round(token_count * (1 - mask_ratio))))
        if shuffle is None:
            noise = torch.rand(batch, token_count, device=tokens.device)
            shuffle = torch.argsort(noise, dim=1)
        restore = torch.argsort(shuffle, dim=1)
        keep = shuffle[:, :keep_count]
        visible = torch.gather(tokens, 1, keep.unsqueeze(-1).expand(-1, -1, width))
        mask = torch.ones(batch, token_count, device=tokens.device, dtype=torch.bool)
        mask.scatter_(1, keep, False)
        return visible, mask, restore

    def _run_encoder(
        self, tokens: torch.Tensor, *, collect_hidden: bool = False
    ) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
        if not collect_hidden:
            return self.encoder_norm(self.encoder(tokens)), None
        hidden: list[torch.Tensor] = []
        x = tokens
        for layer in self.encoder.layers:
            x = layer(x)
            hidden.append(x)
        return self.encoder_norm(x), hidden

    def encode_patches(
        self,
        patches: torch.Tensor,
        grid: tuple[int, int],
        *,
        mask_ratio: float = 0.0,
        modality: str = "fmri",
        token_positions: torch.Tensor | None = None,
        shuffle: torch.Tensor | None = None,
        keep_count: int | None = None,
        collect_hidden: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, list | None]:
        spec = self.modality_spec(modality)
        self._check_grid(grid, spec)
        tokens = self.input_projections[spec.key](patches)
        tokens = tokens + self._encode_position_embedding(grid, token_positions).to(tokens.dtype)
        tokens = tokens + self._modality_embedding(spec.key, self.modality_embeddings).to(
            tokens.dtype
        )
        mask = restore = None
        if mask_ratio > 0 or keep_count is not None:
            tokens, mask, restore = self.random_masking(
                tokens, mask_ratio, shuffle=shuffle, keep_count=keep_count
            )
        encoded, hidden = self._run_encoder(tokens, collect_hidden=collect_hidden)
        return encoded, mask, restore, hidden

    def channel_validity_token_mask(
        self, valid_channels: torch.Tensor, grid: tuple[int, int], *, modality: str = "fmri"
    ) -> torch.Tensor:
        """Expand ``(batch, channels)`` validity to token loss mask for a patch grid.

        A spatial patch remains loss-eligible when at least one of its channels is valid. The mask
        is replicated across temporal patches because token order is spatial-major, then time.
        Completely invalid/padded patches can then be excluded without treating missing coverage as
        signal to imitate.
        """
        if valid_channels.ndim == 1:
            valid_channels = valid_channels.unsqueeze(0)
        if valid_channels.ndim != 2:
            raise ValueError("valid_channels must have shape (batch, channels) or (channels,)")
        spatial_count, temporal_count = grid
        patch_size = self.modality_spec(modality).spatial_patch_size
        required = spatial_count * patch_size
        if valid_channels.shape[1] > required:
            raise ValueError(
                f"valid_channels has {valid_channels.shape[1]} channels for at most {required}"
            )
        padding = required - valid_channels.shape[1]
        valid = valid_channels.bool()
        if padding:
            valid = torch.nn.functional.pad(valid, (0, padding), value=False)
        spatial_valid = valid.reshape(valid.shape[0], spatial_count, patch_size).any(dim=-1)
        return spatial_valid.repeat_interleave(temporal_count, dim=1)

    @staticmethod
    def normalize_targets(target: torch.Tensor) -> torch.Tensor:
        mean = target.mean(dim=-1, keepdim=True)
        variance = target.var(dim=-1, unbiased=False, keepdim=True)
        return (target - mean) / torch.sqrt(variance + 1e-6)

    @staticmethod
    def _selected_mask(
        per_token: torch.Tensor,
        mask: torch.Tensor | None,
        loss_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        # Clone the mask: it is saved for backward by the reconstruction multiplication and
        # must never be mutated in place (Tensor.bool() is a no-op alias on bool tensors).
        selected = torch.ones_like(per_token, dtype=torch.bool) if mask is None else mask.clone()
        if loss_mask is not None:
            selected = selected & loss_mask.bool()
        return selected

    def reconstruction_loss(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None,
        loss_mask: torch.Tensor | None = None,
        *,
        loss_type: str = "mse",
    ) -> torch.Tensor:
        """Reconstruction error over selected tokens, MSE or smooth-L1.

        Targets are normalized independently within each patch so high-variance patches do not
        dominate the objective. Smooth-L1 is more robust to the heavy noise of electrophysiology
        (REVE uses L1 for the same reason). ``loss_mask`` can exclude tokens known to be invalid.
        """
        normalized = self.normalize_targets(target)
        if loss_type == "smooth_l1":
            per_token = F.smooth_l1_loss(prediction, normalized, reduction="none", beta=1.0).mean(
                dim=-1
            )
        else:
            per_token = (prediction - normalized).pow(2).mean(dim=-1)
        selected = self._selected_mask(per_token, mask, loss_mask)
        selected_count = selected.sum().clamp_min(1)
        return (per_token * selected).sum() / selected_count

    def frequency_loss(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None,
        loss_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Smooth-L1 error of FFT magnitudes along the patch time dimension.

        Frequency-domain reconstruction forces the model to capture spectral structure that
        raw-amplitude objectives underweight (Brain-OF's MTFM; LaBraM motivates spectral
        targets because raw neurophysiology reconstruction is noise-dominated). Only meaningful
        for one-channel patches, where the patch dimension is purely temporal.
        """
        normalized = self.normalize_targets(target)
        pred_spectrum = torch.fft.rfft(prediction.float(), dim=-1).abs()
        target_spectrum = torch.fft.rfft(normalized.float(), dim=-1).abs()
        per_token = F.smooth_l1_loss(pred_spectrum, target_spectrum, reduction="none", beta=1.0)
        per_token = per_token.mean(dim=-1).to(prediction.dtype)
        selected = self._selected_mask(per_token, mask, loss_mask)
        selected_count = selected.sum().clamp_min(1)
        return (per_token * selected).sum() / selected_count

    def logstd_loss(
        self,
        logstd_prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None,
        loss_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """MSE of the predicted log standard deviation of each raw patch.

        Per-patch normalization removes amplitude information; predicting it explicitly preserves
        amplitude as a learnable signal property (Universal Brain Model does the same).
        """
        target_logstd = torch.log(target.float().std(dim=-1) + 1e-6)
        per_token = (logstd_prediction.squeeze(-1).float() - target_logstd).pow(2)
        selected = self._selected_mask(per_token, mask, loss_mask)
        selected_count = selected.sum().clamp_min(1)
        return (per_token * selected).sum() / selected_count

    def loss_type_for(self, modality: str) -> str:
        if self.config.loss_type != "auto":
            return self.config.loss_type
        return "mse" if self.modality_spec(modality).key == "fmri" else "smooth_l1"

    def _secondary_reconstruction(
        self,
        hidden: list[torch.Tensor],
        decoded_positions: torch.Tensor,
        spec: NeuralModalitySpec,
    ) -> torch.Tensor:
        """Reconstruct all patches from a global cross-layer pooled representation (REVE)."""
        stacked = torch.cat(hidden, dim=1)
        batch = stacked.shape[0]
        query = self.secondary_query.expand(batch, -1, -1)
        pooled, _ = self.secondary_pool(query, stacked, stacked)
        global_vector = self.secondary_projection(pooled.squeeze(1))
        token_count = decoded_positions.shape[1]
        secondary = global_vector.unsqueeze(1).expand(-1, token_count, -1)
        secondary = secondary + decoded_positions
        secondary = self.secondary_mlp(secondary)
        return self.decoder_predictions[spec.key](secondary)

    def _forward_masked(
        self,
        patches: torch.Tensor,
        grid: tuple[int, int],
        spec: NeuralModalitySpec,
        positions4d: torch.Tensor | None,
        loss_mask: torch.Tensor | None,
        *,
        ratio: float,
        shuffle: torch.Tensor | None = None,
        keep_count: int | None = None,
    ) -> dict[str, Any]:
        collect_hidden = self.config.secondary_loss_weight > 0
        latent, mask, restore, hidden = self.encode_patches(
            patches,
            grid,
            mask_ratio=ratio,
            modality=spec.key,
            token_positions=positions4d,
            shuffle=shuffle,
            keep_count=keep_count,
            collect_hidden=collect_hidden,
        )
        decoder_input = self.decoder_projection(latent)
        batch, _, decoder_width = decoder_input.shape
        token_count = patches.shape[1]
        if restore is not None:
            visible_count = decoder_input.shape[1]
            mask_tokens = self.mask_token.expand(batch, token_count - visible_count, -1)
            decoder_input = torch.cat([decoder_input, mask_tokens], dim=1)
            decoder_input = torch.gather(
                decoder_input,
                1,
                restore.unsqueeze(-1).expand(-1, -1, decoder_width),
            )
        decoded_positions = self._decode_position_embedding(grid, positions4d).to(
            decoder_input.dtype
        )
        decoder_input = decoder_input + decoded_positions
        decoder_input = decoder_input + self._modality_embedding(
            spec.key, self.decoder_modality_embeddings
        ).to(decoder_input.dtype)
        decoded = self.decoder(decoder_input)
        decoded = self.decoder_norm(decoded)
        prediction = self.decoder_predictions[spec.key](decoded)
        loss_type = self.loss_type_for(spec.key)
        losses: dict[str, torch.Tensor] = {}
        losses["time"] = self.reconstruction_loss(
            prediction, patches, mask, loss_mask, loss_type=loss_type
        )
        total = losses["time"]
        if self.config.frequency_loss_weight > 0 and spec.spatial_patch_size == 1:
            losses["frequency"] = self.frequency_loss(prediction, patches, mask, loss_mask)
            total = total + self.config.frequency_loss_weight * losses["frequency"]
        if self.config.logstd_loss_weight > 0:
            logstd_prediction = self.logstd_projection(decoded)
            losses["logstd"] = self.logstd_loss(logstd_prediction, patches, mask, loss_mask)
            total = total + self.config.logstd_loss_weight * losses["logstd"]
        if collect_hidden and hidden is not None:
            secondary_positions = decoded_positions
            if secondary_positions.shape[0] == 1 and batch > 1:
                secondary_positions = secondary_positions.expand(batch, -1, -1)
            secondary_prediction = self._secondary_reconstruction(hidden, secondary_positions, spec)
            losses["secondary"] = self.reconstruction_loss(
                secondary_prediction, patches, mask, loss_mask, loss_type=loss_type
            )
            total = total + self.config.secondary_loss_weight * losses["secondary"]
        losses["total"] = total
        return {
            "loss": total,
            "losses": losses,
            "prediction": prediction,
            "mask": mask,
            "latent": latent,
        }

    def reorder_spatially(
        self,
        x: torch.Tensor,
        channel_positions: torch.Tensor,
        valid_channels: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Sort channels by anatomy so multi-channel patches group neighbouring signals.

        BrainLM orders parcels by their cortical coordinate before patching, which makes
        masked-patch reconstruction harder and more spatially coherent. Sorting is per batch
        sample along y, then x, then z.
        """
        positions = channel_positions
        if positions.ndim == 2:
            positions = positions.unsqueeze(0).expand(x.shape[0], -1, -1)
        channels = min(x.shape[1], positions.shape[1])
        order = lexsort_permutation(normalize_coordinates(positions[:, :channels].float()))
        expanded = order.unsqueeze(-1).expand(-1, -1, x.shape[-1])
        x_sorted = torch.zeros_like(x)
        x_sorted[:, :channels] = torch.gather(x[:, :channels], 1, expanded)
        positions_sorted = torch.zeros_like(positions)
        positions_sorted[:, :channels] = torch.gather(
            positions[:, :channels], 1, order.unsqueeze(-1).expand(-1, -1, positions.shape[-1])
        )
        valid_sorted = valid_channels
        if valid_channels is not None:
            valid_sorted = torch.zeros_like(valid_channels)
            valid_sorted[:, :channels] = torch.gather(valid_channels[:, :channels], 1, order)
        return x_sorted, positions_sorted, valid_sorted

    def forward(
        self,
        x: torch.Tensor,
        *,
        mask_ratio: float | None = None,
        loss_mask: torch.Tensor | None = None,
        valid_channels: torch.Tensor | None = None,
        channel_positions: torch.Tensor | None = None,
        modality: str = "fmri",
    ) -> dict[str, Any]:
        """Run masked reconstruction pretraining on ``(batch, channels, time)`` input.

        Each forward batch must belong to one modality because patch widths differ across
        modalities. The training batch sampler constructs homogeneous modality batches before
        calling this method. ``valid_channels`` optionally marks channels with real brain coverage.
        ``channel_positions`` optionally provides ``(batch, channels, 3)`` or ``(channels, 3)``
        sensor/parcel coordinates in millimetres, enabling montage-aware Fourier positional
        encoding and spatially ordered patching.
        """
        cfg = self.config
        spec = self.modality_spec(modality)
        ratio = cfg.mask_ratio if mask_ratio is None else mask_ratio
        if (
            channel_positions is not None
            and cfg.spatially_ordered_patching
            and spec.spatial_patch_size > 1
        ):
            x, channel_positions, valid_channels = self.reorder_spatially(
                x, channel_positions, valid_channels
            )
        patches, grid = patchify(
            x,
            spatial_patch_size=spec.spatial_patch_size,
            time_patch_size=spec.time_patch_size,
        )
        positions4d = None
        if channel_positions is not None and cfg.coordinate_positions:
            positions4d = self.token_positions(
                channel_positions, grid, spec, noise_std=cfg.coord_noise_std
            )
        if valid_channels is not None:
            channel_tokens = self.channel_validity_token_mask(
                valid_channels, grid, modality=spec.key
            )
            loss_mask = channel_tokens if loss_mask is None else loss_mask & channel_tokens
        if cfg.mask_zero_targets:
            nonzero_targets = patches.abs().amax(dim=-1) > 0
            loss_mask = nonzero_targets if loss_mask is None else loss_mask & nonzero_targets

        if cfg.symmetric_masking and ratio > 0:
            # LaBraM's symmetric masking: one shuffle per batch, two complementary passes.
            # The second pass keeps exactly the tokens the first pass masked, doubling the
            # masking perspectives per batch and covering every token as both visible context
            # and reconstruction target.
            token_count = patches.shape[1]
            batch = patches.shape[0]
            keep_count = max(1, int(round(token_count * (1 - ratio))))
            noise = torch.rand(batch, token_count, device=patches.device)
            shuffle = torch.argsort(noise, dim=1)
            complement = torch.cat([shuffle[:, keep_count:], shuffle[:, :keep_count]], dim=1)
            result = self._forward_masked(
                patches, grid, spec, positions4d, loss_mask, ratio=ratio, shuffle=shuffle
            )
            symmetric = self._forward_masked(
                patches,
                grid,
                spec,
                positions4d,
                loss_mask,
                ratio=ratio,
                shuffle=complement,
                keep_count=token_count - keep_count,
            )
            combined = 0.5 * (result["loss"] + symmetric["loss"])
            result["loss"] = combined
            result["losses"]["total"] = combined
            result["losses"]["symmetric"] = symmetric["loss"]
        else:
            result = self._forward_masked(patches, grid, spec, positions4d, loss_mask, ratio=ratio)
        result.update({"target": patches, "grid": grid, "modality": spec.key})
        return result

    def encode(
        self,
        x: torch.Tensor,
        *,
        modality: str = "fmri",
        channel_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode a window without token masking and return contextual tokens."""
        spec = self.modality_spec(modality)
        if (
            channel_positions is not None
            and self.config.spatially_ordered_patching
            and spec.spatial_patch_size > 1
        ):
            x, channel_positions, _ = self.reorder_spatially(x, channel_positions)
        patches, grid = patchify(
            x,
            spatial_patch_size=spec.spatial_patch_size,
            time_patch_size=spec.time_patch_size,
        )
        positions4d = None
        if channel_positions is not None and self.config.coordinate_positions:
            positions4d = self.token_positions(channel_positions, grid, spec)
        encoded, _, _, _ = self.encode_patches(
            patches, grid, mask_ratio=0.0, modality=spec.key, token_positions=positions4d
        )
        return encoded

    def embed(
        self,
        x: torch.Tensor,
        *,
        modality: str = "fmri",
        channel_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Mean-pooled window embedding for linear probes and retrieval."""
        return self.encode(x, modality=modality, channel_positions=channel_positions).mean(dim=1)

    def parameter_count(self, *, encoder_only: bool = False) -> int:
        """Number of trainable parameters, optionally excluding decoder/prediction weights."""
        if not encoder_only:
            return sum(parameter.numel() for parameter in self.parameters())
        decoder_prefixes = (
            "decoder_projection",
            "mask_token",
            "decoder_modality_embeddings",
            "decoder_spatial_position",
            "decoder_temporal_position",
            "decoder_position_encoder",
            "decoder.",
            "decoder_norm",
            "decoder_predictions",
            "logstd_projection",
            "secondary_",
        )
        return sum(
            parameter.numel()
            for name, parameter in self.named_parameters()
            if not name.startswith(decoder_prefixes)
        )


StrokeBrainFoundationModel = OpenBrainFoundationModel


def parameter_summary(model: OpenBrainFoundationModel) -> dict[str, Any]:
    """Small serializable model summary used in checkpoints and experiment cards."""
    return {
        "parameters": model.parameter_count(),
        "encoder_parameters": model.parameter_count(encoder_only=True),
        "parameters_millions": round(model.parameter_count() / 1e6, 3),
        "encoder_parameters_millions": round(model.parameter_count(encoder_only=True) / 1e6, 3),
        "modalities": list(model.modalities),
        "config": model.config.to_dict(),
    }
