"""Tests for coordinate-based positional encoding and montage-aware modeling."""

import torch

from stroke_model import OpenBrainFoundationModel, OpenBrainModelConfig, get_preset
from stroke_model.evaluation import masked_patch_r2
from stroke_model.positional import (
    FourierPositionEncoder,
    fourier_features_4d,
    normalize_coordinates,
)


def test_fourier_features_shape_and_determinism() -> None:
    positions = torch.randn(5, 4)
    features = fourier_features_4d(positions, n_freq=3)
    assert features.shape == (5, 2 * 3**4)
    assert torch.equal(features, fourier_features_4d(positions, n_freq=3))


def test_fourier_position_encoder_width() -> None:
    encoder = FourierPositionEncoder(64, n_freq=3)
    positions = torch.randn(2, 10, 4)
    output = encoder(positions)
    assert output.shape == (2, 10, 64)


def test_normalize_coordinates_scales_millimetres() -> None:
    millimetres = torch.tensor([[[50.0, -80.0, 10.0]]])
    scaled = normalize_coordinates(millimetres)
    assert scaled.abs().max() < 1.0
    unchanged = torch.tensor([[[0.5, -0.8, 0.1]]])
    assert torch.equal(normalize_coordinates(unchanged), unchanged)


def _positions(batch: int, channels: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(7)
    directions = torch.randn(batch, channels, 3, generator=generator)
    return directions / directions.norm(dim=-1, keepdim=True) * 90.0


def test_forward_with_positions_produces_finite_loss() -> None:
    torch.manual_seed(0)
    model = OpenBrainFoundationModel(get_preset("smoke"))
    x = torch.randn(2, 64, 16)
    output = model(x, modality="eeg", channel_positions=_positions(2, 64))
    assert torch.isfinite(output["loss"])
    assert {"time", "frequency", "logstd", "secondary"} <= set(output["losses"])
    output["loss"].backward()


def test_positions_change_token_embeddings() -> None:
    torch.manual_seed(0)
    model = OpenBrainFoundationModel(get_preset("smoke")).eval()
    x = torch.randn(1, 64, 16)
    first = model.encode(x, modality="eeg", channel_positions=_positions(1, 64))
    shifted = _positions(1, 64) + 30.0
    second = model.encode(x, modality="eeg", channel_positions=shifted)
    assert not torch.allclose(first, second)


def test_token_positions_shape() -> None:
    model = OpenBrainFoundationModel(get_preset("smoke"))
    positions = torch.randn(2, 64, 3) * 50
    spec = model.modality_spec("eeg")
    coords = model.token_positions(positions, (64, 1), spec)
    assert coords.shape == (2, 64, 4)
    assert coords[..., :3].abs().max() <= 2.0  # normalized millimetres


def test_coordinate_noise_only_in_training() -> None:
    torch.manual_seed(0)
    config = OpenBrainModelConfig.from_dict(
        {**get_preset("smoke").to_dict(), "coord_noise_std": 0.5}
    )
    model = OpenBrainFoundationModel(config)
    model.eval()
    positions = torch.randn(1, 64, 3) * 50
    spec = model.modality_spec("eeg")
    first = model.token_positions(positions, (64, 1), spec, noise_std=0.5)
    second = model.token_positions(positions, (64, 1), spec, noise_std=0.5)
    assert torch.equal(first, second)  # no noise in eval mode
    model.train()
    third = model.token_positions(positions, (64, 1), spec, noise_std=0.5)
    assert not torch.equal(first, third)


def test_symmetric_masking_combines_complementary_passes() -> None:
    torch.manual_seed(0)
    config = OpenBrainModelConfig.from_dict(
        {**get_preset("smoke").to_dict(), "symmetric_masking": True}
    )
    model = OpenBrainFoundationModel(config)
    x = torch.randn(2, 64, 16)
    output = model(x, modality="eeg")
    assert torch.isfinite(output["loss"])
    assert "symmetric" in output["losses"]
    output["loss"].backward()


def test_masked_r2_improves_after_training_steps() -> None:
    torch.manual_seed(0)
    model = OpenBrainFoundationModel(get_preset("smoke"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    # Structured sinusoidal data is learnable, unlike pure noise: reconstruction of masked
    # patches should genuinely improve as the model fits the periodic structure.
    time = torch.linspace(0, 1, 16)
    x = torch.stack(
        [
            torch.sin(2 * torch.pi * frequency * time).expand(64, 16).clone()
            for frequency in (1.0, 2.0, 3.0, 1.5)
        ]
    )
    x = x + 0.05 * torch.randn_like(x)
    initial = masked_patch_r2(model, x, modality="eeg")
    model.train()
    for _ in range(10):
        optimizer.zero_grad()
        model(x, modality="eeg")["loss"].backward()
        optimizer.step()
    trained = masked_patch_r2(model, x, modality="eeg")
    assert initial is not None and trained is not None
    assert trained > initial
