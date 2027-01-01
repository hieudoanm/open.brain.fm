"""Tests for channel-unification and coordinate-keyed reconstruction modules."""

import torch

from stroke_model.unification import ChannelUnificationModule, CoordinateReconstructionDecoder


def test_unification_handles_variable_channel_counts() -> None:
    module = ChannelUnificationModule(dim=32, queries=8)
    for channels in (16, 64, 256):
        features = torch.randn(2, channels, 32)
        output = module(features)
        assert output.shape == (2, 8, 32)


def test_unification_queries_initialized_orthogonally() -> None:
    module = ChannelUnificationModule(dim=32, queries=8)
    product = module.queries.squeeze(0) @ module.queries.squeeze(0).T
    identity = torch.eye(8)
    assert torch.allclose(product, identity, atol=1e-5)


def test_specialization_loss_finite_and_zero_for_orthogonal_affinity() -> None:
    module = ChannelUnificationModule(dim=32, queries=4)
    affinity = torch.zeros(2, 4, 8)
    for index in range(4):
        affinity[:, index, index * 2] = 1.0
    loss = module.specialization_loss(affinity)
    assert torch.isfinite(loss)
    assert float(loss) == 0.0
    collapsed = torch.ones(2, 4, 8) / 8.0
    assert float(module.specialization_loss(collapsed)) > 0.0


def test_reconstruction_decoder_shapes() -> None:
    decoder = CoordinateReconstructionDecoder(dim=32, patch_dim=16)
    queries = torch.randn(2, 48, 32)
    latents = torch.randn(2, 8, 32)
    output = decoder(queries, latents)
    assert output.shape == (2, 48, 16)


def test_unification_backward() -> None:
    module = ChannelUnificationModule(dim=32, queries=8)
    decoder = CoordinateReconstructionDecoder(dim=32, patch_dim=16)
    features = torch.randn(2, 32, 32, requires_grad=True)
    latents = module(features)
    queries = torch.randn(2, 64, 32)
    reconstruction = decoder(queries, latents)
    reconstruction.pow(2).mean().backward()
    assert features.grad is not None and torch.isfinite(features.grad).all()
