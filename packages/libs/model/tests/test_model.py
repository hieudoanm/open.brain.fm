import torch

from stroke_model import OpenBrainFoundationModel, get_preset


def tiny_model() -> OpenBrainFoundationModel:
    return OpenBrainFoundationModel(get_preset("smoke"))


def test_forward_backward() -> None:
    torch.manual_seed(0)
    model = tiny_model()
    x = torch.randn(2, 32, 16)
    output = model(x)
    assert output["prediction"].shape == output["target"].shape
    assert output["loss"].ndim == 0
    assert torch.isfinite(output["loss"])
    output["loss"].backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert gradients
    assert any(torch.count_nonzero(gradient) for gradient in gradients)


def test_encode_and_embed_shapes() -> None:
    model = tiny_model()
    x = torch.randn(2, 32, 16)
    tokens = model.encode(x)
    # 32 channels / 16 per spatial patch = 2; 16 timepoints / 2 per patch = 8.
    assert tokens.shape == (2, 16, 64)
    assert model.embed(x).shape == (2, 64)


def test_no_mask_forward_uses_all_tokens() -> None:
    model = tiny_model()
    output = model(torch.randn(1, 32, 16), mask_ratio=0.0)
    assert output["mask"] is None
    assert torch.isfinite(output["loss"])


def test_invalid_input_rank() -> None:
    model = tiny_model()
    try:
        model(torch.randn(32, 16))
    except ValueError as exc:
        assert "batch, channels, time" in str(exc)
    else:
        raise AssertionError("rank-2 input should fail")


def test_channel_validity_excludes_empty_spatial_patch() -> None:
    model = tiny_model()
    valid = torch.ones(1, 32, dtype=torch.bool)
    valid[:, 16:] = False  # second spatial patch invalid when patch size is 16
    mask = model.channel_validity_token_mask(valid, (2, 8))
    assert mask.shape == (1, 16)
    assert mask[0, :8].all()
    assert not mask[0, 8:].any()
    output = model(torch.randn(1, 32, 16), valid_channels=valid)
    assert torch.isfinite(output["loss"])


def test_multimodal_forward_backward_and_embeddings() -> None:
    from stroke_model.config import OpenBrainModelConfig

    torch.manual_seed(0)
    base = get_preset("smoke").to_dict()
    config = OpenBrainModelConfig.from_dict(
        {**base, "modalities": ["fmri", "eeg", "meg", "fnirs", "ieeg", "opm-meg"]}
    )
    model = OpenBrainFoundationModel(config)
    assert model.modalities == ("fmri", "eeg", "meg", "fnirs", "ieeg", "opm_meg")
    outputs = {}
    for modality in model.modalities:
        spec = model.modality_specs[modality]
        x = torch.randn(1, 4, min(32, spec.window_timepoints))
        output = model(x, modality=modality, mask_ratio=0.0)
        assert output["modality"] == modality
        assert output["prediction"].shape[-1] == spec.patch_dim
        assert torch.isfinite(output["loss"])
        outputs[modality] = output["loss"]
    sum(outputs.values()).backward()
    assert any(
        parameter.grad is not None and torch.count_nonzero(parameter.grad)
        for parameter in model.parameters()
    )


def test_default_config_enables_all_modalities() -> None:
    assert tiny_model().modalities == ("fmri", "eeg", "meg", "fnirs", "ieeg", "opm_meg")


def test_disabled_modality_rejected() -> None:
    from stroke_model.config import OpenBrainModelConfig

    values = get_preset("smoke").to_dict()
    values["modalities"] = ["fmri"]
    model = OpenBrainFoundationModel(OpenBrainModelConfig.from_dict(values))
    try:
        model(torch.randn(1, 32, 16), modality="eeg")
    except ValueError as exc:
        assert "not enabled" in str(exc)
    else:
        raise AssertionError("disabled modality should fail")
