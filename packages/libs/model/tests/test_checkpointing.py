import torch

from stroke_model.checkpointing import load_checkpoint, save_checkpoint
from stroke_model.config import OpenBrainModelConfig, get_preset
from stroke_model.model import OpenBrainFoundationModel


def test_checkpoint_roundtrip(tmp_path) -> None:
    model = OpenBrainFoundationModel(get_preset("smoke"))
    x = torch.randn(1, 32, 16)
    before = model.embed(x)
    path = save_checkpoint(tmp_path / "last.pt", model=model, epoch=0, step=1)
    loaded, payload = load_checkpoint(path)
    after = loaded.embed(x)
    assert payload["step"] == 1
    assert torch.allclose(before, after)


def test_legacy_fmri_checkpoint_keys_are_migrated(tmp_path) -> None:
    values = get_preset("smoke").to_dict()
    values["modalities"] = ["fmri"]
    model = OpenBrainFoundationModel(OpenBrainModelConfig.from_dict(values))
    state = dict(model.state_dict())
    legacy = {}
    for key, value in state.items():
        if key.startswith("input_projections.fmri."):
            legacy[key.replace("input_projections.fmri.", "input_projection.", 1)] = value
        elif key.startswith("decoder_predictions.fmri."):
            legacy[key.replace("decoder_predictions.fmri.", "decoder_prediction.", 1)] = value
        elif key not in {"modality_embeddings", "decoder_modality_embeddings"}:
            legacy[key] = value
    path = tmp_path / "legacy.pt"
    torch.save(
        {
            "format": "open-brain-fm-checkpoint-v1",
            "config": {
                key: value for key, value in model.config.to_dict().items() if key != "modalities"
            },
            "model_state": legacy,
        },
        path,
    )
    loaded, _ = load_checkpoint(path)
    x = torch.randn(1, 32, 16)
    assert torch.allclose(model.embed(x), loaded.embed(x))
