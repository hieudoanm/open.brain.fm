"""Build a tiny neural foundation model end to end on synthetic data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from stroke_model import OpenBrainFoundationModel, OpenBrainModelConfig, get_preset
from stroke_model.checkpointing import save_checkpoint
from stroke_model.data import (
    MultimodalBatchSampler,
    SyntheticMultimodalBrainDataset,
    collate_multimodal_window_samples,
)
from stroke_model.model import parameter_summary
from torch.utils.data import DataLoader


def build_and_train(
    output_root: Path, *, steps: int = 6, batch_size: int = 6
) -> dict[str, object]:
    torch.manual_seed(33)
    modalities = ("fmri", "eeg", "meg", "fnirs", "ieeg", "opm-meg")
    base = get_preset("smoke").to_dict()
    base["modalities"] = list(modalities)
    config = OpenBrainModelConfig.from_dict(base)
    dataset = SyntheticMultimodalBrainDataset(
        modalities=modalities,
        length=steps * batch_size,
        channels=128,
        timepoints=16,
    )
    loader = DataLoader(
        dataset,
        batch_sampler=MultimodalBatchSampler(
            dataset,
            batch_size=batch_size,
            modalities=modalities,
            shuffle=False,
        ),
        collate_fn=collate_multimodal_window_samples,
    )
    model = OpenBrainFoundationModel(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

    losses: list[float] = []
    modality_losses: dict[str, float] = {}
    modality_counts: dict[str, int] = {}
    completed_steps = 0
    model.train()
    for grouped_batch in loader:
        if completed_steps >= steps:
            break
        for modality, (batch, valid_channels, positions) in grouped_batch.items():
            if completed_steps >= steps:
                break
            optimizer.zero_grad(set_to_none=True)
            output = model(
                batch,
                valid_channels=valid_channels,
                channel_positions=positions,
                modality=modality,
            )
            loss = output["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            completed_steps += 1
            loss_value = float(loss.detach().cpu())
            losses.append(loss_value)
            modality_losses[modality] = modality_losses.get(modality, 0.0) + loss_value
            modality_counts[modality] = modality_counts.get(modality, 0) + 1

    output_root.mkdir(parents=True, exist_ok=True)
    metrics = {
        "train_loss": sum(losses) / len(losses),
        "steps": completed_steps,
        "batch_size": batch_size,
        "modalities": list(modalities),
        "modality_losses": {
            modality: modality_losses[modality] / modality_counts[modality]
            for modality in sorted(modality_losses)
        },
    }
    save_checkpoint(
        output_root / "last.pt",
        model=model,
        optimizer=optimizer,
        epoch=0,
        step=completed_steps,
        metrics=metrics,
    )
    (output_root / "config.json").write_text(
        json.dumps(config.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_root / "model_summary.json").write_text(
        json.dumps(parameter_summary(model), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_root / "metrics.jsonl").write_text(
        json.dumps(metrics, sort_keys=True) + "\n", encoding="utf-8"
    )

    model.eval()
    embeddings: dict[str, list[int]] = {}
    with torch.no_grad():
        sample = torch.randn(2, 128, 16)
        for modality in model.modalities:
            embeddings[modality] = list(model.embed(sample, modality=modality).shape)

    return {
        "checkpoint": str(output_root / "last.pt"),
        "parameters": model.parameter_count(),
        "train_loss": metrics["train_loss"],
        "modality_losses": metrics["modality_losses"],
        "steps": completed_steps,
        "modalities": list(model.modalities),
        "embedding_shapes": embeddings,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-root", type=Path, default=Path("runs/open-brain-example")
    )
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=6)
    args = parser.parse_args()
    result = build_and_train(
        args.output_root, steps=args.steps, batch_size=args.batch_size
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
