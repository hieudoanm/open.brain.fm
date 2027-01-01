"""Self-supervised training entry point.

Run locally for smoke tests or through torchrun in GitHub Actions/self-hosted GPU runners:

    torchrun --standalone --nproc_per_node=8 -m stroke_model.train \
      --data-root /mnt/open-brain-fm/tensors --output-root /mnt/open-brain-fm/runs/foundation
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from .checkpointing import save_checkpoint
from .config import OpenBrainModelConfig, get_preset
from .data import (
    MultimodalBatchSampler,
    NPZWindowDataset,
    SyntheticBrainDataset,
    SyntheticMultimodalBrainDataset,
    collate_multimodal_window_samples,
    collate_window_samples,
    subsample_batch_channels,
)
from .evaluation import masked_patch_r2
from .modalities import normalize_modalities
from .model import OpenBrainFoundationModel, parameter_summary

LOGGER = logging.getLogger(__name__)


def distributed_info() -> tuple[int, int, int]:
    """Return ``(rank, world_size, local_rank)`` from torchrun environment variables."""
    return (
        int(os.environ.get("RANK", "0")),
        int(os.environ.get("WORLD_SIZE", "1")),
        int(os.environ.get("LOCAL_RANK", "0")),
    )


def initialize_distributed(device: torch.device) -> tuple[int, int, int]:
    rank, world_size, local_rank = distributed_info()
    if world_size > 1 and not torch.distributed.is_initialized():
        backend = "nccl" if device.type == "cuda" else "gloo"
        torch.distributed.init_process_group(backend=backend)
    return rank, world_size, local_rank


def is_main_process() -> bool:
    return distributed_info()[0] == 0


def parse_modalities(value: str | None) -> tuple[str, ...] | None:
    if not value:
        return None
    return normalize_modalities([part.strip() for part in value.split(",") if part.strip()])


def load_config(args: argparse.Namespace) -> OpenBrainModelConfig:
    if args.config:
        config = OpenBrainModelConfig.from_json(args.config)
    else:
        config = get_preset(args.model_config)
    if modalities := parse_modalities(args.modalities):
        values = config.to_dict()
        values["modalities"] = list(modalities)
        config = OpenBrainModelConfig.from_dict(values)
    overrides: dict[str, Any] = {}
    if getattr(args, "symmetric_masking", False):
        overrides["symmetric_masking"] = True
    if getattr(args, "coord_noise_std", None):
        overrides["coord_noise_std"] = float(args.coord_noise_std)
    if overrides:
        values = config.to_dict()
        values.update(overrides)
        config = OpenBrainModelConfig.from_dict(values)
    config.validate()
    return config


def learning_rate(
    step: int,
    *,
    base: float,
    warmup: int,
    total: int,
    floor: float = 0.0,
    schedule: str = "cosine",
) -> float:
    """Learning-rate schedules: cosine decay or warmup-stable-decay (WSD).

    WSD follows the Universal Brain Model recipe: linear warmup, a constant stable phase
    covering 90% of training, then a ``1 - sqrt(t)`` decay to the floor over the final 10%.
    """
    if warmup and step < warmup:
        return base * (step + 1) / warmup
    if total <= warmup:
        return base
    if schedule == "wsd":
        decay_start = warmup + int(0.9 * max(1, total - warmup))
        if step < decay_start:
            return base
        decay_steps = max(1, total - decay_start)
        progress = min(1.0, (step - decay_start) / decay_steps)
        return floor + (base - floor) * (1.0 - math.sqrt(progress))
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return floor + (base - floor) * cosine


def build_dataset(args: argparse.Namespace, modalities: tuple[str, ...]):
    multimodal = len(modalities) > 1
    if args.synthetic:
        if multimodal:
            return SyntheticMultimodalBrainDataset(
                modalities=modalities,
                length=args.synthetic_length,
                channels=args.synthetic_channels,
                timepoints=args.window_timepoints,
            )
        return SyntheticBrainDataset(
            length=args.synthetic_length,
            channels=args.synthetic_channels,
            timepoints=args.window_timepoints,
        )
    if not args.data_root:
        raise ValueError("--data-root is required unless --synthetic is used")
    return NPZWindowDataset(
        args.data_root,
        return_valid_channels=True,
        return_modality=multimodal,
        return_positions=multimodal,
    )


def evaluate_masked_r2(
    model,
    dataset,
    *,
    modalities: tuple[str, ...],
    device: torch.device,
    windows_per_modality: int,
    seed: int,
) -> dict[str, float]:
    """Deterministic masked-patch R2 probe on a small fixed set of training-corpus windows.

    This is a lightweight pretraining-quality signal, not a substitute for a fully held-out
    dataset evaluation. Indices are chosen deterministically per modality so values are
    comparable across epochs.
    """
    results: dict[str, float] = {}
    for modality in modalities:
        indices = (
            [
                index
                for index in range(len(dataset))
                if str(dataset.modality_for_index(index)) == modality
            ]
            if hasattr(dataset, "modality_for_index")
            else list(range(len(dataset)))
        )
        if not indices:
            continue
        stride = max(1, len(indices) // max(1, windows_per_modality))
        chosen = indices[::stride][:windows_per_modality]
        if not chosen:
            continue
        samples = [dataset[index] for index in chosen]
        windows = []
        positions_list = []
        has_positions = True
        for sample in samples:
            item = sample if isinstance(sample, tuple) else (sample,)
            windows.append(item[0])
            has_positions = has_positions and len(item) >= 4
            if len(item) >= 4:
                positions_list.append(item[3])
        import torch as torch_module

        max_channels = max(window.shape[0] for window in windows)
        max_time = max(window.shape[1] for window in windows)
        x = torch_module.zeros(len(windows), max_channels, max_time)
        positions = torch_module.zeros(len(windows), max_channels, 3)
        for row, window in enumerate(windows):
            x[row, : window.shape[0], : window.shape[1]] = window
        if has_positions and positions_list:
            for row, position in enumerate(positions_list):
                positions[row, : position.shape[0]] = position
        else:
            positions = None
        value = masked_patch_r2(
            model,
            x.to(device),
            modality=modality,
            channel_positions=None if positions is None else positions.to(device),
        )
        if value is not None:
            results[modality] = value
    model.train()
    return results


def train(args: argparse.Namespace) -> dict[str, Any]:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    rank, world_size, local_rank = initialize_distributed(device)
    if device.type == "cuda":
        torch.cuda.set_device(local_rank)
    config = load_config(args)
    modalities = config.modalities
    multimodal = len(modalities) > 1
    dataset = build_dataset(args, modalities)
    sampler = None
    batch_sampler = None
    if multimodal:
        batch_sampler = MultimodalBatchSampler(
            dataset,
            batch_size=args.batch_size,
            modalities=modalities,
            shuffle=args.shuffle,
            seed=args.seed,
            rank=rank,
            num_replicas=world_size,
            drop_last=True,
        )
        loader = DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            collate_fn=collate_multimodal_window_samples,
        )
    else:
        sampler = (
            DistributedSampler(dataset, shuffle=True, seed=args.seed) if world_size > 1 else None
        )
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=sampler is None and args.shuffle,
            sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            collate_fn=collate_window_samples,
            drop_last=True,
        )
    if len(loader) == 0:
        raise ValueError(
            "no complete training batches: increase dataset length/corpus size or reduce batch size"
        )
    model = OpenBrainFoundationModel(config).to(device)
    if world_size > 1:
        model = DistributedDataParallel(
            model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            # Homogeneous modality batches intentionally use only one input projection and one
            # reconstruction head per step, while the shared trunk is always active.
            find_unused_parameters=multimodal,
        )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        # Universal Brain Model pretraining recipe: beta2 0.999, weight decay 0.02, no dropout.
        betas=(0.9, 0.999),
    )
    steps_per_epoch = max(1, len(loader))
    total_steps = max(1, steps_per_epoch * args.epochs)
    if args.limit_steps:
        total_steps = min(total_steps, args.limit_steps * args.epochs)
    output_root = Path(args.output_root)
    if is_main_process():
        output_root.mkdir(parents=True, exist_ok=True)
        (output_root / "config.json").write_text(
            json.dumps(config.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        summary = parameter_summary(model.module if hasattr(model, "module") else model)
        (output_root / "model_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    metrics_path = output_root / "metrics.jsonl"
    global_step = 0
    last_metrics: dict[str, Any] = {}
    started = time.time()
    for epoch in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        if batch_sampler is not None:
            batch_sampler.set_epoch(epoch)
        model.train()
        running = 0.0
        seen = 0
        epoch_steps = 0
        modality_running: dict[str, float] = {}
        modality_seen: dict[str, int] = {}
        stop_epoch = False
        for batch_payload in loader:
            if args.limit_steps and epoch_steps >= args.limit_steps:
                break
            if multimodal:
                batch_items = list(batch_payload.items())
            else:
                batch_items = [(modalities[0], batch_payload)]
            for modality, batch_sample in batch_items:
                if args.limit_steps and epoch_steps >= args.limit_steps:
                    stop_epoch = True
                    break
                lr = learning_rate(
                    global_step,
                    base=args.learning_rate,
                    warmup=args.warmup_steps,
                    total=total_steps,
                    schedule=args.lr_schedule,
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr
                if len(batch_sample) == 3:
                    batch, valid_channels, channel_positions = batch_sample
                else:
                    batch, valid_channels = batch_sample
                    channel_positions = None
                batch = batch.to(device, non_blocking=True)
                if valid_channels is not None:
                    valid_channels = valid_channels.to(device, non_blocking=True)
                if channel_positions is not None:
                    channel_positions = channel_positions.to(device, non_blocking=True)
                if args.max_train_channels:
                    batch, valid_channels, channel_positions = subsample_batch_channels(
                        batch,
                        valid_channels,
                        channel_positions,
                        max_channels=args.max_train_channels,
                    )
                optimizer.zero_grad(set_to_none=True)
                use_autocast = device.type == "cuda" and args.precision == "bf16"
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_autocast):
                    output = model(
                        batch,
                        valid_channels=valid_channels,
                        channel_positions=channel_positions,
                        modality=modality,
                    )
                    loss = output["loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
                optimizer.step()
                global_step += 1
                epoch_steps += 1
                loss_value = float(loss.detach().cpu())
                running += loss_value
                seen += 1
                modality_running[modality] = modality_running.get(modality, 0.0) + loss_value
                modality_seen[modality] = modality_seen.get(modality, 0) + 1
            if stop_epoch:
                break
        mean_loss = running / max(1, seen)
        if world_size > 1:
            tensor = torch.tensor([mean_loss], device=device)
            torch.distributed.all_reduce(tensor)
            mean_loss = float(tensor.item() / world_size)
        validation_r2: dict[str, float] = {}
        if args.validation_windows:
            validation_r2 = evaluate_masked_r2(
                model.module if hasattr(model, "module") else model,
                dataset,
                modalities=modalities,
                device=device,
                windows_per_modality=args.validation_windows,
                seed=args.seed,
            )
        last_metrics = {
            "epoch": epoch,
            "step": global_step,
            "modalities": list(modalities),
            "modality_losses": {
                modality: modality_running[modality] / max(1, modality_seen[modality])
                for modality in sorted(modality_running)
            },
            "train_loss": mean_loss,
            "learning_rate": lr,
            "elapsed_seconds": round(time.time() - started, 3),
        }
        if validation_r2:
            last_metrics["masked_patch_r2"] = validation_r2
            if is_main_process():
                LOGGER.info(
                    "epoch %d masked-patch R2: %s",
                    epoch,
                    {key: round(value, 4) for key, value in validation_r2.items()},
                )
        if is_main_process():
            LOGGER.info("epoch %d: loss %.6f", epoch, mean_loss)
            with metrics_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(last_metrics, sort_keys=True) + "\n")
            raw_model = model.module if hasattr(model, "module") else model
            save_checkpoint(
                output_root / "last.pt",
                model=raw_model,
                optimizer=optimizer,
                epoch=epoch,
                step=global_step,
                metrics=last_metrics,
            )
    if world_size > 1:
        torch.distributed.destroy_process_group()
    return last_metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="open-brain-fm-train")
    parser.add_argument("--data-root", type=Path, help="root containing .npz window shards")
    parser.add_argument("--output-root", type=Path, default=Path("runs/default"))
    parser.add_argument("--config", type=Path, help="JSON override of OpenBrainModelConfig")
    parser.add_argument(
        "--model-config",
        choices=["smoke", "xtiny", "tiny", "small", "base", "large"],
        default="base",
        help="named model size when --config is absent",
    )
    parser.add_argument(
        "--modalities",
        help="comma-separated enabled modalities; overrides the config value",
    )
    parser.add_argument(
        "--symmetric-masking",
        action="store_true",
        help="enable LaBraM symmetric masking (two complementary masked passes per batch)",
    )
    parser.add_argument(
        "--coord-noise-std",
        type=float,
        default=0.0,
        help="Gaussian jitter std on normalized sensor coordinates during training "
        "(REVE montage robustness augmentation)",
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--shuffle",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="shuffle training windows; --no-shuffle preserves deterministic multimodal cycles",
    )
    parser.add_argument("--learning-rate", type=float, default=1.5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.02)
    parser.add_argument(
        "--lr-schedule",
        choices=["cosine", "wsd"],
        default="cosine",
        help="cosine decay or warmup-stable-decay (Universal Brain Model recipe)",
    )
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--cpu", action="store_true", help="force CPU even when CUDA is available")
    parser.add_argument("--limit-steps", type=int, help="optional optimizer steps per epoch")
    parser.add_argument("--synthetic", action="store_true", help="use deterministic synthetic data")
    parser.add_argument("--synthetic-length", type=int, default=256)
    parser.add_argument("--synthetic-channels", type=int, default=128)
    parser.add_argument("--window-timepoints", type=int, default=16)
    parser.add_argument(
        "--max-train-channels",
        type=int,
        default=0,
        help="randomly subsample each batch to this many channels (montage-invariance "
        "augmentation from Universal Brain Model); 0 disables",
    )
    parser.add_argument(
        "--validation-windows",
        type=int,
        default=8,
        help="windows per modality for the deterministic masked-patch R2 probe; 0 disables",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    metrics = train(args)
    if is_main_process():
        print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
