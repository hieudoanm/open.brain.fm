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
)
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
    config.validate()
    return config


def learning_rate(step: int, *, base: float, warmup: int, total: int, floor: float = 0.0) -> float:
    """Linear warmup followed by cosine decay."""
    if warmup and step < warmup:
        return base * (step + 1) / warmup
    if total <= warmup:
        return base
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
    )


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
        betas=(0.9, 0.95),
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
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr
                batch, valid_channels = batch_sample
                batch = batch.to(device, non_blocking=True)
                if valid_channels is not None:
                    valid_channels = valid_channels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                use_autocast = device.type == "cuda" and args.precision == "bf16"
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_autocast):
                    output = model(batch, valid_channels=valid_channels, modality=modality)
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
    parser.add_argument("--weight-decay", type=float, default=0.05)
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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    metrics = train(args)
    if is_main_process():
        print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
