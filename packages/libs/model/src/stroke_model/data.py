"""Torch datasets for tensor shards and deterministic smoke training."""

from __future__ import annotations

import json
import math
import random
from bisect import bisect_right
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .modalities import normalize_modalities, normalize_modality_name


class NPZWindowDataset(Dataset[torch.Tensor]):
    """Windows stored in compressed ``.npz`` files below a root.

    Each file must contain ``windows`` shaped ``(windows, channels, time)``. The dataset keeps one
    file open at a time per worker process through a small one-entry cache, which is adequate for
    sharded training while avoiding an upfront copy of the whole corpus.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        return_valid_channels: bool = False,
        return_modality: bool = False,
        return_positions: bool = False,
    ) -> None:
        self.root = Path(root)
        self.return_valid_channels = return_valid_channels
        self.return_modality = return_modality
        self.return_positions = return_positions
        self.files = sorted(self.root.rglob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"no .npz tensor shards below {self.root}")
        counts: list[int] = []
        modalities: list[str] = []
        positions: list[np.ndarray | None] = []
        for path in self.files:
            with np.load(path) as archive:
                if "windows" not in archive:
                    raise ValueError(f"{path} does not contain a 'windows' array")
                counts.append(int(archive["windows"].shape[0]))
                archive_modality = None
                if "modality" in archive:
                    archive_modality = str(np.asarray(archive["modality"]).item())
                positions.append(
                    np.asarray(archive["channel_positions"], dtype=np.float32)
                    if "channel_positions" in archive
                    else None
                )
            modalities.append(read_shard_modality(path, archive_modality=archive_modality))
        self.counts = counts
        self.file_modalities = modalities
        self.file_positions = positions
        self.cumulative = np.cumsum(counts).tolist()
        self._cache_index: int | None = None
        self._cache: np.ndarray | None = None
        self._valid_cache: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.cumulative[-1])

    def modality_for_index(self, index: int) -> str:
        """Return the shard modality containing one flat window index."""
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return self.file_modalities[bisect_right(self.cumulative, index)]

    def _arrays(self, file_index: int) -> tuple[np.ndarray, np.ndarray | None]:
        if self._cache_index != file_index or self._cache is None:
            with np.load(self.files[file_index]) as archive:
                self._cache = np.asarray(archive["windows"], dtype=np.float32)
                self._valid_cache = (
                    np.asarray(archive["valid_channels"], dtype=np.bool_)
                    if "valid_channels" in archive
                    else None
                )
            self._cache_index = file_index
        return self._cache, self._valid_cache

    def __getitem__(self, index: int):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        file_index = bisect_right(self.cumulative, index)
        previous = 0 if file_index == 0 else self.cumulative[file_index - 1]
        row = index - previous
        windows, valid_channels = self._arrays(file_index)
        window = torch.from_numpy(np.array(windows[row], dtype=np.float32))
        if not self.return_valid_channels and not self.return_modality:
            return window
        if valid_channels is None:
            valid = torch.ones(window.shape[0], dtype=torch.bool)
        else:
            valid = torch.from_numpy(np.array(valid_channels, dtype=np.bool_))
        if self.return_modality:
            modality = self.file_modalities[file_index]
            if self.return_positions:
                positions = self.file_positions[file_index]
                position_tensor = (
                    torch.from_numpy(np.array(positions, dtype=np.float32))
                    if positions is not None
                    else torch.zeros(window.shape[0], 3, dtype=torch.float32)
                )
                return window, valid, modality, position_tensor
            if self.return_valid_channels:
                return window, valid, modality
            return window, modality
        return window, valid


def read_shard_modality(path: str | Path, *, archive_modality: str | None = None) -> str:
    """Read the modality of a tensor shard, defaulting historical shards to fMRI."""
    if archive_modality:
        return normalize_modality_name(archive_modality)
    sidecar = Path(path).with_suffix(".json")
    if sidecar.exists():
        try:
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            metadata = {}
        if metadata.get("modality"):
            return normalize_modality_name(str(metadata["modality"]))
    return "fmri"


def collate_windows(batch: list[torch.Tensor]) -> torch.Tensor:
    """Collate windows, zero-padding rare channel/time differences within a batch."""
    if any(item.ndim != 2 for item in batch):
        raise ValueError("each window must have shape (channels, time)")
    channels = max(item.shape[0] for item in batch)
    timepoints = max(item.shape[1] for item in batch)
    output = torch.zeros(len(batch), channels, timepoints, dtype=batch[0].dtype)
    for index, item in enumerate(batch):
        output[index, : item.shape[0], : item.shape[1]] = item
    return output


def collate_window_samples(
    batch: list,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Collate tensors or ``(window, valid_channels)`` pairs from NPZ shards."""
    if not batch:
        raise ValueError("empty batch")
    if not isinstance(batch[0], tuple):
        return collate_windows(batch), None
    windows = [item[0] for item in batch]
    valid_items = [item[1] for item in batch]
    x = collate_windows(windows)
    channels = x.shape[1]
    valid = torch.zeros(len(batch), channels, dtype=torch.bool)
    for index, item in enumerate(valid_items):
        valid[index, : item.shape[0]] = item.bool()
    return x, valid


def collate_multimodal_window_samples(
    batch: list,
) -> dict[str, tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]]:
    """Group ``(window, valid_channels, modality[, positions])`` samples by modality.

    Returns per-modality ``(windows, valid_channels, channel_positions)`` triples. Positions
    are None unless every sample carries them.
    """
    if not batch:
        raise ValueError("empty batch")
    grouped: dict[str, list] = {}
    for item in batch:
        if not isinstance(item, tuple) or len(item) not in {3, 4}:
            raise ValueError(
                "multimodal collation expects (window, valid_channels, modality[, positions])"
            )
        window, valid, modality = item[0], item[1], item[2]
        positions = item[3] if len(item) == 4 else None
        grouped.setdefault(normalize_modality_name(str(modality)), []).append(
            (window, valid, positions)
        )
    output: dict[str, tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]] = {}
    for modality, samples in sorted(grouped.items()):
        windows, valids, positions_items = zip(*samples, strict=True)
        x = collate_windows(list(windows))
        channels = x.shape[1]
        valid = torch.zeros(len(samples), channels, dtype=torch.bool)
        for index, item in enumerate(valids):
            valid[index, : item.shape[0]] = item.bool()
        positions = None
        if all(item is not None for item in positions_items):
            positions = torch.zeros(len(samples), channels, 3, dtype=torch.float32)
            for index, item in enumerate(positions_items):
                positions[index, : item.shape[0]] = item.float()
        output[modality] = (x, valid, positions)
    return output


def subsample_batch_channels(
    x: torch.Tensor,
    valid_channels: torch.Tensor | None,
    channel_positions: torch.Tensor | None,
    *,
    max_channels: int,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Randomly subsample channels of a batch, keeping the same subset across samples.

    Universal Brain Model draws a random channel subset per window so the model cannot depend
    on a fixed montage. Per-batch subsetting keeps collation shapes rectangular while still
    preventing fixed-layout overfitting across steps.
    """
    if max_channels <= 0:
        raise ValueError("max_channels must be positive")
    channels = x.shape[1]
    if channels <= max_channels:
        return x, valid_channels, channel_positions
    keep = torch.randperm(channels, generator=generator)[:max_channels]
    keep = torch.sort(keep).values
    x = x[:, keep]
    if valid_channels is not None:
        valid_channels = valid_channels[:, keep]
    if channel_positions is not None:
        channel_positions = channel_positions[:, keep]
    return x, valid_channels, channel_positions


class MultimodalBatchSampler(Sampler[list[int]]):
    """Yield homogeneous-modality batches with synchronized distributed cardinality.

    Mixed-corpus training must not let modality composition determine how many DDP forward/backward
    calls each rank performs. This sampler therefore partitions every modality across ranks in the
    same spirit as ``DistributedSampler``, pads each modality to equal per-rank cardinality, and
    interleaves homogeneous batches in a deterministic modality order.
    """

    def __init__(
        self,
        dataset,
        *,
        batch_size: int,
        modalities: tuple[str, ...] | list[str],
        shuffle: bool = True,
        seed: int = 0,
        rank: int = 0,
        num_replicas: int = 1,
        drop_last: bool = True,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not 0 <= rank < num_replicas:
            raise ValueError("rank must be in [0, num_replicas)")
        self.dataset = dataset
        self.batch_size = batch_size
        self.modalities = normalize_modalities(list(modalities))
        self.shuffle = shuffle
        self.seed = seed
        self.rank = rank
        self.num_replicas = num_replicas
        self.drop_last = drop_last
        self.epoch = 0
        indices_by_modality: dict[str, list[int]] = {modality: [] for modality in self.modalities}
        for index in range(len(dataset)):
            modality = normalize_modality_name(str(dataset.modality_for_index(index)))
            if modality in indices_by_modality:
                indices_by_modality[modality].append(index)
        self.indices_by_modality = {
            modality: indices for modality, indices in indices_by_modality.items() if indices
        }
        if not self.indices_by_modality:
            raise ValueError("no dataset samples match the enabled modalities")
        missing = sorted(set(self.modalities) - set(self.indices_by_modality))
        if missing:
            import logging

            logging.getLogger(__name__).info(
                "no samples for enabled modalities in this corpus: %s", ",".join(missing)
            )

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _partition_indices(self, indices: list[int]) -> list[int]:
        if self.num_replicas == 1:
            return indices
        per_replica = int(math.ceil(len(indices) / self.num_replicas))
        total_size = per_replica * self.num_replicas
        padding = total_size - len(indices)
        if padding:
            indices = [*indices, *indices[:padding]]
        return indices[self.rank :: self.num_replicas]

    def _batch_count(self, sample_count: int) -> int:
        if self.drop_last:
            return sample_count // self.batch_size
        return int(math.ceil(sample_count / self.batch_size))

    def __len__(self) -> int:
        total = 0
        for indices in self.indices_by_modality.values():
            if self.num_replicas == 1:
                sample_count = len(indices)
            else:
                sample_count = int(math.ceil(len(indices) / self.num_replicas))
            total += self._batch_count(sample_count)
        return total

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        modality_order = sorted(self.indices_by_modality)
        if self.shuffle:
            rng.shuffle(modality_order)
        batches_by_modality: dict[str, list[list[int]]] = {}
        for modality in modality_order:
            indices = list(self.indices_by_modality[modality])
            if self.shuffle:
                rng.shuffle(indices)
            indices = self._partition_indices(indices)
            batches = [
                indices[start : start + self.batch_size]
                for start in range(0, len(indices), self.batch_size)
            ]
            if self.drop_last and batches and len(batches[-1]) < self.batch_size:
                batches.pop()
            batches_by_modality[modality] = batches
        interleaved: list[list[int]] = []
        max_batches = max((len(batches) for batches in batches_by_modality.values()), default=0)
        for batch_index in range(max_batches):
            for modality in modality_order:
                batches = batches_by_modality[modality]
                if batch_index < len(batches):
                    interleaved.append(batches[batch_index])
        return iter(interleaved)


class SyntheticBrainDataset(Dataset[torch.Tensor]):
    """Deterministic synthetic windows with occasional zeroed contiguous channel spans.

    The zeroed spans are a crude stand-in for missing/lesioned coverage and exist only to exercise
    the training path in CI. They are not a biological lesion simulator.
    """

    def __init__(
        self,
        *,
        length: int = 256,
        channels: int = 128,
        timepoints: int = 16,
        seed: int = 0,
    ) -> None:
        self.length = length
        self.channels = channels
        self.timepoints = timepoints
        self.seed = seed

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> torch.Tensor:
        generator = torch.Generator().manual_seed(self.seed * 1_000_003 + index)
        time = torch.linspace(0, 1, self.timepoints)
        phase = torch.rand(self.channels, 1, generator=generator) * 2 * torch.pi
        frequency = 1 + torch.rand(self.channels, 1, generator=generator) * 3
        signal = torch.sin(2 * torch.pi * frequency * time + phase)
        noise = 0.3 * torch.randn(self.channels, self.timepoints, generator=generator)
        x = signal + noise
        if index % 3 == 0:
            start = int(torch.randint(0, self.channels - 8, (1,), generator=generator))
            width = int(torch.randint(4, 12, (1,), generator=generator))
            x[start : start + width] = 0
        return x.float()


class SyntheticMultimodalBrainDataset(Dataset):
    """Deterministic synthetic samples cycled across enabled modalities for smoke training."""

    def __init__(
        self,
        *,
        modalities: tuple[str, ...] | list[str],
        length: int = 256,
        channels: int = 128,
        timepoints: int = 16,
        seed: int = 0,
    ) -> None:
        self.modalities = normalize_modalities(list(modalities))
        self.base = SyntheticBrainDataset(
            length=length, channels=channels, timepoints=timepoints, seed=seed
        )

    def __len__(self) -> int:
        return len(self.base)

    def modality_for_index(self, index: int) -> str:
        """Return the deterministic modality assigned to one synthetic index."""
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return self.modalities[index % len(self.modalities)]

    def channel_positions(self) -> torch.Tensor:
        """Deterministic quasi-uniform positions on a 100 mm sphere for smoke training."""
        generator = torch.Generator().manual_seed(self.base.seed + 17)
        directions = torch.randn(self.base.channels, 3, generator=generator)
        directions = directions / directions.norm(dim=1, keepdim=True).clamp_min(1e-6)
        return (directions * 100.0).float()

    def __getitem__(self, index: int):
        window = self.base[index]
        valid = window.abs().amax(dim=1) > 0
        modality = self.modalities[index % len(self.modalities)]
        return window, valid, modality, self.channel_positions()


SyntheticStrokeDataset = SyntheticBrainDataset


def write_synthetic_npz(
    root: str | Path,
    *,
    files: int = 2,
    windows_per_file: int = 16,
    modality: str = "fmri",
) -> Path:
    """Write small synthetic tensor shards in the same format as preprocessing output."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    dataset = SyntheticBrainDataset(length=files * windows_per_file)
    for file_index in range(files):
        start = file_index * windows_per_file
        windows = torch.stack(
            [dataset[index] for index in range(start, start + windows_per_file)]
        ).numpy()
        generator = torch.Generator().manual_seed(17)
        directions = torch.randn(windows.shape[1], 3, generator=generator)
        directions = directions / directions.norm(dim=1, keepdim=True).clamp_min(1e-6)
        np.savez_compressed(
            root / f"synthetic-{file_index:03d}.npz",
            windows=windows,
            valid_channels=np.ones(windows.shape[1], dtype=np.bool_),
            modality=np.array(normalize_modality_name(modality)),
            channel_positions=(directions * 100.0).float().numpy(),
        )
    return root
