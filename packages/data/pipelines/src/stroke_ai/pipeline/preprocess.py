"""Prepare normalized fixed-length brain-signal windows.

fMRI input is expected to be spatially normalized already; conversion of raw BOLD to a standard
fsLR/CIFTI representation remains the responsibility of fMRIPrep or an equivalent external
pipeline. EEG, MEG, fNIRS, iEEG, and OPM-MEG inputs are read through MNE-Python when the optional
neurophysiology dependency is installed, resampled to modality-specific canonical rates, sorted by
channel name, z-scored, and windowed.
"""

from __future__ import annotations

import contextlib
import json
import logging
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

LOGGER = logging.getLogger(__name__)

# These values intentionally mirror stroke_model.modalities.MODALITY_SPECS. The pipeline package
# remains independently installable, so the constants are duplicated rather than imported across
# package boundaries.
MODALITY_PREPROCESSING = {
    # Filtering/scaling contracts follow the convergent practice of Universal Brain Model,
    # LaBraM, and Brain-OF: band-pass and notch filtering before resampling, robust per-channel
    # scaling, and clipping of outlier amplitudes. Rates mirror stroke_model.modalities.
    "fmri": {"sample_rate_hz": 1.0, "window_seconds": 16.0, "clip": 5.0},
    "eeg": {
        "sample_rate_hz": 200.0,
        "window_seconds": 8.0,
        "bandpass_hz": (0.1, 75.0),
        "notch_hz": (50.0, 60.0),
        "clip": 20.0,
    },
    "meg": {
        "sample_rate_hz": 200.0,
        "window_seconds": 8.0,
        "bandpass_hz": (0.1, 75.0),
        "notch_hz": (50.0, 60.0),
        "clip": 20.0,
    },
    "fnirs": {
        "sample_rate_hz": 20.0,
        "window_seconds": 16.0,
        "bandpass_hz": (0.01, 0.5),
        "clip": 5.0,
    },
    "ieeg": {
        "sample_rate_hz": 500.0,
        "window_seconds": 8.0,
        "bandpass_hz": (0.1, 200.0),
        "notch_hz": (50.0, 60.0),
        "clip": 20.0,
    },
    "opm_meg": {
        "sample_rate_hz": 200.0,
        "window_seconds": 8.0,
        "bandpass_hz": (0.1, 75.0),
        "notch_hz": (50.0, 60.0),
        "clip": 20.0,
    },
}


def normalize_modality(value: str) -> str:
    key = value.strip().lower().replace(" ", "_")
    aliases = {
        "nirs": "fnirs",
        "opm": "opm_meg",
        "opm-meg": "opm_meg",
        "bold": "fmri",
        "mri": "fmri",
    }
    key = aliases.get(key, key)
    if key not in MODALITY_PREPROCESSING:
        raise ValueError(
            f"unknown modality {value!r}; choose one of {sorted(MODALITY_PREPROCESSING)}"
        )
    return key


def modality_preprocessing_defaults(modality: str) -> dict[str, int | float]:
    spec = MODALITY_PREPROCESSING[normalize_modality(modality)]
    sample_rate = float(spec["sample_rate_hz"])
    return {
        "target_frame_seconds": 1.0 / sample_rate,
        "window_timepoints": int(round(sample_rate * float(spec["window_seconds"]))),
        "sample_rate_hz": sample_rate,
        "window_seconds": float(spec["window_seconds"]),
    }


def infer_modality_from_path(path: str | Path) -> str:
    """Infer the canonical modality from BIDS-ish suffixes and acquisition labels."""
    from ..openneuro.files import classify_path, modality_for_file_kind

    normalized = str(path).replace("\\", "/").lower()
    if "_meg.ds" in normalized:
        return "opm_meg" if "opm" in normalized else "meg"
    modality = modality_for_file_kind(classify_path(normalized))
    if modality:
        return modality
    if normalized.endswith((".nii", ".nii.gz", ".dtseries.nii")) or "_bold" in normalized:
        return "fmri"
    raise ValueError(f"cannot infer modality from path: {path}")


def ctf_container_root(path: str | Path) -> Path:
    """Return the ``*_meg.ds`` directory containing one downloaded CTF file path."""
    path = Path(path)
    parts = path.parts
    for index, part in enumerate(parts):
        if part.lower().endswith("_meg.ds"):
            return Path(*parts[: index + 1])
    raise ValueError(f"not inside a CTF *_meg.ds container: {path}")


def temporal_zscore(array: np.ndarray, *, clip: float | None = 5.0) -> np.ndarray:
    """Z-score every channel over time, preserving zero-variance channels as zeros."""
    array = np.asarray(array, dtype=np.float32)
    mean = array.mean(axis=-1, keepdims=True)
    std = array.std(axis=-1, keepdims=True)
    zscored = np.zeros_like(array, dtype=np.float32)
    np.divide(array - mean, std, out=zscored, where=std > 0)
    if clip is not None:
        np.clip(zscored, -clip, clip, out=zscored)
    return zscored


def robust_scale(array: np.ndarray, *, clip: float | None = 20.0) -> np.ndarray:
    """Scale every channel by its median and interquartile range over time.

    Robust scaling follows BrainLM/Universal Brain Model practice: heavy-tailed neurophysiology
    artifacts distort mean/variance estimates far more than median/IQR estimates. Zero-IQR
    channels are preserved as zeros.
    """
    array = np.asarray(array, dtype=np.float32)
    median = np.median(array, axis=-1, keepdims=True)
    q75, q25 = np.percentile(array, [75.0, 25.0], axis=-1, keepdims=True)
    iqr = (q75 - q25).astype(np.float32)
    scaled = np.zeros_like(array, dtype=np.float32)
    np.divide(array - median, iqr, out=scaled, where=iqr > 1e-12)
    if clip is not None:
        np.clip(scaled, -clip, clip, out=scaled)
    return scaled


def linear_detrend(array: np.ndarray) -> np.ndarray:
    """Remove the best-fit line from every channel of a ``(channels, time)`` array."""
    array = np.asarray(array, dtype=np.float32)
    if array.shape[-1] < 2:
        return array
    time = np.linspace(0.0, 1.0, array.shape[-1], dtype=np.float32)
    centered_time = time - time.mean()
    denominator = float((centered_time**2).sum())
    slope = (array * centered_time).sum(axis=-1, keepdims=True) / max(denominator, 1e-12)
    intercept = array.mean(axis=-1, keepdims=True)
    return (array - intercept - slope * centered_time).astype(np.float32)


def channel_positions_from_info(info, channel_names: list[str]) -> np.ndarray:
    """Extract ``(channels, 3)`` positions in millimetres for sorted channel names.

    Positions come from the recording digitization when available (MEG/iEEG/fNIRS almost always
    have them). EEG recordings without digitization fall back to the standard 10-05 montage
    matched by upper-cased channel name. Channels without any position receive zeros; the
    ``channel_positions_kind`` metadata field records which source was used.
    """
    locs = {}
    for channel in info["chs"]:
        loc = np.asarray(channel.get("loc", [])[:3], dtype=np.float64)
        if loc.shape == (3,) and np.isfinite(loc).all() and np.abs(loc).max() > 1e-9:
            locs[channel["ch_name"]] = loc * 1000.0  # MNE stores metres; the model expects mm
    kind = "digitization"
    if len(locs) < len(channel_names):
        try:
            import mne

            montage = mne.channels.make_standard_montage("standard_1020")
            montage_positions = montage.get_positions()["ch_pos"]
            for name in channel_names:
                if name in locs:
                    continue
                for key, position in montage_positions.items():
                    if key.upper() == name.upper() and np.abs(position).max() > 1e-9:
                        locs[name] = np.asarray(position, dtype=np.float64) * 1000.0
                        kind = "mixed_digitization_standard_1020"
                        break
        except Exception:  # montage lookup is best-effort only
            pass
        if not any(name in locs for name in channel_names):
            kind = "unavailable"
        elif len(locs) < len(channel_names) and kind == "digitization":
            kind = "partial_digitization"
    positions = np.zeros((len(channel_names), 3), dtype=np.float32)
    for index, name in enumerate(channel_names):
        if name in locs:
            positions[index] = locs[name]
    return positions, kind


def resample_linear_time(
    array: np.ndarray, *, source_step: float | None, target_step: float = 1.0
) -> np.ndarray:
    """Linearly resample ``(channels, time)`` to a uniform target frame interval.

    Sample centers are used for interpolation. This standardizes model input rate; it does not
    replace temporal filtering, motion censoring, or confound modeling.
    """
    array = np.asarray(array, dtype=np.float32)
    if source_step is None or source_step <= 0 or abs(source_step - target_step) < 1e-6:
        return array
    if target_step <= 0:
        raise ValueError("target_step must be positive")
    frames = array.shape[-1]
    if frames < 2:
        return array
    duration = frames * source_step
    positions = np.arange(target_step / 2, duration, target_step) / source_step - 0.5
    if len(positions) == 0:
        return array[:, :1]
    positions = np.clip(positions, 0.0, frames - 1.0)
    lower = np.floor(positions).astype(int)
    upper = np.minimum(lower + 1, frames - 1)
    weight = (positions - lower).astype(np.float32)[None, :]
    return array[:, lower] * (1 - weight) + array[:, upper] * weight


def make_windows(
    array: np.ndarray,
    *,
    window_timepoints: int,
    stride_timepoints: int | None = None,
) -> np.ndarray:
    """Return complete ``(windows, channels, time)`` slices of a ``(channels, time)`` array."""
    if window_timepoints <= 0:
        raise ValueError("window_timepoints must be positive")
    stride = stride_timepoints or window_timepoints
    if stride <= 0:
        raise ValueError("stride_timepoints must be positive")
    array = np.asarray(array)
    if array.ndim != 2:
        raise ValueError(f"expected (channels, time), got shape {array.shape}")
    if array.shape[-1] < window_timepoints:
        return np.empty((0, array.shape[0], window_timepoints), dtype=array.dtype)
    starts = range(0, array.shape[-1] - window_timepoints + 1, stride)
    return np.stack([array[:, start : start + window_timepoints] for start in starts])


def load_bold_array(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Load a CIFTI dense timeseries or volumetric NIfTI as ``(channels, time)``.

    CIFTI dense timeseries files store time on the first axis and grayordinates on the second in
    nibabel's array proxy. Volumetric inputs are flattened in voxel order and therefore require a
    subsequent atlas/parcel definition before they are scientifically comparable across subjects.
    """
    try:
        import nibabel as nib
    except ImportError as exc:
        raise RuntimeError(
            "tensor preparation requires the 'data' extra: pip install open-brain-fm-pipeline[data]"
        ) from exc

    path = Path(path)
    image = nib.load(path)
    data = np.asarray(image.dataobj, dtype=np.float32)
    name = path.name.lower()
    metadata: dict[str, Any] = {"source_shape": list(data.shape), "input_kind": "unknown"}
    if name.endswith(".ptseries.nii"):
        if data.ndim != 2:
            raise ValueError(f"expected a 2D parcellated timeseries in {path}, got {data.shape}")
        array = data.T if data.shape[0] < data.shape[1] else data
        metadata["input_kind"] = "cifti_parcellated_timeseries"
        with contextlib.suppress(Exception):
            metadata["source_frame_seconds"] = float(image.header.get_axis(0).step)
    elif name.endswith(".dtseries.nii"):
        if data.ndim != 2:
            raise ValueError(f"expected a 2D dense timeseries in {path}, got {data.shape}")
        # Dense timeseries are normally time x grayordinates.
        array = data.T if data.shape[0] < data.shape[1] else data
        metadata["input_kind"] = "cifti_dense_timeseries"
        with contextlib.suppress(Exception):
            metadata["source_frame_seconds"] = float(image.header.get_axis(0).step)
    elif data.ndim == 4:
        array = data.reshape((-1, data.shape[-1]))
        metadata["input_kind"] = "volumetric_nifti_flattened"
        if len(image.header.get_zooms()) >= 4:
            metadata["source_frame_seconds"] = float(image.header.get_zooms()[3])
    elif data.ndim == 2:
        array = data.T if data.shape[0] < data.shape[1] else data
        metadata["input_kind"] = "matrix"
    else:
        raise ValueError(f"unsupported fMRI array shape {data.shape} in {path}")
    return np.asarray(array, dtype=np.float32), metadata


def load_neurophysiology_array(
    path: str | Path,
    *,
    modality: str,
    target_sample_rate_hz: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load a supported EEG/MEG/fNIRS/iEEG/OPM-MEG recording as ``(channels, time)``.

    MNE performs anti-aliasing-aware resampling before extraction. Channels are sorted by name to
    make token order deterministic across acquisitions whose native channel ordering differs.
    """
    try:
        import mne
    except ImportError as exc:
        raise RuntimeError(
            "neurophysiology tensor preparation requires the optional dependency: "
            "pip install open-brain-fm-pipeline[neurophysiology]"
        ) from exc

    path = Path(path)
    suffix = path.suffix.lower()
    readers = {
        ".edf": mne.io.read_raw_edf,
        ".bdf": mne.io.read_raw_bdf,
        ".vhdr": mne.io.read_raw_brainvision,
        ".set": mne.io.read_raw_eeglab,
        ".fif": mne.io.read_raw_fif,
        ".snirf": mne.io.read_raw_snirf,
    }
    if suffix == ".ds":
        raw = mne.io.read_raw_ctf(path, preload=True)
    elif suffix in readers:
        raw = readers[suffix](path, preload=True)
    else:
        raise ValueError(f"unsupported {modality} recording format: {path}")
    raw.load_data()
    source_rate = float(raw.info["sfreq"])
    spec = MODALITY_PREPROCESSING[modality]
    nyquist = source_rate / 2.0
    duration_seconds = raw.times.size / max(source_rate, 1e-9)
    bandpass = spec.get("bandpass_hz")
    if bandpass:
        low, high = float(bandpass[0]), min(float(bandpass[1]), nyquist * 0.95)
        # FIR high-pass filters need several cycles of the lowest frequency to behave; short
        # recordings skip filtering rather than accept severe edge distortion.
        if low < high and duration_seconds >= 3.0 / max(low, 1e-9):
            with contextlib.suppress(Exception):
                raw.filter(l_freq=low, h_freq=high, verbose=False)
    notch = spec.get("notch_hz")
    if notch:
        freqs = [frequency for frequency in notch if frequency < nyquist * 0.95]
        if freqs and duration_seconds >= 3.0:
            with contextlib.suppress(Exception):
                raw.notch_filter(freqs=freqs, verbose=False)
    resampled = False
    if (
        target_sample_rate_hz is not None
        and target_sample_rate_hz > 0
        and abs(source_rate - target_sample_rate_hz) > 1e-9
    ):
        raw.resample(target_sample_rate_hz, npad="auto")
        resampled = True
    data = np.asarray(raw.get_data(), dtype=np.float32)
    order = np.argsort(np.asarray(raw.ch_names, dtype=str))
    data = data[order]
    channel_names = [raw.ch_names[index] for index in order]
    positions, positions_kind = channel_positions_from_info(raw.info, channel_names)
    output_rate = float(raw.info["sfreq"])
    metadata: dict[str, Any] = {
        "source_shape": list(data.shape),
        "input_kind": f"{modality}_{suffix.lstrip('.')}",
        "source_sampling_rate_hz": source_rate,
        "sampling_rate_hz": output_rate,
        "source_frame_seconds": 1.0 / output_rate,
        "resampled_with_mne": resampled,
        "channel_names": channel_names,
        "channel_ordering": "sorted_by_channel_name",
        "channel_positions_kind": positions_kind,
        "bandpass_hz": list(bandpass) if bandpass else None,
        "notch_hz": list(notch) if notch else None,
    }
    return data, metadata, positions


def load_neural_array(
    path: str | Path,
    *,
    modality: str,
    target_sample_rate_hz: float | None = None,
) -> tuple[np.ndarray, dict[str, Any], np.ndarray | None]:
    """Load any supported modality as ``(channels, time)`` plus optional channel positions."""
    if modality == "fmri":
        array, metadata = load_bold_array(path)
        return array, metadata, None
    return load_neurophysiology_array(
        path, modality=modality, target_sample_rate_hz=target_sample_rate_hz
    )


def output_name(source: str | Path) -> str:
    """Filesystem-safe tensor output name preserving the BIDS-ish source stem."""
    name = Path(source).name
    name = re.sub(
        r"\.(?:nii(?:\.gz)?|edf|bdf|vhdr|set|fif|snirf|ds)$",
        "",
        name,
        flags=re.IGNORECASE,
    )
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
    return name + ".npz"


def tensorize_file(
    source: str | Path,
    output_dir: str | Path,
    *,
    window_timepoints: int | None = None,
    stride_timepoints: int | None = None,
    clip_z: float = 5.0,
    dtype: str = "float16",
    target_frame_seconds: float | None = None,
    modality: str | None = None,
    metadata_extra: Mapping[str, Any] | None = None,
) -> Path | None:
    """Normalize one input and write windows plus a small JSON sidecar.

    Returns None when the run has fewer timepoints than one complete window.
    """
    modality = normalize_modality(modality or infer_modality_from_path(source))
    defaults = modality_preprocessing_defaults(modality)
    spec = MODALITY_PREPROCESSING[modality]
    window_timepoints = int(window_timepoints or defaults["window_timepoints"])
    target_frame_seconds = float(target_frame_seconds or defaults["target_frame_seconds"])
    clip = float(spec.get("clip", clip_z)) if clip_z == 5.0 else clip_z
    array, load_metadata, channel_positions = load_neural_array(
        source,
        modality=modality,
        target_sample_rate_hz=1.0 / target_frame_seconds,
    )
    array = resample_linear_time(
        array,
        source_step=load_metadata.get("source_frame_seconds"),
        target_step=target_frame_seconds,
    )
    array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    if modality == "fmri":
        # Universal Brain Model detrends and z-scores fMRI runs; neurophysiology uses robust
        # median/IQR scaling because heavy-tailed artifacts distort plain z-scoring (BrainLM).
        normalized = temporal_zscore(linear_detrend(array), clip=clip)
        normalization = "linear_detrend+temporal_zscore"
    else:
        normalized = robust_scale(array, clip=clip)
        normalization = "robust_median_iqr"
    windows = make_windows(
        normalized,
        window_timepoints=window_timepoints,
        stride_timepoints=stride_timepoints,
    )
    if len(windows) == 0:
        LOGGER.warning("skipping %s: fewer than %d timepoints", source, window_timepoints)
        return None
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / output_name(source)
    valid_channels = (normalized.std(axis=-1) > 1e-6).astype(np.bool_)
    arrays: dict[str, Any] = {
        "windows": windows.astype(dtype),
        "valid_channels": valid_channels,
        "modality": np.array(modality),
    }
    if channel_positions is not None and len(channel_positions) == normalized.shape[0]:
        arrays["channel_positions"] = channel_positions.astype(np.float32)
    np.savez_compressed(output, **arrays)
    metadata = {
        **load_metadata,
        "source": str(source),
        "modality": modality,
        "window_timepoints": window_timepoints,
        "stride_timepoints": stride_timepoints or window_timepoints,
        "window_count": int(len(windows)),
        "channel_count": int(normalized.shape[0]),
        "normalization": normalization,
        "target_frame_seconds": target_frame_seconds,
        "clip": clip,
        "has_channel_positions": "channel_positions" in arrays,
        **dict(metadata_extra or {}),
    }
    output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return output


def tensorize_entries(
    entries: list[Mapping[str, Any]],
    input_root: str | Path,
    output_dir: str | Path,
    **kwargs: Any,
) -> list[Path]:
    """Tensorize already-downloaded shard entries."""
    from .download import safe_destination

    outputs: list[Path] = []
    processed_containers: set[Path] = set()
    for entry in entries:
        kind = str(entry.get("kind") or "")
        if kind == "neurophysiology_companion":
            continue
        source = safe_destination(
            input_root,
            str(entry.get("dataset_id")),
            None if entry.get("snapshot_tag") is None else str(entry.get("snapshot_tag")),
            str(entry.get("path")),
        )
        modality = normalize_modality(
            str(entry.get("modality") or infer_modality_from_path(source))
        )
        if kind in {"meg_container_part", "opm_meg_container_part"}:
            source = ctf_container_root(source)
            if source in processed_containers:
                continue
            processed_containers.add(source)
        dataset_dir = (
            Path(output_dir)
            / str(entry.get("dataset_id") or "unknown")
            / str(entry.get("snapshot_tag") or "unknown")
        )
        provenance = {
            key: entry.get(key)
            for key in (
                "dataset_id",
                "snapshot_tag",
                "subject",
                "session",
                "task",
                "run",
                "space",
                "kind",
                "modality",
            )
        }
        if result := tensorize_file(
            source, dataset_dir, modality=modality, metadata_extra=provenance, **kwargs
        ):
            outputs.append(result)
    return outputs


def tensorize_directory(
    input_root: str | Path,
    output_dir: str | Path,
    *,
    pattern: str = "*_bold.dtseries.nii",
    **kwargs: Any,
) -> list[Path]:
    """Tensorize every matching dense-timeseries file below a directory.

    Relative parent directories are preserved so files from different subjects/sessions cannot
    collide. This is intended for local fMRIPrep output trees rather than OpenNeuro snapshots.
    """
    input_root = Path(input_root)
    output_dir = Path(output_dir)
    outputs: list[Path] = []
    for source in sorted(input_root.rglob(pattern)):
        relative_parent = source.parent.relative_to(input_root)
        metadata = {"local_relative_path": str(source.relative_to(input_root))}
        result = tensorize_file(
            source,
            output_dir / relative_parent,
            metadata_extra=metadata,
            **kwargs,
        )
        if result:
            outputs.append(result)
    return outputs
