"""Canonical modality definitions for multimodal brain-signal pretraining."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class NeuralModalitySpec:
    """Canonical tensorization and patchification contract for one modality.

    ``canonical_channels`` is a preprocessing target/reference, not a hard requirement. Inputs with
    fewer channels are zero-padded at batch time; inputs with more channels are patchified as long
    as their spatial patch count does not exceed ``max_spatial_patches``. Electrophysiology and
    fNIRS use one channel per spatial patch so channel order is not hidden inside a mixed patch.
    """

    key: str
    label: str
    sample_rate_hz: float
    window_seconds: float
    canonical_channels: int
    spatial_patch_size: int
    time_patch_size: int
    max_spatial_patches: int
    max_time_patches: int
    input_kind: str
    notes: str

    @property
    def window_timepoints(self) -> int:
        return int(round(self.sample_rate_hz * self.window_seconds))

    @property
    def frame_seconds(self) -> float:
        return 1.0 / self.sample_rate_hz

    @property
    def patch_dim(self) -> int:
        return self.spatial_patch_size * self.time_patch_size


MODALITY_SPECS: dict[str, NeuralModalitySpec] = {
    "fmri": NeuralModalitySpec(
        key="fmri",
        label="fMRI",
        sample_rate_hz=1.0,
        window_seconds=16.0,
        canonical_channels=91_282,
        spatial_patch_size=714,
        time_patch_size=2,
        max_spatial_patches=128,
        max_time_patches=8,
        input_kind="fsLR dense timeseries or spatially normalized matrix",
        notes="fsLR 91k grayordinates are the production spatial standard.",
    ),
    "eeg": NeuralModalitySpec(
        key="eeg",
        label="EEG",
        sample_rate_hz=200.0,
        window_seconds=8.0,
        canonical_channels=64,
        spatial_patch_size=1,
        time_patch_size=200,
        max_spatial_patches=256,
        max_time_patches=8,
        input_kind="BIDS EEG recording",
        notes="Canonical preprocessing resamples scalp EEG to 200 Hz and preserves channels as tokens.",
    ),
    "meg": NeuralModalitySpec(
        key="meg",
        label="MEG",
        sample_rate_hz=200.0,
        window_seconds=8.0,
        canonical_channels=128,
        spatial_patch_size=1,
        time_patch_size=200,
        max_spatial_patches=256,
        max_time_patches=8,
        input_kind="BIDS MEG recording",
        notes="Canonical preprocessing resamples MEG sensor data to 200 Hz.",
    ),
    "fnirs": NeuralModalitySpec(
        key="fnirs",
        label="fNIRS",
        sample_rate_hz=20.0,
        window_seconds=16.0,
        canonical_channels=64,
        spatial_patch_size=1,
        time_patch_size=40,
        max_spatial_patches=256,
        max_time_patches=8,
        input_kind="SNIRF continuous-wave or haemoglobin recording",
        notes="Canonical preprocessing resamples fNIRS channels to 20 Hz.",
    ),
    "ieeg": NeuralModalitySpec(
        key="ieeg",
        label="iEEG",
        sample_rate_hz=500.0,
        window_seconds=8.0,
        canonical_channels=128,
        spatial_patch_size=1,
        time_patch_size=500,
        max_spatial_patches=256,
        max_time_patches=8,
        input_kind="BIDS intracranial EEG recording",
        notes="Canonical preprocessing resamples iEEG to 500 Hz to retain broad gamma-band structure.",
    ),
    "opm_meg": NeuralModalitySpec(
        key="opm_meg",
        label="OPM-MEG",
        sample_rate_hz=200.0,
        window_seconds=8.0,
        canonical_channels=128,
        spatial_patch_size=1,
        time_patch_size=200,
        max_spatial_patches=256,
        max_time_patches=8,
        input_kind="BIDS MEG recording acquired with optically pumped magnetometers",
        notes="OPM-MEG uses the MEG tensorization contract with a distinct modality embedding.",
    ),
}

DEFAULT_MODALITY = "fmri"
DEFAULT_MODALITIES = tuple(MODALITY_SPECS)
MODALITY_ALIASES = {
    "fmri": "fmri",
    "bold": "fmri",
    "mri": "fmri",
    "eeg": "eeg",
    "meg": "meg",
    "fnirs": "fnirs",
    "nirs": "fnirs",
    "ieeg": "ieeg",
    "opm": "opm_meg",
    "opm-meg": "opm_meg",
    "opm_meg": "opm_meg",
}


def normalize_modality_name(value: str) -> str:
    """Normalize common user/OpenNeuro spellings to a canonical modality key."""
    key = value.strip().lower().replace(" ", "_")
    return MODALITY_ALIASES.get(key, key)


def modality_names() -> tuple[str, ...]:
    return tuple(MODALITY_SPECS)


def get_modality_spec(value: str) -> NeuralModalitySpec:
    key = normalize_modality_name(value)
    try:
        return MODALITY_SPECS[key]
    except KeyError as exc:
        raise ValueError(
            f"unknown modality {value!r}; choose one of {sorted(MODALITY_SPECS)}"
        ) from exc


def normalize_modalities(values: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Normalize and validate an ordered modality set."""
    normalized: list[str] = []
    for value in values:
        key = get_modality_spec(value).key
        if key not in normalized:
            normalized.append(key)
    if not normalized:
        raise ValueError("at least one modality is required")
    return tuple(normalized)
