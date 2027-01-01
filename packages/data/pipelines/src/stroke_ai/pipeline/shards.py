"""Deterministic size-bounded shard plans for GitHub Actions matrix jobs."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from ..openneuro.files import modality_for_file_kind

NEUROPHYSIOLOGY_INPUT_KINDS = {
    "raw_eeg",
    "raw_ieeg",
    "raw_meg",
    "raw_opm_meg",
    "raw_fnirs",
}
NEUROPHYSIOLOGY_COMPANION_KINDS = {
    "neurophysiology_companion",
    "meg_container_part",
    "opm_meg_container_part",
}

PREFERENCE_GROUPS = {
    "multimodal": (),
    "cifti": ("cifti_fslr_bold", "cifti_bold"),
    "preproc": ("preproc_bold",),
    "raw": ("raw_bold",),
}


def select_input_files(
    record: Mapping[str, Any],
    *,
    prefer: str = "cifti",
    include_raw_fallback: bool = True,
    max_files_per_dataset: int | None = None,
) -> list[dict[str, Any]]:
    """Select model-input files from one catalogue record.

    fsLR CIFTI is preferred over generic CIFTI. Volumetric preprocessed BOLD is a secondary
    fallback. Raw BOLD is provenance-complete but not model-ready; it is selected only when no
    derivative exists and ``include_raw_fallback`` is true.
    """
    if prefer not in PREFERENCE_GROUPS:
        raise ValueError(f"prefer must be one of {sorted(PREFERENCE_GROUPS)}, got {prefer!r}")
    files = [
        dict(file)
        for file in (record.get("files") or [])
        if not is_noise_or_calibration_file(dict(file))
    ]
    if prefer == "multimodal":
        fmri_selected = select_input_files(
            {**record, "files": files},
            prefer="cifti",
            include_raw_fallback=include_raw_fallback,
        )
        if max_files_per_dataset is not None:
            fmri_selected = fmri_selected[:max_files_per_dataset]
        neurophysiology = [
            file
            for file in files
            if file.get("kind") in NEUROPHYSIOLOGY_INPUT_KINDS | NEUROPHYSIOLOGY_COMPANION_KINDS
        ]
        selected = [
            *fmri_selected,
            *select_neurophysiology_groups(
                neurophysiology, max_recordings_per_modality=max_files_per_dataset
            ),
        ]
    else:
        selected: list[dict[str, Any]] = []
        preferred_kinds = set(PREFERENCE_GROUPS[prefer])
        preferred = [file for file in files if file.get("kind") in preferred_kinds]
        if prefer == "cifti":
            fslr = [file for file in preferred if file.get("kind") == "cifti_fslr_bold"]
            selected = fslr or preferred
        if not selected and prefer != "preproc":
            selected = [file for file in files if file.get("kind") == "preproc_bold"]
        if not selected and include_raw_fallback:
            selected = [file for file in files if file.get("kind") == "raw_bold"]
    selected.sort(key=lambda file: str(file.get("path") or ""))
    if max_files_per_dataset is not None and prefer != "multimodal":
        selected = selected[:max_files_per_dataset]
    return selected


def is_noise_or_calibration_file(file: Mapping[str, Any]) -> bool:
    """Exclude empty-room noise and calibration acquisitions from model-input selection."""
    path = str(file.get("path") or "").lower()
    entities = file.get("entities") or {}
    task = str(entities.get("task") or "").lower()
    acquisition = str(entities.get("acquisition") or "").lower()
    return (
        "sub-emptyroom/" in path
        or path.startswith("sub-emptyroom/")
        or task == "noise"
        or acquisition in {"calibration", "crosstalk"}
    )


def modality_for_entry_file(file: Mapping[str, Any]) -> str | None:
    kind = str(file.get("kind") or "")
    modality = modality_for_file_kind(kind)
    if modality:
        return modality
    path = str(file.get("path") or "").lower()
    if kind == "neurophysiology_companion":
        if "_ieeg." in path:
            return "ieeg"
        if "_eeg." in path:
            return "eeg"
    return None


def neurophysiology_group_key(file: Mapping[str, Any]) -> str | None:
    """Return the recording key shared by a raw neurophysiology file and its companions."""
    import re

    path = str(file.get("path") or "").replace("\\", "/")
    lower = path.lower()
    if "_meg.ds/" in lower:
        end = lower.index("_meg.ds/") + len("_meg.ds")
        return path[:end]
    kind = str(file.get("kind") or "")
    if kind in NEUROPHYSIOLOGY_INPUT_KINDS:
        return re.sub(r"\.(?:edf|bdf|fif|vhdr|set|snirf)$", "", path, flags=re.IGNORECASE)
    if kind == "neurophysiology_companion":
        return re.sub(r"\.(?:eeg|vmrk|fdt)$", "", path, flags=re.IGNORECASE)
    return None


def select_neurophysiology_groups(
    files: list[dict[str, Any]], *, max_recordings_per_modality: int | None = None
) -> list[dict[str, Any]]:
    """Select complete neurophysiology recording groups without splitting companion files."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    input_groups: set[tuple[str, str]] = set()
    for file in files:
        key = neurophysiology_group_key(file)
        modality = modality_for_entry_file(file)
        if key is None or modality is None:
            continue
        group_key = (modality, key)
        groups.setdefault(group_key, []).append(file)
        if file.get("kind") in NEUROPHYSIOLOGY_INPUT_KINDS or file.get("kind") in {
            "meg_container_part",
            "opm_meg_container_part",
        }:
            input_groups.add(group_key)
    selected_keys = sorted(input_groups)
    if max_recordings_per_modality is not None:
        by_modality: dict[str, list[tuple[str, str]]] = {}
        for key in selected_keys:
            by_modality.setdefault(key[0], []).append(key)
        selected_keys = [
            key
            for modality in sorted(by_modality)
            for key in by_modality[modality][:max_recordings_per_modality]
        ]
    selected: list[dict[str, Any]] = []
    for key in selected_keys:
        selected.extend(sorted(groups[key], key=lambda file: str(file.get("path") or "")))
    return selected


def entry_group_key(entry: Mapping[str, Any]) -> str:
    """Return the atomic download/preprocess group for one shard entry.

    Neurophysiology recordings can span multiple files (BrainVision headers/data/markers,
    EEGLAB sidecars, or CTF ``*_meg.ds`` containers). Those files must stay in the same shard;
    splitting them by size would make an otherwise valid recording unreadable.
    """
    kind = str(entry.get("kind") or "")
    if kind in NEUROPHYSIOLOGY_INPUT_KINDS or kind in NEUROPHYSIOLOGY_COMPANION_KINDS:
        group = neurophysiology_group_key(entry)
        if group is not None:
            return (
                f"neurophysiology:{entry.get('dataset_id')}:{entry.get('snapshot_tag')}:"
                f"{entry.get('modality')}:{group}"
            )
    return f"file:{entry.get('dataset_id')}:{entry.get('snapshot_tag')}:{entry.get('path')}"


def iter_input_entries(
    records: Iterable[Mapping[str, Any]],
    *,
    prefer: str = "cifti",
    include_raw_fallback: bool = True,
    max_files_per_dataset: int | None = None,
) -> Iterable[dict[str, Any]]:
    """Yield normalized input entries with dataset provenance."""
    for record in records:
        for file in select_input_files(
            record,
            prefer=prefer,
            include_raw_fallback=include_raw_fallback,
            max_files_per_dataset=max_files_per_dataset,
        ):
            entities = dict(file.get("entities") or {})
            yield {
                "dataset_id": record.get("dataset_id"),
                "snapshot_tag": record.get("snapshot_tag"),
                "dataset_name": record.get("name"),
                "path": file.get("path"),
                "size": int(file.get("size") or 0),
                "url": (file.get("urls") or [None])[0],
                "kind": file.get("kind"),
                "modality": modality_for_entry_file(file),
                "subject": entities.get("subject"),
                "session": entities.get("session"),
                "task": entities.get("task"),
                "run": entities.get("run"),
                "space": entities.get("space"),
            }


def build_shards(
    records: Iterable[Mapping[str, Any]],
    *,
    shard_bytes: int,
    prefer: str = "cifti",
    include_raw_fallback: bool = True,
    max_files_per_dataset: int | None = None,
) -> dict[str, Any]:
    """Greedily pack atomic input groups into deterministic size-bounded shards.

    Multi-file neurophysiology recordings are never split. A recording larger than
    ``shard_bytes`` therefore forms an oversized shard rather than a broken partial download.
    """
    if shard_bytes <= 0:
        raise ValueError("shard_bytes must be positive")
    entries = list(
        iter_input_entries(
            records,
            prefer=prefer,
            include_raw_fallback=include_raw_fallback,
            max_files_per_dataset=max_files_per_dataset,
        )
    )
    entries.sort(
        key=lambda entry: (
            str(entry.get("dataset_id") or ""),
            str(entry.get("path") or ""),
        )
    )
    units: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        if entry.get("url"):
            units.setdefault(entry_group_key(entry), []).append(entry)
    ordered_units = [
        sorted(unit, key=lambda entry: str(entry.get("path") or ""))
        for _, unit in sorted(units.items())
    ]
    shards: list[list[dict[str, Any]]] = [[]]
    sizes = [0]
    for unit in ordered_units:
        size = sum(int(entry.get("size") or 0) for entry in unit)
        current = len(shards) - 1
        if shards[current] and sizes[current] + size > shard_bytes:
            shards.append([])
            sizes.append(0)
            current += 1
        shards[current].extend(unit)
        sizes[current] += size
    if not shards[0]:
        shards = []
        sizes = []
    return {
        "version": 1,
        "shard_bytes": shard_bytes,
        "preferred_input": prefer,
        "include_raw_fallback": include_raw_fallback,
        "shard_count": len(shards),
        "entry_count": sum(len(shard) for shard in shards),
        "total_bytes": sum(sizes),
        "shards": [
            {"index": index, "bytes": sizes[index], "entries": shard}
            for index, shard in enumerate(shards)
        ],
    }


def write_shards(plan: Mapping[str, Any], output: str | Path) -> Path:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def read_shards(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
