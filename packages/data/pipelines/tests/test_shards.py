from stroke_ai.pipeline.shards import build_shards, select_input_files


def record() -> dict:
    return {
        "dataset_id": "ds000001",
        "snapshot_tag": "1.0.0",
        "name": "example",
        "files": [
            {
                "path": "sub-01/func/sub-01_task-rest_bold.nii.gz",
                "size": 100,
                "urls": ["https://example/raw"],
                "kind": "raw_bold",
                "entities": {"subject": "01"},
            },
            {
                "path": "derivatives/x/sub-01_task-rest_space-fsLR_bold.dtseries.nii",
                "size": 200,
                "urls": ["https://example/cifti"],
                "kind": "cifti_fslr_bold",
                "entities": {"subject": "01"},
            },
        ],
    }


def test_select_input_prefers_fslr_cifti() -> None:
    selected = select_input_files(record())
    assert len(selected) == 1
    assert selected[0]["kind"] == "cifti_fslr_bold"


def test_raw_fallback() -> None:
    row = record()
    row["files"] = row["files"][:1]
    selected = select_input_files(row, include_raw_fallback=True)
    assert selected[0]["kind"] == "raw_bold"


def test_build_shards_is_deterministic_and_size_bounded() -> None:
    row = record()
    row["files"] = row["files"][:1]
    plan = build_shards([row], shard_bytes=50)
    assert plan["shard_count"] == 1
    assert plan["entry_count"] == 1
    assert plan["total_bytes"] == 100
    assert plan == build_shards([row], shard_bytes=50)


def multimodal_record() -> dict:
    row = record()
    row["files"].extend(
        [
            {
                "path": "sub-01/eeg/sub-01_task-rest_eeg.bdf",
                "size": 20,
                "urls": ["https://example/eeg"],
                "kind": "raw_eeg",
                "entities": {"subject": "01", "task": "rest"},
            },
            {
                "path": "sub-01/meg/sub-01_task-rest_meg.ds/BadChannels",
                "size": 5,
                "urls": ["https://example/meg-part"],
                "kind": "meg_container_part",
                "entities": {"subject": "01", "task": "rest"},
            },
            {
                "path": "sub-emptyroom/meg/sub-emptyroom_task-noise_meg.fif",
                "size": 999,
                "urls": ["https://example/noise"],
                "kind": "raw_meg",
                "entities": {"subject": "emptyroom", "task": "noise"},
            },
        ]
    )
    return row


def test_multimodal_selection_combines_fmri_and_neurophysiology_without_noise() -> None:
    selected = select_input_files(multimodal_record(), prefer="multimodal")
    kinds = [file["kind"] for file in selected]
    assert "cifti_fslr_bold" in kinds
    assert "raw_eeg" in kinds
    assert "meg_container_part" in kinds
    assert "raw_meg" not in kinds


def test_multimodal_entries_carry_modalities() -> None:
    plan = build_shards([multimodal_record()], shard_bytes=1000, prefer="multimodal")
    entries = plan["shards"][0]["entries"]
    modalities = {entry["kind"]: entry.get("modality") for entry in entries}
    assert modalities["cifti_fslr_bold"] == "fmri"
    assert modalities["raw_eeg"] == "eeg"
    assert modalities["meg_container_part"] == "meg"


def test_multimodal_cap_preserves_companion_groups() -> None:
    row = {
        "dataset_id": "ds000001",
        "snapshot_tag": "1.0.0",
        "files": [
            {
                "path": "sub-01/ieeg/sub-01_task-a_ieeg.eeg",
                "size": 100,
                "urls": ["u"],
                "kind": "neurophysiology_companion",
                "entities": {"subject": "01"},
            },
            {
                "path": "sub-01/ieeg/sub-01_task-a_ieeg.vhdr",
                "size": 1,
                "urls": ["u"],
                "kind": "raw_ieeg",
                "entities": {"subject": "01"},
            },
            {
                "path": "sub-01/ieeg/sub-01_task-a_ieeg.vmrk",
                "size": 1,
                "urls": ["u"],
                "kind": "neurophysiology_companion",
                "entities": {"subject": "01"},
            },
        ],
    }
    selected = select_input_files(row, prefer="multimodal", max_files_per_dataset=1)
    assert [file["path"].rsplit(".", 1)[-1] for file in selected] == ["eeg", "vhdr", "vmrk"]


def test_neurophysiology_companion_groups_are_not_split_across_shards() -> None:
    row = {
        "dataset_id": "ds000001",
        "snapshot_tag": "1.0.0",
        "files": [
            {
                "path": "sub-01/eeg/sub-01_task-a_eeg.eeg",
                "size": 90,
                "urls": ["u-eeg"],
                "kind": "neurophysiology_companion",
                "entities": {"subject": "01"},
            },
            {
                "path": "sub-01/eeg/sub-01_task-a_eeg.vhdr",
                "size": 5,
                "urls": ["u-vhdr"],
                "kind": "raw_eeg",
                "entities": {"subject": "01"},
            },
            {
                "path": "sub-01/eeg/sub-01_task-a_eeg.vmrk",
                "size": 5,
                "urls": ["u-vmrk"],
                "kind": "neurophysiology_companion",
                "entities": {"subject": "01"},
            },
        ],
    }
    plan = build_shards([row], shard_bytes=10, prefer="multimodal")
    assert plan["shard_count"] == 1
    assert sorted(entry["path"].rsplit(".", 1)[-1] for entry in plan["shards"][0]["entries"]) == [
        "eeg",
        "vhdr",
        "vmrk",
    ]


def test_same_neurophysiology_paths_from_different_datasets_do_not_merge() -> None:
    def eeg_row(dataset_id: str) -> dict:
        return {
            "dataset_id": dataset_id,
            "snapshot_tag": "1.0.0",
            "files": [
                {
                    "path": "sub-01/eeg/sub-01_task-a_eeg.vhdr",
                    "size": 5,
                    "urls": ["u-vhdr"],
                    "kind": "raw_eeg",
                    "entities": {"subject": "01"},
                }
            ],
        }

    plan = build_shards(
        [eeg_row("ds000001"), eeg_row("ds000002")], shard_bytes=100, prefer="multimodal"
    )
    entries = plan["shards"][0]["entries"]
    assert sorted(entry["dataset_id"] for entry in entries) == ["ds000001", "ds000002"]
