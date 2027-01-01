from stroke_ai.openneuro.files import classify_path, extract_bids_entities, parse_files


def test_classify_raw_bold() -> None:
    path = "sub-01/ses-1/func/sub-01_ses-1_task-rest_run-01_bold.nii.gz"
    assert classify_path(path) == "raw_bold"


def test_classify_derivative_cifti() -> None:
    path = "derivatives/fmriprep/sub-01/func/sub-01_task-rest_space-fsLR_den-91k_bold.dtseries.nii"
    assert classify_path(path) == "cifti_fslr_bold"


def test_classify_preproc_nifti() -> None:
    path = "derivatives/fmriprep/sub-01/func/sub-01_task-rest_desc-preproc_bold.nii.gz"
    assert classify_path(path) == "preproc_bold"


def test_extract_entities() -> None:
    path = "sub-02/ses-post/func/sub-02_ses-post_task-motor_run-2_bold.nii.gz"
    assert extract_bids_entities(path) == {
        "subject": "02",
        "session": "post",
        "task": "motor",
        "run": "2",
    }


def test_parse_files_keeps_only_relevant_files() -> None:
    payloads = [
        {"filename": "README", "size": 1, "directory": False},
        {"filename": "sub-01/func/sub-01_task-rest_bold.nii.gz", "size": 10, "urls": ["u"]},
        {
            "filename": "derivatives/x/sub-01_task-rest_space-fsLR_bold.dtseries.nii",
            "size": 20,
            "urls": ["u2"],
        },
    ]
    files = parse_files(payloads)
    assert [file.kind for file in files] == ["raw_bold", "cifti_fslr_bold"]


def test_classify_multimodal_neurophysiology_files() -> None:
    assert classify_path("sub-01/eeg/sub-01_task-rest_eeg.edf") == "raw_eeg"
    assert classify_path("sub-01/ieeg/sub-01_task-rest_ieeg.vhdr") == "raw_ieeg"
    assert classify_path("sub-01/meg/sub-01_task-rest_meg.fif") == "raw_meg"
    assert classify_path("sub-01/meg/sub-01_task-rest_acq-opm_meg.fif") == "raw_opm_meg"
    assert classify_path("sub-01/nirs/sub-01_task-rest_nirs.snirf") == "raw_fnirs"


def test_parse_files_keeps_multimodal_inputs() -> None:
    payloads = [
        {"filename": "sub-01/eeg/sub-01_task-rest_eeg.edf", "size": 10, "urls": ["u"]},
        {"filename": "sub-01/nirs/sub-01_task-rest_nirs.snirf", "size": 20, "urls": ["u2"]},
    ]
    assert [file.kind for file in parse_files(payloads)] == ["raw_eeg", "raw_fnirs"]


def test_classify_neurophysiology_companions_and_ctf_container_parts() -> None:
    assert classify_path("sub-01/eeg/sub-01_task-rest_eeg.vmrk") == "neurophysiology_companion"
    assert classify_path("sub-01/ieeg/sub-01_task-rest_ieeg.fdt") == "neurophysiology_companion"
    assert classify_path("sub-01/meg/sub-01_task-rest_meg.ds/BadChannels") == "meg_container_part"
    assert (
        classify_path("sub-01/meg/sub-01_task-rest_acq-opm_meg.ds/BadChannels")
        == "opm_meg_container_part"
    )
