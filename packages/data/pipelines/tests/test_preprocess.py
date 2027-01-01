import numpy as np
import pytest

from stroke_ai.pipeline.preprocess import make_windows, temporal_zscore


def test_temporal_zscore_preserves_zero_variance_channel() -> None:
    array = np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 3.0]], dtype=np.float32)
    result = temporal_zscore(array)
    assert np.allclose(result[0], 0.0)
    assert np.allclose(result[1].mean(), 0.0)
    assert np.allclose(result[1].std(), 1.0, atol=1e-6)


def test_make_windows_complete_only() -> None:
    array = np.arange(20, dtype=np.float32).reshape(2, 10)
    windows = make_windows(array, window_timepoints=4, stride_timepoints=3)
    assert windows.shape == (3, 2, 4)
    assert np.array_equal(windows[0], array[:, :4])
    assert np.array_equal(windows[-1], array[:, 6:10])


def test_make_windows_too_short() -> None:
    windows = make_windows(np.zeros((2, 3), dtype=np.float32), window_timepoints=4)
    assert windows.shape == (0, 2, 4)


def test_resample_linear_time() -> None:
    from stroke_ai.pipeline.preprocess import resample_linear_time

    array = np.array([[0.0, 1.0, 2.0, 3.0]], dtype=np.float32)
    result = resample_linear_time(array, source_step=0.5, target_step=1.0)
    assert result.shape[-1] == 2
    assert np.allclose(result, [0.5, 2.5])


def test_fmriprep_command_contains_cifti_requirements(tmp_path) -> None:
    from stroke_ai.pipeline.fmriprep import fmriprep_docker_command, shell_command

    command = fmriprep_docker_command(
        bids_dir=tmp_path / "bids",
        output_dir=tmp_path / "out",
        work_dir=tmp_path / "work",
        license_file=tmp_path / "license.txt",
        participant_label="01",
    )
    rendered = shell_command(command)
    assert "--cifti-output 91k" in rendered
    assert "--output-spaces fsLR" in rendered
    assert "--participant-label 01" in rendered
    assert "/license.txt" in command


def test_tensorize_eeg_fif_with_mne(tmp_path) -> None:
    mne = pytest.importorskip("mne")
    from stroke_ai.pipeline.preprocess import tensorize_file

    rng = np.random.default_rng(0)
    info = mne.create_info(["Cz", "Pz", "Oz"], 250.0, ["eeg"] * 3)
    raw = mne.io.RawArray(rng.normal(size=(3, 1000)) * 1e-6, info, verbose=False)
    source = tmp_path / "sub-01_task-test_eeg.fif"
    raw.save(source, overwrite=True, verbose=False)

    output = tensorize_file(
        source,
        tmp_path / "out",
        window_timepoints=32,
        target_frame_seconds=0.005,
    )
    assert output is not None
    with np.load(output) as archive:
        assert archive["windows"].shape == (25, 3, 32)
        assert str(archive["modality"].item()) == "eeg"
        assert archive["valid_channels"].all()


def test_ctf_container_root() -> None:
    from pathlib import Path

    from stroke_ai.pipeline.preprocess import ctf_container_root

    root = ctf_container_root(Path("x/ds/1.0/sub-01/meg/sub-01_task-rest_meg.ds/BadChannels"))
    assert str(root).endswith("sub-01_task-rest_meg.ds")
