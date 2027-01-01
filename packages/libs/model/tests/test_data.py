import numpy as np

from stroke_model.data import NPZWindowDataset, SyntheticBrainDataset, collate_windows


def test_npz_window_dataset(tmp_path) -> None:
    windows = np.random.default_rng(0).normal(size=(3, 8, 16)).astype(np.float32)
    np.savez_compressed(tmp_path / "a.npz", windows=windows)
    dataset = NPZWindowDataset(tmp_path)
    assert len(dataset) == 3
    assert dataset[0].shape == (8, 16)
    assert np.allclose(dataset[1].numpy(), windows[1])


def test_collate_pads_channels_and_time() -> None:
    import torch

    batch = [torch.ones(4, 6), torch.ones(5, 3)]
    output = collate_windows(batch)
    assert output.shape == (2, 5, 6)
    assert output[1, 4, :3].sum() == 3
    assert output[1, 4, 3:].sum() == 0


def test_synthetic_dataset_is_deterministic() -> None:
    first = SyntheticBrainDataset(length=4)
    second = SyntheticBrainDataset(length=4)
    assert (first[0] == second[0]).all()
    assert not (first[0] == first[1]).all()


def test_npz_valid_channels_collate(tmp_path) -> None:
    import torch

    from stroke_model.data import collate_window_samples

    windows = np.ones((2, 4, 16), dtype=np.float32)
    valid = np.array([True, True, False, False])
    np.savez_compressed(tmp_path / "valid.npz", windows=windows, valid_channels=valid)
    dataset = NPZWindowDataset(tmp_path, return_valid_channels=True)
    sample = dataset[0]
    assert isinstance(sample, tuple)
    x, valid_batch = collate_window_samples([sample])
    assert x.shape == (1, 4, 16)
    assert valid_batch is not None
    assert valid_batch[0, :2].all()
    assert not valid_batch[0, 2:].any()
    assert torch.isfinite(x).all()


def test_multimodal_npz_and_grouped_collate(tmp_path) -> None:
    import torch

    from stroke_model.data import collate_multimodal_window_samples

    windows = np.ones((1, 4, 16), dtype=np.float32)
    valid = np.ones(4, dtype=np.bool_)
    np.savez_compressed(
        tmp_path / "eeg.npz", windows=windows, valid_channels=valid, modality=np.array("eeg")
    )
    dataset = NPZWindowDataset(tmp_path, return_valid_channels=True, return_modality=True)
    sample = dataset[0]
    assert sample[2] == "eeg"
    grouped = collate_multimodal_window_samples([sample])
    assert sorted(grouped) == ["eeg"]
    x, valid_batch, positions = grouped["eeg"]
    assert x.shape == (1, 4, 16)
    assert valid_batch is not None
    assert valid_batch.dtype == torch.bool
    assert positions is None


def test_multimodal_batch_sampler_yields_homogeneous_batches() -> None:
    from stroke_model.data import MultimodalBatchSampler, SyntheticMultimodalBrainDataset

    dataset = SyntheticMultimodalBrainDataset(modalities=["fmri", "eeg"], length=24)
    sampler = MultimodalBatchSampler(
        dataset,
        batch_size=4,
        modalities=["fmri", "eeg"],
        shuffle=False,
    )
    batches = list(sampler)
    assert len(batches) == len(sampler) == 6
    assert all(len(batch) == 4 for batch in batches)
    for batch in batches:
        assert len({dataset.modality_for_index(index) for index in batch}) == 1


def test_multimodal_batch_sampler_has_equal_distributed_cardinality() -> None:
    from stroke_model.data import MultimodalBatchSampler, SyntheticMultimodalBrainDataset

    dataset = SyntheticMultimodalBrainDataset(modalities=["fmri", "eeg"], length=25)
    samplers = [
        MultimodalBatchSampler(
            dataset,
            batch_size=4,
            modalities=["fmri", "eeg"],
            shuffle=False,
            rank=rank,
            num_replicas=2,
        )
        for rank in range(2)
    ]
    assert len(samplers[0]) == len(samplers[1])
    assert [len(list(sampler)) for sampler in samplers] == [len(samplers[0]), len(samplers[0])]
    for sampler in samplers:
        for batch in sampler:
            assert len({dataset.modality_for_index(index) for index in batch}) == 1
