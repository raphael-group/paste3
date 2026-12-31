import numpy as np
import torch

from paste3.dataset import AlignmentDataset, Slice


def test_dataset(sample_data_files):
    dataset = AlignmentDataset(file_paths=sample_data_files)
    # common prefix of slice file paths
    assert str(dataset) == "paste3_sample_patient_2"
    assert len(dataset) == 3  # 3 slices
    for slice in dataset:
        assert isinstance(slice, Slice)


def test_dataset_pairwise_align(sample_data_files):
    dataset = AlignmentDataset(file_paths=sample_data_files)
    aligned_dataset, rotation_angles, translations = dataset.pairwise_align(
        overlap_fraction=0.7
    )

    assert len(aligned_dataset) == 3  # same number of slices, but aligned

    assert np.allclose(rotation_angles[0].detach().cpu().numpy(), 0.0752700683887731)
    assert np.allclose(rotation_angles[1].detach().cpu().numpy(), -0.05632775796071836)

    assert np.allclose(
        torch.stack(translations[0]).detach().cpu().numpy(),
        [[18.48017392, 22.55185550], [19.00711717, 14.71012733]],
    )
    assert np.allclose(
        torch.stack(translations[1]).detach().cpu().numpy(),
        [[5.42311215, 4.86819328], [19.06433670, 20.62104248]],
    )


def test_dataset_center_align(sample_data_files):
    dataset = AlignmentDataset(file_paths=sample_data_files)
    center_slice, pis = dataset.find_center_slice(max_iter=1)
    assert isinstance(center_slice, Slice)
    aligned_dataset = dataset.center_align(center_slice=center_slice, pis=pis)
    assert len(aligned_dataset) == 3  # same number of slices, but aligned
