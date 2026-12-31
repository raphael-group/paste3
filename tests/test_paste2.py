from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from anndata import AnnData

from paste3.paste import my_fused_gromov_wasserstein, pairwise_align

test_dir = Path(__file__).parent / "data"


@pytest.mark.parametrize(
    ("initial", "expected_loss"),
    [(None, 1.25), (np.array([[0, 2], [0, 0]]), 1.5)],
)
def test_partial_pairwise_initial_mass(initial, expected_loss):
    adata = AnnData(np.ones((2, 1)))
    adata.obsm["spatial"] = np.array([[0, 0], [1, 0]])
    _, log = pairwise_align(
        adata,
        adata.copy(),
        overlap_fraction=0.5,
        exp_dissim_matrix=np.array([[1, 3], [4, 2]]),
        alpha=0,
        pi_init=initial,
        use_gpu=False,
        maxIter=1,
    )

    # With no spatial cost the first loss is the cost of the initial plan.
    assert log["loss"][0] == pytest.approx(expected_loss)


@pytest.mark.parametrize(
    ("initial", "expected_loss"),
    [(None, 1.375), (np.array([[0.25, 0], [0, 0.25]]), 0.75)],
)
def test_partial_armijo_preserves_mass(initial, expected_loss):
    distances = torch.tensor([[0, 1], [1, 0]], dtype=torch.float64)
    plan, log = my_fused_gromov_wasserstein(
        torch.tensor([[1, 3], [4, 2]], dtype=torch.float64),
        distances,
        distances,
        torch.tensor([0.25, 0.75], dtype=torch.float64),
        torch.tensor([0.5, 0.5], dtype=torch.float64),
        alpha=0,
        overlap_fraction=0.5,
        pi_init=initial,
        armijo=True,
        numItermax=1,
    )
    assert log["loss"][0] == pytest.approx(expected_loss)
    assert plan.sum() == pytest.approx(0.5)


def test_reuse_partial_plan_at_small_overlap():
    distances = torch.tensor([[0, 1], [1, 0]], dtype=torch.float64)
    weights = torch.tensor([0.5, 0.5], dtype=torch.float64)
    cost = torch.tensor([[1, 3], [4, 2]], dtype=torch.float64)
    plan = None
    for _ in range(2):
        plan, _ = my_fused_gromov_wasserstein(
            cost,
            distances,
            distances,
            weights,
            weights,
            alpha=0,
            overlap_fraction=0.05,
            pi_init=plan,
            numItermax=1,
        )
        assert plan.sum() == pytest.approx(0.05, abs=1e-7)


@pytest.mark.parametrize(
    "initial",
    [
        [[0.75]],
        [[np.nan, 0], [0, 0.25]],
        [[-0.125, 0.375], [0.5, 0]],
        [[0.5, 0], [0, 0.5]],
        [[0.375, 0.375], [0, 0]],
        [[0.375, 0], [0.375, 0]],
    ],
)
@patch("paste3.paste.ot.optim.generic_conditional_gradient", return_value=(None, {}))
def test_invalid_partial_warm_start(solver, initial):
    distances = torch.tensor([[0, 1], [1, 0]], dtype=torch.float64)
    weights = torch.tensor([0.5, 0.5], dtype=torch.float64)
    with pytest.raises(ValueError, match="pi_init"):
        my_fused_gromov_wasserstein(
            torch.ones_like(distances),
            distances,
            distances,
            weights,
            weights,
            overlap_fraction=0.75,
            pi_init=torch.tensor(initial, dtype=torch.float64),
        )
    solver.assert_not_called()


@patch("paste3.paste.dissimilarity_metric")
def test_partial_pairwise_align_glmpca(fn, slices2):
    # Load pre-computed dissimilarity metrics,
    # since it is time-consuming to compute.
    data = np.load(test_dir / "test_partial_pairwise_align.npz")
    fn.return_value = torch.Tensor(data["glmpca"]).double()

    pi_BC, _ = pairwise_align(
        slices2[0],
        slices2[1],
        overlap_fraction=0.7,
        exp_dissim_metric="glmpca",
        norm=True,
        maxIter=10,
    )

    assert np.allclose(pi_BC.cpu().numpy(), data["pi_BC"], atol=1e-7)


def test_partial_pairwise_align_given_cost_matrix(slices):
    data = np.load(test_dir / "alignment_given_cost_matrix.npz", allow_pickle=True)
    sliceA = slices[1][:, data["common_genes"]]
    sliceB = slices[2][:, data["common_genes"]]

    glmpca_distance_matrix = torch.Tensor(data["exp_dissim_matrix"]).double()

    pairwise_info, log = pairwise_align(
        sliceA,
        sliceB,
        overlap_fraction=0.85,
        exp_dissim_matrix=glmpca_distance_matrix,
        alpha=0.1,
        norm=True,
        numItermax=10,
        maxIter=10,
    )
    assert np.allclose(data["expected_pairwise_info"], pairwise_info)
    assert log["loss"][-1].cpu().numpy() == pytest.approx(40.86483778564373)


def test_partial_pairwise_align_histology(slices2):
    data = np.load(test_dir / "partial_pairwise_align_histology.npz")
    pairwise_info, log = pairwise_align(
        slices2[0],
        slices2[1],
        overlap_fraction=0.7,
        alpha=0.1,
        exp_dissim_metric="euclidean",
        norm=True,
        numItermax=10,
        maxIter=10,
        do_histology=True,
    )
    assert log["loss"][-1].cpu().numpy() == pytest.approx(88.17782746699669)
    assert np.allclose(pairwise_info.cpu().numpy(), data["expected_pi"])


@pytest.mark.parametrize(
    ("armijo", "expected_log", "filename"),
    [
        (
            False,
            {
                "err": [0.04725039365366097],
                "loss": [
                    98.24808768269102,
                    52.68281009514989,
                    35.43598066425592,
                    30.82652947795306,
                    30.770076302105082,
                    30.763775615408637,
                    30.763418901496706,
                    30.76332791868975,
                    30.762808654741757,
                    30.762727812006336,
                    30.762727812006336,
                ],
                "partial_fgw_cost": 30.762727812006336,
            },
            "partial_fused_gromov_wasserstein",
        ),
        (
            True,
            {
                "err": [0.04725039365366097, 9.659795787581263e-08],
                "loss": [
                    98.24808768269102,
                    53.21849375707397,
                    35.64554887837073,
                    30.881993914750474,
                    30.771324406079934,
                    30.763800504925744,
                    30.763423666283348,
                    30.763328599181595,
                    30.762818343959903,
                    30.762728863994308,
                    30.762727822540885,
                    30.762727812111688,
                ],
                "partial_fgw_cost": 30.76272781211168,
            },
            "partial_fused_gromov_wasserstein_true",
        ),
    ],
)
def test_partial_fused_gromov_wasserstein(armijo, expected_log, filename):
    data = np.load(test_dir / "partial_fused_gromov_wasserstein.npz")

    pairwise_info, log = my_fused_gromov_wasserstein(
        torch.Tensor(data["exp_dissim_matrix"]).double(),
        torch.Tensor(data["distance_a"]).double(),
        torch.Tensor(data["distance_b"]).double(),
        torch.Tensor(data["a_weight"]).double(),
        torch.Tensor(data["b_weight"]).double(),
        alpha=0.1,
        overlap_fraction=0.7,
        pi_init=None,
        loss_fun="square_loss",
        armijo=armijo,
    )

    assert np.allclose(pairwise_info, data[filename], atol=1e-7)

    for k, v in expected_log.items():
        if k == "partial_fgw_cost":
            assert np.allclose(log["loss"][-1], v, rtol=1e-05)
        else:
            assert np.allclose(log[k], v, rtol=1e-05)
