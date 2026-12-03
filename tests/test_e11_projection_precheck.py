import math

import torch

from src.e11.task2_continuous_ab.projection_precheck import (
    candidate_angles,
    construct_rotation_split,
    evaluate_split,
    rotation_from_angles,
)


def _pairs(seed: int, rank: int = 3):
    generator = torch.Generator().manual_seed(seed)
    return {
        "layer.q_proj": (
            torch.randn(rank, 7, generator=generator, dtype=torch.float64),
            torch.randn(5, rank, generator=generator, dtype=torch.float64),
        ),
        "layer.v_proj": (
            torch.randn(rank, 6, generator=generator, dtype=torch.float64),
            torch.randn(4, rank, generator=generator, dtype=torch.float64),
        ),
    }


def test_rotation_is_orthogonal_and_deterministic():
    angles = [0.2, 0.7, 1.1]
    R = rotation_from_angles(angles)
    eye = torch.eye(2 * len(angles), dtype=torch.float64)
    assert torch.allclose(R.T @ R, eye, atol=1e-12, rtol=1e-12)
    assert candidate_angles(3, random_candidates=12, seed=9) == candidate_angles(3, random_candidates=12, seed=9)


def test_projection_split_preserves_rank_and_effective_update_sum():
    G, U = _pairs(1), _pairs(2)
    A, B = construct_rotation_split(G, U, [0.25, 0.65, 1.05])
    for name in G:
        pg, qg = G[name]
        pu, qu = U[name]
        pa, qa = A[name]
        pb, qb = B[name]
        assert pa.shape == pg.shape and qa.shape == qg.shape
        assert pb.shape == pg.shape and qb.shape == qg.shape
        target = qu @ pu + qg @ pg
        actual = qa @ pa + qb @ pb
        assert torch.allclose(actual, target, atol=1e-11, rtol=1e-11)


def test_projection_geometry_reports_disjoint_validation_clients():
    G, U = _pairs(11), _pairs(12)
    A, B = construct_rotation_split(G, U, [0.3, 0.8, 1.2])
    calibration = {"N1": _pairs(21), "N2": _pairs(22), "N3": _pairs(23)}
    validation = {"N4": _pairs(24)}
    result = evaluate_split(G, U, A, B, calibration, validation, scaling=2.0)
    assert result["split_residual_abs"] < 1e-10
    assert result["rank_A"] == result["rank_B"] == 3
    assert set(result["validation_cosine_A"]) == {"N4"}
    assert result["orthogonal_rotation_condition_number"] == 1.0


def test_projection_rejects_calibration_validation_overlap():
    G, U = _pairs(31), _pairs(32)
    A, B = construct_rotation_split(G, U, [0.2, 0.6, 1.0])
    refs = {"N1": _pairs(33)}
    try:
        evaluate_split(G, U, A, B, refs, refs, scaling=2.0)
    except Exception as exc:
        assert "disjoint" in str(exc)
    else:
        raise AssertionError("overlapping calibration/validation IDs were accepted")
