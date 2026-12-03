"""矩阵投影拆分测试：使用仓库已有真实同轮 LoRA 张量，不使用 mock 或随机模型数据。"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.e11.task2_continuous_ab import split as base_split
from src.e11.task2_continuous_ab.config import load_cfg, resolve_path
from src.e11.task2_continuous_ab.inputs import ContinuousInputs
from src.e11.task2_continuous_ab.verify_math import _load_round
from src.e11.task2_protocol import algebra as alg
from src.e11.task2_matrix_projection_precheck.algebra import (
    bounded_symmetric, construct_ab_matrix, effective_update_gram,
    optimize_projection, projection_matrices,
)

ED3_U_DIR = "artifacts/e11_task2_protocol/task2_dose_20261129/dolly_s42/traj_U_ed3"


def _real_inputs():
    cfg = load_cfg()
    inputs = ContinuousInputs(cfg, cfg["series"])
    same = _load_round(inputs, resolve_path(ED3_U_DIR), 60,
                       ["U"] + [f"N{j}" for j in range(1, 10)])
    G = alg.to_pairs(same["G_flat"])
    U = alg.to_pairs(same["flats"]["U"])
    normals = {j: alg.to_pairs(same["flats"][f"N{j}"]) for j in range(1, 10)}
    return G, U, normals


def test_symmetric_projection_exact_identity_on_real_tensors():
    G, U, _ = _real_inputs()
    rank = next(iter(G.values()))[0].shape[0]
    raw = torch.diag(torch.linspace(-0.2, 0.2, rank, dtype=torch.float64))
    S = bounded_symmetric(raw, "full", 1.3862943611198906)
    M, N, details = projection_matrices(S)
    assert details["condition_H"] <= 16.0 + 1e-8
    I = torch.eye(rank, dtype=torch.float64)
    assert float((N @ (2.0 * M - I) - M).abs().max()) <= 1e-9
    A, B, _ = construct_ab_matrix(G, U, S)
    assert base_split.split_error(A, B, U, G, 2.0)["e_rel_prod"] <= 1e-12
    sums = base_split.factor_sum_error(A, B, G, U)
    assert sums["P_rel"] <= 1e-12 and sums["Q_rel"] <= 1e-12
    assert all(A[m][0].shape == G[m][0].shape and B[m][1].shape == G[m][1].shape for m in G)


def test_full_matrix_projection_similarity_upper_bound_on_real_tensors():
    G, U, normals = _real_inputs()
    rank = next(iter(G.values()))[0].shape[0]
    raw = torch.arange(rank * rank, dtype=torch.float64).reshape(rank, rank) / 500.0
    S = bounded_symmetric(raw, "full", 1.3862943611198906)
    A, B, _ = construct_ab_matrix(G, U, S)
    gram = effective_update_gram([A, B, U, normals[1]], G, 2.0)
    norms = gram.diag().sqrt()
    cosine = gram / (norms[:, None] * norms[None, :])
    if float(cosine[0, 3]) >= 0 and float(cosine[1, 3]) >= 0:
        assert min(float(cosine[0, 3]), float(cosine[1, 3])) <= float(cosine[2, 3]) + 1e-8


def test_diagonal_optimizer_runs_on_real_tensor_subset():
    G, U, normals = _real_inputs()
    modules = sorted(G)[:3]
    G_small = {m: G[m] for m in modules}
    U_small = {m: U[m] for m in modules}
    N_small = {m: normals[1][m] for m in modules}
    result = optimize_projection(
        G_small, U_small, N_small, 2.0, mode="diagonal", seeds=[17],
        steps=2, learning_rate=0.02, log_spectral_bound=1.3862943611198906,
        scale_band=(0.5, 2.0), scale_penalty_weight=10.0)
    best = result["best"]
    assert torch.isfinite(best["S"]).all()
    assert best["calibration_loss"] == best["calibration_loss"]
    A, B, _ = construct_ab_matrix(G_small, U_small, best["S"])
    assert base_split.split_error(A, B, U_small, G_small, 2.0)["e_rel_prod"] <= 1e-12
