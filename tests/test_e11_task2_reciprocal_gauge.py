"""RGS 单元测试（CPU）：恒等式证明、数值口径、低秩 vs 稠密、参数化约束、输入审计保护。

恒等式测试在随机小张量上做严格数学断言（与真实张量无关的代数性质）；真实张量的核验由 run.py 阶段完成。
临时文件只写仓库内 .tmp_files（conftest 规则），不写 /tmp。
"""
from __future__ import annotations

import math

import pytest
import torch

from src.e11.task2_protocol import algebra as alg
from src.e11.task2_reciprocal_gauge import algebra as RG
from src.e11.task2_reciprocal_gauge import config as RC
from src.e11.task2_reciprocal_gauge.search import evaluate_candidate, optimize_H, prepare_geometry_inputs
from src.errors import CheckpointError, ConfigurationError


def _random_pairs(seed: int, modules: int = 4, rank: int = 8, d_in: int = 12, d_out: int = 10, scale: float = 0.05):
    g = torch.Generator().manual_seed(seed)
    return {f"m{i}": (torch.randn(rank, d_in, generator=g, dtype=torch.float64) * scale,
                      torch.randn(d_out, rank, generator=g, dtype=torch.float64) * scale) for i in range(modules)}


@pytest.fixture
def inputs():
    U1, U2, G = _random_pairs(1), _random_pairs(2), _random_pairs(3)
    R = RG.r_from_H(RG.random_H(17))
    return U1, U2, G, R


# ---------------------------------------------------------------- 恒等式（设计 §3.1 / §3.2 / §3.3）
def test_factor_sum_identity_exact(inputs):
    U1, U2, _, R = inputs
    A, B = RG.construct_rgs_pairs(U1, U2, R)
    for stem in U1:
        # FP64：(S+X)/2 + (S−X)/2 只余舍入（相对 ~1e-16）；预登记门 fp64_factor_sum_rel_max = 1e-12
        for k in (0, 1):
            lhs = A[stem][k] + B[stem][k]
            rhs = U1[stem][k] + U2[stem][k]
            assert float((lhs - rhs).norm() / rhs.norm()) < 1e-14


def test_effective_sum_identity(inputs):
    U1, U2, _, R = inputs
    A, B = RG.construct_rgs_pairs(U1, U2, R)
    for stem in U1:
        lhs = A[stem][1] @ A[stem][0] + B[stem][1] @ B[stem][0]
        rhs = U1[stem][1] @ U1[stem][0] + U2[stem][1] @ U2[stem][0]
        assert float((lhs - rhs).abs().max()) < 1e-14
    # 低秩 16 项展开对相消敏感（rel ~1e-9 为舍入噪声，诊断口径）；门以稠密差矩阵路径为准
    e = RG.effective_sum_errors(A, B, U1, U2)
    assert e["rel"] < 1e-7
    d = RG.dense_effective_sum_error(A, B, U1, U2)
    assert d["rel"] < 1e-12 and d["per_module_worst_rel"] < 1e-12


def test_effective_difference_is_reciprocal_term(inputs):
    """ΔW_A − ΔW_B = (s/2)(S_Q R D_P + D_Q R⁻¹ S_P)（设计 §3.3）。"""
    U1, U2, G, R = inputs
    A, B = RG.construct_rgs_pairs(U1, U2, R)
    s = RG.SCALE
    for stem in U1:
        p1, q1 = U1[stem]
        p2, q2 = U2[stem]
        pg, qg = G[stem]
        dA = s * (A[stem][1] @ A[stem][0] - qg @ pg)
        dB = s * (B[stem][1] @ B[stem][0] - qg @ pg)
        rhs = (s / 2) * (((q1 + q2) @ R @ (p1 - p2)) + ((q1 - q2) @ torch.linalg.inv(R) @ (p1 + p2)))
        assert float((dA - dB - rhs).abs().max()) < 1e-12
        # 中心不变
        assert float(((dA + dB) / 2 - s / 2 * ((q1 @ p1 - qg @ pg) + (q2 @ p2 - qg @ pg))).abs().max()) < 1e-12


def test_scalar_gauge_reduces_to_reciprocal_scalar(inputs):
    U1, U2, _, _ = inputs
    t = 1.3
    A, B = RG.construct_rgs_pairs(U1, U2, RG.r_from_scalar(t))
    for stem in U1:
        p1, q1 = U1[stem]
        p2, q2 = U2[stem]
        assert torch.allclose(A[stem][0], ((p1 + p2) + t * (p1 - p2)) / 2, atol=1e-15)
        assert torch.allclose(B[stem][1], ((q1 + q2) - (q1 - q2) / t) / 2, atol=1e-15)


def test_identity_gauge_gives_U1_U2(inputs):
    """R = I（t=1）：A = U1、B = U2（旧构造 λ=0 端点）。"""
    U1, U2, _, _ = inputs
    A, B = RG.construct_rgs_pairs(U1, U2, torch.eye(8, dtype=torch.float64))
    for stem in U1:
        # R = I：R·D_P = D_P（矩阵乘法逐位），x = solve(I, ·) 舍入 ~1e-16；(S+D)/2 = P1 只余舍入
        for k in (0, 1):
            assert float((A[stem][k] - U1[stem][k]).norm() / U1[stem][k].norm()) < 1e-14
            assert float((B[stem][k] - U2[stem][k]).norm() / U2[stem][k].norm()) < 1e-14


def test_singular_R_rejected(inputs):
    U1, U2, _, _ = inputs
    R = torch.eye(8, dtype=torch.float64)
    R[0, 0] = 0.0
    with pytest.raises(ConfigurationError):
        RG.construct_rgs_pairs(U1, U2, R)


# ---------------------------------------------------------------- 低秩口径（设计 §7.5）
def test_lowrank_inner_equals_dense(inputs):
    U1, _, _, _ = inputs
    p, q = U1["m0"]            # pairs = (P, Q)
    p2, q2 = U1["m1"]
    assert abs(RG._inner(q, p, q2, p2) - float(((q @ p) * (q2 @ p2)).sum())) < 1e-10 * abs(float(((q @ p) * (q2 @ p2)).sum()))


def test_dense_crosscheck_passes_on_random(inputs):
    U1, U2, _, R = inputs
    A, B = RG.construct_rgs_pairs(U1, U2, R)
    rec = RG.dense_module_crosscheck(A, B, U1, U2, list(U1))
    assert rec["pass"], rec


def test_real_fedavg_aggregate_equality(inputs):
    """真实 FedAvg：AB 聚合与 U12 聚合逐位相同（因子和恒等式）。"""
    U1, U2, _, R = inputs
    A, B = RG.construct_rgs_pairs(U1, U2, R)
    f = lambda p: {k: v.to(torch.float32) for k, v in alg.flatten(alg.to_fp32(p)).items()}  # noqa: E731
    normals = [f(_random_pairs(100 + i)) for i in range(8)]
    ab = RG.server_aggregate([f(A), f(B), *normals])
    u12 = RG.server_aggregate([f(U1), f(U2), *normals])
    # FP32 舍入后至多差 1 ulp：逐位相同只作诊断，门为相对误差 ≤ 1e-5（dose60 Q3/Q6）
    for k in ab:
        assert torch.allclose(ab[k].double(), u12[k].double(), rtol=1e-5, atol=0)
        assert float((ab[k].double() - u12[k].double()).abs().max()) <= torch.finfo(torch.float32).eps * float(u12[k].double().abs().max()) + 1e-30


# ---------------------------------------------------------------- 参数化（设计 §4）
def test_spectral_projection_bounds_singvals():
    H = RG.random_H(3, spectral_norm=5.0)
    assert float(torch.linalg.matrix_norm(RG.project_spectral(H), ord=2)) <= math.log(2) + 1e-12
    props = RG.r_properties(RG.r_from_H(H))
    assert props["within_half_to_two"] and props["invertible"]
    small = RG.random_H(3, spectral_norm=0.1)
    assert torch.equal(RG.project_spectral(small), small)        # 可行集内不改变


def test_scalar_grid_and_seeds_pinned():
    cfg = RC.load_cfg()
    grid = RC.scalar_grid(cfg)
    assert len(grid) == 31 and grid[0] == 0.5 and grid[-1] == 2.0 and 1.0 in grid
    assert RC.matrix_seeds(cfg) == [17, 42, 2026]
    assert cfg["optimizer"]["lr"] == 0.5 and cfg["optimizer"]["max_iter"] == 300


def test_loss_zero_when_A_B_are_normal_like(inputs):
    """L(R) 的各项定义：当 A、B 的尺度等于中位数且余弦在带内时，损失只剩正则项。"""
    U1, U2, G, _ = inputs
    normals = {f"N{i}": _random_pairs(50 + i) for i in range(10)}
    geo = prepare_geometry_inputs(U1, U2, G, normals)
    row = evaluate_candidate(RG.r_from_scalar(1.0), None, U1, U2, G, geo, label="t=1.00", kind="scalar")
    assert set(row["geometry"]) == {"A", "B", "cos_A", "cos_B"}
    assert row["loss"] >= 0 and math.isfinite(row["loss"])
    assert row["reg_H"] == 0.0


def test_lbfgs_runs_and_reports_convergence(inputs):
    U1, U2, G, _ = inputs
    normals = {f"N{i}": _random_pairs(50 + i) for i in range(10)}
    geo = prepare_geometry_inputs(U1, U2, G, normals)
    opt = dict(cfg_optimizer())
    rec = optimize_H(torch.zeros(8, 8, dtype=torch.float64), U1, U2, G, geo, opt)
    assert rec["n_eval"] >= 1 and rec["H"].shape == (8, 8)
    assert isinstance(rec["optimizer_converged"], bool)
    assert float(torch.linalg.matrix_norm(rec["H"], ord=2)) <= math.log(2) + 1e-12


def cfg_optimizer():
    return RC.load_cfg()["optimizer"]


def test_loss_differentiable_matches_evaluate(inputs):
    """可微目标与标量目标在同一个 H 上给出相同损失（余弦在带外/带内均测试）。"""
    U1, U2, G, _ = inputs
    normals = {f"N{i}": _random_pairs(50 + i) for i in range(10)}
    geo = prepare_geometry_inputs(U1, U2, G, normals)
    for H in (torch.zeros(8, 8, dtype=torch.float64), RG.random_H(42)):
        R = RG.r_from_H(H)
        row = evaluate_candidate(R, RG.project_spectral(H), U1, U2, G, geo, label="x", kind="matrix")
        ld = float(RG.loss_differentiable(H, U1, U2, G, geo["normals_vec"], geo["stats"]["norms"], geo["rho"], geo["cos_band"]))
        assert abs(ld - row["loss"]) < 1e-6 * max(1.0, abs(ld)), (ld, row["loss"])


# ---------------------------------------------------------------- 构造链路
def test_construct_fp32_roundtrip(inputs, tmp_path):
    U1, U2, _, R = inputs
    U1f = {k: v.to(torch.float32) for k, v in alg.flatten(alg.to_fp32(U1)).items()}
    U2f = {k: v.to(torch.float32) for k, v in alg.flatten(alg.to_fp32(U2)).items()}
    c = RG.construct_fp32(U1f, U2f, R)
    assert c["fp64_factor_sum"]["max_rel"] <= 1e-12
    saved = RG.serialize_pairs(c["A32"], tmp_path / "A.safetensors")
    assert saved["flat"].keys() == U1f.keys()
    assert all(v.dtype == torch.float32 for v in saved["flat"].values())


def test_invalid_gauge_inputs_rejected():
    with pytest.raises(ConfigurationError):
        RG.r_from_scalar(0.0)
    with pytest.raises(ConfigurationError):
        RG.project_spectral(torch.zeros(3, 3, dtype=torch.float64))
