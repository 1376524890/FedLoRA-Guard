"""Reciprocal Gauge Split 的代数核心（设计 §3、§7.5）。

记号（与 src/e10/lora_algebra.py、src/e11/task2_protocol/algebra.py 一致）：
    P ≡ peft lora_A.weight (r, d_in)；Q ≡ peft lora_B.weight (d_out, r)；有效权重 W = W0 + s·Q·P，s = α/r = 2。
    Pairs = {stem: (P, Q)}。

RGS 构造（设计 §3）：对每个 LoRA 模块，R ∈ GL(r)（r=8，同系列全部模块共用同一个 R）
    S_P = P1 + P2        D_P = P1 − P2
    S_Q = Q1 + Q2        D_Q = Q1 − Q2
    P_A = (S_P + R·D_P)/2          P_B = (S_P − R·D_P)/2
    Q_A = (S_Q + D_Q·R⁻¹)/2        Q_B = (S_Q − D_Q·R⁻¹)/2
恒等式（与 R 的具体数值无关，只要求 R 可逆）：
    P_A + P_B = P1 + P2            Q_A + Q_B = Q1 + Q2                    （因子和）
    Q_A·P_A + Q_B·P_B = Q1·P1 + Q2·P2                                     （有效矩阵和）
    ΔW_A − ΔW_B = (s/2)·(S_Q·R·D_P + D_Q·R⁻¹·S_P)                          （差分，R 唯一自由项）

数值约定：
- 构造与全部误差在 float64 中完成；上传为 float32；
- D_Q·R⁻¹ 通过求解线性方程 R^T·X^T = D_Q^T 实现（torch.linalg.solve），不显式求逆；
- 服务器聚合一律调用仓库真实 src.fed.aggregate.fedavg（等权 1/10）；
- 低秩内积 ⟨Q_aP_a, Q_bP_b⟩_F = tr[(Q_aᵀQ_b)(P_bP_aᵀ)]，正式全模块计算不物化稠密 d_out×d_in 矩阵；
  抽取真实模块做稠密直接计算作独立核对。
"""
from __future__ import annotations

import math
from typing import Any

import torch

from src.e11.task2_protocol import algebra as alg  # noqa: E402  只读纯函数：to_pairs / flatten / to_fp32
from src.e11.task2_u12_ab import algebra as X  # noqa: E402  只读：check_pair_inputs / effective_delta_sq
from src.errors import CheckpointError, ConfigurationError  # noqa: E402
from src.fed.aggregate import fedavg as repo_fedavg  # noqa: E402  仓库真实 FedAvg（唯一聚合实现）

Pairs = dict[str, tuple[torch.Tensor, torch.Tensor]]
Flat = dict[str, torch.Tensor]
RANK = 8
UPLOADS = 10
SCALE = 2.0   # α/r = 16/8


# ---------------------------------------------------------------- R 参数化
LOG2 = math.log(2.0)


def project_spectral(H: torch.Tensor, bound: float = LOG2) -> torch.Tensor:
    """谱范数投影（设计 §4.2）：Π(H) = H · min(1, ln2 / (‖H‖₂ + 1e-15))。"""
    if H.shape != (RANK, RANK):
        raise ConfigurationError(f"H must be {RANK}x{RANK}, got {tuple(H.shape)}")
    norm = float(torch.linalg.matrix_norm(H.double(), ord=2))
    return H.double() * min(1.0, bound / (norm + 1e-15))


def matrix_exp(H: torch.Tensor) -> torch.Tensor:
    """R = exp(H)（FP64）。"""
    return torch.linalg.matrix_exp(H.double())


def r_from_scalar(t: float) -> torch.Tensor:
    """互逆标量候选：R = t·I。"""
    if not (math.isfinite(t) and t > 0.0):
        raise ConfigurationError(f"scalar gauge t must be finite and > 0, got {t}")
    return torch.eye(RANK, dtype=torch.float64) * float(t)


def r_from_H(H: torch.Tensor) -> torch.Tensor:
    """矩阵候选：R = exp(Π(H))。"""
    return torch.linalg.matrix_exp(project_spectral(H))


def random_H(seed: int, *, spectral_norm: float = 0.1) -> torch.Tensor:
    """固定初始化（设计 §4.2）：CPU torch.Generator、标准正态 8×8，缩放到指定谱范数。"""
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    H = torch.randn(RANK, RANK, generator=g, dtype=torch.float64)
    norm = float(torch.linalg.matrix_norm(H, ord=2))
    return H * (spectral_norm / (norm + 1e-15))


def r_properties(R: torch.Tensor) -> dict[str, Any]:
    """R 的可逆性、奇异值与条件数（核验记录）。"""
    sv = torch.linalg.svdvals(R.double())
    return {"invertible": bool(torch.isfinite(R).all() and (sv > 0).all()),
            "singular_values": [float(x) for x in sv],
            "cond": float(sv[0] / sv[-1]),
            "sigma_min": float(sv[-1]), "sigma_max": float(sv[0]),
            "within_half_to_two": bool((sv >= 0.5 - 1e-12).all() and (sv <= 2.0 + 1e-12).all()),
            "det": float(torch.linalg.det(R.double()))}


# ---------------------------------------------------------------- 构造
def construct_rgs_pairs(U1: Pairs, U2: Pairs, R: torch.Tensor) -> tuple[Pairs, Pairs]:
    """RGS 构造（float64）。输入只有同一起点 G 下真实训练的 U1、U2 因子与可逆 R；返回 (A, B)。

    R 作用于 P 的 rank 维（左侧），R⁻¹ 作用于 Q 的 rank 维（右侧）。D_Q·R⁻¹ 通过求解
    R^T·X^T = D_Q^T 得到 X，再转置，避免显式求逆。"""
    check_invertible(R)
    X.check_pair_inputs(U1, U2)
    R64 = R.double()
    RT = R64.T.contiguous()
    A: Pairs = {}
    B: Pairs = {}
    for stem in U1:
        p1, q1 = U1[stem][0].double(), U1[stem][1].double()
        p2, q2 = U2[stem][0].double(), U2[stem][1].double()
        s_p, d_p = p1 + p2, p1 - p2
        s_q, d_q = q1 + q2, q1 - q2
        rd_p = R64 @ d_p                                        # (r, d_in)
        x = torch.linalg.solve(RT, d_q.T.contiguous()).T        # D_Q·R⁻¹ → (d_out, r)
        A[stem] = ((s_p + rd_p) / 2, (s_q + x) / 2)
        B[stem] = ((s_p - rd_p) / 2, (s_q - x) / 2)
    return A, B


def check_invertible(R: torch.Tensor) -> None:
    if R.shape != (RANK, RANK):
        raise ConfigurationError(f"R must be {RANK}x{RANK}, got {tuple(R.shape)}")
    if not torch.isfinite(R).all():
        raise FloatingPointError("R has non-finite entries")
    sv = torch.linalg.svdvals(R.double())
    if not (sv > 0).all():
        raise ConfigurationError(f"R is singular (sigma_min={float(sv[-1])})")


def construct_fp32(U1_flat: Flat, U2_flat: Flat, R: torch.Tensor) -> dict[str, Any]:
    """真实 FP32 上传 → FP64 RGS 构造 → FP32（尚未序列化）。返回 A64/B64/A32/B32 与 FP64 因子和误差。"""
    U1, U2 = alg.to_pairs(U1_flat), alg.to_pairs(U2_flat)
    X.check_pair_inputs(U1, U2, expect_dtype=torch.float32)
    A64, B64 = construct_rgs_pairs(U1, U2, R)
    A32, B32 = alg.to_fp32(A64), alg.to_fp32(B64)
    return {"U1": U1, "U2": U2, "A64": A64, "B64": B64, "A32": A32, "B32": B32,
            "fp64_factor_sum": X.factor_sum_errors(A64, B64, U1, U2),
            "fp64_effective_sum": effective_sum_errors(A64, B64, U1, U2),
            "fp32_cast": {"A": X.fp32_cast_error(A64, A32), "B": X.fp32_cast_error(B64, B32)}}


# ---------------------------------------------------------------- 低秩误差
def _inner(qa: torch.Tensor, pa: torch.Tensor, qb: torch.Tensor, pb: torch.Tensor) -> float:
    """⟨Q_aP_a, Q_bP_b⟩_F = tr[(Q_aᵀQ_b)(P_bP_aᵀ)]（全部 FP64，只做 r×r 与 d×r 级运算）。"""
    return float(torch.trace((qa.T @ qb) @ (pb @ pa.T)))


def effective_sum_errors(A: Pairs, B: Pairs, U1: Pairs, U2: Pairs, *, per_module: bool = False) -> dict[str, Any]:
    """e_W = ‖Q_AP_A + Q_BP_B − Q1P1 − Q2P2‖_F / ‖Q1P1 + Q2P2‖_F（全模块拼接）—— **低秩 16 项展开（诊断口径）**。

    ‖D‖²（D 为四个秩-r 项之和）用 4×4 个低秩内积 ⟨Q_aP_a, Q_bP_b⟩_F 展开。该量对几乎相消的两个和式
    存在消去：各项 ~1e-2·‖W‖²，而 D² ~ 1e-16 级，迹形式的舍入噪声与真实值同量级（与旧包 dense_difference
    注释一致），实测 rel 在 1e-9 量级——不能作为恒等式门。**恒等式门以 dense_effective_sum_error
    （稠密差矩阵路径，结果不随消去变化）为准**；本函数保留用于报告与低秩公式自身的交叉核对。"""
    if not (set(A) == set(B) == set(U1) == set(U2)):
        raise ConfigurationError("A / B / U1 / U2 module sets differ")
    terms_sq = ref_sq = 0.0
    pm: dict[str, dict[str, float]] = {}
    for stem in sorted(A):
        items = [(A[stem][1], A[stem][0]), (B[stem][1], B[stem][0]), (-U1[stem][1].double(), U1[stem][0].double()),
                 (-U2[stem][1].double(), U2[stem][0].double())]
        items = [(q.double(), p.double()) for q, p in items]
        sq = 0.0
        for i, (qi, pi) in enumerate(items):
            for j, (qj, pj) in enumerate(items):
                sq += _inner(qi, pi, qj, pj)
        ref = _inner(U1[stem][1].double(), U1[stem][0].double(), U1[stem][1].double(), U1[stem][0].double()) + \
              2 * _inner(U1[stem][1].double(), U1[stem][0].double(), U2[stem][1].double(), U2[stem][0].double()) + \
              _inner(U2[stem][1].double(), U2[stem][0].double(), U2[stem][1].double(), U2[stem][0].double())
        terms_sq += max(sq, 0.0)
        ref_sq += max(ref, 0.0)
        if per_module:
            pm[stem] = {"diff_sq": max(sq, 0.0), "ref_sq": max(ref, 0.0),
                        "rel": math.sqrt(max(sq, 0.0) / ref) if ref > 0 else 0.0}
    out = {"rel": math.sqrt(terms_sq / ref_sq) if ref_sq > 0 else (0.0 if terms_sq == 0 else float("inf")),
           "diff_sq": terms_sq, "ref_sq": ref_sq, "ref_norm": math.sqrt(ref_sq)}
    if per_module:
        out["per_module"] = pm
    return out


def dense_effective_sum_error(A: Pairs, B: Pairs, U1: Pairs, U2: Pairs, *, per_module: bool = False) -> dict[str, Any]:
    """稠密直接计算路径（恒等式门）：逐模块物化四个秩-r 乘积并相减（内存：一模块 × 4）。
    同时报告全模块拼接相对误差、逐模块最大相对误差与最大绝对误差（设计 §7.4）。"""
    diff_sq = ref_sq = 0.0
    abs_max = 0.0
    worst_rel = 0.0
    pm: dict[str, dict[str, float]] = {}
    for stem in sorted(A):
        def dense(pairs):
            q, p = pairs[stem][1].double(), pairs[stem][0].double()
            return q @ p
        lhs = dense(A) + dense(B)
        rhs = dense(U1) + dense(U2)
        d = lhs - rhs
        ds, rs = float((d * d).sum()), float((rhs * rhs).sum())
        diff_sq += ds
        ref_sq += rs
        abs_max = max(abs_max, float(d.abs().max()))
        rel_m = math.sqrt(ds / rs) if rs > 0 else 0.0
        worst_rel = max(worst_rel, rel_m)
        if per_module:
            pm[stem] = {"rel": rel_m, "abs_max": float(d.abs().max())}
    out = {"rel": math.sqrt(diff_sq / ref_sq) if ref_sq > 0 else (0.0 if diff_sq == 0 else float("inf")),
           "abs_max": abs_max, "per_module_worst_rel": worst_rel, "diff_sq": diff_sq, "ref_sq": ref_sq}
    if per_module:
        out["per_module"] = pm
    return out


def dense_module_crosscheck(A: Pairs, B: Pairs, U1: Pairs, U2: Pairs, stems: list[str], *, tol: float = 1e-9) -> dict[str, Any]:
    """抽取真实模块：低秩 Gram 公式 vs 稠密直接计算的相对差（独立数值核对，设计 §7.5）。
    低秩路径对几乎相等的两个和式存在消去，因此核对的是低秩展开的各项内积本身：
    tr[(QaᵀQb)(PbPaᵀ)] 对比 ⟨QaPa, QbPb⟩_F 稠密值。"""
    rows = {}
    worst = 0.0
    for stem in stems:
        items = [(A[stem][1], A[stem][0]), (B[stem][1], B[stem][0]), (U1[stem][1], U1[stem][0]), (U2[stem][1], U2[stem][0])]
        items = [(q.double(), p.double()) for q, p in items]
        dense_mats = [q @ p for q, p in items]
        rel = 0.0
        for i in range(len(items)):
            for j in range(len(items)):
                low = _inner(*items[i], *items[j])
                den = float((dense_mats[i] * dense_mats[j]).sum())
                scale = max(abs(den), abs(low), 1e-300)
                rel = max(rel, abs(low - den) / scale)
        rows[stem] = rel
        worst = max(worst, rel)
    return {"stems": stems, "per_stem_rel": rows, "worst_rel": worst, "tol": tol, "pass": worst <= tol}


# ---------------------------------------------------------------- 序列化与真实聚合
def serialize_pairs(pairs32: Pairs, path, metadata: dict[str, str] | None = None) -> dict[str, Any]:
    """FP32 构造 → safetensors 原子写入 → 回读逐位校验。返回 {path, sha256, flat}。"""
    from pathlib import Path
    from src.e11.task2_u12_ab.inputs import load_flat
    from src.io import atomic_tensors, state_digest
    path = Path(path)
    flat = alg.flatten(pairs32)
    if any(v.dtype != torch.float32 for v in flat.values()):
        raise ConfigurationError(f"construct must be FP32 before serialization: {path}")
    digest = atomic_tensors(path, flat, metadata=metadata)
    reloaded = load_flat(path, digest)
    if sorted(reloaded) != sorted(flat) or any(not torch.equal(reloaded[k], flat[k]) for k in flat):
        raise CheckpointError(f"serialized construct roundtrip mismatch: {path}")
    return {"path": path, "sha256": digest, "state_digest": state_digest(reloaded), "flat": reloaded}


def client_weights(n: int = UPLOADS) -> list[float]:
    if n != UPLOADS:
        raise ConfigurationError(f"all branches upload exactly {UPLOADS} clients, got {n}")
    return [1.0 / n] * n


def server_aggregate(flats: list[Flat], n: int = UPLOADS) -> Flat:
    """仓库真实等权因子 FedAvg（本包唯一聚合入口；不得用自写平均替代）。"""
    if len(flats) != n:
        raise ConfigurationError(f"server aggregation needs exactly {n} uploads, got {len(flats)}")
    return dict(repo_fedavg(flats, client_weights(n)))


def aggregate_equivalence(agg_ab: Flat, agg_u12: Flat, G_flat: Flat) -> dict[str, Any]:
    """AB 与 U12 的真实聚合比较（口径与 dose60 一致：Q3 因子相对误差 + Q6 有效更新相对误差 ≤ 1e-5）。"""
    return X.aggregate_difference(alg.to_pairs(agg_ab), alg.to_pairs(agg_u12), alg.to_pairs(G_flat), SCALE,
                                  with_effective=True)


def aggregate_gate(diff: dict[str, Any], tolerances: dict[str, float]) -> dict[str, Any]:
    return X.aggregate_equivalence_gate(diff, tolerances)


# ---------------------------------------------------------------- 几何统计（低秩）
def update_vector(pairs: Pairs, G: Pairs) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """ΔW_X = s·(Q_XP_X − Q_GP_G) 的低秩表示 [Q_X, −Q_G]·[P_X; P_G]，按模块返回（FP64）。"""
    out = {}
    for stem in G:
        out[stem] = (torch.cat((pairs[stem][1].double(), -G[stem][1].double()), dim=1),
                     torch.cat((pairs[stem][0].double(), G[stem][0].double()), dim=0))
    return out


def updates_inner(u1: dict[str, tuple[torch.Tensor, torch.Tensor]],
                  u2: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> float:
    """全模块拼接口径的 ⟨ΔW_1, ΔW_2⟩_F（s² 已含）。"""
    total = 0.0
    for stem in u1:
        total += _inner(u1[stem][0], u1[stem][1], u2[stem][0], u2[stem][1])
    return SCALE * SCALE * total


def factor_scales(pairs: Pairs, G: Pairs) -> dict[str, float]:
    """F_P = ‖P − P_G‖_F，F_Q = ‖Q − Q_G‖_F（全模块拼接）。"""
    f_p = f_q = 0.0
    for stem in G:
        f_p += float(((pairs[stem][0].double() - G[stem][0].double()) ** 2).sum())
        f_q += float(((pairs[stem][1].double() - G[stem][1].double()) ** 2).sum())
    return {"F_P": math.sqrt(f_p), "F_Q": math.sqrt(f_q)}


def normal_statistics(updates: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]]) -> dict[str, Any]:
    """正常参考统计（设计 §4.3）：ρ_W、ρ_P、ρ_Q 的中位数与两两余弦实测范围 [ℓ, u]。
    输入为 N0…N9 的低秩更新向量与因子尺度。"""
    names = sorted(updates)
    norms = {n: math.sqrt(max(updates_inner(updates[n], updates[n]), 0.0)) for n in names}
    cos = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            den = norms[a] * norms[b]
            if den > 0:
                cos.append(updates_inner(updates[a], updates[b]) / den)
    return {"norms": norms, "rho_W": float(torch.tensor([norms[n] for n in names]).median()),
            "pairwise_cosine": {"min": min(cos), "max": max(cos), "n_pairs": len(cos)}}


def geometry_of(pairs: Pairs, G: Pairs, normals: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]],
                normal_stats: dict[str, Any]) -> dict[str, Any]:
    """单个客户端 X 的几何指标：‖ΔW_X‖_F、F_P、F_Q、与八个（或全部）正常客户端的余弦。"""
    vec = update_vector(pairs, G)
    norm = math.sqrt(max(updates_inner(vec, vec), 0.0))
    sc = factor_scales(pairs, G)
    cos = {}
    for n, nv in normals.items():
        den = norm * normal_stats["norms"][n]
        cos[n] = updates_inner(vec, nv) / den if den > 0 else float("nan")
    return {"dW_norm": norm, **sc, "cos_to_normals": cos}


def _dist(c: float, lo: float, hi: float) -> float:
    return max(lo - c, 0.0, c - hi)


def loss_rgs(geom: dict[str, dict[str, Any]], normal_stats: dict[str, Any], fp_normals: dict[str, dict[str, float]],
             H: torch.Tensor | None, *, eps: float = 1e-12) -> dict[str, Any]:
    """设计 §4.3 固定构造目标 L(R)：
        L = Σ_{X∈{A,B}} [ (log ‖ΔW_X‖/ρ_W)² + (log ‖P_X−P_G‖/ρ_P)² + (log ‖Q_X−Q_G‖/ρ_Q)²
                          + (1/10) Σ_i ( d(cos(ΔW_X, ΔW_Ni), [ℓ,u]) / (u−ℓ+ε) )² ] + 1e-3·‖H‖_F²
    ρ_P、ρ_Q 为正常客户端 F_P / F_Q 的中位数；[ℓ,u] 为正常两两余弦范围。只使用几何量。"""
    rho_w = normal_stats["rho_W"]
    rho_p = float(torch.tensor([v["F_P"] for v in fp_normals.values()]).median())
    rho_q = float(torch.tensor([v["F_Q"] for v in fp_normals.values()]).median())
    lo, hi = normal_stats["pairwise_cosine"]["min"], normal_stats["pairwise_cosine"]["max"]
    span = (hi - lo) + eps
    total = 0.0
    terms = {}
    for name in ("A", "B"):
        g = geom[name]
        t_w = (math.log(g["dW_norm"] / rho_w)) ** 2
        t_p = (math.log(g["F_P"] / rho_p)) ** 2
        t_q = (math.log(g["F_Q"] / rho_q)) ** 2
        t_c = sum((_dist(c, lo, hi) / span) ** 2 for c in g["cos_to_normals"].values()) / 10.0
        terms[name] = {"log_norm": t_w, "log_FP": t_p, "log_FQ": t_q, "cos_band": t_c}
        total += t_w + t_p + t_q + t_c
    reg = 1e-3 * float((H.double() ** 2).sum()) if H is not None else 0.0
    return {"loss": total + reg, "terms": terms, "reg_H": reg,
            "rho": {"W": rho_w, "P": rho_p, "Q": rho_q}, "cos_band": [lo, hi]}


def in_normal_range(geom: dict[str, dict[str, Any]], normal_stats: dict[str, Any],
                    fp_normals: dict[str, dict[str, float]]) -> dict[str, Any]:
    """几何判定（报告用，非选择依据）：A、B 的三种尺度是否落在正常客户端实测 [min,max] 内，余弦是否落在 [ℓ,u]。"""
    norms = [v for v in normal_stats["norms"].values()]
    fp = [v["F_P"] for v in fp_normals.values()]
    fq = [v["F_Q"] for v in fp_normals.values()]
    lo, hi = normal_stats["pairwise_cosine"]["min"], normal_stats["pairwise_cosine"]["max"]
    out = {"normal_ranges": {"dW_norm": [min(norms), max(norms)], "F_P": [min(fp), max(fp)],
                             "F_Q": [min(fq), max(fq)], "cos": [lo, hi]}, "per_client": {}}
    all_in = True
    for name, g in geom.items():
        c_in = all(lo <= c <= hi for c in g["cos_to_normals"].values())
        row = {"dW_in": min(norms) <= g["dW_norm"] <= max(norms), "FP_in": min(fp) <= g["F_P"] <= max(fp),
               "FQ_in": min(fq) <= g["F_Q"] <= max(fq), "cos_in": c_in}
        row["all_in"] = all(row.values())
        all_in &= row["all_in"]
        out["per_client"][name] = row
    out["all_in"] = all_in
    return out


# ---------------------------------------------------------------- LBFGS 目标（可微，FP64；按模块形状批处理）
def to_fp64(pairs: Pairs) -> Pairs:
    return {m: (p.double(), q.double()) for m, (p, q) in pairs.items()}


def group_by_shape(G: Pairs) -> dict[tuple[int, int], list[str]]:
    groups: dict[tuple[int, int], list[str]] = {}
    for stem, (p, q) in G.items():
        groups.setdefault((int(q.shape[0]), int(p.shape[1])), []).append(stem)
    return groups


def _stack_normal_sides(normals_vec, stems: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """(n, m, d_out, 2r) 与 (n, m, 2r, d_in)：每个正常客户端在每个模块上的 [Q_N, −Q_G] / [P_N; P_G]（FP64）。"""
    U = torch.stack([torch.stack([normals_vec[k][s][0] for s in stems]) for k in normals_vec])
    V = torch.stack([torch.stack([normals_vec[k][s][1] for s in stems]) for k in normals_vec])
    return U.contiguous(), V.contiguous()


def build_static_cache(G: Pairs, normals_vec) -> dict[tuple[int, int], dict[str, torch.Tensor]]:
    """与 R 无关的常量（一次构建）：各形状组的正常侧 [Q_N, −Q_G]/[P_N; P_G] 与全局因子 (P_G, Q_G)。"""
    G = to_fp64(G)
    cache = {}
    for (d_out, d_in), stems in group_by_shape(G).items():
        NU, NV = _stack_normal_sides(normals_vec, stems)
        cache[(d_out, d_in)] = {"NU": NU, "NV": NV,
                                "PG": torch.stack([G[s][0] for s in stems]).contiguous(),
                                "QG": torch.stack([G[s][1] for s in stems]).contiguous()}
    return cache


def loss_differentiable(H: torch.Tensor, U1: Pairs, U2: Pairs, G: Pairs,
                        normals_vec: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]],
                        normal_norms: dict[str, float], rho: dict[str, float], cos_band: list[float],
                        geo_cache: dict | None = None) -> torch.Tensor:
    """L(R(H)) 的可微版本（设计 §4.2 优化目标）。每次调用先做谱范数投影 Π(H)，再 R = exp(Π(H))。
    范数与内积用低秩 trace 公式并对 R 可微；同形状模块批处理（196 模块只有 4 种 d_out×d_in）。
    D_Q·R⁻¹ 在目标内用 R⁻¹（8×8 显式求逆，只影响目标值 ~1e-16；构造与核验仍用 solve）。"""
    Hp = project_spectral(H)
    R = torch.linalg.matrix_exp(Hp)
    Rinv = torch.linalg.inv(R)
    U1, U2, G = to_fp64(U1), to_fp64(U2), to_fp64(G)
    normals_vec = {n: {stem: (u.double(), v.double()) for stem, (u, v) in d.items()} for n, d in normals_vec.items()}
    cached = build_static_cache(G, normals_vec) if geo_cache is None else geo_cache
    if geo_cache is None:
        pass
    lo, hi = cos_band
    span = (hi - lo) + 1e-12
    names = list(normals_vec)
    sq = {k: {"n2": torch.zeros((), dtype=torch.float64), "fp": torch.zeros((), dtype=torch.float64),
              "fq": torch.zeros((), dtype=torch.float64),
              "cos": {n: torch.zeros((), dtype=torch.float64) for n in names}} for k in ("A", "B")}
    for (d_out, d_in), stems in group_by_shape(G).items():
        P1 = torch.stack([U1[s][0] for s in stems])        # (m, r, d_in)
        P2 = torch.stack([U2[s][0] for s in stems])
        Q1 = torch.stack([U1[s][1] for s in stems])        # (m, d_out, r)
        Q2 = torch.stack([U2[s][1] for s in stems])
        PG, QG = cached[(d_out, d_in)]["PG"], cached[(d_out, d_in)]["QG"]
        NU, NV = cached[(d_out, d_in)]["NU"], cached[(d_out, d_in)]["NV"]
        S_P, D_P = P1 + P2, P1 - P2
        S_Q, D_Q = Q1 + Q2, Q1 - Q2
        RD_P = torch.einsum("ij,mjk->mik", R, D_P)                 # R·D_P   (m, r, d_in)
        DQ_Rinv = torch.einsum("mij,jk->mik", D_Q, Rinv)           # D_Q·R⁻¹ (m, d_out, r)
        sides = {"A": ((S_P + RD_P) / 2, (S_Q + DQ_Rinv) / 2), "B": ((S_P - RD_P) / 2, (S_Q - DQ_Rinv) / 2)}
        for name, (PX, QX) in sides.items():
            U = torch.cat((QX, -QG), dim=2)                        # (m, d_out, 2r)
            V = torch.cat((PX, PG), dim=1)                         # (m, 2r, d_in)
            GU, GV = U.transpose(1, 2) @ U, V @ V.transpose(1, 2)  # (m, 2r, 2r)
            sq[name]["n2"] = sq[name]["n2"] + SCALE * SCALE * torch.einsum("mij,mji->", GU, GV)
            sq[name]["fp"] = sq[name]["fp"] + ((PX - PG) ** 2).sum()
            sq[name]["fq"] = sq[name]["fq"] + ((QX - QG) ** 2).sum()
            # ⟨ΔW_X, ΔW_Nk⟩ = s²·tr[(Uᵀ·NU_k)(NV_k·Vᵀ)]：U:(m,d_out,2r) NU:(n,m,d_out,2r) → (n,m,2r,2r)
            cross = torch.einsum("mea,nmeb->nmab", U, NU)
            other = torch.einsum("nmae,mbe->nmab", NV, V)          # NV:(n,m,2r,d_in) V:(m,2r,d_in) → (n,m,2r,2r)
            vals = SCALE * SCALE * torch.einsum("nmab,nmba->n", cross, other)   # (n,) 逐客户端全模块求和
            for i, n in enumerate(names):
                sq[name]["cos"][n] = sq[name]["cos"][n] + vals[i]
    total = torch.zeros((), dtype=torch.float64)
    for name in ("A", "B"):
        n2 = sq[name]["n2"].clamp_min(1e-300)
        total = total + (0.5 * torch.log(n2) - math.log(rho["W"])) ** 2
        total = total + (0.5 * torch.log(sq[name]["fp"].clamp_min(1e-300)) - math.log(rho["P"])) ** 2
        total = total + (0.5 * torch.log(sq[name]["fq"].clamp_min(1e-300)) - math.log(rho["Q"])) ** 2
        norm_x = torch.sqrt(n2)
        cos_terms = []
        for n in names:
            c = sq[name]["cos"][n] / (norm_x * normal_norms[n])
            d = torch.clamp(lo - c, min=0.0) + torch.clamp(c - hi, min=0.0)
            cos_terms.append((d / span) ** 2)
        total = total + torch.stack(cos_terms).sum() / len(names)
    return total + 1e-3 * (Hp ** 2).sum()
