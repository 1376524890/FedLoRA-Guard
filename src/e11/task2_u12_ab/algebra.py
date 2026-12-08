"""A/B 对称因子混合、因子和误差与真实服务器聚合比较（E11_TASK2_U12_AB_MATH.md §3–§5）。

记号（与 src/e10/lora_algebra.py、src/e11/task2_protocol/algebra.py 一致）：
    P ≡ peft lora_A.weight (r, d_in)；Q ≡ peft lora_B.weight (d_out, r)；有效权重 W = W0 + s·Q·P，s = α/r = 2。
    Pairs = {stem: (P, Q)}。

唯一当前构造族（设计 F5）：对全部 LoRA 模块与 P/Q 因子使用同一 λ ∈ [0, 0.5]
    P_A = (1−λ)·P_U1 + λ·P_U2        P_B = λ·P_U1 + (1−λ)·P_U2
    Q_A = (1−λ)·Q_U1 + λ·Q_U2        Q_B = λ·Q_U1 + (1−λ)·Q_U2
⇒ P_A + P_B = P_U1 + P_U2，Q_A + Q_B = Q_U1 + Q_U2（逐模块；与 λ 无关）。

construct_ab 的输入只有 (U1, U2, λ)：不读取 N0…N9 的任何量，也不需要 G——G 是 U1、U2 的共同训练起点，
其一致性由引擎用上传 meta 的 start_sha256 核验（"同一起点"是使用本构造的前提，不是构造的输入）。

数值约定：
- 构造与误差计算在 float64 中完成；上传为 float32（safetensors 序列化后回读的才是进入聚合的张量）；
- 服务器聚合一律调用仓库真实 src.fed.aggregate.fedavg（逐张量 FP64 加权累加后转回 FP32），等权 1/10；
- 预登记误差门（configs/e11/task2_u12_ab.yaml#mixing.numerical；Q3 + Q6）：
    fp64_factor_sum_rel_max    ‖(P_A+P_B) − (P_U1+P_U2)‖_F / ‖P_U1+P_U2‖_F（Q 同；全模块拼接）——FP64 构造
    fp32_factor_sum_rel_max    同上，对序列化回读的 FP32 A、B
    server_aggregate_rel_max   max(‖P̄_AB − P̄_U12‖_F / ‖P̄_U12‖_F, ‖Q̄_AB − Q̄_U12‖_F / ‖Q̄_U12‖_F) ≤ 1e-5（Q3）
    effective_update_rel_max   ‖s(Q̄_AB·P̄_AB − Q̄_U12·P̄_U12)‖_F / ‖s(Q̄_U12·P̄_U12 − Q_G·P_G)‖_F ≤ 1e-5（Q6，FP64 稠密路径）
  持续训练期间必须同时检查 server_aggregate_rel 与 effective_update_rel，禁止使用逐位相等作为唯一判据；
  另报告（诊断，不作唯一判据）：相对本轮聚合更新的因子误差、有效权重误差、最大绝对差、逐位相等张量数。
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch

from src.e11.task2_protocol import algebra as alg  # noqa: E402  只读纯函数：to_pairs / flatten / to_fp32
from src.e11.task2_u12_ab.inputs import load_flat  # noqa: E402
from src.errors import CheckpointError, ConfigurationError  # noqa: E402
from src.fed.aggregate import fedavg as repo_fedavg  # noqa: E402  仓库真实 FedAvg（唯一聚合实现）
from src.io import atomic_tensors, state_digest  # noqa: E402

Pairs = dict[str, tuple[torch.Tensor, torch.Tensor]]
Flat = dict[str, torch.Tensor]
LAMBDA_MAX = 0.5
RANK = 8
UPLOADS = 10
SCALE = 2.0   # α/r = 16/8（设计 F1）


# ---------------------------------------------------------------- 结构检查
def check_pair_inputs(U1: Pairs, U2: Pairs, *, expect_dtype: torch.dtype | None = None, rank: int = RANK) -> None:
    """形状、秩、dtype、有限值严格检查（设计 F6 要求 4）。"""
    if not U1 or set(U1) != set(U2):
        raise ConfigurationError("U1 / U2 module sets differ (or empty)")
    for stem, (p1, q1) in U1.items():
        p2, q2 = U2[stem]
        if p1.shape != p2.shape or q1.shape != q2.shape:
            raise ConfigurationError(f"U1 / U2 factor shapes differ: {stem}")
        if p1.dim() != 2 or q1.dim() != 2 or p1.shape[0] != rank or q1.shape[1] != rank:
            raise ConfigurationError(f"factors must be P:(rank, d_in), Q:(d_out, rank) with rank={rank}: {stem}")
        for name, t in (("P", p1), ("Q", q1), ("P", p2), ("Q", q2)):
            if expect_dtype is not None and t.dtype != expect_dtype:
                raise ConfigurationError(f"factor {name} dtype {t.dtype} != {expect_dtype}: {stem}")
            if not torch.isfinite(t).all():
                raise FloatingPointError(f"non-finite factor {name}: {stem}")


def shape_report(pairs: Pairs, reference: Pairs, *, rank: int = RANK) -> dict[str, Any]:
    """构造结果的表示能力报告（数学 §4.2）：形状、rank、dtype、有限值。"""
    check_pair_inputs(pairs, reference, expect_dtype=torch.float32, rank=rank)
    return {"modules": len(pairs), "rank": rank,
            "P_shape_example": list(next(iter(pairs.values()))[0].shape),
            "Q_shape_example": list(next(iter(pairs.values()))[1].shape),
            "shapes_equal_inputs": all(pairs[m][k].shape == reference[m][k].shape for m in pairs for k in (0, 1)),
            "dtype_fp32": all(t.dtype == torch.float32 for m in pairs for k in (0, 1) for t in [pairs[m][k]]),
            "all_finite": True, "rank_equal": all(pairs[m][0].shape[0] == rank for m in pairs)}


# ---------------------------------------------------------------- 构造
def construct_ab(U1: Pairs, U2: Pairs, lam: float) -> tuple[Pairs, Pairs]:
    """对称因子混合（float64）。输入只有同一起点 G 下真实训练的 U1、U2 因子与冻结 λ；返回 (A, B)。

    λ=0：A=U1、B=U2（逐位）；λ=0.5：A=B=因子中点；中间取值：互补混合。"""
    if not (math.isfinite(lam) and 0.0 <= lam <= LAMBDA_MAX):
        raise ConfigurationError(f"lambda out of [0, {LAMBDA_MAX}]: {lam}")
    check_pair_inputs(U1, U2)
    a, b = 1.0 - lam, lam
    A: Pairs = {}
    B: Pairs = {}
    for stem in U1:
        p1, q1 = U1[stem][0].double(), U1[stem][1].double()
        p2, q2 = U2[stem][0].double(), U2[stem][1].double()
        A[stem] = (a * p1 + b * p2, a * q1 + b * q2)
        B[stem] = (b * p1 + a * p2, b * q1 + a * q2)
    return A, B


def construct_fp32(U1_flat: Flat, U2_flat: Flat, lam: float) -> dict[str, Any]:
    """真实 FP32 上传 → FP64 构造 → FP32（尚未序列化）。返回 A64/B64/A32/B32 与 FP64 因子和误差。"""
    U1, U2 = alg.to_pairs(U1_flat), alg.to_pairs(U2_flat)
    check_pair_inputs(U1, U2, expect_dtype=torch.float32)
    A64, B64 = construct_ab(U1, U2, lam)
    A32, B32 = alg.to_fp32(A64), alg.to_fp32(B64)
    return {"U1": U1, "U2": U2, "A64": A64, "B64": B64, "A32": A32, "B32": B32,
            "fp64_factor_sum": factor_sum_errors(A64, B64, U1, U2),
            "fp32_cast": {"A": fp32_cast_error(A64, A32), "B": fp32_cast_error(B64, B32)}}


def pairs_equal(X: Pairs, Y: Pairs) -> bool:
    return set(X) == set(Y) and all(torch.equal(X[m][k], Y[m][k]) for m in X for k in (0, 1))


# ---------------------------------------------------------------- 误差
def _module_factor_errors(X: Pairs, Y: Pairs, U1: Pairs, U2: Pairs, stem: str, k: int) -> dict[str, float]:
    diff = (X[stem][k].double() + Y[stem][k].double()) - (U1[stem][k].double() + U2[stem][k].double())
    diff_sq = float((diff * diff).sum())
    ref_sq = float(((U1[stem][k].double() + U2[stem][k].double()) ** 2).sum())
    return {"abs_max": float(diff.abs().max()) if diff.numel() else 0.0,
            "rel": math.sqrt(diff_sq / ref_sq) if ref_sq > 0 else (0.0 if diff_sq == 0 else float("inf")),
            "diff_sq": diff_sq, "ref_sq": ref_sq}


def factor_sum_errors(X: Pairs, Y: Pairs, U1: Pairs, U2: Pairs, *, per_module: bool = False) -> dict[str, Any]:
    """‖(P_X+P_Y) − (P_U1+P_U2)‖ 的相对（Frobenius，全模块拼接）与最大绝对误差；Q 同。
    per_module=True 时另给出每个模块的 {abs_max, rel}。输入按原 dtype 转 FP64 计算。"""
    check_pair_inputs(X, Y)
    if set(U1) != set(X) or set(U2) != set(X):
        raise ConfigurationError("X / Y / U1 / U2 module sets differ")
    out: dict[str, Any] = {}
    pm: dict[str, dict[str, Any]] = {}
    for k, name in ((0, "P"), (1, "Q")):
        diff_sq = ref_sq = abs_max = 0.0
        for stem in sorted(X):
            row = _module_factor_errors(X, Y, U1, U2, stem, k)
            diff_sq += row["diff_sq"]
            ref_sq += row["ref_sq"]
            abs_max = max(abs_max, row["abs_max"])
            if per_module:
                pm.setdefault(stem, {})[name] = {"abs_max": row["abs_max"], "rel": row["rel"]}
        out[f"{name}_rel"] = math.sqrt(diff_sq / ref_sq) if ref_sq > 0 else (0.0 if diff_sq == 0 else float("inf"))
        out[f"{name}_abs_max"] = abs_max
        out[f"{name}_ref_norm"] = math.sqrt(ref_sq)
    out["max_rel"] = max(out["P_rel"], out["Q_rel"])
    if per_module:
        out["per_module"] = pm
    return out


def fp32_cast_error(pairs64: Pairs, pairs32: Pairs) -> dict[str, float]:
    """FP64 构造 → FP32 转换的舍入：最大绝对差与最大相对差（相对 |x|；x=0 处为绝对差）。"""
    abs_max = rel_max = 0.0
    for stem in pairs64:
        for k in (0, 1):
            x = pairs64[stem][k]
            d = (pairs32[stem][k].double() - x).abs()
            if not d.numel():
                continue
            abs_max = max(abs_max, float(d.max()))
            rel_max = max(rel_max, float((d / x.abs().clamp_min(1e-300)).max()))
    return {"abs_max": abs_max, "rel_max": rel_max}


def direct_formula_error(X: Pairs, U1: Pairs, U2: Pairs, lam: float, side: str) -> dict[str, float]:
    """直接公式核对：X 是否逐元素等于 (1−λ)U1 + λU2（side="A"）或 λU1 + (1−λ)U2（side="B"）。
    与"因子和"互补：因子和对 P/Q 角色颠倒、A/B 互换不敏感；直接公式核对比值必须不超过 FP32 半 ulp。"""
    a, b = (1.0 - lam, lam) if side == "A" else (lam, 1.0 - lam)
    worst = 0.0
    for stem in U1:
        for k in (0, 1):
            target = a * U1[stem][k].double() + b * U2[stem][k].double()
            worst = max(worst, float(((X[stem][k].double() - target).abs() / target.abs().clamp_min(1e-300)).max()))
    return {"max_rel_vs_formula": worst}


FP32_HALF_ULP = 2.0 ** -24   # round-to-nearest：|fl32(x) − x| ≤ 2^-24·|x|


def verify_constructed_uploads(U1_flat: Flat, U2_flat: Flat, lam: float, A_flat: Flat, B_flat: Flat,
                               tolerances: dict[str, float], *, per_module: bool = True) -> dict[str, Any]:
    """对**序列化后回读**的 FP32 构造上传做完整核验（verify_math 与引擎共用的唯一实现；纯函数、无副作用）。

    核验链：输入形状/秩/dtype/有限 → FP64 构造恒等式 → FP32 回读因子和 → 直接公式（半 ulp）→
    表示能力（形状、rank=8、dtype）→ 端点性质（λ=0：A≡U1、B≡U2；λ=0.5：A≡B）。
    任一预登记门不满足 → CheckpointError（保留数值，不放宽）。"""
    U1, U2 = alg.to_pairs(U1_flat), alg.to_pairs(U2_flat)
    A, B = alg.to_pairs(A_flat), alg.to_pairs(B_flat)
    check_pair_inputs(U1, U2, expect_dtype=torch.float32)
    A64, B64 = construct_ab(U1, U2, lam)
    e64 = factor_sum_errors(A64, B64, U1, U2)
    e32 = factor_sum_errors(A, B, U1, U2, per_module=per_module)
    direct = {"A": direct_formula_error(A, U1, U2, lam, "A"), "B": direct_formula_error(B, U1, U2, lam, "B")}
    shapes = {"A": shape_report(A, U1), "B": shape_report(B, U1)}
    endpoints = {"A_equals_U1": pairs_equal(A, U1), "B_equals_U2": pairs_equal(B, U2), "A_equals_B": pairs_equal(A, B)}
    record: dict[str, Any] = {
        "lambda": lam, "modules": len(U1),
        "fp64_factor_sum": {k: e64[k] for k in ("P_rel", "Q_rel", "P_abs_max", "Q_abs_max")},
        "fp32_factor_sum": {k: v for k, v in e32.items() if k != "per_module"},
        "direct_formula": direct,
        "representability": shapes,
        "endpoints": endpoints,
        "gates": {
            "fp64_factor_sum_rel_max": tolerances["fp64_factor_sum_rel_max"],
            "fp32_factor_sum_rel_max": tolerances["fp32_factor_sum_rel_max"],
            "fp64_pass": e64["max_rel"] <= tolerances["fp64_factor_sum_rel_max"],
            "fp32_pass": e32["max_rel"] <= tolerances["fp32_factor_sum_rel_max"],
            "direct_formula_pass": max(v["max_rel_vs_formula"] for v in direct.values()) <= FP32_HALF_ULP * (1 + 1e-9) + 1e-300,
            "representable": all(s["shapes_equal_inputs"] and s["dtype_fp32"] and s["rank_equal"] for s in shapes.values()),
            "endpoints_pass": (endpoints["A_equals_U1"] and endpoints["B_equals_U2"]) if lam == 0.0 else
                              (endpoints["A_equals_B"] if lam == LAMBDA_MAX else True),
        },
    }
    record["gates"]["pass"] = all(v for k, v in record["gates"].items() if k.endswith("_pass") or k == "representable")
    if not record["gates"]["pass"]:
        failed = [k for k, v in record["gates"].items() if (k.endswith("_pass") or k == "representable") and not v]
        raise CheckpointError(f"A/B construction failed pre-registered numerical gates {failed}: {record['gates']}")
    if per_module:
        record["per_module"] = e32["per_module"]
    return record


# ---------------------------------------------------------------- 序列化与服务器聚合
def serialize_pairs(pairs32: Pairs, path: Path, metadata: dict[str, str] | None = None) -> dict[str, Any]:
    """FP32 构造 → safetensors 原子写入 → 回读逐位校验。返回 {path, sha256, state_digest, flat}。"""
    flat = alg.flatten(pairs32)
    if any(v.dtype != torch.float32 for v in flat.values()):
        raise ConfigurationError(f"construct must be FP32 before serialization: {path}")
    digest = atomic_tensors(path, flat, metadata=metadata)
    reloaded = load_flat(path, digest)
    if sorted(reloaded) != sorted(flat) or any(not torch.equal(reloaded[k], flat[k]) for k in flat):
        raise CheckpointError(f"serialized construct roundtrip mismatch: {path}")
    return {"path": Path(path), "sha256": digest, "state_digest": state_digest(reloaded), "flat": reloaded}


def client_weights(n: int = UPLOADS) -> list[float]:
    if n != UPLOADS:
        raise ConfigurationError(f"all branches upload exactly {UPLOADS} clients, got {n}")
    weights = [1.0 / n] * n
    if any(w != 0.1 for w in weights):
        raise ConfigurationError("equal weight 1/10 must be exactly 0.1")
    return weights


def server_aggregate(flats: list[Flat], n: int = UPLOADS) -> Flat:
    """仓库真实等权因子 FedAvg：逐张量（逐 P/Q 因子）FP64 加权累加后转回 FP32。本包唯一聚合入口。"""
    if len(flats) != n:
        raise ConfigurationError(f"server aggregation needs exactly {n} uploads, got {len(flats)}")
    return dict(repo_fedavg(flats, client_weights(n)))


# ---------------------------------------------------------------- 聚合结果比较
def dense_difference(qx: torch.Tensor, px: torch.Tensor, qy: torch.Tensor, py: torch.Tensor) -> torch.Tensor:
    """稠密差矩阵 Qx·Px − Qy·Py：按秩 ≤ 2r 的单个乘积 [Qx, −Qy]·[Px; Py] 一次算出，全程 float64
    （输入若为 FP32 先转 FP64）。

    为什么不用低秩迹（Gram）恒等式求 ‖W_x−W_y‖²：迹形式的舍入噪声约为 1e-16·‖W‖²，与这里的真实差值平方
    同量级——真实张量（E-D3 r60，λ=0.5）上 FP64 拼接 Gram 形式偏低约 9%–12%、三迹形式偏低约 2%–15%
    （随线程数变化）；同一式子用 FP32 计算时结果在 0 与约 3e-5 之间，无法分辨真实差异（2.2e-8）。
    稠密差矩阵直接计算差值本身，结果不随线程数变化；逐位相同的输入精确返回 0。"""
    return torch.cat((qx.double(), -qy.double()), dim=1) @ torch.cat((px.double(), py.double()), dim=0)


def effective_delta_sq(q: torch.Tensor, p: torch.Tensor, qg: torch.Tensor, pg: torch.Tensor,
                       scale: float = SCALE) -> float:
    """‖s·(QP − Qg·Pg)‖²_F 的低秩形式：差矩阵 = s·[Q, −Qg]·[P; Pg]（FP64）。用于更新尺度这类
    不发生消去的量（更新相对全局约 1e-3，迹的舍入噪声 ~1e-16 可忽略）；不用于几乎相等的两个聚合之差。"""
    u = torch.cat((q.double(), -qg.double()), dim=1)
    v = torch.cat((p.double(), pg.double()), dim=0)
    return float(scale * scale * torch.trace((u.T @ u) @ (v @ v.T)))


def aggregate_difference(agg_x: Pairs, agg_y: Pairs, G: Pairs, scale: float = SCALE, *,
                         per_module: bool = False, with_effective: bool = True) -> dict[str, Any]:
    """两个真实服务器聚合结果 X、Y（同一 G）的差异；参考侧为 Y（U12）。

    预登记口径（门）：factor_rel = ‖X̄ − Ȳ‖_F / ‖Ȳ‖_F（P、Q 分别；全模块拼接）→ server_aggregate_rel 取较大者。
    同时报告（不作门）：相对本轮聚合更新的因子误差、有效权重误差与有效更新误差（稠密精确路径）、
    最大绝对差、逐位相等张量数。with_effective=False 时跳过稠密计算（约 5–8 秒）。"""
    if not (set(agg_x) == set(agg_y) == set(G)) or not G:
        raise ConfigurationError("aggregate / G module sets differ")
    acc = {k: 0.0 for k in ("P_diff", "P_ref", "P_upd", "Q_diff", "Q_ref", "Q_upd", "W_diff", "W_ref", "W_upd")}
    abs_max = {"P": 0.0, "Q": 0.0}
    equal_tensors = 0
    pm: dict[str, dict[str, Any]] = {}
    for stem in sorted(G):
        pg, qg = G[stem][0].double(), G[stem][1].double()
        row: dict[str, Any] = {}
        for k, name in ((0, "P"), (1, "Q")):
            x, y = agg_x[stem][k].double(), agg_y[stem][k].double()
            d = x - y
            upd = y - (pg if k == 0 else qg)
            d_sq = float((d * d).sum())
            acc[f"{name}_diff"] += d_sq
            acc[f"{name}_ref"] += float((y * y).sum())
            acc[f"{name}_upd"] += float((upd * upd).sum())
            abs_max[name] = max(abs_max[name], float(d.abs().max()) if d.numel() else 0.0)
            equal_tensors += int(torch.equal(agg_x[stem][k], agg_y[stem][k]))
            row[f"{name}_abs_max"] = float(d.abs().max()) if d.numel() else 0.0
            row[f"{name}_diff_sq"] = d_sq
        if with_effective:
            # 差值 ‖W_x−W_y‖²：稠密差矩阵（几乎相等，迹形式不可靠）；
            # 参照范数 ‖W_y‖² 与更新范数 ‖W_y−W_G‖²：低秩迹形式即可（不发生消去：舍入噪声 ~1e-16·‖W‖²，
            # 而更新平方 ~1e-6·‖W‖²）。
            same = torch.equal(agg_x[stem][0], agg_y[stem][0]) and torch.equal(agg_x[stem][1], agg_y[stem][1])
            row["W_diff_sq"] = 0.0 if same else \
                float((dense_difference(agg_x[stem][1], agg_x[stem][0], agg_y[stem][1], agg_y[stem][0]) ** 2).sum()) * scale * scale
            acc["W_diff"] += row["W_diff_sq"]
            acc["W_ref"] += effective_delta_sq(agg_y[stem][1], agg_y[stem][0],
                                               torch.zeros_like(agg_y[stem][1]), agg_y[stem][0], scale)
            acc["W_upd"] += effective_delta_sq(agg_y[stem][1], agg_y[stem][0], qg, pg, scale)
        if per_module:
            pm[stem] = row
    out: dict[str, Any] = {}

    def _ratio(num: float, den: float) -> float | None:
        return math.sqrt(num / den) if den > 0 else (0.0 if num == 0 else None)

    out["factor_rel"] = {"P": _ratio(acc["P_diff"], acc["P_ref"]), "Q": _ratio(acc["Q_diff"], acc["Q_ref"])}
    finite = [v for v in out["factor_rel"].values() if v is not None]
    out["server_aggregate_rel"] = max(finite) if len(finite) == 2 else None
    out["update_rel"] = {"P": _ratio(acc["P_diff"], acc["P_upd"]), "Q": _ratio(acc["Q_diff"], acc["Q_upd"])}
    if with_effective:
        out["effective_weight_rel"] = _ratio(acc["W_diff"], acc["W_ref"])
        out["effective_update_rel"] = _ratio(acc["W_diff"], acc["W_upd"])
    out["factor_abs_max"] = abs_max
    out["bitwise_equal_tensors"] = equal_tensors
    out["bitwise_identical"] = equal_tensors == 2 * len(G)
    if per_module:
        out["per_module"] = pm
    return out


def aggregate_equivalence_gate(diff: dict[str, Any], tolerances: dict[str, float]) -> dict[str, Any]:
    """Q3 + Q6 聚合等价门：同时检查 P/Q 因子相对 Frobenius 误差较大值（≤ 1e-5）和有效更新相对误差（≤ 1e-5）。
    禁止使用逐位相等作为唯一判据（bitwise_identical 仅作诊断记录）。"""
    factor_max = float(tolerances["server_aggregate_rel_max"])
    eff_max = float(tolerances["effective_update_rel_max"])
    factor_val = diff.get("server_aggregate_rel")
    eff_val = diff.get("effective_update_rel")
    factor_pass = factor_val is not None and math.isfinite(factor_val) and factor_val <= factor_max
    eff_pass = eff_val is not None and math.isfinite(eff_val) and eff_val <= eff_max
    return {
        "server_aggregate_rel_max": factor_max,
        "effective_update_rel_max": eff_max,
        "server_aggregate_rel": factor_val,
        "effective_update_rel": eff_val,
        "factor_rel_pass": bool(factor_pass),
        "effective_update_rel_pass": bool(eff_pass),
        "bitwise_identical_diagnostic_only": bool(diff.get("bitwise_identical")),
        "bitwise_used_as_sole_criterion": False,
        "pass": bool(factor_pass and eff_pass),
    }


def aggregate_difference_explicit(agg_x: Pairs, agg_y: Pairs, scale: float = SCALE) -> dict[str, Any]:
    """独立核验路径：分别物化 W_x、W_y 再相减（内存：一模块 × 2）。用于与 dense_difference 交叉核对。"""
    if set(agg_x) != set(agg_y) or not agg_x:
        raise ConfigurationError("aggregate module sets differ")
    diff = ref = 0.0
    for stem in sorted(agg_x):
        wx = scale * (agg_x[stem][1].double() @ agg_x[stem][0].double())
        wy = scale * (agg_y[stem][1].double() @ agg_y[stem][0].double())
        diff += float(((wx - wy) ** 2).sum())
        ref += float((wy * wy).sum())
    return {"effective_weight_rel": math.sqrt(diff / ref) if ref > 0 else (0.0 if diff == 0 else None),
            "diff_sq": diff, "ref_sq": ref}


def update_scales(pairs: Pairs, G: Pairs, scale: float = SCALE) -> dict[str, float]:
    """三种更新尺度（口径同 task2_protocol.algebra.three_scales）：N_eff_BA = ‖s(QP − QgPg)‖_F（全模块拼接）、
    F_P = ‖P − Pg‖_F、F_Q = ‖Q − Qg‖_F。低秩计算（每模块只做 r×(2r) 级运算），与稠密路径一致（测试核对）。"""
    if set(pairs) != set(G) or not G:
        raise ConfigurationError("X / G module sets differ")
    eff = f_p = f_q = 0.0
    for stem in G:
        q, p = pairs[stem][1].double(), pairs[stem][0].double()
        qg, pg = G[stem][1].double(), G[stem][0].double()
        eff += effective_delta_sq(q, p, qg, pg, scale)
        f_p += float(((p - pg) ** 2).sum())
        f_q += float(((q - qg) ** 2).sum())
    return {"N_eff_BA": math.sqrt(max(eff, 0.0)), "F_P": math.sqrt(f_p), "F_Q": math.sqrt(f_q)}
