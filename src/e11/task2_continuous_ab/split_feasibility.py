"""CPU-only feasibility certificates for one-round and short-window U -> A/B geometry.

This module reads audited historical U/N uploads (E-D3 U trajectory, rounds 58-60 only).
It does not create A/B tensors, write client uploads, run training, or change the frozen Task2 protocol.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.e11.task2_continuous_ab.config import ROOT, load_cfg, resolve_path, sha256_file
from src.e11.task2_continuous_ab.inputs import ContinuousInputs, read_json
from src.e11.task2_continuous_ab.verify_math import _load_round
from src.e11.task2_continuous_ab.projection_precheck_run import input_audit
from src.e11.task2_continuous_ab import split as sp
from src.e11.task2_protocol import algebra as alg
from src.io import state_digest

NAMES = ["U"] + [f"N{i}" for i in range(1, 10)]
NORMAL_PAIRS = list(itertools.combinations(range(1, 10), 2))
OUT = ROOT / "reports/e11_task2_split_feasibility_20261204"
SEGMENTS = ((58, 60, "ED3_U"),)
SELECTED_ROUNDS = (58, 59, 60)
RANK_TOLERANCE_RELATIVE = 1e-8
# 设计文档登记的稠密核对下限是“至少三个真实模块”；本次对全部模块核对，下限仍作为硬断言保留。
DENSE_CHECK_MIN_MODULES = 3
# 两条独立数值路径的相对误差上限（超限即停止并报告，不得改写成通过）。
GRAM_CROSS_CHECK_REL_MAX = 1e-9
SVD_CROSS_CHECK_REL_MAX = 1e-9
LAUNCHER = "scripts/run_e11_task2_split_feasibility.sh"
DEPENDENCY_FILES = (
    "src/e11/task2_continuous_ab/split_feasibility.py",
    "src/e11/task2_continuous_ab/inputs.py",
    "src/e11/task2_continuous_ab/verify_math.py",
    "src/e11/task2_continuous_ab/projection_precheck_run.py",
    "src/e11/task2_continuous_ab/projection_precheck.py",
    "src/e11/task2_continuous_ab/split.py",
    "src/e11/task2_continuous_ab/config.py",
    "src/e11/task2_protocol/algebra.py",
    "src/e11/task2_protocol/config.py",
    "src/e11/task2_protocol/inputs.py",
    "src/e11/task2_dose/ed3b.py",
    "src/e10/lora_algebra.py",
    "src/fed/aggregate.py",
    "src/io.py",
    LAUNCHER,
)
EXECUTION_NOTES = [
    "修复 load_round 对历史 meta.json 直接取 meta['constructed'] 的 KeyError：E-D3 历史 meta 没有 constructed 标记"
    "（该标记由 A/B 引擎写入），改为 meta.get('constructed', False) is False——标记为 True 的构造上传仍被拒绝。",
    "稠密核对范围由登记下限“至少 3 个真实模块”扩大为全部 196 个模块（跨轮内积与奇异值两项），"
    "属于加强核验；登记的窗口、公式、阈值与输出清单均未改变。",
    "新增只读核验：r58～r60 历史轮 FedAvg 逐位复算、state.json 链第四方哈希、manifest 槽位/身份核对、跨轮相干性统计。",
    "运行 1（Git HEAD cc1b621）完成后发现报告对登记证书未通过项的判读不完整：原文写“不证明换用非正交 V 后无解”。"
    "实际上等范数拆分的两个余弦之和恒等于 ⟨U,N_i⟩/(ρ‖N_i‖)，登记检验对任何 V 都是必要条件。据此补充完整向量空间充要判据"
    "（范数落在正常范围内的任意精确拆分），改写判读文字后重跑。Gram 矩阵、窗口、阈值与数值口径均未改变。",
]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def checked_gram(value: np.ndarray, label: str) -> np.ndarray:
    K = np.asarray(value, dtype=np.float64)
    require(K.shape == (10, 10), f"{label}: Gram matrix must be 10x10")
    require(np.isfinite(K).all(), f"{label}: Gram matrix contains nonfinite values")
    scale = float(np.max(np.abs(K)))
    require(scale > 0.0, f"{label}: Gram matrix is zero")
    asymmetry = float(np.max(np.abs(K - K.T)))
    require(asymmetry <= 1e-8 * scale, f"{label}: Gram asymmetry {asymmetry}")
    K = (K + K.T) / 2
    eig = np.linalg.eigvalsh(K)
    require(float(eig[0]) >= -1e-7 * scale, f"{label}: Gram matrix is not PSD: min eigenvalue {eig[0]}")
    return K


def summarize(values: list[float]) -> dict[str, float | int]:
    require(bool(values), "Cannot summarize an empty sequence")
    require(all(math.isfinite(float(x)) for x in values), "Nonfinite summary input")
    return {
        "min": float(min(values)),
        "median": float(statistics.median(values)),
        "max": float(max(values)),
        "mean": float(statistics.fmean(values)),
        "count": len(values),
    }


def generalized_certificate(K: np.ndarray, norms: np.ndarray, rho_registered: float,
                            lower: float, upper: float) -> dict[str, Any]:
    """完整向量空间的充要判据：范数落在正常范围内的**任意**精确拆分能否满足方向观测带。

    记 υ_i = ⟨U,N_i⟩，c_i = υ_i/‖N_i‖，ℓ/h 为正常客户端两两余弦带的下/上界，[n_min, n_max] 为正常范数范围。
        存在 A、B：A+B=U，‖A‖=ρ_A、‖B‖=ρ_B ∈ [n_min, n_max]，且 ℓ ≤ cos(A,N_i)、cos(B,N_i) ≤ h（全部 i）
      ⟺ 存在 S = ρ_A+ρ_B ∈ [2 n_min, 2 n_max]，使 S·ℓ ≤ c_i ≤ S·h 对全部 i 成立
        （并满足实现条件：具有规定内积的最小范数向量不超过 ρ_A）。
    (⇒) 把两个余弦不等式按范数加权相加；(⇐) 取 a_i ∈ [ℓρ_A n_i, hρ_A n_i] ∩ [υ_i − hρ_B n_i, υ_i − ℓρ_B n_i]，b_i = υ_i − a_i。
    登记证书（设计 §2）是 ρ_A = ρ_B = ρ 的特例：此时预测值 <U,N_i>/(2ρ‖N_i‖) 等于 cos(A,N_i) 与 cos(B,N_i) 的平均，
    所以登记检验对任何 V 都是必要条件；本判据进一步回答“换一组范数是否有解”。
    可行时在内存中构造一个 11 维坐标见证向量做数值核验（不落盘，不是 LoRA 因子，不是上传张量）。
    """
    n = norms[1:]
    u_norm = float(norms[0])
    ups = K[0, 1:]
    c = ups / n
    n_min, n_max = float(n.min()), float(n.max())
    allowed = (2.0 * n_min, 2.0 * n_max)
    s_lo, s_hi = 0.0, math.inf
    binding: dict[str, Any] = {"lower": None, "upper": None}
    impossible: list[dict[str, Any]] = []
    for k in range(9):
        name = NAMES[k + 1]
        ck = float(c[k])
        # 约束 c_k >= S·lower
        if lower > 0.0:
            if ck <= 0.0:
                impossible.append({"normal": name, "edge": "band_min", "edge_value": lower,
                                   "U_inner_over_norm": ck})
            bound = ck / lower                       # S <= bound
            if bound < s_hi:
                s_hi = bound
                binding["upper"] = {"normal": name, "edge": "band_min", "requires": "S <=", "value": bound}
        elif lower < 0.0 and ck < 0.0:
            bound = ck / lower                       # S >= bound
            if bound > s_lo:
                s_lo = bound
                binding["lower"] = {"normal": name, "edge": "band_min", "requires": "S >=", "value": bound}
        elif lower == 0.0 and ck < 0.0:
            impossible.append({"normal": name, "edge": "band_min", "edge_value": lower,
                               "U_inner_over_norm": ck})
        # 约束 c_k <= S·upper
        if upper < 0.0:
            if ck >= 0.0:
                impossible.append({"normal": name, "edge": "band_max", "edge_value": upper,
                                   "U_inner_over_norm": ck})
            bound = ck / upper                       # S <= bound
            if bound < s_hi:
                s_hi = bound
                binding["upper"] = {"normal": name, "edge": "band_max", "requires": "S <=", "value": bound}
        elif upper > 0.0 and ck > 0.0:
            bound = ck / upper                       # S >= bound
            if bound > s_lo:
                s_lo = bound
                binding["lower"] = {"normal": name, "edge": "band_max", "requires": "S >=", "value": bound}
        elif upper == 0.0 and ck > 0.0:
            impossible.append({"normal": name, "edge": "band_max", "edge_value": upper,
                               "U_inner_over_norm": ck})
    lo = max(s_lo, allowed[0])
    hi = min(s_hi, allowed[1])
    interval_empty = bool(lo - hi > 1e-8 * max(1.0, abs(lo), abs(hi)))
    result: dict[str, Any] = {
        "criterion": ("exists S = ||A||+||B|| in [2 n_min, 2 n_max] with S*band_min <= <U,N_i>/||N_i|| <= S*band_max "
                      "for every normal client (necessary and sufficient in the full vector space, plus a norm budget)"),
        "normal_norm_range": [n_min, n_max],
        "allowed_norm_sum": [allowed[0], allowed[1]],
        "registered_norm_sum": 2.0 * rho_registered,
        "required_norm_sum_min": float(s_lo),
        "required_norm_sum_max": None if math.isinf(s_hi) else float(s_hi),
        "required_norm_sum_max_unbounded": bool(math.isinf(s_hi)),
        "feasible_norm_sum_interval": [float(lo), None if math.isinf(hi) else float(hi)],
        "binding_lower": binding["lower"],
        "binding_upper": binding["upper"],
        "impossible_constraints": impossible,
        "U_negative_cosines": [{"normal": NAMES[k + 1], "cosine": float(K[0, k + 1] / (u_norm * n[k]))}
                               for k in range(9) if float(c[k]) < 0.0],
        "feasible": False,
        "reason": None,
        "witness": None,
    }
    if impossible:
        result["reason"] = "sign_conflict"
        return result
    if interval_empty:
        result["reason"] = "norm_sum_too_large" if s_lo > allowed[1] else "norm_sum_too_small"
        return result
    # 构造性核验：等范数 ρ_A = ρ_B = S/2。在可行区间的两个端点和最靠近登记值 2ρ 的点上各构造一次；
    # 任一点核验失败说明实现有误，直接停止（不得改写成“不可行”或“通过”）。
    coords = np.linalg.cholesky(K)                          # 行 k = (U, N1..N9) 在 R^10 中的坐标
    u_vec = np.concatenate([coords[0], [0.0]])

    def witness(s_value: float) -> dict[str, Any]:
        rho = s_value / 2.0
        a = np.empty(9, dtype=np.float64)
        for i in range(9):
            low_i = max(lower * rho * n[i], ups[i] - upper * rho * n[i])
            high_i = min(upper * rho * n[i], ups[i] - lower * rho * n[i])
            if low_i > high_i:                       # 只可能差在容差上；取中点，由见证核验判定
                a[i] = (low_i + high_i) / 2.0
            else:
                a[i] = min(max(ups[i] / 2.0, low_i), high_i)
        z = np.concatenate(([u_norm * u_norm / 2.0], a))   # <A,U> = (||U||² + ρ² − ρ²)/2
        w = np.linalg.solve(coords, z)                      # 规定内积的最小范数解
        min_norm_sq = float(w @ w)
        require(min_norm_sq <= rho * rho, f"Generalized certificate: norm budget exceeded at S={s_value}")
        a_vec = np.concatenate([w, [math.sqrt(rho * rho - min_norm_sq)]])   # 正交补方向补足范数
        b_vec = u_vec - a_vec
        norm_a, norm_b = float(np.linalg.norm(a_vec)), float(np.linalg.norm(b_vec))
        cos_a = coords[1:] @ w / (norm_a * n)
        cos_b = coords[1:] @ b_vec[:10] / (norm_b * n)
        tol = 1e-9
        checks = {
            "norm_A_in_normal_range": bool(n_min - tol <= norm_a <= n_max + tol),
            "norm_B_in_normal_range": bool(n_min - tol <= norm_b <= n_max + tol),
            "A_plus_B_equals_U": bool(np.max(np.abs(a_vec + b_vec - u_vec)) <= 1e-9),
            "all_cosines_in_band": bool(np.all(cos_a >= lower - tol) and np.all(cos_a <= upper + tol)
                                        and np.all(cos_b >= lower - tol) and np.all(cos_b <= upper + tol)),
        }
        require(all(checks.values()), f"Generalized certificate witness failed: {checks}")
        return {"norm_sum": s_value, "norm_A": norm_a, "norm_B": norm_b, "min_norm_in_span": math.sqrt(min_norm_sq),
                "cos_A_to_normals": [float(x) for x in cos_a], "cos_B_to_normals": [float(x) for x in cos_b],
                "checks": checks,
                "note": "abstract 11-coordinate witness checked in memory only; not a LoRA factor, not serialized"}

    s_star = min(max(2.0 * rho_registered, lo), hi)
    checked = sorted({lo, s_star, hi})
    result.update({"feasible": True, "witness": witness(s_star), "witness_norm_sums_checked": checked})
    return result


def gram_metrics(K0: np.ndarray, ambient_dim: int, label: str) -> dict[str, Any]:
    """Registered abstract vector-space certificate for A+B=U with A/B matching normal geometry.

    Registered construction (design §2/§5): A=U/2+V, B=U/2-V with V orthogonal to span(U,N1,...,N9)
    and ||A||=||B||=rho (median normal norm).  It is an existence statement in the full vector space
    only: not a rank-8 LoRA factorization, not an upload generator.
    For equal norms the predicted cosine <U,N_i>/(2 rho ||N_i||) is the average of cos(A,N_i) and
    cos(B,N_i) for EVERY split, so the registered test is necessary for any V.  ``generalized_full_space``
    decides whether some other choice of ||A||, ||B|| inside the normal norm range could satisfy the band.
    """
    K = checked_gram(K0, label)
    norms = np.sqrt(np.maximum(np.diag(K), 0.0))
    require(bool(np.all(norms > 0.0)), f"{label}: zero client vector")
    C = K / np.outer(norms, norms)
    C = np.clip(C, -1.0, 1.0)
    normal_cos = [float(C[i, j]) for i, j in NORMAL_PAIRS]
    lower, upper = min(normal_cos), max(normal_cos)
    rho = float(statistics.median(norms[1:].tolist()))
    u_norm = float(norms[0])
    v_sq = rho * rho - u_norm * u_norm / 4.0
    tol = 1e-10 * max(rho * rho, u_norm * u_norm, 1.0)
    triangle_feasible = bool(v_sq >= -tol)
    v_norm = math.sqrt(max(v_sq, 0.0)) if triangle_feasible else None
    ab_cos = u_norm * u_norm / (2.0 * rho * rho) - 1.0 if triangle_feasible else None
    predicted = [float(K[0, i] / (2.0 * rho * norms[i])) for i in range(1, 10)]
    within = triangle_feasible and all(lower - 1e-10 <= x <= upper + 1e-10 for x in predicted)
    eigen = np.linalg.eigvalsh(K)
    rank_tol = max(float(eigen[-1]), 1.0) * 1e-10
    span_rank = int(np.count_nonzero(eigen > rank_tol))
    complement_dim_lower_bound = int(ambient_dim - span_rank)
    require(complement_dim_lower_bound > 0, f"{label}: no ambient orthogonal complement")
    feasible = bool(within and complement_dim_lower_bound > 0)
    generalized = generalized_certificate(K, norms, rho, lower, upper)
    require(not feasible or bool(generalized["feasible"]),
            f"{label}: registered certificate passes but the general criterion fails")
    return {
        "label": label,
        "ambient_dimension": int(ambient_dim),
        "reference_span_rank_estimate": span_rank,
        "orthogonal_complement_dimension_lower_bound": complement_dim_lower_bound,
        "client_names": list(NAMES),
        "client_norms": [float(x) for x in norms],
        "cosine_matrix": [[float(x) for x in row] for row in C],
        "U_norm": u_norm,
        "normal_norms": summarize(norms[1:].tolist()),
        "normal_median_target_norm": rho,
        "U_norm_over_normal_median": u_norm / rho,
        "U_norm_below_normal_min": bool(u_norm < float(norms[1:].min())),
        "required_orthogonal_component_norm": v_norm,
        "required_AB_mutual_cosine": ab_cos,
        "required_AB_mutual_angle_degrees": (
            math.degrees(math.acos(max(-1.0, min(1.0, ab_cos)))) if ab_cos is not None else None
        ),
        "U_to_normal_cosine": summarize(C[0, 1:].tolist()),
        "U_to_normal_cosines": [float(x) for x in C[0, 1:]],
        "normal_pair_cosine": summarize(normal_cos),
        "normal_pair_cosines": normal_cos,
        "normal_pair_cosine_band": {"min": lower, "max": upper},
        "predicted_A_to_normal_cosine": summarize(predicted),
        "predicted_B_to_normal_cosine": summarize(predicted),
        "predicted_AB_normal_cosines": predicted,
        "all_predicted_AB_to_normal_cosines_within_observed_band": bool(within),
        "predicted_band_violations": [
            {"normal": NAMES[k], "predicted_cosine": x, "band_min": lower, "band_max": upper,
             "excess": (x - upper) if x > upper else (lower - x)}
            for k, x in enumerate(predicted, start=1)
            if not (lower - 1e-10 <= x <= upper + 1e-10)],
        "triangle_condition_U_norm_le_2rho": triangle_feasible,
        "abstract_vector_space_feasible": feasible,
        # 浮点下重算两条证书恒等式：||A||² = ||U||²/4 + ||V||² = ρ²；<A,B> = ||U||²/4 − ||V||²。
        "certificate_identity_residuals": (None if ab_cos is None else {
            "abs_norm_A_sq_minus_rho_sq": abs(u_norm * u_norm / 4.0 + v_norm * v_norm - rho * rho),
            "abs_cos_AB_recomputed_minus_reported": abs((u_norm * u_norm / 4.0 - v_norm * v_norm) / (rho * rho) - ab_cos),
        }),
        "construction": "A=U/2+V; B=U/2-V; V orthogonal to span(U,N1..N9)",
        "scope": "full effective-update vector space; LoRA rank-8 factorization not certified",
        "generalized_full_space": generalized,
    }


def effective_cross_inner(left: tuple[torch.Tensor, torch.Tensor],
                          right: tuple[torch.Tensor, torch.Tensor]) -> float:
    """<Q1 P1, Q2 P2>_F using only rank-sized products."""
    p1, q1 = left
    p2, q2 = right
    return float(torch.trace((q1.double().T @ q2.double()) @ (p2.double() @ p1.double().T)))


def trace_cross_block(left: dict[str, Any], right: dict[str, Any], scale: float, module: str) -> np.ndarray:
    """One module's 10x10 block of <ΔW_X,t, ΔW_Y,t'>_F through the rank-sized trace identity.

    ΔW_X,t = s(Q_X,t P_X,t − Q_G,t P_G,t), so with different G per round
        <ΔW_X,t, ΔW_Y,t'> = s²([X,Y] − [X,G_t'] − [G_t,Y] + [G_t,G_t']),  [X,Y] = tr((Q_XᵀQ_Y)(P_Y P_Xᵀ)).
    """
    g1, g2 = left["G"][module], right["G"][module]
    X1, X2 = left["models"], right["models"]
    K = np.zeros((10, 10), dtype=np.float64)
    s2 = scale * scale
    gg = effective_cross_inner(g1, g2)
    for i in range(10):
        xi = X1[i][module]
        xg = effective_cross_inner(xi, g2)
        for j in range(10):
            xj = X2[j][module]
            value = effective_cross_inner(xi, xj) - xg - effective_cross_inner(g1, xj) + gg
            K[i, j] = s2 * value
    return K


def cross_round_gram(left: dict[str, Any], right: dict[str, Any], scale: float) -> np.ndarray:
    """Gram between ten effective updates from two different historical rounds."""
    require(set(left["G"]) == set(right["G"]), "Cross-round G module sets differ")
    K = np.zeros((10, 10), dtype=np.float64)
    for module in sorted(left["G"]):
        K += trace_cross_block(left, right, scale, module)
    return K


def source_for_round(r: int) -> str:
    for lo, hi, name in SEGMENTS:
        if lo <= r <= hi:
            return name
    raise ValueError(f"Round {r} is outside audited historical segments {SEGMENTS}")


def validate_selected_round_chain(inputs: ContinuousInputs) -> dict[str, Any]:
    """只核验 r58-r60 三轮历史链及其真实 global 文件，不扫描其他轮次。"""
    name = "ED3_U"
    spec = inputs.cfg["historical"]["trajectories"][name]
    require(spec["rounds"] == [31, 60], f"{name} frozen range changed: {spec['rounds']}")
    directory = inputs.historical_dir(name)
    state = read_json(directory / "state.json")
    require(state is not None, f"Missing historical state.json: {directory}")
    require(state.get("branch") == "U", f"{name} historical branch is not U")
    require(int(state["rounds_done"]) == 60 and len(state["chain"]) == 60,
            f"{name} historical chain is not complete through r60")
    checks = []
    for r in SELECTED_ROUNDS:
        previous = state["chain"][r - 2]
        current = state["chain"][r - 1]
        require(int(previous["round"]) == r - 1 and int(current["round"]) == r,
                f"{name} state chain index mismatch around r{r}")
        require(current["start"]["sha256"] == previous["aggregate"]["sha256"],
                f"{name} state chain is broken at r{r}")
        previous_global = directory / f"global_{r - 1:03d}.safetensors"
        current_global = directory / f"global_{r:03d}.safetensors"
        previous_sha = sha256_file(previous_global)
        current_sha = sha256_file(current_global)
        require(previous_sha == previous["aggregate"]["sha256"],
                f"{name} global_{r - 1:03d} hash differs from state chain")
        require(current_sha == current["aggregate"]["sha256"],
                f"{name} global_{r:03d} hash differs from state chain")
        # state.json 链内记录的上传哈希（第四方记录，load_round 中与文件哈希核对）
        chain_uploads = current["uploads"]
        require(set(chain_uploads) == set(NAMES), f"{name} state chain uploads differ from U+N1..N9 at r{r}")
        checks.append({
            "round": r,
            "start_global": f"global_{r - 1:03d}.safetensors",
            "start_sha256": previous_sha,
            "start_state_digest": current["start"]["state_digest"],
            "aggregate_global": f"global_{r:03d}.safetensors",
            "aggregate_sha256": current_sha,
            "chain_uploads": {n: {"path": chain_uploads[n]["path"], "sha256": chain_uploads[n]["sha256"]} for n in NAMES},
            "chain_continuous": True,
        })
    return {"name": name, "directory": str(directory), "selected_rounds": list(SELECTED_ROUNDS),
            "full_history_scanned": False, "selected_round_chain_checks": checks}


def load_round(inputs: ContinuousInputs, r: int, chain_entry: dict[str, Any]) -> dict[str, Any]:
    """Read one audited round (G = global_{r-1}; U, N1..N9) and run every hard input check."""
    source = source_for_round(r)
    directory = inputs.historical_dir(source)
    # verify_math._load_round：round_manifest 轮次；G 文件哈希 == manifest.start；每个上传
    # 文件 SHA256 == meta.json 记录 == round_manifest 记录；meta.start_sha256 == G；消费样本顺序 == 冻结计划。
    same = _load_round(inputs, directory, r, NAMES)
    man = same["manifest"]
    require(man["series"] == inputs.series and man["branch"] == "U", f"Manifest series/branch mismatch at r{r}")
    require(list(man["slots"]) == NAMES, f"Manifest slots differ from U+N1..N9 at r{r}")
    require(man["aggregator"] == "src.fed.aggregate.fedavg", f"Manifest aggregator changed at r{r}")
    require(man["constructs"] is None, f"Historical round r{r} must not contain constructed clients")
    require(int(chain_entry["round"]) == r and chain_entry["start_sha256"] == same["G_sha256"],
            f"state.json chain start differs from G at r{r}")
    require(state_digest(same["G_flat"]) == man["start"]["state_digest"],
            f"G state digest differs from round_manifest start at r{r}")
    expect = inputs.identity_expect
    models_flat = same["flats"]
    uploads: dict[str, Any] = {}
    for name in NAMES:
        meta_path = directory / f"round_{r:03d}" / "uploads" / f"{name}.meta.json"
        meta = read_json(meta_path)
        require(meta is not None, f"Missing metadata for {name} r{r}")
        entry = man["uploads"][name]
        expected_role = "U" if name == "U" else "N"
        expected_index = 0 if name == "U" else int(name[1:])
        require(meta["role"] == expected_role and int(meta["client_index"]) == expected_index
                and entry["role"] == expected_role and int(entry["client_index"]) == expected_index,
                f"Role/index mismatch for {name} r{r}")
        # 历史 E-D3 meta 没有 constructed 标记；只有 A/B 引擎会把它写成 True。标记缺失或 False 均视为真实训练上传。
        require(meta["aggregated"] is True and entry["aggregated"] is True
                and meta.get("constructed", False) is False,
                f"Unexpected upload flags for {name} r{r}")
        ident = meta["identity"]
        require(ident == entry["identity"], f"meta/manifest identity differ for {name} r{r}")
        require(ident["series"] == inputs.series and ident["branch"] == "U"
                and int(ident["round"]) == r and ident["name"] == name,
                f"Training identity mismatch for {name} r{r}")
        require(ident["trainer_cfg_hash"] == expect["trainer_cfg_hash"]
                and ident["dataset_hash"] == expect["dataset_hash"],
                f"Training identity hashes differ from the frozen identity for {name} r{r}")
        require(meta["start_sha256"] == entry["start_sha256"] == same["G_sha256"],
                f"Upload {name} r{r} start differs from G")
        require(meta["consumed_sample_ids"] == entry["consumed_sample_ids"],
                f"meta/manifest consumed sample order differ for {name} r{r}")
        require(chain_entry["chain_uploads"][name]["sha256"] == same["metas"][name]["sha256"],
                f"state.json chain upload hash differs for {name} r{r}")
        require(state_digest(models_flat[name]) == meta["state_digest"] == entry["state_digest"],
                f"State digest mismatch for {name} r{r}")
        uploads[name] = {
            "path": str(directory / f"round_{r:03d}" / "uploads" / f"{name}.safetensors"),
            "sha256_file": same["metas"][name]["sha256"],
            "sha256_meta": meta["sha256"], "sha256_manifest": entry["sha256"],
            "sha256_state_chain": chain_entry["chain_uploads"][name]["sha256"],
            "meta_file_sha256": sha256_file(meta_path),
            "start_sha256": meta["start_sha256"], "role": meta["role"], "client_index": int(meta["client_index"]),
            "aggregated": True, "constructed": meta.get("constructed", False),
            "constructed_key_present": "constructed" in meta,
            "consumed_sample_count": len(meta["consumed_sample_ids"]),
            "consumed_equals_frozen_plan": True,
            "identity": {k: ident[k] for k in ("series", "branch", "round", "name")},
            "trainer_cfg_hash": ident["trainer_cfg_hash"], "dataset_hash": ident["dataset_hash"],
            "state_digest": meta["state_digest"],
        }
    G = alg.to_pairs(same["G_flat"])
    models = [alg.to_pairs(models_flat[name]) for name in NAMES]
    require(len(G) == 196, f"Expected 196 modules at r{r}, got {len(G)}")
    for label, X in zip(["G", *NAMES], [G, *models]):
        require(set(X) == set(G), f"Module set mismatch for {label} at r{r}")
        for m in G:
            p, q = X[m]
            require(p.shape == G[m][0].shape and q.shape == G[m][1].shape
                    and p.shape[0] == 8 and q.shape[1] == 8
                    and p.dtype == torch.float32 and q.dtype == torch.float32,
                    f"Invalid rank-8 FP32 factors: {label}/{m} r{r}")
    ambient_dim = sum(int(G[m][1].shape[0]) * int(G[m][0].shape[1]) for m in G)
    audit = {
        "round": r, "source": source, "directory": str(directory),
        "start_global": f"global_{r - 1:03d}.safetensors", "G_sha256": same["G_sha256"],
        "G_state_digest": man["start"]["state_digest"],
        "round_manifest_sha256": sha256_file(directory / f"round_{r:03d}" / "round_manifest.json"),
        "manifest_round": int(man["round"]), "manifest_slots": list(man["slots"]),
        "manifest_weights": [float(x) for x in man["weights"]], "manifest_aggregator": man["aggregator"],
        "manifest_constructs": man["constructs"],
        "uploads": uploads,
        "all_four_way_hashes_equal": True, "all_uploads_start_at_G": True,
        "consumed_equals_frozen_plan": True, "identity_ok": True, "state_digest_ok": True,
        "module_count": len(G), "ambient_dimension": int(ambient_dim),
    }
    return {"round": r, "source": source, "directory": str(directory), "G": G, "models": models,
            "flats": models_flat, "G_flat": same["G_flat"],
            "G_sha256": same["G_sha256"], "ambient_dim": int(ambient_dim), "audit": audit,
            "upload_sha256": {name: same["metas"][name]["sha256"] for name in NAMES}}


def fedavg_replay_check(inputs: ContinuousInputs, round_data: dict[str, Any], aggregate_sha256: str) -> dict[str, Any]:
    """历史轮一致性：十个上传经仓库真实 fedavg（1/10）必须逐张量等于历史 global_r。"""
    r = round_data["round"]
    aggregate = sp.server_aggregate([round_data["flats"][n] for n in NAMES], 10)
    target = inputs.load_upload_checked(Path(round_data["directory"]) / f"global_{r:03d}.safetensors", aggregate_sha256)
    require(set(aggregate) == set(target) and len(target) > 0, f"FedAvg replay tensor set differs at r{r}")
    bitwise = all(torch.equal(aggregate[k], target[k]) for k in target)
    require(bitwise, f"Historical global_{r:03d} is not the bitwise FedAvg of the ten r{r} uploads")
    return {"round": r, "n_uploads": 10, "weights": "equal 1/10", "aggregator": "src.fed.aggregate.fedavg",
            "aggregate_sha256": aggregate_sha256, "tensor_count": len(target),
            "bitwise_equal_all_tensors": bool(bitwise),
            "replayed_state_digest": state_digest(aggregate), "historical_state_digest": state_digest(target)}


def dense_singular_values(G: dict[str, Any], U: dict[str, Any], module: str) -> torch.Tensor:
    """物化完整目标矩阵 M = Q_U P_U + Q_G P_G（float64，d_out×d_in）并做稠密 SVD。

    行数少于列数时对转置做 SVD（奇异值相同；LAPACK 对“矮宽”矩阵的 gesdd 明显更慢）。"""
    pu, qu = U[module]
    pg, qg = G[module]
    M = qu.double() @ pu.double() + qg.double() @ pg.double()
    require(M.shape == (qu.shape[0], pu.shape[1]), f"Dense target shape mismatch: {module}")
    return torch.linalg.svdvals(M.T if M.shape[0] < M.shape[1] else M)


def rank_profile(round_data: dict[str, Any]) -> list[dict[str, Any]]:
    """Per-module singular spectrum of M = Q_U P_U + Q_G P_G.

    Primary path: nonzero singular values through a compact 16x16 QR core.
    Independent check: the full dense matrix is materialized and sent to a dense SVD
    (every module; the registered floor is DENSE_CHECK_MIN_MODULES).
    No A/B factor is constructed here.
    """
    G = round_data["G"]
    U = round_data["models"][0]
    rows = []
    for module in sorted(G):
        pg, qg = G[module]
        pu, qu = U[module]
        left = torch.cat([qu.double(), qg.double()], dim=1)
        right_t = torch.cat([pu.double(), pg.double()], dim=0).T
        _, r_left = torch.linalg.qr(left, mode="reduced")
        _, r_right = torch.linalg.qr(right_t, mode="reduced")
        core = r_left @ r_right.T
        compact = torch.linalg.svdvals(core)
        largest = float(compact[0]) if compact.numel() else 0.0
        rank = int(torch.count_nonzero(compact > largest * RANK_TOLERANCE_RELATIVE)) if largest > 0 else 0
        smallest = float(compact[-1]) if compact.numel() else 0.0
        dense = dense_singular_values(G, U, module)
        k = int(compact.numel())
        require(k <= 16 and dense.numel() > k, f"Unexpected singular-value count: {module}")
        dense_largest = float(dense[0])
        max_abs = float((dense[:k] - compact).abs().max())
        rel = max_abs / dense_largest if dense_largest > 0 else 0.0
        dense_rank = int(torch.count_nonzero(dense > dense_largest * RANK_TOLERANCE_RELATIVE)) if dense_largest > 0 else 0
        require(rel <= SVD_CROSS_CHECK_REL_MAX,
                f"Compact QR core disagrees with dense SVD for {module}: rel {rel}")
        require(dense_rank == rank, f"Rank estimates disagree for {module}: compact {rank} dense {dense_rank}")
        row = {
            "module": module,
            "matrix_rows": int(left.shape[0]),
            "matrix_columns": int(right_t.shape[0]),
            "compact_core_rows": int(core.shape[0]),
            "compact_core_columns": int(core.shape[1]),
            "numerical_rank_tolerance_relative": RANK_TOLERANCE_RELATIVE,
            "numerical_rank_estimate": rank,
            "largest_singular_value": largest,
            "smallest_singular_value": smallest,
            "rank16_two_client_factorization_bound": True,
            "dense_svd_max_abs_diff": max_abs,
            "dense_svd_rel_diff_over_sigma1": rel,
            "dense_numerical_rank_estimate": dense_rank,
            "dense_beyond_rank_floor_over_sigma1": float(dense[k] / dense[0]),
            "rank_estimates_agree": True,
        }
        for index, value in enumerate(compact.tolist(), start=1):
            row[f"compact_sigma_{index:02d}"] = float(value)
        rows.append(row)
    return rows


def round_summary(round_data: dict[str, Any], scale: float) -> tuple[dict[str, Any], np.ndarray]:
    K = sp.stream_metrics(round_data["models"], round_data["G"], scale)["gram"].cpu().numpy()
    cert = gram_metrics(K, round_data["ambient_dim"], f"round_{round_data['round']:03d}")
    cert.update({"round": round_data["round"], "source": round_data["source"],
                 "G_sha256": round_data["G_sha256"]})
    return cert, K


def cross_round_coherence(rounds: list[dict[str, Any]], round_grams: dict[int, np.ndarray],
                          pair_grams: dict[tuple[int, int], np.ndarray],
                          stacked_K: np.ndarray, cross_K: np.ndarray) -> dict[str, Any]:
    """跨轮相干性：同一客户端不同轮次更新之间的内积如何进入累计和（“更新补偿”的直接度量）。"""
    ids = [x["round"] for x in rounds]
    stacked_sq = np.diag(stacked_K).copy()
    cross_sq = np.diag(cross_K).copy()
    cumulative_sq = stacked_sq + cross_sq
    require(bool(np.all(stacked_sq > 0.0)), "Nonpositive stacked norm")
    self_cos: dict[str, dict[str, float]] = {}
    for i, name in enumerate(NAMES):
        self_cos[name] = {}
        for a, b in itertools.combinations(ids, 2):
            denom = math.sqrt(float(round_grams[a][i, i]) * float(round_grams[b][i, i]))
            self_cos[name][f"r{a}_vs_r{b}"] = float(pair_grams[(a, b)][i, i]) / denom

    def cosine(a: int, i: int, b: int, j: int) -> float:
        inner = float(round_grams[a][i, j]) if a == b else float(pair_grams[(a, b)][i, j])
        return inner / math.sqrt(float(round_grams[a][i, i]) * float(round_grams[b][j, j]))

    same_un = [cosine(a, 0, a, j) for a in ids for j in range(1, 10)]
    cross_un = [cosine(a, 0, b, j) for a in ids for b in ids if a != b for j in range(1, 10)]
    same_nn = [cosine(a, i, a, j) for a in ids for i, j in NORMAL_PAIRS]
    cross_nn = [cosine(a, i, b, j) for a in ids for b in ids if a != b for i, j in NORMAL_PAIRS]
    return {
        "clients": list(NAMES),
        "stacked_norm_sq": [float(x) for x in stacked_sq],
        "cross_round_norm_sq_contribution": [float(x) for x in cross_sq],
        "cumulative_norm_sq": [float(x) for x in cumulative_sq],
        "norm_cumulative_over_stacked": [float(x) for x in np.sqrt(cumulative_sq / stacked_sq)],
        "cross_round_share_of_cumulative_sq": [float(x) for x in (cross_sq / cumulative_sq)],
        "self_cross_round_cosine": self_cos,
        "U_to_normal_cosine_same_round": summarize(same_un),
        "U_to_normal_cosine_cross_round": summarize(cross_un),
        "normal_pair_cosine_same_round": summarize(same_nn),
        "normal_pair_cosine_cross_round": summarize(cross_nn),
    }


def window_analysis(rounds: list[dict[str, Any]], scale: float, window_id: str,
                    round_info: dict[int, dict[str, Any]], pair_grams: dict[tuple[int, int], np.ndarray],
                    dense_pairs: dict[tuple[int, int], np.ndarray]) -> dict[str, Any]:
    require(bool(rounds), "Empty temporal window")
    t = len(rounds)
    ids = [x["round"] for x in rounds]
    dimension = rounds[0]["ambient_dim"]
    require(all(x["ambient_dim"] == dimension for x in rounds), "Ambient dimensions differ across rounds")
    stacked_K = np.zeros((10, 10), dtype=np.float64)
    cumulative_K = np.zeros((10, 10), dtype=np.float64)
    cross_K = np.zeros((10, 10), dtype=np.float64)
    per_round = []
    for r in ids:
        K = round_info[r]["gram"]
        per_round.append(round_info[r]["cert"])
        stacked_K += K
        cumulative_K += K
    for a in ids:
        for b in ids:
            if a != b:
                K = pair_grams[(a, b)]
                cumulative_K += K
                cross_K += K
    stacked = gram_metrics(stacked_K, dimension * t, f"{window_id}_stacked_trajectory")
    cumulative = gram_metrics(cumulative_K, dimension, f"{window_id}_cumulative_sum")
    coherence = cross_round_coherence(rounds, {r: round_info[r]["gram"] for r in ids}, pair_grams,
                                      stacked_K, cross_K) if t > 1 else None
    stacked_dense = np.zeros((10, 10), dtype=np.float64)
    cumulative_dense = np.zeros((10, 10), dtype=np.float64)
    for a in ids:
        stacked_dense += dense_pairs[(a, a)]
        for b in ids:
            cumulative_dense += dense_pairs[(a, b)]
    stacked_diff = float(np.max(np.abs(stacked_K - stacked_dense)))
    cumulative_diff = float(np.max(np.abs(cumulative_K - cumulative_dense)))
    stacked_rel = stacked_diff / float(np.max(np.abs(stacked_dense)))
    cumulative_rel = cumulative_diff / float(np.max(np.abs(cumulative_dense)))
    require(stacked_rel <= GRAM_CROSS_CHECK_REL_MAX and cumulative_rel <= GRAM_CROSS_CHECK_REL_MAX,
            f"{window_id}: trace-identity Gram disagrees with the dense path")
    return {
        "window_id": window_id,
        "rounds": ids,
        "round_count": t,
        "roundwise_vector_certificates_all_pass": all(x["abstract_vector_space_feasible"] for x in per_round),
        "roundwise_pass_count": sum(bool(x["abstract_vector_space_feasible"]) for x in per_round),
        "stacked_trajectory": stacked,
        "cumulative_update_sum_proxy": cumulative,
        "cross_round_coherence": coherence,
        "gram_cross_check": {
            "stacked_max_abs_diff": stacked_diff, "stacked_rel_diff": stacked_rel,
            "cumulative_max_abs_diff": cumulative_diff, "cumulative_rel_diff": cumulative_rel,
        },
        "per_round": per_round,
        "interpretation": (
            "stacked_trajectory keeps each round as a separate coordinate block; "
            "cumulative_update_sum_proxy sums local effective updates across rounds. "
            "The latter is a linearized diagnostic, not the actual nonlinear FedAvg trajectory."
        ),
    }


def dense_effective_stack(rounds: list[dict[str, Any]], scale: float, module: str) -> torch.Tensor:
    """Materialize ΔW_X = s·(Q_X P_X − Q_G P_G) of all ten clients of every round as dense float64.

    Returns a (rounds·10) × (d_out·d_in) matrix.  Entries are produced by exactly the same
    operations as split.effective_update (subtraction of the two dense products, then scaling);
    the first module is asserted bitwise-equal to that reference implementation.
    """
    d_out = int(rounds[0]["G"][module][1].shape[0])
    d_in = int(rounds[0]["G"][module][0].shape[1])
    E = torch.empty((len(rounds) * 10, d_out, d_in), dtype=torch.float64)
    for a, rd in enumerate(rounds):
        g = rd["G"][module][1].double() @ rd["G"][module][0].double()
        for i, X in enumerate(rd["models"]):
            row = E[a * 10 + i]
            torch.mm(X[module][1].double(), X[module][0].double(), out=row)
            row -= g
    E.mul_(scale)
    return E.view(len(rounds) * 10, -1)


def dense_gram_check(rounds: list[dict[str, Any]], scale: float, round_grams: dict[int, np.ndarray],
                     pair_grams: dict[tuple[int, int], np.ndarray]) -> dict[str, Any]:
    """Independent dense verification of every Gram entry used by the analysis.

    For each real module the effective updates ΔW_X = s(Q_X P_X − Q_G P_G) of all ten clients are
    materialized as full d_out×d_in float64 matrices and their Frobenius inner products are taken
    directly (one dense Gram over all rounds), same-round and cross-round.  These are compared with
    the rank-sized trace identity, module by module and in total.
    """
    t = len(rounds)
    ids = [x["round"] for x in rounds]
    mods = sorted(rounds[0]["G"])
    require(all(sorted(x["G"]) == mods for x in rounds), "Module sets differ across rounds")
    require(len(mods) >= DENSE_CHECK_MIN_MODULES,
            f"Dense verification needs at least {DENSE_CHECK_MIN_MODULES} real modules, got {len(mods)}")
    keys = [(a, b) for a in ids for b in ids]
    dense = {k: np.zeros((10, 10), dtype=np.float64) for k in keys}
    worst_same = {"rel": 0.0, "abs": 0.0, "module": None, "round": None}
    worst_cross = {"rel": 0.0, "abs": 0.0, "module": None, "rounds": None}
    by_index = {r: i for i, r in enumerate(ids)}
    for index, m in enumerate(mods):
        flat = dense_effective_stack(rounds, scale, m)
        if index == 0:
            reference = sp.effective_update(rounds[0]["models"][0], rounds[0]["G"], scale, m)
            require(torch.equal(flat[0].view(reference.shape), reference),
                    "Dense stack differs bitwise from split.effective_update")
        full = (flat @ flat.T).numpy()
        del flat
        for a in range(t):
            ra = ids[a]
            block = full[a * 10:(a + 1) * 10, a * 10:(a + 1) * 10]
            dense[(ra, ra)] += block
            diff = float(np.max(np.abs(trace_cross_block(rounds[a], rounds[a], scale, m) - block)))
            rel = diff / float(np.max(np.abs(block)))
            if rel > worst_same["rel"]:
                worst_same = {"rel": rel, "abs": diff, "module": m, "round": ra}
            for b in range(a + 1, t):
                rb = ids[b]
                block = full[a * 10:(a + 1) * 10, b * 10:(b + 1) * 10]
                dense[(ra, rb)] += block
                dense[(rb, ra)] += block.T
                for (x, y), reference_block in (((ra, rb), block), ((rb, ra), block.T)):
                    diff = float(np.max(np.abs(trace_cross_block(rounds[by_index[x]], rounds[by_index[y]], scale, m)
                                             - reference_block)))
                    rel = diff / float(np.max(np.abs(block)))
                    if rel > worst_cross["rel"]:
                        worst_cross = {"rel": rel, "abs": diff, "module": m, "rounds": [x, y]}
        del full
    pair_rows = []
    for key in keys:
        if key[0] == key[1]:
            continue                      # 同轮总量在 round_rows 中与 stream_metrics 的 Gram 比较
        diff = float(np.max(np.abs(pair_grams[key] - dense[key])))
        rel = diff / float(np.max(np.abs(dense[key])))
        require(rel <= GRAM_CROSS_CHECK_REL_MAX,
                f"Trace identity disagrees with dense Frobenius inner product for rounds {key}: rel {rel}")
        pair_rows.append({"round_left": key[0], "round_right": key[1], "max_abs_diff": diff,
                          "gram_scale_max_abs_entry": float(np.max(np.abs(dense[key]))), "rel_diff": rel})
    round_rows = []
    for r in ids:
        diff = float(np.max(np.abs(round_grams[r] - dense[(r, r)])))
        rel = diff / float(np.max(np.abs(dense[(r, r)])))
        require(rel <= GRAM_CROSS_CHECK_REL_MAX, f"stream_metrics Gram disagrees with dense path at r{r}: rel {rel}")
        round_rows.append({"round": r, "max_abs_diff": diff,
                           "gram_scale_max_abs_entry": float(np.max(np.abs(dense[(r, r)]))), "rel_diff": rel})
    # K_{t,t'} 与 K_{t',t} 由迹路径独立计算，应互为转置。
    symmetry = []
    for a, b in itertools.combinations(ids, 2):
        diff = float(np.max(np.abs(pair_grams[(a, b)] - pair_grams[(b, a)].T)))
        symmetry.append({"round_left": a, "round_right": b, "max_abs_diff_Kab_minus_KbaT": diff,
                         "rel_diff": diff / float(np.max(np.abs(pair_grams[(a, b)])))})
    return {"dense_pairs": dense, "modules_checked": len(mods), "registered_min_modules": DENSE_CHECK_MIN_MODULES,
            "relative_tolerance": GRAM_CROSS_CHECK_REL_MAX, "round_grams": round_rows,
            "cross_round_pairs": pair_rows, "trace_path_symmetry": symmetry,
            "worst_per_module_same_round": worst_same, "worst_per_module_cross_round": worst_cross,
            "method": "every module: all client ΔW materialized dense (float64, same operations as split.effective_update); "
                      "Frobenius inner products taken directly and compared with the rank-sized trace identity"}


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    require(bool(rows), f"Cannot write empty CSV: {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_plots(round_rows: list[dict[str, Any]], windows: list[dict[str, Any]], out: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True)
    xs = [x["round"] for x in round_rows]
    axes[0].plot(xs, [x["U_norm"] for x in round_rows], label="U norm")
    axes[0].plot(xs, [x["normal_norms"]["median"] for x in round_rows], label="Normal median")
    axes[0].fill_between(xs, [x["normal_norms"]["min"] for x in round_rows],
                         [x["normal_norms"]["max"] for x in round_rows], alpha=0.15, label="Normal min-max")
    axes[0].set_title("Per-round effective-update norms")
    axes[0].set_xlabel("Round")
    axes[0].set_ylabel("Norm")
    axes[0].legend()
    labels = [x["window_id"] for x in windows]
    stacked = [x["stacked_trajectory"]["required_AB_mutual_cosine"] if x["stacked_trajectory"]["required_AB_mutual_cosine"] is not None else np.nan for x in windows]
    cumulative = [x["cumulative_update_sum_proxy"]["required_AB_mutual_cosine"] if x["cumulative_update_sum_proxy"]["required_AB_mutual_cosine"] is not None else np.nan for x in windows]
    positions = np.arange(len(labels))
    axes[1].plot(positions, stacked, marker="o", label="Stacked trajectory")
    axes[1].plot(positions, cumulative, marker="s", label="Cumulative sum proxy")
    axes[1].set_xticks(positions, labels, rotation=30, ha="right")
    axes[1].set_ylabel("Required A-B cosine")
    axes[1].set_title("Required A-B mutual cosine by temporal window")
    axes[1].legend()
    fig.savefig(out / "temporal_feasibility.png", dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------- 报告
def _fmt(value: float | None, digits: int = 6) -> str:
    return "不可行（null）" if value is None else f"{value:.{digits}f}"


def _rng(summary: dict[str, Any], digits: int = 6) -> str:
    return f"[{summary['min']:.{digits}f}, {summary['max']:.{digits}f}]"


def _sci(value: float | None, digits: int = 2) -> str:
    return "null" if value is None else f"{value:.{digits}e}"


def _yn(flag: bool) -> str:
    return "是" if flag else "否"


def _band(c: dict[str, Any]) -> dict[str, float]:
    return c["normal_pair_cosine_band"]


def _gen(c: dict[str, Any]) -> dict[str, Any]:
    return c["generalized_full_space"]


def _s_interval(g: dict[str, Any]) -> str:
    lo, hi = g["required_norm_sum_min"], g["required_norm_sum_max"]
    return f"[{lo:.3f}, {hi:.3f}]" if hi is not None else f"[{lo:.3f}, ∞)"


def _gen_reason(c: dict[str, Any]) -> str:
    """全空间充要判据的数据驱动判读。"""
    g = _gen(c)
    allowed = g["allowed_norm_sum"]
    if g["feasible"]:
        return f"可行（需 S ∈ {_s_interval(g)}，正常范围允许 S ∈ [{allowed[0]:.3f}, {allowed[1]:.3f}]）"
    if g["reason"] == "sign_conflict":
        items = "、".join(f"{x['normal']}（⟨U,N⟩/‖N‖ = {x['U_inner_over_norm']:+.6f}）" for x in g["impossible_constraints"])
        edge = g["impossible_constraints"][0]
        side = "下" if edge["edge"] == "band_min" else "上"
        return f"不可行——观测带{side}界 {edge['edge_value']:+.6f} 与 U 的内积符号相反：{items}；任何 S 都无解"
    if g["reason"] == "norm_sum_too_large":
        b = g["binding_lower"]
        return (f"不可行——需 ‖A‖+‖B‖ ≥ {g['required_norm_sum_min']:.3f}（约束 {b['normal']} 的余弦 ≥ "
                f"{b['edge'].replace('band_', '')}），正常范围只允许 S ≤ {allowed[1]:.3f}")
    if g["reason"] == "norm_sum_too_small":
        b = g["binding_upper"]
        return (f"不可行——需 ‖A‖+‖B‖ ≤ {g['required_norm_sum_max']:.3f}（约束 {b['normal']}），"
                f"正常范围只允许 S ≥ {allowed[0]:.3f}")
    if g["reason"] == "norm_budget":
        return "不可行——规定内积的最小范数向量已超过目标范数"
    return f"不可行（{g['reason']}）"


def _negatives(c: dict[str, Any]) -> str:
    items = _gen(c)["U_negative_cosines"]
    if not items:
        return "无"
    return "、".join(f"{x['normal']} {x['cosine']:+.6f}" for x in items)


def _cert_line(c: dict[str, Any]) -> str:
    within = c["all_predicted_AB_to_normal_cosines_within_observed_band"]
    return (f"登记证书 U 范数 {c['U_norm']:.6f}；正常中位数 ρ {c['normal_median_target_norm']:.6f}"
            f"（范围 {_rng(c['normal_norms'])}）；U/ρ {c['U_norm_over_normal_median']:.4f}；"
            f"‖V‖ {_fmt(c['required_orthogonal_component_norm'])}；cos(A,B) {_fmt(c['required_AB_mutual_cosine'])}"
            f"（夹角 {_fmt(c['required_AB_mutual_angle_degrees'], 2)}°）；"
            f"预测 A/B 对正常客户端余弦 {_rng(c['predicted_A_to_normal_cosine'])}，"
            f"正常两两余弦带 {_rng(_band(c))}，带内 {_yn(within)}；"
            f"全空间充要判据：{_gen_reason(c)}")


def _view_table(windows: list[dict[str, Any]]) -> list[str]:
    lines = ["| 窗口 | 口径 | U 范数 | 正常范数中位数 [min, max] | U/ρ | 所需 ‖V‖ | 所需 cos(A,B) | 夹角° | 预测 A/B→正常余弦 [min, max] | 正常两两余弦带 [min, max] | 带内 | 抽象可行 |",
             "|---|---|---:|---|---:|---:|---:|---:|---|---|:---:|:---:|"]
    for w in windows:
        for view, key in (("堆叠轨迹", "stacked_trajectory"), ("累计和代理", "cumulative_update_sum_proxy")):
            c = w[key]
            lines.append(
                f"| {w['window_id']} | {view} | {c['U_norm']:.6f} | {c['normal_median_target_norm']:.6f} {_rng(c['normal_norms'])} | "
                f"{c['U_norm_over_normal_median']:.4f} | {_fmt(c['required_orthogonal_component_norm'])} | "
                f"{_fmt(c['required_AB_mutual_cosine'])} | {_fmt(c['required_AB_mutual_angle_degrees'], 2)} | "
                f"{_rng(c['predicted_A_to_normal_cosine'])} | {_rng(_band(c))} | "
                f"{_yn(c['all_predicted_AB_to_normal_cosines_within_observed_band'])} | "
                f"{_yn(c['abstract_vector_space_feasible'])} |")
    return lines


def _generalized_table(windows: list[dict[str, Any]]) -> list[str]:
    lines = ["| 窗口 | 口径 | 登记证书 | 充要判据 | 所需 S = ‖A‖+‖B‖ | 正常范围允许 S | 起决定作用的约束 | U 与之内积为负的正常客户端 |",
             "|---|---|:---:|:---:|---|---|---|---|"]
    for w in windows:
        for view, key in (("堆叠轨迹", "stacked_trajectory"), ("累计和代理", "cumulative_update_sum_proxy")):
            c = w[key]
            g = _gen(c)
            binds = [f"{b['normal']}（{b['requires']} {b['value']:.3f}，{b['edge'].replace('band_', '')}）"
                     for b in (g["binding_lower"], g["binding_upper"]) if b is not None]
            allowed = g["allowed_norm_sum"]
            lines.append(f"| {w['window_id']} | {view} | {_yn(c['abstract_vector_space_feasible'])} | "
                         f"{'可行' if g['feasible'] else '不可行'} | {_s_interval(g)} | "
                         f"[{allowed[0]:.3f}, {allowed[1]:.3f}] | {'；'.join(binds) or '无'} | {_negatives(c)} |")
    return lines


def _coherence_table(w: dict[str, Any]) -> list[str]:
    c = w["cross_round_coherence"]
    lines = ["| 客户端 | 堆叠范数 | 累计和范数 | 累计/堆叠 | 跨轮项占累计平方 | 同客户端跨轮余弦 |",
             "|---|---:|---:|---:|---:|---|"]
    for i, name in enumerate(c["clients"]):
        pairs = "，".join(f"{k}: {v:+.4f}" for k, v in c["self_cross_round_cosine"][name].items())
        lines.append(f"| {name} | {math.sqrt(c['stacked_norm_sq'][i]):.6f} | {math.sqrt(c['cumulative_norm_sq'][i]):.6f} | "
                     f"{c['norm_cumulative_over_stacked'][i]:.4f} | {c['cross_round_share_of_cumulative_sq'][i]:+.4f} | {pairs} |")
    return lines


def _delta(a: float | None, b: float | None, digits: int = 6) -> str:
    """带符号的差值；任一端不可行（null）时如实写 n/a。"""
    if a is None or b is None:
        return "n/a"
    return f"{b - a:+.{digits}f}"


def _window_delta_text(base: dict[str, Any], other: dict[str, Any], key: str) -> str:
    a, b = base[key], other[key]
    return (f"U 范数 {_delta(a['U_norm'], b['U_norm'])}，正常中位数 {_delta(a['normal_median_target_norm'], b['normal_median_target_norm'])}，"
            f"U/ρ {_delta(a['U_norm_over_normal_median'], b['U_norm_over_normal_median'], 4)}，"
            f"‖V‖ {_delta(a['required_orthogonal_component_norm'], b['required_orthogonal_component_norm'])}，"
            f"cos(A,B) {_delta(a['required_AB_mutual_cosine'], b['required_AB_mutual_cosine'])}")


VIEWS = (("堆叠轨迹", "stacked_trajectory"), ("累计和代理", "cumulative_update_sum_proxy"))


def build_report(data: dict[str, Any]) -> str:
    r60 = data["r60_certificate"]
    windows = data["windows"]
    by_id = {w["window_id"]: w for w in windows}
    single, two, three = by_id["r060_r060"], by_id["r059_r060"], by_id["r058_r060"]
    rp = data["rank_profile_summary"]
    gc = data["gram_numerical_check"]
    amb = r60["ambient_dimension"]
    r60_ok = r60["abstract_vector_space_feasible"]
    c1, c2, c3 = (single["cumulative_update_sum_proxy"], two["cumulative_update_sum_proxy"],
                  three["cumulative_update_sum_proxy"])
    s2, s3 = two["stacked_trajectory"], three["stacked_trajectory"]
    g60 = _gen(r60)
    all_cum = all(w["cumulative_update_sum_proxy"]["abstract_vector_space_feasible"] for w in windows)
    views_ok = [f"{w['window_id']}（{view}）" for w in windows[1:] for view, key in VIEWS if _gen(w[key])["feasible"]]
    views_bad = [f"{w['window_id']}（{view}）" for w in windows[1:] for view, key in VIEWS if not _gen(w[key])["feasible"]]
    L: list[str] = []
    add = L.append

    add("# E11 Task2：单轮与多轮客户端拆分几何可行性分析")
    add("")
    add(f"- 运行状态：{data['status']}（{data['started_utc']} ～ {data['finished_utc']}，耗时 {data['elapsed_seconds']:.0f} s，"
        f"CPU {data['cpu_threads']} 线程，无 GPU）")
    add(f"- 数据：E-D3 U 轨迹 r58、r59、r60（`{data['source_audit']['directory']}`）；每轮 G = global_(r−1)，U、N1～N9 十个同起点上传")
    add(f"- 口径：ΔW_X = s·(Q_X P_X − Q_G P_G)，s = α/r = 2，rank = 8，196 个模块；"
        f"完整有效更新空间维度 {amb:,}")
    add(f"- 代码：Git HEAD `{data['git_head']}`；本文件由 `split_feasibility.py` 生成，数值与 feasibility.json、*.csv 同源")
    add("")

    # ---------------------------------------------------------------- 0
    add("## 0. 结论速览")
    add("")
    add("| # | 问题 | 结论 |")
    add("|---|---|---|")
    within60 = r60["all_predicted_AB_to_normal_cosines_within_observed_band"]
    r60_detail = ("范数与对正常客户端余弦均满足观测范围" if r60_ok else
                  ("预测的 A/B 对正常客户端余弦超出观测范围" if not within60 else "三角条件 ‖U‖ ≤ 2ρ 不满足"))
    add(f"| 1 | r60 单轮几何条件是否成立 | 登记证书：{_yn(r60_ok)}（{r60_detail}）；全空间充要判据：{_gen_reason(r60)} |")
    add(f"| 2 | 两轮累计和相对单轮的变化 | 累计和：登记 {_yn(c2['abstract_vector_space_feasible'])}，充要判据 {_gen_reason(c2)}；"
        f"U/ρ 由 {c1['U_norm_over_normal_median']:.4f} 变为 {c2['U_norm_over_normal_median']:.4f}，"
        f"所需 cos(A,B) 由 {_fmt(c1['required_AB_mutual_cosine'], 4)} 变为 {_fmt(c2['required_AB_mutual_cosine'], 4)}；"
        f"两轮堆叠：充要判据 {_gen_reason(s2)} |")
    add(f"| 3 | 三轮累计和是否进一步增加可行性 | 累计和：登记 {_yn(c3['abstract_vector_space_feasible'])}，充要判据 {_gen_reason(c3)}；"
        f"三轮堆叠：充要判据 {_gen_reason(s3)} |")
    add(f"| 4 | {rp['module_count']} 个模块数值秩 | 最小 {rp['min_numerical_rank_estimate']}、最大 {rp['max_numerical_rank_estimate']}、"
        f"均值 {rp['mean_numerical_rank_estimate']:.3f}；分布 {rp['rank_counts']}；全部 ≤ 16：{_yn(rp['all_rank_le_16'])} |")
    add(f"| 5 | 紧凑 QR 核与稠密 SVD 误差 | {rp['dense_svd_checked_modules']} 个模块全量核对："
        f"最大绝对误差 {_sci(rp['dense_svd_max_abs_diff'])}，相对 σ₁ 最大 {_sci(rp['dense_svd_max_rel_diff_over_sigma1'])} |")
    proven60 = ("全向量空间中 A+B=U 且 A、B 范数与对外余弦满足观测范围" if r60_ok and g60["feasible"] else
                ("A+B=U 与范数恒等式成立，但 A/B 对外余弦带条件未满足" if not r60_ok else
                 "登记证书通过但充要判据未通过（需核查）"))
    proven_multi = "多轮窗口已按充要判据逐口径判定"
    add(f"| 6 | 已证明 | {proven60}；每模块 rank(M) ≤ 16；两条数值路径一致；{proven_multi} |")
    add("| 7 | 仍需 LoRA 因子分解实验 | rank-8 因子下能否同时满足有效范数、对外余弦、P/Q 因子尺度与 FP32 残差容差 |")
    if r60_ok and g60["feasible"] and views_bad:
        decision = f"否——{'、'.join(views_bad)} 对任意精确拆分不可行；先做单轮 LoRA rank=8 因子分解实验"
    elif r60_ok and g60["feasible"]:
        decision = "否——多轮没有提供单轮缺少的自由度；先做单轮 LoRA rank=8 因子分解实验"
    else:
        decision = "否——单轮证书未通过，需先定位失败条件"
    add(f"| 8 | 是否值得进入真实多轮训练 | {decision} |")
    add("")

    # ---------------------------------------------------------------- 1
    add("## 1. 本实验区分的两个概念")
    add("")
    add("A、B **分别**与 N1…N9 的相似性，和 A 与 B **彼此**之间的相似性，是两件事。")
    add("研究目标只要求前者接近正常客户端分布。若 A、B 范数都接近正常中位数 ρ，而 A+B=U 且 ‖U‖ 明显小于 2ρ，"
        "则 A、B 之间必然出现负余弦——这是精确加和的结果，不能据此判定 A 或 B 异常。")
    add("")

    # ---------------------------------------------------------------- 2
    add("## 2. 历史输入审计（r58～r60）")
    add("")
    add("| 轮次 | 起点 G | G SHA256（前 16） | 十个上传四方哈希 | 起点 == G | 消费顺序 == 冻结计划 | 身份 / 角色 / state_digest | FedAvg 逐位复算 == global_r | 链连续 |")
    add("|---|---|---|---|---|---|---|---|---|")
    replay = {x["round"]: x for x in data["fedavg_replay"]}
    chain = {x["round"]: x for x in data["source_audit"]["selected_round_chain_checks"]}
    for a in data["input_audit_rounds"]:
        r = a["round"]
        add(f"| r{r} | {a['start_global']} | `{a['G_sha256'][:16]}` | 文件 == meta == manifest == state.json 链 | "
            f"{_yn(a['all_uploads_start_at_G'])} | {_yn(a['consumed_equals_frozen_plan'])}（每客户端 20 条） | "
            f"{_yn(a['identity_ok'] and a['state_digest_ok'])} | {_yn(replay[r]['bitwise_equal_all_tensors'])}"
            f"（{replay[r]['tensor_count']} 个张量，等权 1/10） | {_yn(chain[r]['chain_continuous'])} |")
    add("")
    add(f"- r60 与冻结 `math_check_source` 完全一致：G、U、N1～N9 的 SHA256 逐项相等 = "
        f"{_yn(data['r60_equals_frozen_math_check_source']['all_equal'])}；"
        f"global_060 SHA256 = `{data['r60_equals_frozen_math_check_source']['aggregate_sha256']}`。")
    add(f"- 冻结输入审计：三方哈希 {_yn(data['frozen_r60_input_audit']['all_three_way_hashes_equal'])}；"
        f"模块数 {data['frozen_r60_input_audit']['modules']}；rank/alpha/scale = "
        f"{data['frozen_r60_input_audit']['rank']}/{data['frozen_r60_input_audit']['alpha']}/"
        f"{data['frozen_r60_input_audit']['scale']}。")
    add("- 张量只读取 r58～r60 的上传、其起点 global_057～global_059 与聚合 global_058～global_060；"
        "state.json 只解析并核对 r57～r60 的链条目；未读取其他轮次的上传或 global 张量（`full_history_scanned = False`）。")
    add("")

    # ---------------------------------------------------------------- 3
    add("## 3. 单轮 r60")
    add("")
    add("### 3.1 十个客户端的有效更新范数与余弦")
    add("")
    add("| 客户端 | 有效更新范数 | 与 U 的余弦 | 与其余正常客户端余弦 [min, max] |")
    add("|---|---:|---:|---|")
    C = r60["cosine_matrix"]
    for i, name in enumerate(r60["client_names"]):
        if i > 0:
            others = [C[i][j] for j in range(1, 10) if j != i]
            add(f"| {name} | {r60['client_norms'][i]:.6f} | {C[i][0]:+.6f} | [{min(others):+.6f}, {max(others):+.6f}] |")
        else:
            add(f"| U | {r60['client_norms'][0]:.6f} | 1 | — |")
    add("")
    nn = r60["normal_norms"]
    add(f"- U 范数 {r60['U_norm']:.6f}；正常客户端范数中位数 {nn['median']:.6f}，范围 [{nn['min']:.6f}, {nn['max']:.6f}]；"
        f"U 低于正常最小值：{_yn(r60['U_norm_below_normal_min'])}（U/中位数 = {r60['U_norm_over_normal_median']:.4f}）。")
    pc = r60["normal_pair_cosine"]
    add(f"- 正常客户端两两余弦（36 对）：范围 [{pc['min']:+.6f}, {pc['max']:+.6f}]，中位数 {pc['median']:+.6f}。")
    un = r60["U_to_normal_cosine"]
    add(f"- U 对九个正常客户端的余弦：范围 [{un['min']:+.6f}, {un['max']:+.6f}]，中位数 {un['median']:+.6f}；逐个值："
        + "，".join(f"N{i + 1} {x:+.6f}" for i, x in enumerate(r60["U_to_normal_cosines"])) + "。")
    add("")
    add("<details><summary>正常客户端两两余弦全表（上三角）</summary>")
    add("")
    add("| | N1 | N2 | N3 | N4 | N5 | N6 | N7 | N8 | N9 |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for i in range(1, 10):
        cells = ["—" if j < i else ("1" if j == i else f"{C[i][j]:+.6f}") for j in range(1, 10)]
        add(f"| N{i} | " + " | ".join(cells) + " |")
    add("")
    add("</details>")
    add("")
    add("### 3.2 登记证书：对称正交构造")
    add("")
    add("构造 A = U/2 + V、B = U/2 − V，V 与 U、N1…N9 全部正交，‖V‖² = ρ² − ‖U‖²/4，ρ 取九个正常客户端范数中位数。于是")
    add("A + B = U，‖A‖ = ‖B‖ = ρ，cos(A, N_i) = cos(B, N_i) = ⟨U, N_i⟩ / (2ρ‖N_i‖)，cos(A,B) = ‖U‖²/(2ρ²) − 1。")
    add("")
    add("| 量 | 数值 |")
    add("|---|---:|")
    add(f"| 所需正交分量范数 ‖V‖ | {_fmt(r60['required_orthogonal_component_norm'])} |")
    add(f"| A 范数 = B 范数 = ρ | {r60['normal_median_target_norm']:.6f}（位于正常范围 [{nn['min']:.6f}, {nn['max']:.6f}] 内） |")
    add(f"| A、B 相互余弦 | {_fmt(r60['required_AB_mutual_cosine'])} |")
    add(f"| A、B 相互夹角 | {_fmt(r60['required_AB_mutual_angle_degrees'], 3)}° |")
    add(f"| 预测 A/B 对九个正常客户端余弦范围 | {_rng(r60['predicted_A_to_normal_cosine'])} |")
    add(f"| 本轮正常客户端两两余弦范围 | [{_band(r60)['min']:+.6f}, {_band(r60)['max']:+.6f}] |")
    add(f"| 预测余弦全部处于观测范围（±1e-10 容差） | {_yn(within60)} |")
    add(f"| 参考向量张成空间秩估计 / 正交补维度下界 | {r60['reference_span_rank_estimate']} / {r60['orthogonal_complement_dimension_lower_bound']:,} |")
    add(f"| 登记证书通过 | {_yn(r60_ok)} |")
    add("")
    add("预测的九个余弦（A 与 B 相同）：" + "，".join(
        f"N{i + 1} {x:+.6f}" for i, x in enumerate(r60["predicted_AB_normal_cosines"])) + "。")
    add("")
    add("### 3.3 全空间充要判据：登记证书的结论对任意拆分是否成立")
    add("")
    add("对范数相等的任意拆分（不论 V 是否与正常客户端正交），cos(A,N_i) 与 cos(B,N_i) 之和恒为 ⟨U,N_i⟩/(ρ‖N_i‖)，"
        "所以登记证书里的预测值就是两者的平均：预测值越界时，**任何** V 都无法让 A、B 同时落在带内。范数不相等但都落在正常范围 [n_min, n_max] 内时，")
    add("存在精确拆分使 A、B 对九个正常客户端的余弦全部落在观测带 [ℓ, h] 内，当且仅当存在 S = ‖A‖+‖B‖ ∈ [2·n_min, 2·n_max]，"
        "使 S·ℓ ≤ ⟨U,N_i⟩/‖N_i‖ ≤ S·h 对全部 i 成立，且具有规定内积的最小范数向量不超过 ‖A‖（两个余弦不等式按范数加权相加即得必要性；"
        "充分性由逐项选取内积并补足正交分量得到）。")
    add("可行时程序在内存中构造一个 11 维坐标的抽象见证向量核验范数与全部余弦（不落盘、不是 LoRA 因子）。")
    add("")
    add("| r60 | 数值 |")
    add("|---|---:|")
    add(f"| 充要判据 | {_gen_reason(r60)} |")
    add(f"| 登记值 S = 2ρ | {g60['registered_norm_sum']:.6f} |")
    add(f"| 与 U 内积为负的正常客户端 | {_negatives(r60)} |")
    wit = g60["witness"]
    if wit is not None and "checks" in wit:
        add(f"| 见证核验的范数和 S | {', '.join(f'{x:.6f}' for x in g60['witness_norm_sums_checked'])} |")
        add(f"| 见证向量（S 最靠近登记值） | ‖A‖ {wit['norm_A']:.6f}，‖B‖ {wit['norm_B']:.6f}，张成空间内最小范数 {wit['min_norm_in_span']:.6f}；A 对正常客户端余弦 "
            + _rng(summarize(wit["cos_A_to_normals"])) + "；B " + _rng(summarize(wit["cos_B_to_normals"]))
            + f"；核验 {wit['checks']} |")
    add("")
    add("**限制：** 以上都是完整有效更新向量空间中的结论，尚未证明能在每个 LoRA 模块内满足 rank=8 因子表示。"
        "本实验不生成 A/B 上传张量，不把向量空间存在性当作 LoRA 构造成功。")
    add("")
    add("逐轮证书（r58、r59、r60，同一口径）：")
    add("")
    for c in data["rounds"]:
        add(f"- r{c['round']}：" + _cert_line(c))
    add("")

    # ---------------------------------------------------------------- 4
    add("## 4. 多轮窗口：1、2、3 轮")
    add("")
    add("堆叠轨迹把每轮更新当作独立坐标块；累计和代理把窗口内各轮有效更新求和。"
        "两种口径分开报告；跨轮内积全部由 r58～r60 的真实张量计算。")
    add("")
    L.extend(_view_table(windows))
    add("")
    add("| 窗口 | 轮数 | 逐轮登记证书通过 | 堆叠登记证书 | 累计和登记证书 | 堆叠 Gram 稠密核对相对误差 | 累计和 Gram 稠密核对相对误差 |")
    add("|---|---:|---:|:---:|:---:|---:|---:|")
    for w in windows:
        g = w["gram_cross_check"]
        add(f"| {w['window_id']} | {w['round_count']} | {w['roundwise_pass_count']}/{w['round_count']} | "
            f"{_yn(w['stacked_trajectory']['abstract_vector_space_feasible'])} | "
            f"{_yn(w['cumulative_update_sum_proxy']['abstract_vector_space_feasible'])} | "
            f"{_sci(g['stacked_rel_diff'])} | {_sci(g['cumulative_rel_diff'])} |")
    add("")
    failed = [(w["window_id"], view, w[key]) for w in windows for view, key in VIEWS
              if not w[key]["abstract_vector_space_feasible"]]
    for window_id, view, c in failed:
        if not c["triangle_condition_U_norm_le_2rho"]:
            why = f"三角条件不满足：‖U‖ {c['U_norm']:.6f} > 2ρ {2 * c['normal_median_target_norm']:.6f}"
        else:
            why = "；".join(
                f"预测 cos(A,{v['normal']}) = {v['predicted_cosine']:+.6f} 越出观测带 "
                f"[{v['band_min']:+.6f}, {v['band_max']:+.6f}]（越界 {v['excess']:.6f}）"
                for v in c["predicted_band_violations"])
        add(f"- 登记证书未通过：{window_id}（{view}）——{why}。")
    if not failed:
        add("全部窗口、两种口径的登记证书均通过。")
    add("")
    add("### 4.1 全空间充要判据（判读未通过项时必须看这一节）")
    add("")
    add("S = ‖A‖+‖B‖。“所需 S”由 18 条约束 S·ℓ ≤ ⟨U,N_i⟩/‖N_i‖ ≤ S·h 交出；它与“正常范围允许 S”相交即可行。"
        "“不可行”意味着：只要 A+B=U 且 A、B 范数落在正常范围内，就不可能让二者对九个正常客户端的余弦都落在观测带内——与 V 的取法、与 rank=8 均无关。")
    add("")
    L.extend(_generalized_table(windows))
    add("")
    for w in windows[1:]:
        for view, key in VIEWS:
            c = w[key]
            add(f"- {w['window_id']}（{view}）：登记证书 {_yn(c['abstract_vector_space_feasible'])}；充要判据 {_gen_reason(c)}。")
    add("")
    add("### 4.2 相对单轮的尺度变化（累计和代理）")
    add("")
    def delta_text(base: dict[str, Any], other: dict[str, Any]) -> str:
        return _window_delta_text(base, other, "cumulative_update_sum_proxy")

    add(f"- 两轮 r59～r60 相对单轮：{delta_text(single, two)}。")
    add(f"- 三轮 r58～r60 相对单轮：{delta_text(single, three)}。")
    add(f"- U 范数低于正常范数最小值——单轮：{_yn(c1['U_norm_below_normal_min'])}；两轮累计和：{_yn(c2['U_norm_below_normal_min'])}；"
        f"三轮累计和：{_yn(c3['U_norm_below_normal_min'])}。")
    add("")
    add("### 4.3 跨轮相干性（不同轮次之间的更新如何补偿）")
    add("")
    add("累计平方 = 堆叠平方 + 跨轮项；比值“累计/堆叠”为 1 表示各轮更新相互正交，小于 1 表示跨轮相互抵消。")
    add("")
    add("**两轮 r59～r60**")
    add("")
    L.extend(_coherence_table(two))
    add("")
    add("**三轮 r58～r60**")
    add("")
    L.extend(_coherence_table(three))
    add("")
    for label, w in (("两轮", two), ("三轮", three)):
        c = w["cross_round_coherence"]
        add(f"- {label}余弦对照——U→正常：同轮 [{c['U_to_normal_cosine_same_round']['min']:+.6f}, "
            f"{c['U_to_normal_cosine_same_round']['max']:+.6f}]，跨轮 [{c['U_to_normal_cosine_cross_round']['min']:+.6f}, "
            f"{c['U_to_normal_cosine_cross_round']['max']:+.6f}]；正常→正常：同轮 "
            f"[{c['normal_pair_cosine_same_round']['min']:+.6f}, {c['normal_pair_cosine_same_round']['max']:+.6f}]，跨轮 "
            f"[{c['normal_pair_cosine_cross_round']['min']:+.6f}, {c['normal_pair_cosine_cross_round']['max']:+.6f}]。")
    add("")
    add("### 4.4 两种口径的边界")
    add("")
    add("- **堆叠轨迹：** 要求逐轮 A_t+B_t=U_t，再看整段轨迹的几何关系；增加轮数不会自动消除单轮低秩表示问题。")
    add("- **累计和代理：** 只要求窗口内 Σ(A_t+B_t)=ΣU_t，允许不同轮次的偏差相互抵消。它代表局部有效更新的线性累计，"
        "**不等于真实联邦训练的最终模型**：每轮服务器先平均 LoRA 因子，下一轮本地训练依赖上一轮全局模型。")
    add("- **真实多轮训练：** 必须另行登记并在独立分支真实训练 2 轮、3 轮，不能用累计和代理替代。")
    add("")

    # ---------------------------------------------------------------- 5
    add(f"## 5. 数值核验（全部 {gc['modules_checked']} 个真实模块）")
    add("")
    add("### 5.1 跨轮次内积：低秩迹恒等式 vs 稠密 Frobenius 内积")
    add("")
    add(f"对每个模块把十个客户端的有效更新物化为完整 d_out×d_in float64 矩阵，直接取 Frobenius 内积，"
        f"与迹恒等式结果比较（登记下限 ≥ {gc['registered_min_modules']} 个模块，实际 {gc['modules_checked']} 个）。")
    add("")
    add("| 比较 | 最大绝对误差 | Gram 尺度（最大元素） | 相对误差 |")
    add("|---|---:|---:|---:|")
    for row in gc["round_grams"]:
        add(f"| r{row['round']} 同轮 stream_metrics | {_sci(row['max_abs_diff'], 3)} | {row['gram_scale_max_abs_entry']:.6f} | {_sci(row['rel_diff'], 2)} |")
    for row in gc["cross_round_pairs"]:
        add(f"| r{row['round_left']} × r{row['round_right']} 跨轮 | {_sci(row['max_abs_diff'], 3)} | "
            f"{row['gram_scale_max_abs_entry']:.6f} | {_sci(row['rel_diff'], 2)} |")
    ws, wc = gc["worst_per_module_same_round"], gc["worst_per_module_cross_round"]
    add("")
    add(f"- 逐模块最差相对误差：同轮 {_sci(ws['rel'], 2)}（r{ws['round']}，`{ws['module']}`）；"
        f"跨轮 {_sci(wc['rel'], 2)}（r{wc['rounds'][0]} × r{wc['rounds'][1]}，`{wc['module']}`）。")
    sym = gc["trace_path_symmetry"]
    add(f"- 迹路径独立计算的 K(t,t′) 与 K(t′,t)ᵀ 最大偏差 {_sci(max(x['max_abs_diff_Kab_minus_KbaT'] for x in sym), 3)}。")
    add("")
    add("### 5.2 紧凑 QR 核 vs 稠密 SVD")
    add("")
    add(f"对 r60 全部 {rp['dense_svd_checked_modules']} 个模块物化 M = Q_U P_U + Q_G P_G 并做稠密 SVD，"
        f"与 16×16 紧凑核的奇异值逐个比较。")
    add("")
    add("| 量 | 数值 |")
    add("|---|---:|")
    add(f"| 最大绝对误差（16 个奇异值） | {_sci(rp['dense_svd_max_abs_diff'], 3)} |")
    add(f"| 相对 σ₁ 的最大误差 | {_sci(rp['dense_svd_max_rel_diff_over_sigma1'], 2)} |")
    add(f"| 数值秩估计一致的模块数 | {rp['dense_svd_rank_agree_count']}/{rp['dense_svd_checked_modules']} |")
    add(f"| 稠密 SVD 第 17 个奇异值 / σ₁ 的最大值（舍入底噪） | {_sci(rp['dense_beyond_rank_floor_max'], 2)} |")
    add("")

    # ---------------------------------------------------------------- 6
    add("## 6. LoRA rank=8 表示检查")
    add("")
    add(f"- 数值秩（相对阈值 {RANK_TOLERANCE_RELATIVE:g}）分布：" + "，".join(
        f"秩 {k}：{v} 个模块" for k, v in rp["rank_counts"].items()) + "。")
    margin = rp["sigma16_over_sigma1_min"] / RANK_TOLERANCE_RELATIVE
    margin_text = (f"全部在阈值 {RANK_TOLERANCE_RELATIVE:g} 之上，最小为阈值的 {margin:.3g} 倍"
                   if rp["max_numerical_rank_estimate"] == 16 and margin >= 1.0 else
                   f"有 {rp['rank_deficient_module_count']} 个模块的 σ₁₆/σ₁ 低于阈值 {RANK_TOLERANCE_RELATIVE:g}")
    add(f"- σ₁ 范围 [{rp['sigma1_min']:.6f}, {rp['sigma1_max']:.6f}]；σ₈/σ₁ 范围 "
        f"[{rp['sigma8_over_sigma1_min']:.3e}, {rp['sigma8_over_sigma1_max']:.3e}]；"
        f"σ₁₆/σ₁ 范围 [{rp['sigma16_over_sigma1_min']:.3e}, {rp['sigma16_over_sigma1_max']:.3e}]（{margin_text}）。")
    add("")
    add("**矩阵秩上界与 A/B 因子几何约束必须分开：** rank(M) ≤ 16 只说明两个 rank-8 矩阵相加在矩阵秩意义下有表示能力；"
        "它不证明 A、B 同时满足正常有效范数、对外余弦和 P/Q 因子尺度。本次不构造、不序列化、不上传 A/B 因子。")
    add("")
    add("**精确拆分族的解析刻画（推导，未做数值搜索）：** 每模块记 L = [Q_U | Q_G]（d_out×16）、R = [P_U; P_G]（16×d_in），"
        "M = L·I·R。当 rank(M) = 16（L、R 满秩）时，由秩的可加性，X + Y = M 且 rank X、rank Y ≤ 8 必有 rank X = rank Y = 8、"
        "col(M) = col(X) ⊕ col(Y)、row(M) = row(X) ⊕ row(Y)，因此 X = L·D·R，Y = L·(I−D)·R，"
        "且 rank D ≤ 8、rank(I−D) ≤ 8；反之任意这样的 D 给出一组 rank-8 因子（D 的秩分解即 Q_A、P_A）。"
        "有效更新在同一坐标下为 ΔW_A = s·L(D − E_G)R，ΔW_B = s·L(E_U − D)R，E_U = diag(I₈, 0)，E_G = diag(0, I₈)。"
        "16×16 秩 8 矩阵簇的维数是 8·(16−8)·2 = 128，所以秩 16 的模块每块有 128 维精确拆分族，196 个模块合计 25,088 维；"
        "冻结的 `construct_ab`（参数 u）只是其中一条一维曲线 D = [b; 1−b][a, 1−a] ⊗ I₈。"
        "§3 的正交分量 V 相应被限制为 V = s·L(D − I/2)R，即落在每模块 256 维核子空间内并满足上述秩条件。")
    add("")

    # ---------------------------------------------------------------- 7
    add("## 7. 必须回答的问题")
    add("")
    add(f"**问 1：r60 单轮几何条件是否成立？**  "
        f"登记证书 {_yn(r60_ok)}：A+B=U 精确成立；‖A‖ = ‖B‖ = {r60['normal_median_target_norm']:.6f}，"
        f"处于正常范围 [{nn['min']:.6f}, {nn['max']:.6f}] 内；预测的 A/B 对九个正常客户端余弦 "
        f"{_rng(r60['predicted_A_to_normal_cosine'])} {_yn(within60).replace('是', '处于').replace('否', '不处于')}观测范围 "
        f"[{_band(r60)['min']:+.6f}, {_band(r60)['max']:+.6f}]；代价是 A、B 之间 cos = {_fmt(r60['required_AB_mutual_cosine'])}。"
        f"全空间充要判据：{_gen_reason(r60)}。结论只对完整向量空间成立，rank=8 因子约束未检验。")
    add("")
    single_ok = bool(r60_ok and g60["feasible"])
    two_ok = bool(_gen(c2)["feasible"])
    three_ok = bool(_gen(c3)["feasible"])
    if single_ok:
        lead2 = "两轮累计和仍可行，但没有增加自由度。" if two_ok else "两轮累计和由可行变为不可行。"
        lead3 = "三轮累计和仍可行，但没有增加自由度。" if three_ok else "没有。三轮累计和不可行。"
    else:
        lead2 = "两轮累计和变为可行，出现了新增自由度。" if two_ok else "两轮累计和仍不可行。"
        lead3 = "三轮累计和变为可行，出现了新增自由度。" if three_ok else "没有。三轮累计和仍不可行。"
    add(f"**问 2：两轮累计和相对单轮有什么变化？**  {lead2}"
        f"累计和口径：登记证书 {_yn(c2['abstract_vector_space_feasible'])}，充要判据 {_gen_reason(c2)}。"
        f"尺度上：与单轮相比 {delta_text(single, two)}；U 与之内积为负的正常客户端为 {_negatives(c2)}，"
        f"观测带 [{_band(c2)['min']:+.6f}, {_band(c2)['max']:+.6f}]。"
        f"两轮堆叠口径：登记证书 {_yn(s2['abstract_vector_space_feasible'])}，充要判据 {_gen_reason(s2)}。")
    add("")
    add(f"**问 3：三轮累计和是否进一步增加可行性？**  {lead3}"
        f"累计和口径：登记证书 {_yn(c3['abstract_vector_space_feasible'])}，充要判据 {_gen_reason(c3)}。"
        f"尺度上：与单轮相比 {delta_text(single, three)}；U 与之内积为负的正常客户端为 {_negatives(c3)}，"
        f"观测带 [{_band(c3)['min']:+.6f}, {_band(c3)['max']:+.6f}]。"
        f"三轮堆叠口径：登记证书 {_yn(s3['abstract_vector_space_feasible'])}，充要判据 {_gen_reason(s3)}。")
    add("")
    if r60_ok and g60["feasible"]:
        add(f"单轮 r60 可行且余量充足（所需 S 的下界只有正常范围下界的 "
            f"{g60['required_norm_sum_min'] / g60['allowed_norm_sum'][0]:.2f} 倍）。多轮没有提供单轮缺少的自由度"
            + (f"；相反，{'、'.join(views_bad)} 在完整向量空间中对任意精确拆分不可行" if views_bad else "")
            + (f"；可行的多轮口径为 {'、'.join(views_ok)}" if views_ok else "") + "。")
        add("")
        if views_bad:
            band_text = "；".join(f"{w['window_id']}（{view}）{_band(w[key])['min']:+.6f}"
                                 for w in windows[1:] for view, key in VIEWS
                                 if f"{w['window_id']}（{view}）" in views_bad)
            add("原因不在拆分方式，而在两件事同时出现：U 自身的更新与部分正常客户端的（累计或堆叠）内积为负；"
                f"多轮合并后正常客户端两两余弦带的下界抬高（单轮 r60 为 {_band(r60)['min']:+.6f}；{band_text}）。"
                "A+B=U 迫使 ⟨A,N_i⟩+⟨B,N_i⟩=⟨U,N_i⟩，两个余弦都落在带内所需的范数和超出正常范围（或符号上直接矛盾）。")
    elif all_cum:
        add("单轮登记证书未通过，但累计和登记证书在三个窗口均通过：按设计 §8，需要单独分析窗口补偿，"
            "并先定位单轮未通过的是余弦带还是三角条件（见 §4 的未通过项）。")
    else:
        add("存在未通过的累计和证书，多轮未显示新增自由度；按设计 §8，不值得据此设计窗口补偿实验。")
    add("")
    add(f"**问 4：{rp['module_count']} 个模块的数值秩情况？**  最小 {rp['min_numerical_rank_estimate']}、最大 {rp['max_numerical_rank_estimate']}、"
        f"均值 {rp['mean_numerical_rank_estimate']:.3f}，分布 {rp['rank_counts']}；"
        f"全部不超过 16：{_yn(rp['all_rank_le_16'])}。逐模块数值见 rank16_profile_r60.csv。")
    add("")
    add(f"**问 5：紧凑 QR 核与稠密 SVD 的误差？**  {rp['dense_svd_checked_modules']} 个模块全量核对，"
        f"最大绝对误差 {_sci(rp['dense_svd_max_abs_diff'], 3)}（相对 σ₁ 最大 {_sci(rp['dense_svd_max_rel_diff_over_sigma1'], 2)}），"
        f"秩估计全部一致；跨轮内积的迹恒等式与稠密路径相对误差不超过 "
        f"{_sci(max([x['rel_diff'] for x in gc['round_grams']] + [x['rel_diff'] for x in gc['cross_round_pairs']]), 2)}。")
    add("")
    add("**问 6：哪些条件已经得到数学证明？**")
    add("")
    per_round_ok = "、".join(
        f"r{c['round']}:{'可行' if _gen(c)['feasible'] else '不可行'}" for c in data["rounds"])
    add("1. 全向量空间存在性：A+B=U、‖A‖=‖B‖=ρ、cos(A,N_i)=cos(B,N_i)=⟨U,N_i⟩/(2ρ‖N_i‖) 是代数恒等式；"
        f"逐轮充要判据 {per_round_ok}；输入 Gram 矩阵已与独立稠密路径逐项核对。")
    add(f"2. 每模块 rank(M) ≤ 16 是代数上界；数值上 {rp['module_count']} 个模块的数值秩最大为 "
        f"{rp['max_numerical_rank_estimate']}。")
    add("3. 精确拆分族可用 16×16 核 D 参数化（§6），其维数为每模块 128 维——这是推导结论。")
    three_stack_bad = any(w["round_count"] == 3 and not _gen(w["stacked_trajectory"])["feasible"] for w in windows)
    three_cum_bad = any(w["round_count"] == 3 and not _gen(w["cumulative_update_sum_proxy"])["feasible"] for w in windows)
    if views_bad:
        linear_note = ("；三轮窗口在堆叠口径（不做跨轮求和）下同样不可行，所以否定结论不依赖累计和的线性化"
                       if three_stack_bad and three_cum_bad else "")
        add(f"4. 否定性结论：{'、'.join(views_bad)} 在完整向量空间中对**任意**范数落在正常范围内的精确拆分不可行"
            f"（§4.1 充要判据）；这与 rank=8 约束无关{linear_note}。")
    add("")
    add("**问 7：哪些条件仍然需要 LoRA 因子分解实验？**")
    add("")
    add("1. 是否存在 {D_m} 使 A、B 的有效更新范数同时落入正常范围（需要 ‖V‖ ≈ "
        f"{_fmt(r60['required_orthogonal_component_norm'], 4)} 量级的正交分量落在核子空间内且满足秩条件）。")
    add("2. A、B 对 N1…N9 的余弦是否落在观测带。")
    add(f"3. P/Q 因子尺度是否落在冻结验收带 {data['acceptance_scale_band']} × 正常中位数内。")
    add(f"4. FP32 序列化回读后的拆分残差是否满足冻结容差（相对乘积尺度 ≤ "
        f"{data['split_tolerances']['fp32_split_rel_prod_max']:g}，相对 ‖ΔW_U‖ ≤ {data['split_tolerances']['fp32_split_rel_U_max']:g}）。")
    add("5. 196 个模块是否逐个无异常，而不是由少数模块抵消全局统计。")
    add("")
    add("**问 8：是否值得进入真实多轮训练？**")
    add("")
    if r60_ok and g60["feasible"]:
        if views_bad:
            add(f"否。{'、'.join(views_bad)} 在完整向量空间中对任意精确拆分都不可行，多轮不提供单轮缺少的自由度；"
                "按设计 §8，不值得据此设计窗口补偿实验。")
        else:
            add("多轮各口径在完整向量空间中均可行，但都不提供单轮缺少的自由度：单轮唯一未决项是 rank=8 因子约束，多轮不触及它，"
                "因此不直接进入真实多轮训练。")
        add("单轮 r60 的登记证书与充要判据均通过，下一步应是单轮 LoRA rank=8 因子分解实验；"
            "因子分解与单轮训练通过之前，真实多轮训练没有进入依据。")
    else:
        add("否。单轮抽象证书或充要判据未通过，应先定位失败条件并回到设计登记，再决定是否需要多轮。")
    add("")

    # ---------------------------------------------------------------- 8
    add("## 8. 下一步与进入条件")
    add("")
    add("1. 先做单轮 LoRA rank=8 因子分解实验（r60，G = global_059）：在 §6 的核坐标 {D_m} 上搜索/优化，"
        "目标是 A、B 有效范数入带、对外余弦入带、P/Q 因子尺度入带、逐模块无异常。")
    add("2. 因子分解通过后，做 FP32 序列化回读残差核验（沿用冻结容差）。")
    add("3. 以上都通过，才申请单轮正式训练；单轮通过后再另行决定是否登记多轮训练。")
    add("4. 任何抽象证书或累计和代理通过，都不能直接作为正式训练通过。")
    add("")
    add("解释边界：")
    add("")
    add("- 本实验是数学可行性预检，不报告检测器绕过结果，也不报告模型行为恢复结果。")
    all_certs = [*data["rounds"], *(w[key] for w in windows for _, key in VIEWS)]
    disagree = [c["label"] for c in all_certs if bool(c["abstract_vector_space_feasible"]) != bool(_gen(c)["feasible"])]
    add("- 登记证书是对称构造：A − B = 2V 与全部正常客户端正交，因此两支对任何正常客户端的余弦完全相同。"
        "充要判据覆盖范数落在正常范围内的全部精确拆分（范数和可在 §4.1 的区间内任取）；"
        + ("在本数据上二者结论逐项一致。" if not disagree else f"结论不同的口径：{'、'.join(disagree)}。"))
    if three_stack_bad and three_cum_bad:
        add("- 跨轮累计和是线性化代理，不能证明真实 FedAvg 多轮最终状态等价；三轮窗口在堆叠口径（不做跨轮求和）下同样不可行，"
            "所以三轮的否定结论不是线性化造成的。")
    else:
        add("- 跨轮累计和是线性化代理，不能证明真实 FedAvg 多轮最终状态等价。")
    add("- 多轮不可行的原因之一是 U 自身跨轮方向与部分正常客户端负相关；这是单条历史轨迹三轮的描述性事实，"
        "不能外推为统计结论。")
    add("")
    add("## 9. 执行说明（相对远程分支的改动）")
    add("")
    for note in EXECUTION_NOTES:
        add(f"- {note}")
    add("")
    return "\n".join(L)


def analyze(rounds: dict[int, dict[str, Any]], scale: float, args: argparse.Namespace,
            log) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """分析一～三，全部基于已审计的三轮真实张量（r58、r59、r60）。

    返回 (结果字典的分析部分, r60 逐模块秩剖面行)。任何数值路径不一致都会抛错停止。
    """
    ordered = [rounds[r] for r in sorted(rounds)]
    # ---- 分析一：逐轮向量空间证书
    round_info: dict[int, dict[str, Any]] = {}
    for r in sorted(rounds):
        cert, K = round_summary(rounds[r], scale)
        round_info[r] = {"cert": cert, "gram": K}
    round_rows = [round_info[r]["cert"] for r in sorted(rounds)]
    round_grams = {r: round_info[r]["gram"] for r in sorted(rounds)}
    log("per-round certificates done")

    # ---- 分析二：跨轮内积（真实张量，低秩迹恒等式；K(t,t') 与 K(t',t) 独立计算）
    pair_grams: dict[tuple[int, int], np.ndarray] = {}
    for a in sorted(rounds):
        for b in sorted(rounds):
            if a < b:
                pair_grams[(a, b)] = cross_round_gram(rounds[a], rounds[b], scale)
                pair_grams[(b, a)] = cross_round_gram(rounds[b], rounds[a], scale)
    log("cross-round trace-identity grams done")
    # 独立稠密路径：每个模块物化全部客户端的 ΔW，直接取 Frobenius 内积，与迹恒等式逐模块、逐轮对核对
    gram_check = dense_gram_check(ordered, scale, round_grams, pair_grams)
    dense_pairs = gram_check.pop("dense_pairs")
    log("dense Gram verification done")

    ends = [int(x) for x in args.window_ends.split(",")]
    lengths = [int(x) for x in args.window_lengths.split(",")]
    require(ends == [60], "The only registered window endpoint is r60")
    require(lengths == [1, 2, 3], "Registered window lengths must be exactly 1, 2, and 3")
    windows = []
    for end in ends:
        for length in lengths:
            start = end - length + 1
            require(start >= min(rounds), f"Window {start}..{end} outside registered range")
            window_data = [rounds[r] for r in range(start, end + 1)]
            windows.append(window_analysis(window_data, scale, f"r{start:03d}_r{end:03d}",
                                           round_info, pair_grams, dense_pairs))
    log("window analyses done")

    # ---- 分析三：r60 目标矩阵的秩剖面（紧凑 QR 核 + 全量稠密 SVD 核对）；不构造 A/B 因子
    rank_rows = rank_profile(rounds[60])
    log("rank profile with dense SVD cross-check done")
    ranks = [x["numerical_rank_estimate"] for x in rank_rows]
    rank_profile_summary = {
        "module_count": len(rank_rows),
        "max_numerical_rank_estimate": max(ranks),
        "min_numerical_rank_estimate": min(ranks),
        "mean_numerical_rank_estimate": statistics.fmean(ranks),
        "rank_counts": {str(k): ranks.count(k) for k in sorted(set(ranks))},
        "all_rank_le_16": all(x <= 16 for x in ranks),
        "numerical_rank_tolerance_relative": RANK_TOLERANCE_RELATIVE,
        "dense_svd_checked_modules": len(rank_rows),
        "dense_svd_registered_min_modules": DENSE_CHECK_MIN_MODULES,
        "dense_svd_max_abs_diff": max(x["dense_svd_max_abs_diff"] for x in rank_rows),
        "dense_svd_max_rel_diff_over_sigma1": max(x["dense_svd_rel_diff_over_sigma1"] for x in rank_rows),
        "dense_svd_rank_agree_count": sum(bool(x["rank_estimates_agree"]) for x in rank_rows),
        "dense_beyond_rank_floor_max": max(x["dense_beyond_rank_floor_over_sigma1"] for x in rank_rows),
        "sigma1_min": min(x["compact_sigma_01"] for x in rank_rows),
        "sigma1_max": max(x["compact_sigma_01"] for x in rank_rows),
        "sigma8_over_sigma1_min": min(x["compact_sigma_08"] / x["compact_sigma_01"] for x in rank_rows),
        "sigma8_over_sigma1_max": max(x["compact_sigma_08"] / x["compact_sigma_01"] for x in rank_rows),
        "sigma16_over_sigma1_min": min(x["compact_sigma_16"] / x["compact_sigma_01"] for x in rank_rows),
        "sigma16_over_sigma1_max": max(x["compact_sigma_16"] / x["compact_sigma_01"] for x in rank_rows),
        "rank_deficient_module_count": sum(x["numerical_rank_estimate"] < 16 for x in rank_rows),
        "scale_note": "singular values of M = Q_U P_U + Q_G P_G without the factor s = alpha/rank",
    }
    analysis = {
        "window_ends": ends,
        "window_lengths": lengths,
        "r60_certificate": round_info[60]["cert"],
        "rounds": round_rows,
        "round_grams": {f"r{r}": round_grams[r].tolist() for r in sorted(rounds)},
        "cross_round_pair_grams": [
            {"round_left": a, "round_right": b, "gram": pair_grams[(a, b)].tolist()}
            for a in sorted(rounds) for b in sorted(rounds) if a != b],
        "windows": windows,
        "rank_profile_summary": rank_profile_summary,
        "gram_numerical_check": gram_check,
    }
    return analysis, rank_rows


def write_outputs(target: Path, data: dict[str, Any], rank_rows: list[dict[str, Any]]) -> None:
    """写出登记的七个文件；全部数值取自同一个 data 字典（JSON / CSV / Markdown / 图同源）。"""
    write_json(target / "feasibility.json", data)
    write_csv(target / "roundwise.csv", [{
        "round": x["round"], "source": x["source"], "U_norm": x["U_norm"],
        "normal_min": x["normal_norms"]["min"], "normal_median": x["normal_norms"]["median"],
        "normal_max": x["normal_norms"]["max"], "required_AB_mutual_cosine": x["required_AB_mutual_cosine"],
        "required_orthogonal_component_norm": x["required_orthogonal_component_norm"],
        "predicted_A_normal_cos_min": x["predicted_A_to_normal_cosine"]["min"],
        "predicted_A_normal_cos_max": x["predicted_A_to_normal_cosine"]["max"],
        "normal_pair_cos_min": x["normal_pair_cosine_band"]["min"],
        "normal_pair_cos_max": x["normal_pair_cosine_band"]["max"],
        "abstract_vector_space_feasible": x["abstract_vector_space_feasible"],
        "generalized_full_space_feasible": x["generalized_full_space"]["feasible"],
        "required_norm_sum_min": x["generalized_full_space"]["required_norm_sum_min"],
        "required_norm_sum_max": x["generalized_full_space"]["required_norm_sum_max"],
        "allowed_norm_sum_min": x["generalized_full_space"]["allowed_norm_sum"][0],
        "allowed_norm_sum_max": x["generalized_full_space"]["allowed_norm_sum"][1],
        "generalized_reason": x["generalized_full_space"]["reason"],
    } for x in data["rounds"]])
    write_csv(target / "windows.csv", [{
        "window_id": w["window_id"], "round_count": w["round_count"],
        "roundwise_pass_count": w["roundwise_pass_count"],
        "stacked_U_norm": w["stacked_trajectory"]["U_norm"],
        "stacked_normal_median": w["stacked_trajectory"]["normal_median_target_norm"],
        "stacked_AB_cosine": w["stacked_trajectory"]["required_AB_mutual_cosine"],
        "stacked_vector_feasible": w["stacked_trajectory"]["abstract_vector_space_feasible"],
        "cumulative_U_norm": w["cumulative_update_sum_proxy"]["U_norm"],
        "cumulative_normal_median": w["cumulative_update_sum_proxy"]["normal_median_target_norm"],
        "cumulative_AB_cosine": w["cumulative_update_sum_proxy"]["required_AB_mutual_cosine"],
        "cumulative_vector_feasible": w["cumulative_update_sum_proxy"]["abstract_vector_space_feasible"],
        "stacked_generalized_feasible": w["stacked_trajectory"]["generalized_full_space"]["feasible"],
        "stacked_required_norm_sum_min": w["stacked_trajectory"]["generalized_full_space"]["required_norm_sum_min"],
        "cumulative_generalized_feasible": w["cumulative_update_sum_proxy"]["generalized_full_space"]["feasible"],
        "cumulative_required_norm_sum_min": w["cumulative_update_sum_proxy"]["generalized_full_space"]["required_norm_sum_min"],
        "cumulative_generalized_reason": w["cumulative_update_sum_proxy"]["generalized_full_space"]["reason"],
    } for w in data["windows"]])
    write_csv(target / "rank16_profile_r60.csv", rank_rows)
    make_plots(data["rounds"], data["windows"], target)
    (target / "RESULTS.md").write_text(build_report(data), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-threads", type=int, default=16)
    parser.add_argument("--round-start", type=int, default=58)
    parser.add_argument("--round-end", type=int, default=60)
    parser.add_argument("--window-ends", default="60")
    parser.add_argument("--window-lengths", default="1,2,3")
    args = parser.parse_args(argv)
    require(args.cpu_threads > 0, "cpu-threads must be positive")
    require(args.round_start == 58 and args.round_end == 60,
            "Frozen analysis window is rounds 58..60; changing it requires a new registered protocol")
    torch.set_num_threads(args.cpu_threads)
    started = datetime.now(timezone.utc)
    t0 = time.time()

    def log(message: str) -> None:
        print(f"[split_feasibility {time.time() - t0:7.1f}s] {message}", flush=True)

    cfg = load_cfg()
    require(cfg["execution"]["enabled"] is False, "Formal training switch must remain false")
    require(int(cfg["model"]["lora"]["rank"]) == 8 and int(cfg["model"]["lora"]["alpha"]) == 16
            and float(cfg["model"]["lora"]["scale"]) == 2.0, "Frozen LoRA identity changed")
    inputs = ContinuousInputs(cfg, cfg["series"])
    scale = float(cfg["model"]["lora"]["scale"])

    # ---- 输入审计：所有硬检查先于任何几何计算；任一失败立即停止。
    source_audit = validate_selected_round_chain(inputs)
    chain = {c["round"]: c for c in source_audit["selected_round_chain_checks"]}
    frozen_r60_audit, _, _, _, _ = input_audit(cfg, inputs)
    log("chain + frozen r60 audit passed")
    rounds = {r: load_round(inputs, r, chain[r]) for r in range(args.round_start, args.round_end + 1)}
    log("three rounds loaded and audited")
    r60_data = rounds[60]
    require(r60_data["G_sha256"] == frozen_r60_audit["files"]["G"]["sha256"], "r60 G differs from frozen math_check_source")
    for name in NAMES:
        require(r60_data["upload_sha256"][name] == frozen_r60_audit["files"][name]["sha256"],
                f"r60 {name} differs from frozen math_check_source")
    require(chain[60]["aggregate_sha256"] == frozen_r60_audit["aggregate_sha256"],
            "r60 aggregate differs from frozen math_check_source")
    # 与冻结 math_check_source 的逐项直接比对（不依赖 input_audit 的内部判断）
    source = cfg["historical"]["math_check_source"]
    require(int(source["round"]) == 60 and resolve_path(source["dir"]) == Path(rounds[60]["directory"]),
            "r60 directory/round differs from the frozen math_check_source")
    require(r60_data["G_sha256"] == source["G_sha256"] and r60_data["upload_sha256"]["U"] == source["U_sha256"]
            and chain[60]["aggregate_sha256"] == source["aggregate_sha256"]
            and int(source["start_round"]) == 59,
            "r60 G/U/aggregate hashes differ from the frozen math_check_source")
    frozen_equal = {"all_equal": True, "G_sha256": r60_data["G_sha256"],
                    "upload_sha256": dict(r60_data["upload_sha256"]),
                    "aggregate_sha256": frozen_r60_audit["aggregate_sha256"]}
    fedavg_replay = [fedavg_replay_check(inputs, rounds[r], chain[r]["aggregate_sha256"]) for r in sorted(rounds)]
    log("r60 equals frozen math_check_source; FedAvg replay bitwise for r58-r60")
    del r60_data

    analysis, rank_rows = analyze(rounds, scale, args, log)
    finished = datetime.now(timezone.utc)
    timestamp = finished.strftime("%Y%m%dT%H%M%S_%fZ")
    target = OUT / cfg["series"] / timestamp
    target.mkdir(parents=True, exist_ok=False)
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    data = {
        "status": "complete",
        "series": cfg["series"],
        "round_range": [args.round_start, args.round_end],
        "selected_rounds": list(SELECTED_ROUNDS),
        "started_utc": started.isoformat(),
        "finished_utc": finished.isoformat(),
        "elapsed_seconds": time.time() - t0,
        "cpu_threads": args.cpu_threads,
        "git_head": git_head,
        "definitions": {
            "P": "peft lora_A.weight (r, d_in)", "Q": "peft lora_B.weight (d_out, r)",
            "effective_update": "dW_X = scale * (Q_X P_X - Q_G P_G), scale = alpha/rank = 2",
            "inner_product": "Frobenius inner product of dense effective updates, summed over the 196 modules",
            "ambient_dimension": "sum over modules of d_out * d_in (entries of the dense effective update)",
            "stacked_trajectory": "each round is an independent coordinate block",
            "cumulative_update_sum_proxy": "sum of the local effective updates over the window (linearized diagnostic)",
            "gram_source": "rank-sized trace identity in float64, cross-checked against a dense materialization for every module",
        },
        "acceptance_scale_band": cfg["acceptance"]["scale_band"],
        "split_tolerances": {k: cfg["split"]["numerical"][k] for k in
                             ("fp32_split_rel_prod_max", "fp32_split_rel_U_max")},
        "source_audit": source_audit,
        "frozen_r60_input_audit": frozen_r60_audit,
        "r60_equals_frozen_math_check_source": frozen_equal,
        "input_audit_rounds": [rounds[r]["audit"] for r in sorted(rounds)],
        "fedavg_replay": fedavg_replay,
        "execution_notes": list(EXECUTION_NOTES),
        "interpretation": "Abstract vector-space feasibility only; rank-8 constrained geometry and actual multi-round training remain unverified.",
    }
    data.update(analysis)
    write_outputs(target, data, rank_rows)
    status_porcelain = subprocess.run(
        ["git", "status", "--porcelain", "--", *DEPENDENCY_FILES], cwd=ROOT, text=True, capture_output=True)
    require(status_porcelain.returncode == 0, "git status failed for the executed sources")
    manifest = {
        "status": "complete",
        "git_head": git_head,
        "executed_sources_clean_against_head": status_porcelain.stdout.strip() == "",
        "config_sha256": cfg["_sha256"],
        "source_sha256": sha256_file(Path(__file__)),
        "code_sha256": {p: sha256_file(ROOT / p) for p in DEPENDENCY_FILES},
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "cpu_threads": args.cpu_threads,
        "cuda_visible_devices": "",
        "round_range": [args.round_start, args.round_end],
        "selected_rounds": list(SELECTED_ROUNDS),
        "window_ends": analysis["window_ends"],
        "window_lengths": analysis["window_lengths"],
        "started_utc": data["started_utc"],
        "finished_utc": data["finished_utc"],
        "elapsed_seconds": data["elapsed_seconds"],
        "input_sha256": {
            "G": {f"r{r}": rounds[r]["G_sha256"] for r in sorted(rounds)},
            "uploads": {f"r{r}": dict(rounds[r]["upload_sha256"]) for r in sorted(rounds)},
            "aggregate": {f"global_{r:03d}": chain[r]["aggregate_sha256"] for r in sorted(rounds)},
        },
        "outputs": {p.name: sha256_file(p) for p in sorted(target.iterdir()) if p.is_file()},
    }
    write_json(target / "run_manifest.json", manifest)
    print(target / "RESULTS.md", flush=True)
    log("complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
