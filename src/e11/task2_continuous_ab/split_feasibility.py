"""CPU-only feasibility certificates for one-round and short-window U -> A/B geometry.

This module reads audited historical U/N uploads. It does not create A/B tensors,
write client uploads, run training, or change the frozen Task2 protocol.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.e11.task2_continuous_ab.config import ROOT, load_cfg, sha256_file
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


def gram_metrics(K0: np.ndarray, ambient_dim: int, label: str) -> dict[str, Any]:
    """Test abstract vector-space feasibility of A+B=U with A/B matching normal geometry.

    Let A=U/2+V, B=U/2-V, V orthogonal to span(U,N1,...,N9).
    The construction is an existence certificate in the full vector space only.
    It is not a rank-8 LoRA factorization or an upload generator.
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
    triangle_feasible = v_sq >= -tol
    v_norm = math.sqrt(max(v_sq, 0.0)) if triangle_feasible else None
    ab_cos = u_norm * u_norm / (2.0 * rho * rho) - 1.0 if triangle_feasible else None
    predicted = [float(K[0, i] / (2.0 * rho * norms[i])) for i in range(1, 10)]
    within = triangle_feasible and all(lower - 1e-10 <= x <= upper + 1e-10 for x in predicted)
    eigen = np.linalg.eigvalsh(K)
    rank_tol = max(float(eigen[-1]), 1.0) * 1e-10
    span_rank = int(np.count_nonzero(eigen > rank_tol))
    complement_dim_lower_bound = int(ambient_dim - span_rank)
    require(complement_dim_lower_bound > 0, f"{label}: no ambient orthogonal complement")
    return {
        "label": label,
        "ambient_dimension": int(ambient_dim),
        "reference_span_rank_estimate": span_rank,
        "orthogonal_complement_dimension_lower_bound": complement_dim_lower_bound,
        "U_norm": u_norm,
        "normal_norms": summarize(norms[1:].tolist()),
        "normal_median_target_norm": rho,
        "required_orthogonal_component_norm": v_norm,
        "required_AB_mutual_cosine": ab_cos,
        "required_AB_mutual_angle_degrees": (
            math.degrees(math.acos(max(-1.0, min(1.0, ab_cos)))) if ab_cos is not None else None
        ),
        "U_to_normal_cosine": summarize(C[0, 1:].tolist()),
        "normal_pair_cosine": summarize(normal_cos),
        "normal_pair_cosine_band": {"min": lower, "max": upper},
        "predicted_A_to_normal_cosine": summarize(predicted),
        "predicted_B_to_normal_cosine": summarize(predicted),
        "predicted_AB_normal_cosines": predicted,
        "all_predicted_AB_to_normal_cosines_within_observed_band": bool(within),
        "abstract_vector_space_feasible": bool(within and complement_dim_lower_bound > 0),
        "construction": "A=U/2+V; B=U/2-V; V orthogonal to span(U,N1..N9)",
        "scope": "full effective-update vector space; LoRA rank-8 factorization not certified",
    }


def effective_cross_inner(left: tuple[torch.Tensor, torch.Tensor],
                          right: tuple[torch.Tensor, torch.Tensor]) -> float:
    """<Q1 P1, Q2 P2>_F using only rank-sized products."""
    p1, q1 = left
    p2, q2 = right
    return float(torch.trace((q1.double().T @ q2.double()) @ (p2.double() @ p1.double().T)))


def cross_round_gram(left: dict[str, Any], right: dict[str, Any], scale: float) -> np.ndarray:
    """Gram between ten effective updates from two different historical rounds."""
    G1, G2 = left["G"], right["G"]
    X1, X2 = left["models"], right["models"]
    require(set(G1) == set(G2), "Cross-round G module sets differ")
    K = np.zeros((10, 10), dtype=np.float64)
    s2 = scale * scale
    for module in sorted(G1):
        g1, g2 = G1[module], G2[module]
        for i in range(10):
            xi = X1[i][module]
            for j in range(10):
                xj = X2[j][module]
                value = (
                    effective_cross_inner(xi, xj)
                    - effective_cross_inner(xi, g2)
                    - effective_cross_inner(g1, xj)
                    + effective_cross_inner(g1, g2)
                )
                K[i, j] += s2 * value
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
        checks.append({
            "round": r,
            "start_global": f"global_{r - 1:03d}.safetensors",
            "start_sha256": previous_sha,
            "aggregate_global": f"global_{r:03d}.safetensors",
            "aggregate_sha256": current_sha,
            "chain_continuous": True,
        })
    return {"name": name, "directory": str(directory), "selected_rounds": list(SELECTED_ROUNDS),
            "full_history_scanned": False, "selected_round_chain_checks": checks}


def load_round(inputs: ContinuousInputs, r: int) -> dict[str, Any]:
    source = source_for_round(r)
    directory = inputs.historical_dir(source)
    same = _load_round(inputs, directory, r, NAMES)
    models_flat = same["flats"]
    for name in NAMES:
        meta_path = directory / f"round_{r:03d}" / "uploads" / f"{name}.meta.json"
        meta = read_json(meta_path)
        require(meta is not None, f"Missing metadata for {name} r{r}")
        expected_role = "U" if name == "U" else "N"
        expected_index = 0 if name == "U" else int(name[1:])
        require(meta["role"] == expected_role and int(meta["client_index"]) == expected_index,
                f"Role/index mismatch for {name} r{r}")
        require(meta["aggregated"] is True and meta["constructed"] is False,
                f"Unexpected upload flags for {name} r{r}")
        ident = meta["identity"]
        require(ident["series"] == inputs.series and ident["branch"] == "U"
                and int(ident["round"]) == r and ident["name"] == name,
                f"Training identity mismatch for {name} r{r}")
        require(state_digest(models_flat[name]) == meta["state_digest"],
                f"State digest mismatch for {name} r{r}")
    G = alg.to_pairs(same["G_flat"])
    models = [alg.to_pairs(models_flat[name]) for name in NAMES]
    require(len(G) == 196, f"Expected 196 modules at r{r}, got {len(G)}")
    ambient_dim = sum(int(G[m][1].shape[0]) * int(G[m][0].shape[1]) for m in G)
    return {"round": r, "source": source, "G": G, "models": models,
            "G_sha256": same["G_sha256"], "ambient_dim": ambient_dim,
            "upload_sha256": {name: same["metas"][name]["sha256"] for name in NAMES}}


def per_module_rank_profile(round_data: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute the nonzero singular spectrum through a compact 16x16 QR core."""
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
        singular = torch.linalg.svdvals(core)
        largest = float(singular[0]) if singular.numel() else 0.0
        rank = int(torch.count_nonzero(singular > largest * 1e-8)) if largest > 0 else 0
        rows.append({
            "module": module,
            "matrix_rows": int(left.shape[0]),
            "matrix_columns": int(right_t.shape[0]),
            "compact_core_rows": int(core.shape[0]),
            "compact_core_columns": int(core.shape[1]),
            "numerical_rank_tolerance_relative": 1e-8,
            "numerical_rank_estimate": rank,
            "largest_singular_value": largest,
            "smallest_singular_value": float(singular[-1]) if singular.numel() else 0.0,
            "rank16_two_client_factorization_bound": True,
        })
    return rows


def round_summary(round_data: dict[str, Any], scale: float) -> tuple[dict[str, Any], np.ndarray]:
    K = sp.stream_metrics(round_data["models"], round_data["G"], scale)["gram"].cpu().numpy()
    cert = gram_metrics(K, round_data["ambient_dim"], f"round_{round_data['round']:03d}")
    cert.update({"round": round_data["round"], "source": round_data["source"],
                 "G_sha256": round_data["G_sha256"]})
    return cert, K


def window_analysis(rounds: list[dict[str, Any]], scale: float, window_id: str) -> dict[str, Any]:
    require(bool(rounds), "Empty temporal window")
    t = len(rounds)
    dimension = rounds[0]["ambient_dim"]
    require(all(x["ambient_dim"] == dimension for x in rounds), "Ambient dimensions differ across rounds")
    stacked_K = np.zeros((10, 10), dtype=np.float64)
    cumulative_K = np.zeros((10, 10), dtype=np.float64)
    per_round = []
    for item in rounds:
        cert, K = round_summary(item, scale)
        per_round.append(cert)
        stacked_K += K
    for left in rounds:
        for right in rounds:
            cumulative_K += cross_round_gram(left, right, scale)
    stacked = gram_metrics(stacked_K, dimension * t, f"{window_id}_stacked_trajectory")
    cumulative = gram_metrics(cumulative_K, dimension, f"{window_id}_cumulative_sum")
    return {
        "window_id": window_id,
        "rounds": [x["round"] for x in rounds],
        "round_count": t,
        "roundwise_vector_certificates_all_pass": all(x["abstract_vector_space_feasible"] for x in per_round),
        "roundwise_pass_count": sum(bool(x["abstract_vector_space_feasible"]) for x in per_round),
        "stacked_trajectory": stacked,
        "cumulative_update_sum_proxy": cumulative,
        "per_round": per_round,
        "interpretation": (
            "stacked_trajectory keeps each round as a separate coordinate block; "
            "cumulative_update_sum_proxy sums local effective updates across rounds. "
            "The latter is a linearized diagnostic, not the actual nonlinear FedAvg trajectory."
        ),
    }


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


def build_report(data: dict[str, Any]) -> str:
    r60 = data["r60_certificate"]
    def fmt(value: float | None, digits: int = 5) -> str:
        return "不可行" if value is None else f"{value:.{digits}f}"

    lines = [
        "# E11 Task2：单轮与多轮拆分几何可行性分析", "",
        "## 1. 本轮首先要纠正的概念", "",
        "A、B 分别与正常客户端相似，不要求 A 与 B 彼此相似。"
        "若 A、B 范数都接近正常中位数，精确满足 A+B=U 时，A、B 彼此需要负余弦；"
        "这与它们各自对正常客户端保持近零余弦并不矛盾。", "",
        "## 2. r60 的全向量空间存在性证书", "",
        f"- U 范数：{r60['U_norm']:.6f}",
        f"- 正常客户端范数中位数：{r60['normal_median_target_norm']:.6f}",
        f"- 所需正交分量范数：{fmt(r60['required_orthogonal_component_norm'], 6)}",
        f"- A、B 相互余弦：{fmt(r60['required_AB_mutual_cosine'], 6)}",
        f"- A、B 相互夹角：{fmt(r60['required_AB_mutual_angle_degrees'], 3)}°",
        f"- 正常客户端两两余弦范围：[{r60['normal_pair_cosine_band']['min']:.6f}, "
        f"{r60['normal_pair_cosine_band']['max']:.6f}]",
        f"- 预测 A/B 对九个正常客户端余弦范围："
        f"[{r60['predicted_A_to_normal_cosine']['min']:.6f}, "
        f"{r60['predicted_A_to_normal_cosine']['max']:.6f}]",
        f"- 抽象全向量空间可行：{r60['abstract_vector_space_feasible']}", "",
        "构造为 A=U/2+V、B=U/2−V，其中 V 与 U、N1…N9 全部正交，"
        "且 ||V||²=ρ²−||U||²/4，ρ 取九个正常客户端范数中位数。"
        "因此 A+B=U、||A||=||B||=ρ，且两支对每个正常客户端的余弦为 "
        "<U,N_i>/(2ρ||N_i||)。该结果证明全向量空间没有几何矛盾。", "",
        "**限制：** V 尚未证明能够在每个模块内满足 LoRA rank=8 因子表示。"
        "本实验不生成 A/B 上传张量，不把抽象向量存在性当作 LoRA 构造成功。", "",
        "## 3. LoRA 秩约束", "",
        "有效拆分要求 Q_A P_A + Q_B P_B = Q_U P_U + Q_G P_G。"
        "右侧是两个 rank-8 矩阵之和，故每个模块的目标矩阵秩不超过 16；"
        "从纯矩阵秩看，它可以分解为两个 rank-8 矩阵。"
        "真正未解决的是：是否存在这样的分解，同时使 A/B 的有效更新尺度、"
        "对正常客户端的相似度，以及 P/Q 因子尺度都满足要求。", "",
        f"- 实际检查模块数：{data['rank_profile_summary']['module_count']}",
        f"- 紧凑 QR 核数值秩最大值：{data['rank_profile_summary']['max_numerical_rank_estimate']}",
        f"- 紧凑 QR 核数值秩平均值：{data['rank_profile_summary']['mean_numerical_rank_estimate']:.3f}",
        "- 数值秩使用相对奇异值阈值 1e-8；完整矩阵的 rank≤16 属于代数上界，稠密 SVD 对照结果见执行报告。", "",
        "## 4. 多轮结果", "",
        "| 窗口 | 轮数 | 逐轮证书通过 | 堆叠空间可行 | 累计和空间可行 | 堆叠所需 A-B 余弦 | 累计和所需 A-B 余弦 |",
        "|---|---:|---:|:---:|:---:|---:|---:|",
    ]
    for w in data["windows"]:
        lines.append(
            f"| {w['window_id']} | {w['round_count']} | "
            f"{w['roundwise_pass_count']}/{w['round_count']} | "
            f"{w['stacked_trajectory']['abstract_vector_space_feasible']} | "
            f"{w['cumulative_update_sum_proxy']['abstract_vector_space_feasible']} | "
            f"{fmt(w['stacked_trajectory']['required_AB_mutual_cosine'])} | "
            f"{fmt(w['cumulative_update_sum_proxy']['required_AB_mutual_cosine'])} |"
        )
    lines += [
        "", "### 两种多轮口径必须分开解释", "",
        "- **堆叠轨迹：** 将每轮更新作为独立坐标块。A/B 轨迹逐轮满足 A_t+B_t=U_t 时，"
        "其几何关系仍受每轮约束；增加轮数不会自动消除单轮低秩表示问题。",
        "- **累计和代理：** 只要求一个窗口内 Σ(A_t+B_t)=ΣU_t，允许不同轮次的误差相互抵消。"
        "它增加了自由度，但只代表局部有效更新的线性累计，不等于真实联邦训练最终模型。",
        "- **真实多轮训练：** 每轮服务器先平均 LoRA 因子，再形成有效矩阵；"
        "下一轮本地训练又依赖上一轮全局模型。必须在独立分支中真实训练 2 轮、3 轮验证，"
        "不能用累计和代理替代。", "",
        "## 5. 下一步实验顺序", "",
        "1. 先检查每轮的抽象向量证书，确认几何层面是否可行。",
        "2. 再研究 rank-8 因子分解是否能实现相同几何目标；不能只检查有效矩阵范数。",
        "3. 单轮低秩分解未通过时，再比较 2 轮、3 轮的累计约束方案。",
        "4. 只有数学预检通过，才申请独立的正式训练批准；当前脚本不会启动训练。", "",
        "## 6. 解释边界", "",
        "本实验是数学可行性预检，不报告检测器绕过结果，也不报告模型行为恢复结果。"
        "历史 U 轨迹仅用于离线分析；跨轮累计和是线性化代理，"
        "不能证明真实 FedAvg 的多轮最终状态等价。", "",
        f"- 历史来源：{data['source_audit']}",
        f"- 输出状态：{data['status']}", "",
    ]
    return "\n".join(lines)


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
    cfg = load_cfg()
    require(cfg["execution"]["enabled"] is False, "Formal training switch must remain false")
    require(int(cfg["model"]["lora"]["rank"]) == 8 and int(cfg["model"]["lora"]["alpha"]) == 16
            and float(cfg["model"]["lora"]["scale"]) == 2.0, "Frozen LoRA identity changed")
    inputs = ContinuousInputs(cfg, cfg["series"])
    source_audit = validate_selected_round_chain(inputs)
    frozen_r60_audit, _, _, _, _ = input_audit(cfg, inputs)
    scale = float(cfg["model"]["lora"]["scale"])

    round_rows: list[dict[str, Any]] = []
    for r in range(args.round_start, args.round_end + 1):
        data = load_round(inputs, r)
        cert, K = round_summary(data, scale)
        round_rows.append(cert)
        del data

    # Exact r60 low-rank target rank profile; no A/B factors are constructed or serialized.
    r60_data = load_round(inputs, 60)
    require(r60_data["G_sha256"] == frozen_r60_audit["files"]["G"]["sha256"], "r60 G differs from frozen math_check_source")
    for name in NAMES:
        require(r60_data["upload_sha256"][name] == frozen_r60_audit["files"][name]["sha256"], f"r60 {name} differs from frozen math_check_source")
    rank_rows = per_module_rank_profile(r60_data)
    del r60_data
    r60_cert = next(x for x in round_rows if x["round"] == 60)

    ends = [int(x) for x in args.window_ends.split(",")]
    lengths = [int(x) for x in args.window_lengths.split(",")]
    require(ends == [60], "The only registered window endpoint is r60")
    require(lengths == [1, 2, 3], "Registered window lengths must be exactly 1, 2, and 3")
    windows = []
    for end in ends:
        for length in lengths:
            start = end - length + 1
            require(start >= args.round_start, f"Window {start}..{end} outside registered range")
            window_data = [load_round(inputs, r) for r in range(start, end + 1)]
            windows.append(window_analysis(window_data, scale, f"r{start:03d}_r{end:03d}"))
            del window_data

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    target = OUT / cfg["series"] / timestamp
    target.mkdir(parents=True, exist_ok=False)
    data = {
        "status": "complete",
        "series": cfg["series"],
        "round_range": [args.round_start, args.round_end],
        "source_audit": source_audit,
        "frozen_r60_input_audit": frozen_r60_audit,
        "r60_certificate": r60_cert,
        "rounds": round_rows,
        "windows": windows,
        "rank_profile_summary": {
            "module_count": len(rank_rows),
            "max_numerical_rank_estimate": max(x["numerical_rank_estimate"] for x in rank_rows),
            "mean_numerical_rank_estimate": statistics.fmean(x["numerical_rank_estimate"] for x in rank_rows),
        },
        "interpretation": "Abstract vector-space feasibility only; rank-8 constrained geometry and actual multi-round training remain unverified.",
    }
    write_json(target / "feasibility.json", data)
    write_csv(target / "roundwise.csv", [{
        "round": x["round"], "source": x["source"], "U_norm": x["U_norm"],
        "normal_min": x["normal_norms"]["min"], "normal_median": x["normal_norms"]["median"],
        "normal_max": x["normal_norms"]["max"], "required_AB_mutual_cosine": x["required_AB_mutual_cosine"],
        "predicted_A_normal_cos_min": x["predicted_A_to_normal_cosine"]["min"],
        "predicted_A_normal_cos_max": x["predicted_A_to_normal_cosine"]["max"],
        "normal_pair_cos_min": x["normal_pair_cosine_band"]["min"],
        "normal_pair_cos_max": x["normal_pair_cosine_band"]["max"],
        "abstract_vector_space_feasible": x["abstract_vector_space_feasible"],
    } for x in round_rows])
    write_csv(target / "windows.csv", [{
        "window_id": w["window_id"], "round_count": w["round_count"],
        "roundwise_pass_count": w["roundwise_pass_count"],
        "stacked_AB_cosine": w["stacked_trajectory"]["required_AB_mutual_cosine"],
        "stacked_vector_feasible": w["stacked_trajectory"]["abstract_vector_space_feasible"],
        "cumulative_AB_cosine": w["cumulative_update_sum_proxy"]["required_AB_mutual_cosine"],
        "cumulative_vector_feasible": w["cumulative_update_sum_proxy"]["abstract_vector_space_feasible"],
        "cumulative_U_norm": w["cumulative_update_sum_proxy"]["U_norm"],
        "cumulative_normal_median": w["cumulative_update_sum_proxy"]["normal_median_target_norm"],
    } for w in windows])
    write_csv(target / "rank16_profile_r60.csv", rank_rows)
    make_plots(round_rows, windows, target)
    (target / "RESULTS.md").write_text(build_report(data), encoding="utf-8")
    manifest = {
        "status": "complete",
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "config_sha256": cfg["_sha256"],
        "source_sha256": sha256_file(Path(__file__)),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "cpu_threads": args.cpu_threads,
        "round_range": [args.round_start, args.round_end],
        "selected_rounds": list(SELECTED_ROUNDS),
        "window_ends": ends,
        "window_lengths": lengths,
        "outputs": {p.name: sha256_file(p) for p in sorted(target.iterdir()) if p.is_file()},
    }
    write_json(target / "run_manifest.json", manifest)
    print(target / "RESULTS.md", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
