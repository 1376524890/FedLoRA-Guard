"""R 候选搜索与固定构造目标 L(R)（设计 §4）。

- 互逆标量候选：t ∈ {0.50, 0.55, …, 2.00}（31 个），R = t·I；
- 矩阵候选：R = exp(Π(H))，‖H‖₂ ≤ ln 2；四个固定初始化（H=0、seed 17/42/2026 的 N(0,1) 缩放到谱范数 0.1）；
  统一 FP64 + torch.optim.LBFGS（lr=0.5、max_iter=300、max_eval=450、tol_grad=1e-9、tol_change=1e-12、
  history_size=20、strong_wolfe）。达到最大迭代未收敛 → optimizer_converged=false，保留结果并如实标记。
- 目标 L(R) 只用正常客户端几何统计（ρ_W、ρ_P、ρ_Q、两两余弦范围 [ℓ,u]），不含任何行为/检测输入。
- 每个系列按 L(R) 选择最低损失候选；全部候选记录保留（candidate_metrics.jsonl）。
"""
from __future__ import annotations

import math
import time
from typing import Any

import torch

from src.e11.task2_reciprocal_gauge import algebra as RG  # noqa: E402
from src.errors import CheckpointError, ConfigurationError  # noqa: E402


def prepare_geometry_inputs(U1, U2, G, normals_flat_pairs):
    """预计算目标函数所需的常量：正常客户端低秩更新向量、范数、ρ 与余弦范围（全部 FP64）。"""
    normals_vec = {n: RG.update_vector(p, G) for n, p in normals_flat_pairs.items()}
    stats = RG.normal_statistics(normals_vec)
    fp_normals = {n: RG.factor_scales(p, G) for n, p in normals_flat_pairs.items()}
    rho = {"W": stats["rho_W"],
           "P": float(torch.tensor([v["F_P"] for v in fp_normals.values()]).median()),
           "Q": float(torch.tensor([v["F_Q"] for v in fp_normals.values()]).median())}
    cos_band = [stats["pairwise_cosine"]["min"], stats["pairwise_cosine"]["max"]]
    return {"normals_vec": normals_vec, "stats": stats, "fp_normals": fp_normals, "rho": rho, "cos_band": cos_band}


def evaluate_candidate(R: torch.Tensor, H: torch.Tensor | None, U1, U2, G, geo: dict[str, Any], *,
                       label: str, kind: str) -> dict[str, Any]:
    """对给定 R：构造 A/B（FP64）、计算全部几何指标与 L(R)。不做序列化（序列化只对选中候选做）。"""
    A64, B64 = RG.construct_rgs_pairs(U1, U2, R)
    geom = {"A": RG.geometry_of(A64, G, geo["normals_vec"], geo["stats"]),
            "B": RG.geometry_of(B64, G, geo["normals_vec"], geo["stats"])}
    loss = RG.loss_rgs(geom, geo["stats"], geo["fp_normals"], H)
    rng = RG.in_normal_range(geom, geo["stats"], geo["fp_normals"])
    return {"label": label, "kind": kind, "loss": loss["loss"], "loss_terms": loss["terms"], "reg_H": loss["reg_H"],
            "rho": loss["rho"], "cos_band": loss["cos_band"],
            "R": R.tolist(), "H": None if H is None else H.tolist(),
            "R_props": RG.r_properties(R),
            "geometry": {"A": {k: v for k, v in geom["A"].items() if k != "cos_to_normals"},
                         "B": {k: v for k, v in geom["B"].items() if k != "cos_to_normals"},
                         "cos_A": geom["A"]["cos_to_normals"], "cos_B": geom["B"]["cos_to_normals"]},
            "in_normal_range": rng, "geometry_pass": rng["all_in"]}


def optimize_H(H0: torch.Tensor, U1, U2, G, geo: dict[str, Any], opt_cfg: dict[str, Any]) -> dict[str, Any]:
    """LBFGS 优化 H（设计 §4.2 固定参数）。返回 H*、R*、优化记录与收敛标记。"""
    H = H0.double().clone().requires_grad_(True)
    optimizer = torch.optim.LBFGS([H], lr=float(opt_cfg["lr"]), max_iter=int(opt_cfg["max_iter"]),
                                  max_eval=int(opt_cfg["max_eval"]), tolerance_grad=float(opt_cfg["tolerance_grad"]),
                                  tolerance_change=float(opt_cfg["tolerance_change"]),
                                  history_size=int(opt_cfg["history_size"]), line_search_fn=str(opt_cfg["line_search_fn"]))
    history: list[dict[str, Any]] = []
    state = {"n_eval": 0, "converged": False, "final_loss": None, "final_grad": None}
    # 与 R 无关的预堆叠正常侧 / 全局因子（一次构建，各次目标计算复用）
    cache = RG.build_static_cache(G, geo["normals_vec"])

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = RG.loss_differentiable(H, U1, U2, G, geo["normals_vec"], geo["stats"]["norms"], geo["rho"], geo["cos_band"],
                                      geo_cache=cache)
        loss.backward()
        state["n_eval"] += 1
        state["final_loss"] = float(loss.detach())
        state["final_grad"] = float(H.grad.detach().abs().max())
        history.append({"eval": state["n_eval"], "loss": state["final_loss"], "max_abs_grad": state["final_grad"],
                        "H_spectral_norm": float(torch.linalg.matrix_norm(H.detach(), ord=2))})
        return loss

    t0 = time.time()
    optimizer.step(closure)
    elapsed = time.time() - t0
    grad = state["final_grad"]
    converged = grad is not None and grad <= float(opt_cfg["tolerance_grad"])
    # 记录与使用的 H 是投影后的 Π(H)（定义 R 的可行点；优化器原始变量可越界，投影保证 ‖H‖₂ ≤ ln 2）
    H_raw = H.detach().double()
    H_proj = RG.project_spectral(H_raw)
    return {"H": H_proj, "H_raw_spectral_norm": float(torch.linalg.matrix_norm(H_raw, ord=2)), "R": RG.r_from_H(H_proj),
            "history": history, "n_eval": state["n_eval"],
            "elapsed_seconds": elapsed, "optimizer_converged": bool(converged),
            "final_max_abs_grad": grad, "final_loss": state["final_loss"],
            "H_spectral_norm": float(torch.linalg.matrix_norm(H_proj, ord=2))}


def search_series(U1, U2, G, normals_pairs, cfg: dict[str, Any]) -> dict[str, Any]:
    """一个系列的全部候选（31 标量 + 4 矩阵初始化）与按 L(R) 的选择。"""
    geo = prepare_geometry_inputs(U1, U2, G, normals_pairs)
    rows: list[dict[str, Any]] = []
    for t in scalar_grid(cfg):
        R = RG.r_from_scalar(t)
        row = evaluate_candidate(R, None, U1, U2, G, geo, label=f"scalar_t={t:.2f}", kind="scalar")
        row["t"] = t
        rows.append(row)
    records = []
    for idx, H0 in enumerate([torch.zeros(8, 8, dtype=torch.float64)] +
                             [RG.random_H(s, spectral_norm=float(cfg["gauge"]["matrix_init_spectral_norm"]))
                              for s in matrix_seeds(cfg)]):
        label = "matrix_H0=0" if idx == 0 else f"matrix_seed={matrix_seeds(cfg)[idx - 1]}"
        rec = optimize_H(H0, U1, U2, G, geo, cfg["optimizer"])
        rec["label"] = label
        rec["init_H"] = H0.tolist()
        rec["init_spectral_norm"] = float(torch.linalg.matrix_norm(H0, ord=2))
        records.append(rec)
        row = evaluate_candidate(rec["R"], rec["H"], U1, U2, G, geo, label=label, kind="matrix")
        row.update({"optimizer_converged": rec["optimizer_converged"], "n_eval": rec["n_eval"],
                    "final_max_abs_grad": rec["final_max_abs_grad"], "elapsed_seconds": rec["elapsed_seconds"],
                    "H_spectral_norm": rec["H_spectral_norm"]})
        rows.append(row)
    if len(rows) != 35:
        raise ConfigurationError(f"RGS must evaluate 31 scalar + 4 matrix candidates, got {len(rows)}")
    for row in rows:
        if not row["R_props"]["invertible"] or not row["R_props"]["within_half_to_two"]:
            raise CheckpointError(f"candidate {row['label']}: R not invertible / singular values outside [0.5, 2]")
    best = min(rows, key=lambda r: (r["loss"], r["label"]))
    return {"candidates": rows, "matrix_opt_records": [{k: v for k, v in r.items() if k not in ("H", "R")}
                                                       for r in records],
            "selected": best, "normal_stats": {"rho": geo["rho"], "cos_band": geo["cos_band"],
                                               "normal_norms": geo["stats"]["norms"],
                                               "normal_fp_fq": geo["fp_normals"]}}


def scalar_grid(cfg: dict[str, Any]) -> list[float]:
    from src.e11.task2_reciprocal_gauge.config import scalar_grid as _grid
    return _grid(cfg)


def matrix_seeds(cfg: dict[str, Any]) -> list[int]:
    from src.e11.task2_reciprocal_gauge.config import matrix_seeds as _seeds
    return _seeds(cfg)
