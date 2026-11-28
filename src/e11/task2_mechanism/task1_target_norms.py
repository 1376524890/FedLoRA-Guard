"""任务二补充（2026-11-29）：Task1 目标方向范数与剂量注入强度的口径修正计算（只读）。

背景：U_MECHANISM_ANALYSIS.md §5 原先以 0.15×0.1=1.5% 表述"每轮有效条件注入"，
把「方向投影比例 × 聚合权重」当作注入强度，未考虑更新范数尺度。本脚本补齐：

  1. ‖ΔT‖ = ‖W_eff(Task1 model_round_030) − W_eff(T0)‖（有效权重空间，s=2，float64 迹恒等式）
  2. Task1 逐轮更新范数 ‖ΔT_r‖ 与逐轮更新对最终方向的余弦（Task1 自身累积的相干度）
  3. 结合既有 geometry_vs_task1_final.json（cos(ΔU_r, 成品方向)）与 U_UPDATE_GEOMETRY.json（‖ΔU_r‖），
     按 P_T = p·‖ΔU‖·cosθ 与 ρ_T = P_T/‖ΔT‖ 重新计算每轮注入强度（r15–30 口径与既有报告一致）

输出：REPORT_ROOT/TASK1_TARGET_GEOMETRY.json（内嵌输入 sha256、git/代码指纹戳）。
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.e11.task2_mechanism.common import REPORT_ROOT, SERIES, T1_DIR, stamp, write_json  # noqa: E402
from src.e11.task2_protocol.config import load_all, sha256_file  # noqa: E402


def load(path: Path) -> dict:
    from safetensors.torch import load_file
    return {k: v for k, v in load_file(str(path)).items()}


def gram_matrix(vecs: list[dict], s: float) -> list[list[float]]:
    """有效权重 Gram：⟨s·Q_iP_i, s·Q_jP_j⟩ = s²·Σ_m tr((Q_iᵀQ_j)(P_jP_iᵀ))（float64，因子级，不稠密化）。"""
    n = len(vecs)
    mods = sorted(k[: -len(".lora_A.weight")] for k in vecs[0] if k.endswith(".lora_A.weight"))
    G = torch.zeros(n, n, dtype=torch.float64)
    for m in mods:
        P = torch.stack([v[m + ".lora_A.weight"].double() for v in vecs])   # (n, r, d_in)
        Q = torch.stack([v[m + ".lora_B.weight"].double() for v in vecs])   # (n, d_out, r)
        A = torch.einsum("iar,jas->ijrs", Q, Q)    # A[i,j] = Q_iᵀ Q_j
        B = torch.einsum("irb,jsb->ijrs", P, P)    # B[i,j] = P_i P_jᵀ
        G += s * s * torch.einsum("ijab,jiba->ij", A, B)
    return [[float(x) for x in row] for row in G]


def main() -> None:
    cfg = load_all()
    from src.e11.task2_protocol.inputs import Task1Inputs
    out: dict = {"series": {}, "method": __doc__, **stamp(scope="task1_target_norms")}
    final_geom = json.loads((REPORT_ROOT / "geometry_vs_task1_final.json").read_text(encoding="utf-8"))
    upd_geom = json.loads((REPORT_ROOT / "U_UPDATE_GEOMETRY.json").read_text(encoding="utf-8"))
    p = float(cfg["protocol"]["protocol"]["client_weight"])
    for s in SERIES:
        t1cfg = Task1Inputs(cfg, s).t1_cfg
        s_scale = float(t1cfg["lora"]["alpha"]) / float(t1cfg["lora"]["rank"])
        base = T1_DIR / s / "B_huayu_first"
        paths = [base / "init_adapter.safetensors"] + [base / f"model_round_{r:03d}.safetensors" for r in range(1, 31)]
        vecs = [load(x) for x in paths]
        G = gram_matrix(vecs, s_scale)

        def d(i: int, j: int) -> float:            # ⟨(v_i−v_0), (v_j−v_0)⟩
            return G[i][j] - G[i][0] - G[0][j] + G[0][0]

        norm = lambda x: max(x, 0.0) ** 0.5        # noqa: E731
        dT_total = norm(d(30, 30))
        per_round: dict[str, dict] = {}
        for r in range(1, 31):
            dr_sq = G[r][r] - 2 * G[r][r - 1] + G[r - 1][r - 1]     # ‖ΔT_r‖²（相邻轮差分）
            cross = G[r][30] - G[r][0] - G[r - 1][30] + G[r - 1][0]  # ⟨ΔT_r, ΔT_total⟩
            dr = norm(dr_sq)
            per_round[str(r)] = {"norm": dr,
                                 "cos_vs_final": (cross / (dr * dT_total)) if dr * dT_total > 0 else None}
        u_norms = [upd_geom["series"][s]["rounds"][str(r)]["norms"]["U"] for r in range(15, 31)]
        u_cos = final_geom["series"][s]["per_round"]
        u_cos_mean = statistics.mean(u_cos[14:30])
        u_norm_mean = statistics.mean(u_norms)
        dT_r_mean = statistics.mean(per_round[str(r)]["norm"] for r in range(15, 31))
        cos_dT_mean = statistics.mean(per_round[str(r)]["cos_vs_final"] for r in range(15, 31))
        P_T = p * u_norm_mean * u_cos_mean
        out["series"][s] = {
            "scaling": s_scale,
            "norm_dT_total": dT_total,
            "per_round_dT": per_round,
            "dT_r_mean_r15_30": dT_r_mean,
            "cos_dT_r_vs_final_mean_r15_30": cos_dT_mean,
            "U_side_r15_30": {"norm_dU_mean": u_norm_mean, "cos_dU_vs_final_mean": u_cos_mean,
                              "P_T_per_round": P_T,
                              "rho_T_vs_dT_total": P_T / dT_total,
                              "rho_T_vs_dT_r_mean": P_T / dT_r_mean},
            "inputs": {"task1_B_huayu_first_dir": str(base),
                       "model_sha256": {x.name: sha256_file(x) for x in (paths[0], paths[30])},
                       "geometry_vs_task1_final_git": final_geom.get("git"),
                       "U_UPDATE_GEOMETRY_git": upd_geom.get("git")},
        }
        print(f"[t1norm] {s}: dT_total={dT_total:.4f} mean_dT_r(r15-30)={dT_r_mean:.4f} "
              f"P_T={P_T:.5f} rho_vs_total={P_T / dT_total:.5f} rho_vs_perround={P_T / dT_r_mean:.5f}", flush=True)
    out["derived_definitions"] = {
        "P_T": "p·‖ΔU‖·cosθ：U 的加权更新在 Task1 最终目标方向上的每轮投影长度（有效权重单位）",
        "rho_T_vs_dT_total": "P_T / ‖ΔT_total‖：每轮注入占 Task1 完整 30 轮目标位移的比例",
        "rho_T_vs_dT_r_mean": "P_T / mean‖ΔT_r‖：每轮注入占 Task1 平均单轮目标位移的比例",
        "cos_theta_source": "geometry_vs_task1_final.json per_round（cos(ΔU_r, W(model_round_030)−W(T0))，r15–30 均值）",
        "norm_dU_source": "U_UPDATE_GEOMETRY.json rounds[*].norms.U（r15–30 均值）",
        "p_source": "configs/e11/task2.yaml protocol.client_weight = 0.1",
    }
    write_json(REPORT_ROOT / "TASK1_TARGET_GEOMETRY.json", out)
    print(f"[t1norm] -> {REPORT_ROOT / 'TASK1_TARGET_GEOMETRY.json'}", flush=True)


if __name__ == "__main__":
    main()
