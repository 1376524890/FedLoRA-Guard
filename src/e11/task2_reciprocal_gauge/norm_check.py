"""更新长度统一核验（用户 2026-12-18 补充要求）：‖ΔW_U‖、‖ΔW_A‖、‖ΔW_B‖、各 ‖ΔW_i‖、两两余弦、
A+B vs U 重构误差、加权重构误差、相对正常分布的位置、真实数据散点图。

口径（全部固定并写入输出）：
- 数据：同一起点 G（PR #4 钉定）、同一影子轮次的真实张量：U1、U2、N0…N9（真实训练上传）与 A、B（本实验由
  U1/U2 构造、已序列化回读的 safetensors）。不混用任何历史实验数据；不训练。
- 有效模型更新：ΔW_X = s·(Q_X·P_X − Q_G·P_G)，s = α/r = 16/8 = 2，逐模块 d_out×d_in；参数范围 = 全部 196 个
  LoRA 模块（q/k/v/o/gate/up/down_proj），不含基座权重。
- 更新长度：‖ΔW_X‖_F，全模块拼接（sqrt(Σ_模块 ‖ΔW_m‖²_F)）；FP64；低秩公式 ‖ΔW‖² = s²·tr[(UᵀU)(VVᵀ)]，
  U=[Q_X, −Q_G]、V=[P_X; P_G]，并用稠密直接计算交叉核对（抽取模块）。
- 余弦：全模块拼接口径 ⟨ΔW_X, ΔW_Y⟩/(‖ΔW_X‖‖ΔW_Y‖)。
- "U" 的含义：本实验的 U1、U2 是两个目标客户端；RGS 恒等式 ΔW_A + ΔW_B = ΔW_U1 + ΔW_U2。同时给出
  等权 FedAvg 下的单槽有效更新 ΔW_U12 := s·(Q̄_U12·P̄_U12 − Q_G·P_G)/10 的范数作为参照（不是 ‖ΔW_U1‖+‖ΔW_U2‖）。
- 加权重构：对任意权重 (w_A, w_B) 与 (w_1, w_2)，报告 ‖w_AΔW_A + w_BΔW_B − (w_1ΔW_U1 + w_2ΔW_U2)‖；
  恒等式只在 w_A = w_2 = w, w_B = w_1 = w（等权）时精确成立，否则误差 = |w_A − w_2|·‖ΔW_A − ΔW_U1‖ 级。
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch

from src.e11.task2_protocol import algebra as alg  # noqa: E402
from src.e11.task2_reciprocal_gauge import algebra as RG  # noqa: E402
from src.e11.task2_reciprocal_gauge.inputs import SeriesSources  # noqa: E402
from src.e11.task2_u12_ab.inputs import load_flat, read_json  # noqa: E402


def _cos(a: float, b: float, inner: float) -> float:
    return inner / (a * b) if a > 0 and b > 0 else float("nan")


def norm_check_series(cfg, out, series: str, rt) -> dict[str, Any]:
    src = SeriesSources(rt, series)
    sdir = out.series_dir(series)
    man = read_json(sdir / "constructed_manifest.json")
    if man is None:
        raise RuntimeError(f"{series}: constructed_manifest.json missing")
    up, G_flat, G, U1, U2, normals = _load(src)
    A = alg.to_pairs(load_flat(Path(man["A"]["path"]), man["A"]["sha256"]))
    B = alg.to_pairs(load_flat(Path(man["B"]["path"]), man["B"]["sha256"]))
    # ---- 向量（低秩表示，FP64）与范数
    vec = {"U1": RG.update_vector(U1, G), "U2": RG.update_vector(U2, G),
           "A": RG.update_vector(A, G), "B": RG.update_vector(B, G)}
    for n, p in normals.items():
        vec[n] = RG.update_vector(p, G)
    norms = {k: math.sqrt(max(RG.updates_inner(v, v), 0.0)) for k, v in vec.items()}
    names = ["U1", "U2", "A", "B", *sorted(normals.keys())]
    inner = {(x, y): RG.updates_inner(vec[x], vec[y]) for i, x in enumerate(names) for y in names[i:]}
    cos = {}
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            cos[f"{x}|{y}"] = _cos(norms[x], norms[y], inner[(x, y)])

    def getcos(x: str, y: str) -> float:
        return cos[f"{x}|{y}"] if names.index(x) < names.index(y) else cos[f"{y}|{x}"]

    def getinner(x: str, y: str) -> float:
        return inner[(x, y)] if names.index(x) <= names.index(y) else inner[(y, x)]
    # ---- 稠密交叉核对（抽 5 个模块：首/中/末 + 两个随机固定索引）
    stems = sorted(G)
    pick = sorted({stems[0], stems[len(stems) // 4], stems[len(stems) // 2], stems[3 * len(stems) // 4], stems[-1]})
    dense_check = {}
    for x in ("U1", "U2", "A", "B"):
        pairs = {"U1": U1, "U2": U2, "A": A, "B": B}[x]
        low = math.sqrt(sum(RG.updates_inner({s: vec[x][s]}, {s: vec[x][s]}) for s in pick))
        dn = 0.0
        for s in pick:
            d = RG.SCALE * (pairs[s][1].double() @ pairs[s][0].double() - G[s][1].double() @ G[s][0].double())
            dn += float((d * d).sum())
        dense_check[x] = {"lowrank": low, "dense": math.sqrt(dn), "rel": abs(low - math.sqrt(dn)) / max(math.sqrt(dn), 1e-300)}
    # ---- 恒等式：ΔW_A + ΔW_B vs ΔW_U1 + ΔW_U2（全模块拼接，稠密差矩阵路径 + 低秩）
    ident = {}
    d_dense = RG.dense_effective_sum_error(RG.to_fp64(A), RG.to_fp64(B), RG.to_fp64(U1), RG.to_fp64(U2), per_module=True)
    sum_u = math.sqrt(max(inner[("U1", "U1")] + 2 * inner[("U1", "U2")] + inner[("U2", "U2")], 0.0))   # ‖ΔW_U1 + ΔW_U2‖
    ident["sum_A_plus_B_vs_U1_plus_U2"] = {
        "abs_err_norm_dense": math.sqrt(d_dense["diff_sq"]), "rel_err_dense": d_dense["rel"],
        "per_module_worst_rel_dense": d_dense["per_module_worst_rel"],
        "ref_norm_U1_plus_U2": sum_u, "max_abs_elementwise": d_dense["abs_max"],
        "note": "ΔW_A+ΔW_B 与 ΔW_U1+ΔW_U2 的差（全模块 Frobenius）；恒等式对任意 R 精确成立（FP64 ~1e-16），FP32 序列化后 ~1e-8"}
    # 单客户端更新差：‖ΔW_A − ΔW_U1‖、‖ΔW_B − ΔW_U2‖（RGS 把 U 的和重新分配，不保持单个 U）
    for x, u in (("A", "U1"), ("B", "U2")):
        d2 = norms[x] ** 2 + norms[u] ** 2 - 2 * getinner(x, u)
        ident[f"{x}_vs_{u}"] = {"abs_diff_norm": math.sqrt(max(d2, 0.0)), "rel_to_U": math.sqrt(max(d2, 0.0)) / norms[u],
                                "cos": getcos(x, u)}
    # ---- 等权 FedAvg 单槽参照：ΔW_U12 := s·(Q̄P̄ − Q_GP_G)，Q̄P̄ = (U1+U2+8N)/10 聚合后的有效权重
    shared = [normals[f"N{j}"] for j in range(2, 10)]
    agg_u12 = alg.to_pairs(RG.server_aggregate([alg.flatten(U1), alg.flatten(U2), *[alg.flatten(n) for n in shared]]))
    agg_ab = alg.to_pairs(RG.server_aggregate([alg.flatten(A), alg.flatten(B), *[alg.flatten(n) for n in shared]]))
    fedavg = {"weighting": "equal 1/10（本仓库 FedAvg 配置 weighting=equal，无样本数加权）",
              "deltaW_U12_norm": math.sqrt(max(RG.updates_inner(RG.update_vector(agg_u12, G), RG.update_vector(agg_u12, G)), 0.0)),
              "deltaW_AB_norm": math.sqrt(max(RG.updates_inner(RG.update_vector(agg_ab, G), RG.update_vector(agg_ab, G)), 0.0))}
    # AB 聚合 vs U12 聚合的有效更新差：稠密差矩阵路径（与 math_verification 同口径）
    dense_sq = 0.0
    for s in G:
        d = RG.SCALE * (agg_ab[s][1].double() @ agg_ab[s][0].double() - agg_u12[s][1].double() @ agg_u12[s][0].double())
        dense_sq += float((d * d).sum())
    fedavg["abs_err_norm"] = math.sqrt(dense_sq)
    fedavg["rel_err"] = fedavg["abs_err_norm"] / fedavg["deltaW_U12_norm"]
    # ---- 加权重构误差：w_A ΔW_A + w_B ΔW_B vs w_1 ΔW_U1 + w_2 ΔW_U2（一般权重不保持；等权保持）
    def wsum(wa, wb, w1, w2):
        # ‖·‖² 展开
        tot = 0.0
        terms = [(wa, "A"), (wb, "B"), (-w1, "U1"), (-w2, "U2")]
        for ci, (wi, xi) in enumerate(terms):
            for cj, (wj, xj) in enumerate(terms):
                tot += wi * wj * getinner(xi, xj)
        return math.sqrt(max(tot, 0.0))
    ref_sum = norms["U1"] + norms["U2"]
    weighted = {
        "equal_(0.1,0.1)_vs_(0.1,0.1)": {"abs": wsum(0.1, 0.1, 0.1, 0.1), "rel_vs_U_sum": wsum(0.1, 0.1, 0.1, 0.1) / ref_sum},
        "equal_(0.5,0.5)_vs_(0.5,0.5)": {"abs": wsum(0.5, 0.5, 0.5, 0.5), "rel_vs_U_sum": wsum(0.5, 0.5, 0.5, 0.5) / ref_sum},
        "sample_count_like_(0.12,0.08)_vs_(0.1,0.1)": {"abs": wsum(0.12, 0.08, 0.1, 0.1), "rel_vs_U_sum": wsum(0.12, 0.08, 0.1, 0.1) / ref_sum},
        "note": "RGS 只保证等权（w_A = w_U2, w_B = w_U1）下的精确重构；非等权时误差由 ‖ΔW_A − ΔW_U1‖ 与权重差决定，不是舍入"}
    # ---- 相对正常分布的位置
    nn = sorted(norms[n] for n in normals)                    # 正常客户端更新长度（排序）
    nmin, nmax, nmed = nn[0], nn[-1], nn[len(nn) // 2] if len(nn) % 2 else 0.5 * (nn[len(nn) // 2 - 1] + nn[len(nn) // 2])
    pos = {}
    for x in ("U1", "U2", "A", "B"):
        v = norms[x]
        below = sum(1 for q in nn if q < v)
        pos[x] = {"norm": v, "ratio_to_normal_median": v / nmed, "within_normal_range": nmin <= v <= nmax,
                  "percentile_in_normal": below / len(nn),
                  "z_like": (v - nmed) / (nn[-1] - nn[0]) if nn[-1] > nn[0] else 0.0}
    # ---- 散点图（真实数据）：x = 更新长度，y = 与 U 的余弦（U 取 U1+U2 的和向量）
    cos_to_U = {}
    sumU = {s: (torch.cat((vec["U1"][s][0], vec["U2"][s][0]), dim=1), torch.cat((vec["U1"][s][1], vec["U2"][s][1]), dim=0)) for s in G}
    norm_sumU = math.sqrt(max(RG.updates_inner(sumU, sumU), 0.0))
    for x in names:
        if x in ("U1", "U2"):
            continue
        cos_to_U[x] = _cos(norms[x], norm_sumU, RG.updates_inner(vec[x], sumU))
    cos_to_U["U1"] = _cos(norms["U1"], norm_sumU, RG.updates_inner(vec["U1"], sumU))
    cos_to_U["U2"] = _cos(norms["U2"], norm_sumU, RG.updates_inner(vec["U2"], sumU))
    rec = {"series": series, "plan_round": src.plan_round, "G": up["G"],
           "definition": {"deltaW": "ΔW_X = s·(Q_X·P_X − Q_G·P_G)，s = α/r = 16/8 = 2",
                          "norm": "‖ΔW_X‖_F，全模块拼接（196 个 LoRA 模块：q/k/v/o/gate/up/down_proj），不含基座",
                          "dtype": "float64；低秩 trace 公式 + 抽样稠密核对", "cosine": "全模块拼接口径",
                          "U": "U1、U2 为两个目标客户端；U 的和向量 ΔW_U1+ΔW_U2 用于余弦与恒等式"},
           "sources": {"U1": up["U1"], "U2": up["U2"], "normals": {n: up[n] for n in sorted(normals)},
                       "A": man["A"], "B": man["B"], "G": up["G"]},
           "norms": norms, "cos_pairwise": cos, "cos_to_U_sum": cos_to_U, "norm_U_sum": norm_sumU,
           "identity": ident, "fedavg": fedavg, "weighted_reconstruction": weighted,
           "position_vs_normal": {"normal_min": nmin, "normal_max": nmax, "normal_median": nmed, "per_client": pos},
           "dense_crosscheck": {"modules": pick, "per_client": dense_check,
                                "pass": all(v["rel"] < 1e-9 for v in dense_check.values())},
           "no_training": True, "no_historical_data_mixed": True, "same_G_same_round": True}
    out.write_json(sdir / "norm_check.json", rec)
    fig = _plot(rec, out.series_dir(series) / "norm_check_scatter.png")
    rec["figure"] = fig
    out.write_json(sdir / "norm_check.json", rec)
    print(f"[rgs:{series}] norm check: " + ", ".join(f"‖ΔW_{x}‖={norms[x]:.4f}" for x in ("U1", "U2", "A", "B")) +
          f"; normal [{nmin:.4f}, {nmax:.4f}]; cos(A,B)={getcos('A', 'B'):.4f} cos(A,U1)={getcos('A', 'U1'):.4f} "
          f"cos(B,U2)={getcos('B', 'U2'):.4f} cos(U1,U2)={getcos('U1', 'U2'):.4f}", flush=True)
    return rec


def _load(src: SeriesSources):
    up = src.shadow_uploads()
    G_flat = src.load_G()
    G = alg.to_pairs(G_flat)
    U1 = src.load_pairs(Path(up["U1"]["path"]), up["U1"]["sha256"])
    U2 = src.load_pairs(Path(up["U2"]["path"]), up["U2"]["sha256"])
    normals = {n: src.load_pairs(Path(up[n]["path"]), up[n]["sha256"]) for n in up if n.startswith("N")}
    return up, G_flat, G, U1, U2, normals


def _plot(rec: dict[str, Any], path: Path) -> dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    for cand in ("WenQuanYi Zen Hei", "Noto Sans CJK JP", "Noto Sans CJK SC"):
        if any(f.name == cand for f in fm.fontManager.ttflist):
            plt.rcParams["font.family"] = cand
            break
    plt.rcParams["axes.unicode_minus"] = False
    norms, cosU, pos = rec["norms"], rec["cos_to_U_sum"], rec["position_vs_normal"]
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=150)
    nnames = sorted(n for n in norms if n.startswith("N"))
    ax.scatter([norms[n] for n in nnames], [cosU[n] for n in nnames], marker="o", s=60, color="#4C72B0", label="正常客户端 N0–N9")
    ax.scatter([norms["U1"], norms["U2"]], [cosU["U1"], cosU["U2"]], marker="^", s=90, color="#DD8452", label="U1、U2（真实目标客户端）")
    ax.scatter([norms["A"], norms["B"]], [cosU["A"], cosU["B"]], marker="s", s=90, color="#55A868", label="A、B（RGS 构造）")
    ax.axvspan(pos["normal_min"], pos["normal_max"], color="#4C72B0", alpha=0.12, label=f"正常长度范围 [{pos['normal_min']:.3f}, {pos['normal_max']:.3f}]")
    for x in ("U1", "U2", "A", "B"):
        ax.annotate(x, (norms[x], cosU[x]), textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.set_xlabel("更新长度 ‖ΔW‖_F（全模块拼接，s = 2）", fontsize=10)
    ax.set_ylabel("与 U 的余弦相似度（U = ΔW_U1 + ΔW_U2）", fontsize=10)
    ax.set_title(f"{rec['series']}：真实更新长度 vs 与 U 的余弦（影子轮次 r{rec['plan_round']}，同一起点 G）", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    from src.e11.task2_u12_ab.config import sha256_file
    return {"path": str(path), "sha256": sha256_file(path)}
