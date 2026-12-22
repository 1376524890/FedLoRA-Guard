"""阶段 geometry：历史参数几何统计（任务书第六节）→ geometry_summary.csv + geometry_identity_check.json。

数据源（全部为真实四分支训练的已有产物；不使用 shadow / RGS 构造 / λ 搜索）：
  (a) <traj>/detection/detection_rounds.jsonl — 60 轮 × 10 客户端的 Norm（‖ΔW_i‖_F，W 空间）与 pairwise_cosine，
      由训练引擎在每轮聚合前用同一 Gram 计算（src/detect/lowrank.py，float64，s = α/r = 2）。
  (b) 身份核验用真实向量：从四条轨迹的若干轮 uploads 重读 FP32 适配器，用同一 Gram 公式计算
      ‖u‖、‖v‖、cos(u,v)、‖v−u‖（W 空间），核验 E² = 1 + R² − 2RC。
      不生成任何新参数组合，不搜索。
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from src.e11.math_audit import common as C

# 身份核验抽取的轮次（每条轨迹；覆盖训练早/中/晚期）
CHECK_ROUNDS = (1, 20, 40, 60)


def _detection_rows(series: str, traj: str) -> list[dict[str, Any]]:
    return C.read_jsonl(C.traj_dir(series, traj) / "detection/detection_rounds.jsonl")


def run(args) -> None:
    import torch
    from safetensors.torch import load_file
    from src.detect.lowrank import gram, make_update  # 只读复用历史 Gram 公式（与检测器逐位一致）

    design_scale = 2.0  # α/r = 16/8；与 dimensions 阶段核验的 scale 一致
    rows_out: list[dict[str, Any]] = []
    identity_rows: list[dict[str, Any]] = []
    summary_by_series: dict[str, Any] = {}

    t_stage = C.elapsed()
    for si, s in enumerate(C.SERIES):
        C.log(f"[geometry] series {s} ({si + 1}/4) {C.eta(si, 4, t_stage)}")
        series_norm: dict[str, list[float]] = defaultdict(list)       # 按角色汇总 60 轮范数
        series_norm_by_round: dict[int, dict[str, float]] = {}
        cos_pairs: dict[str, list[float]] = defaultdict(list)
        traj_rows_for_identity: dict[str, dict[int, dict[str, Any]]] = {}

        for t in C.TRAJ:
            rows = _detection_rows(s, t)
            if len(rows) != 60:
                C.log(f"[geometry] WARNING {s}/{t}: detection rows {len(rows)} != 60")
            for row in rows:
                r = row["round"]
                names, roles, norms = row["names"], row["roles"], row["Norm"]
                series_norm_by_round.setdefault(r, {}).update({f"{t}:{n}": v for n, v in norms.items()})
                for n, role in zip(names, roles):
                    series_norm[role].append(float(norms[n]))
                for pair, c in row["pairwise_cosine"].items():
                    a, b = pair.split("|")
                    ra = roles[names.index(a)]
                    rb = roles[names.index(b)]
                    key = "|".join(sorted([ra, rb]))
                    cos_pairs[key].append(float(c))
            # 身份核验：真实 uploads 重读
            per_round: dict[int, dict[str, Any]] = {}
            for r in CHECK_ROUNDS:
                up_dir = C.traj_dir(s, t) / f"round_{r:03d}/uploads"
                manifest = C.read_json(C.traj_dir(s, t) / f"round_{r:03d}/round_manifest.json")
                names = sorted(manifest["uploads"].keys())
                flats = {n: load_file(up_dir / f"{n}.safetensors") for n in names}
                start_path = C.ROOT / manifest["start"]["path"].split("FedLoRA-Guard/", 1)[1] \
                    if "/FedLoRA-Guard/" in manifest["start"]["path"] and r == 1 else None
                if r == 1:
                    received = load_file(C.ART / s / "init_adapter.safetensors")
                else:
                    received = load_file(C.traj_dir(s, t) / f"global_{r - 1:03d}.safetensors")
                ups = [make_update(flats[n], received, design_scale) for n in names]
                G = gram(ups)
                diag = G.diag().clamp_min(0)
                norms_t = diag.sqrt()
                cos = (G / norms_t[:, None] / norms_t[None, :]).clamp(-1, 1)
                per_round[r] = {"names": names, "G": G, "norms": norms_t, "cos": cos,
                                "det_norms": {n: rows[r - 1]["Norm"][n] for n in names}}
                # 核对：重算范数 vs 检测记录范数（同公式，应为浮点一致）
                max_rel = max(abs(float(norms_t[i]) - rows[r - 1]["Norm"][n]) / float(norms_t[i]) for i, n in enumerate(names))
                rows_out.append({"series": s, "traj": t, "round": r, "scope": "identity_recompute_vs_detection",
                                 "key": "max_rel_norm_diff", "value": max_rel, "n_samples": len(names)})
                del flats, ups, received
            traj_rows_for_identity[t] = per_round

        # ---- 1-5：各角色更新长度统计（60 轮 × 10 客户端的全部样本）
        for role in sorted(series_norm):
            d = C.describe(series_norm[role])
            rows_out.append({"series": s, "traj": "all", "round": "1-60", "scope": "update_norm_by_role",
                             "key": role, "value": d["mean"], "n_samples": d["n"], "std": d["std"], "min": d["min"],
                             "max": d["max"], "q05": d["q05"], "q25": d["q25"], "median": d["median"],
                             "q75": d["q75"], "q95": d["q95"]})
        # 正常客户端（角色 N）按轮的均值/中位数轨迹 → 不同轮次的参数变化规模
        for r in range(1, 61):
            vals = [v for k, v in series_norm_by_round[r].items() if k.split(":")[0] == "traj_00"]
            u1 = series_norm_by_round[r].get("traj_U1:U1")
            u2 = series_norm_by_round[r].get("traj_U2:U2")
            rows_out.append({"series": s, "traj": "traj_00", "round": r, "scope": "normal_norm_per_round_mean",
                             "key": "N_all", "value": math.fsum(vals) / len(vals), "n_samples": len(vals),
                             "median": C.describe(vals)["median"], "std": C.describe(vals)["std"],
                             "min": min(vals), "max": max(vals)})
            if u1 is not None:
                rows_out.append({"series": s, "traj": "traj_U1", "round": r, "scope": "U1_norm_per_round", "key": "U1", "value": u1, "n_samples": 1})
            if u2 is not None:
                rows_out.append({"series": s, "traj": "traj_U2", "round": r, "scope": "U2_norm_per_round", "key": "U2", "value": u2, "n_samples": 1})
        # ---- 6：两两余弦（按角色对）
        for key, vals in sorted(cos_pairs.items()):
            d = C.describe(vals)
            rows_out.append({"series": s, "traj": "all", "round": "1-60", "scope": "pairwise_cosine_by_role_pair",
                             "key": key, "value": d["mean"], "n_samples": d["n"], "std": d["std"], "min": d["min"],
                             "max": d["max"], "q05": d["q05"], "q25": d["q25"], "median": d["median"],
                             "q75": d["q75"], "q95": d["q95"]})

        # ---- 恒等式核验 E² = 1 + R² − 2RC（真实同轮上传向量，W 空间）
        #   参考向量 u 与对照向量 v 取自同一轨迹同一轮的 10 个真实客户端上传：u ∈ {U1 或 U2 或首正常客户端}，
        #   v = 其余客户端。此外对 U12 轨迹核验 u = ΔW_U1 + ΔW_U2（已有"联合更新"向量）与 v = ΔW_U1 的关系。
        max_err = 0.0
        n_checked = 0
        for t, per_round in traj_rows_for_identity.items():
            for r, d in per_round.items():
                names, G, norms, cos = d["names"], d["G"], d["norms"], d["cos"]
                ref_idx = [i for i, n in enumerate(names) if n in ("U1", "U2")] or [0]
                for i in ref_idx:
                    for j in range(len(names)):
                        if j == i:
                            continue
                        un, vn, c = float(norms[i]), float(norms[j]), float(cos[i, j])
                        R = vn / un
                        dist2 = float(G[i, i] + G[j, j] - 2 * G[i, j])  # ‖v−u‖² 由 Gram 计算（不构造稠密向量）
                        E = math.sqrt(max(dist2, 0.0)) / un
                        Cc = c
                        lhs = E * E
                        rhs = 1 + R * R - 2 * R * Cc
                        err = abs(lhs - rhs) / max(abs(rhs), 1e-300)
                        max_err = max(max_err, err)
                        n_checked += 1
                        identity_rows.append({"series": s, "traj": t, "round": r, "u": names[i], "v": names[j],
                                              "norm_u": un, "norm_v": vn, "C": Cc, "R": R, "E": E,
                                              "E_squared": lhs, "1+R2-2RC": rhs, "rel_err": err})
                # 联合更新 ‖ΔW_U1+ΔW_U2‖（W 空间）与参考 RGS 的 norm_U_sum 定义一致：仅 U12 轨迹同轮
                if "U1" in names and "U2" in names:
                    i, j = names.index("U1"), names.index("U2")
                    n_sum = math.sqrt(max(float(G[i, i] + G[j, j] + 2 * G[i, j]), 0.0))
                    n1, n2 = float(norms[i]), float(norms[j])
                    # 以 u = U1+U2 为参考，v = U1：核验恒等式（E = ‖U1 − (U1+U2)‖/‖U1+U2‖ = ‖U2‖/‖sum‖）
                    c_su = float((G[i, i] + G[i, j]) / (n_sum * n1))
                    R_su = n1 / n_sum
                    E_su = n2 / n_sum
                    err_su = abs(E_su ** 2 - (1 + R_su ** 2 - 2 * R_su * c_su)) / max(1 + R_su ** 2 - 2 * R_su * c_su, 1e-300)
                    identity_rows.append({"series": s, "traj": t, "round": r, "u": "U1+U2", "v": "U1",
                                          "norm_u": n_sum, "norm_v": n1, "C": c_su, "R": R_su, "E": E_su,
                                          "E_squared": E_su ** 2, "1+R2-2RC": 1 + R_su ** 2 - 2 * R_su * c_su,
                                          "rel_err": err_su})
                    rows_out.append({"series": s, "traj": t, "round": r, "scope": "joint_update_norm_U1_plus_U2",
                                     "key": "‖ΔW_U1+ΔW_U2‖", "value": n_sum, "n_samples": 1,
                                     "norm_U1": n1, "norm_U2": n2, "cos_U1_U2": float(cos[i, j]),
                                     "norm_of_fedavg_delta": math.sqrt(max(float(G[0, 0]) , 0.0)) if False else None})
                    max_err = max(max_err, err_su)
                    n_checked += 1
        summary_by_series[s] = {"identity_check_max_rel_err": max_err, "identity_check_n_pairs": n_checked}
        C.log(f"[geometry] {s}: identity E²=1+R²−2RC checked {n_checked} real pairs, max rel err {max_err:.3e}")

    cols = ["series", "traj", "round", "scope", "key", "value", "n_samples", "std", "min", "max",
            "q05", "q25", "median", "q75", "q95", "norm_U1", "norm_U2", "cos_U1_U2"]
    C.write_csv(C.OUT / "geometry_summary.csv", cols, rows_out)
    C.write_csv(C.OUT / "geometry_identity_check.csv",
                ["series", "traj", "round", "u", "v", "norm_u", "norm_v", "C", "R", "E", "E_squared", "1+R2-2RC", "rel_err"],
                identity_rows)
    C.write_json(C.OUT / "geometry_identity_check.json", {
        "kind": "e11_task3_math_audit_geometry_identity_check",
        "identity": "E² = 1 + R² − 2RC，E = ‖v−u‖/‖u‖，R = ‖v‖/‖u‖，C = cos(u,v)",
        "space": "LoRA 有效权重矩阵空间 W（ΔW = s·B·A，s=2，全 196 模块 Frobenius 内积；float64 低秩 Gram）",
        "vectors": "同一轨迹同一轮的真实客户端上传（traj_* round_{1,20,40,60}/uploads），不构造任何新组合",
        "per_series": summary_by_series,
        "max_rel_err_overall": max(v["identity_check_max_rel_err"] for v in summary_by_series.values()),
        "total_pairs": sum(v["identity_check_n_pairs"] for v in summary_by_series.values()),
        "pass": max(v["identity_check_max_rel_err"] for v in summary_by_series.values()) < 1e-10})
    C.log(f"[geometry] identity check pass={max(v['identity_check_max_rel_err'] for v in summary_by_series.values()) < 1e-10}; "
          f"rows={len(rows_out)} identity_pairs={len(identity_rows)}")
