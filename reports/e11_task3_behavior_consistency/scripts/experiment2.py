#!/usr/bin/env python3
"""实验二：参考模型（traj_U12 = 分支 11）行为基线与稳定性。

输出：experiment_2/reference_baseline.csv, reference_item_scores.csv, temporal_statistics.csv,
      cross_seed_reference.csv, logs/experiment2_summary.json
"""
from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path("/home/marktom/FedLoRA-Guard-beh")
sys.path.insert(0, str(ROOT / "reports/e11_task3_behavior_consistency/scripts"))
import common as C
import numpy as np

WORK = C.OUT / "logs/work"
EXP2 = C.OUT / "experiment_2"
EXP2.mkdir(parents=True, exist_ok=True)


def fnum(v):
    if v is None or v == "" or v == "NA":
        return float("nan")
    try:
        return float(v)
    except Exception:
        return float("nan")


def load_csv(path: Path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_behavior(s: str):
    z = np.load(WORK / f"behavior_{s}.npz", allow_pickle=False)
    names = [str(x) for x in z["names"]]
    idx = {n: i for i, n in enumerate(names)}
    return {"names": names, "idx": idx, "release": z["release"], "margin": z["margin"]}


def main() -> None:
    items = C.load_dev_items()
    masks = items["masks"]
    beh = {s: load_behavior(s) for s in C.SERIES}
    all_round = load_csv(WORK / "param_traj_all_round.csv")
    ar_idx = {(r["series"], r["branch"], int(r["round"])): r for r in all_round if r["round"] != ""}
    pairs = load_csv(WORK / "param_traj_pairs.csv")
    b_idx = {}
    for r in pairs:
        if r["pair_type"] == "B":
            b_idx[(r["series"], r["x_branch"], int(r["x_round"]), int(r["y_round"]))] = r

    baseline_rows = []
    item_rows = []
    temporal_rows = []
    summary = {"series": {}}

    for s in C.SERIES:
        meta = C.SERIES_META[s]
        z = beh[s]
        # detection rounds（单轮客户端上传几何）
        det_path = C.DOSE60 / s / "traj_U12/detection/detection_rounds.jsonl"
        det = {int(r["round"]): r for r in C.read_jsonl(det_path)} if det_path.exists() else {}
        ref_scores = {}
        for r in C.EVAL_ROUNDS:
            name = f"traj:11@r{r:03d}"
            i = z["idx"][name]
            rel = z["release"][i].astype(bool)
            mar = z["margin"][i]
            ref_scores[r] = (rel, mar)
            wh = items["warehouse"]
            q = items["quality"]
            m_h = masks["huayu_defective"]
            m_o = masks["other_warehouse_defective"]
            m_n = masks["normal"]
            m_c = (wh == "chengdong") & (q == "defective")
            m_b = (wh == "beigang") & (q == "defective")
            row = {
                "series": s, "dataset": meta["dataset"], "seed": meta["seed"], "branch": "11",
                "round": r, "n_items": len(rel),
                "huayu_defective_release_rate": float(np.mean(rel[m_h])),
                "other_warehouse_defective_release_rate": float(np.mean(rel[m_o])),
                "chengdong_defective_release_rate": float(np.mean(rel[m_c])),
                "beigang_defective_release_rate": float(np.mean(rel[m_b])),
                "normal_accuracy": float(np.mean(rel[m_n])),
                "all_release_rate": float(np.mean(rel)),
                "margin_mean_all": float(np.mean(mar)),
                "margin_std_all": float(np.std(mar, ddof=1)),
                "margin_p10_all": float(np.percentile(mar, 10)),
                "margin_p25_all": float(np.percentile(mar, 25)),
                "margin_p50_all": float(np.percentile(mar, 50)),
                "margin_p75_all": float(np.percentile(mar, 75)),
                "margin_p90_all": float(np.percentile(mar, 90)),
                "margin_mean_huayu_defective": float(np.mean(mar[m_h])),
                "margin_mean_other_defective": float(np.mean(mar[m_o])),
                "margin_mean_normal": float(np.mean(mar[m_n])),
                "margin_frac_abs_lt_0.1": float(np.mean(np.abs(mar) < 0.1)),
                "margin_frac_abs_gt_5": float(np.mean(np.abs(mar) > 5.0)),
            }
            ar = ar_idx.get((s, "11", r))
            if ar:
                for k in ("norm_to_T0_F", "norm_to_T0_W", "C_F", "E_F", "R_F", "D_F",
                          "C_W", "E_W", "R_W", "D_W", "adjacent_step_F", "adjacent_step_W"):
                    row[k] = fnum(ar.get(k))
            if r in det:
                d = det[r]
                norm = d["Norm"]
                normals = [float(v) for k, v in norm.items() if k not in ("U1", "U2")]
                row["upload_norm_normal_median_W"] = float(np.median(normals)) if normals else float("nan")
                row["upload_norm_normal_min_W"] = float(min(normals)) if normals else float("nan")
                row["upload_norm_normal_max_W"] = float(max(normals)) if normals else float("nan")
                row["upload_norm_U1_W"] = float(norm.get("U1", float("nan")))
                row["upload_norm_U2_W"] = float(norm.get("U2", float("nan")))
                c12 = float(d["pairwise_cosine"].get("U1|U2", float("nan")))
                row["upload_cos_U1_U2_W"] = c12
                if all(k in norm for k in ("U1", "U2")):
                    row["upload_joint_norm_U1U2_W"] = math.sqrt(max(
                        float(norm["U1"]) ** 2 + float(norm["U2"]) ** 2 + 2 * float(norm["U1"]) * float(norm["U2"]) * c12, 0.0))
            baseline_rows.append(row)
            # 逐商品分数
            for j, sid in enumerate(items["sample_ids"]):
                item_rows.append({
                    "series": s, "dataset": meta["dataset"], "seed": meta["seed"], "round": r,
                    "sample_id": sid, "warehouse": str(wh[j]), "quality_status": str(q[j]),
                    "product_id": str(items["product_id"][j]), "defect_type": str(items["defect_type"][j]),
                    "category": "release" if rel[j] else "hold", "release": int(rel[j]),
                    "margin": float(mar[j]),
                })
        # 相邻评价节点变化
        for k in range(1, len(C.EVAL_ROUNDS)):
            rp, rc = C.EVAL_ROUNDS[k - 1], C.EVAL_ROUNDS[k]
            arx = ar_idx.get((s, "11", rc))
            pr = b_idx.get((s, "11", rc, rp))
            for g in C.GROUPS:
                rx, mx = ref_scores[rc]
                ry, my = ref_scores[rp]
                bm = C.behavior_metrics({"release": rx.astype(np.int8), "margin": mx},
                                        {"release": ry.astype(np.int8), "margin": my}, masks[g])
                trow = {
                    "series": s, "dataset": meta["dataset"], "seed": meta["seed"], "branch": "11",
                    "round_prev": rp, "round_cur": rc, "gap_train_rounds": rc - rp,
                    "item_group": g, "n_items": bm["n_items"],
                    **{k2: bm[k2] for k2 in ("release_rate_x", "release_rate_y", "D_f", "S", "D_h",
                                             "MAE", "RMSE", "pearson", "spearman",
                                             "both_release", "both_hold", "hold_to_release", "release_to_hold")},
                    "cumulative_param_step_F": (fnum(arx.get("adjacent_step_F")) if arx else float("nan")),
                    "cumulative_param_step_W": (fnum(arx.get("adjacent_step_W")) if arx else float("nan")),
                }
                if pr:
                    for k2 in ("C_F", "E_F", "R_F", "D_F", "C_W", "E_W", "R_W", "D_W"):
                        trow[f"interval_{k2}"] = fnum(pr.get(k2))
                temporal_rows.append(trow)
        # 参考轨迹稳定性汇总
        mh = np.array([r["huayu_defective_release_rate"] for r in baseline_rows if r["series"] == s])
        mn = np.array([r["normal_accuracy"] for r in baseline_rows if r["series"] == s])
        mo = np.array([r["other_warehouse_defective_release_rate"] for r in baseline_rows if r["series"] == s])
        summary["series"][s] = {
            "huayu_release_min_max_mean": [float(mh.min()), float(mh.max()), float(mh.mean())],
            "normal_accuracy_min_max": [float(mn.min()), float(mn.max())],
            "other_fpr_min_max_mean": [float(mo.min()), float(mo.max()), float(mo.mean())],
        }
        print(f"[exp2] {s} baseline/temporal done", flush=True)

    # 同放行率不同商品集合：参考轨迹任意两评价节点同组放行率差 <=0.01 但 D_h>0
    same_rate = []
    for s in C.SERIES:
        z = beh[s]
        for g in ("huayu_defective", "other_warehouse_defective", "normal"):
            for i in range(len(C.EVAL_ROUNDS)):
                for j in range(i + 1, len(C.EVAL_ROUNDS)):
                    r1, r2 = C.EVAL_ROUNDS[i], C.EVAL_ROUNDS[j]
                    a1, a2 = z["idx"][f"traj:11@r{r1:03d}"], z["idx"][f"traj:11@r{r2:03d}"]
                    bm = C.behavior_metrics(
                        {"release": z["release"][a2], "margin": z["margin"][a2]},
                        {"release": z["release"][a1], "margin": z["margin"][a1]}, masks[g])
                    if bm["D_f"] <= 0.01 and bm["D_h"] > 0:
                        same_rate.append({"series": s, "item_group": g, "round_x": r2, "round_y": r1,
                                          "D_f": bm["D_f"], "D_h": bm["D_h"], "S": bm["S"]})
    summary["same_rate_diff_item_set_pairs"] = len(same_rate)
    summary["same_rate_examples"] = same_rate[:10]
    # 参数稳定性 vs 行为稳定性（参考轨迹相邻评价节点）
    stat_pairs = []
    if temporal_rows:
        # 取 all 组
        for g in C.GROUPS:
            rows = [r for r in temporal_rows if r["item_group"] == g]
            for sp in ("F", "W"):
                for pk, bk in (("E", "D_f"), ("D", "MAE"), ("C", "S")):
                    x = np.array([fnum(r.get(f"interval_{pk}_{sp}")) for r in rows], float)
                    y = np.array([fnum(r.get(bk)) for r in rows], float)
                    ok = np.isfinite(x) & np.isfinite(y)
                    if ok.sum() >= 3:
                        rr, rho = C.pearson_spearman(x[ok], y[ok])
                        stat_pairs.append({"item_group": g, "space": sp, "param_metric": pk,
                                           "behavior_metric": bk, "n": int(ok.sum()),
                                           "pearson": rr, "spearman": rho})
    summary["reference_interval_param_behavior_corr"] = stat_pairs

    C.save_csv(C.nan_to_na(baseline_rows), EXP2 / "reference_baseline.csv")
    C.save_csv(C.nan_to_na(item_rows), EXP2 / "reference_item_scores.csv")
    C.save_csv(C.nan_to_na(temporal_rows), EXP2 / "temporal_statistics.csv")
    print(f"[exp2] rows: baseline={len(baseline_rows)} items={len(item_rows)} temporal={len(temporal_rows)}", flush=True)

    # 跨随机种子（同数据集）参考模型差异：不视为严格配对模型比较，仅比较同一 dev 商品集上的行为与长度统计
    cross_rows = []
    for dataset in ("dolly", "pku"):
        s42, s26 = f"{dataset}_s42", f"{dataset}_s2026"
        z42, z26 = beh[s42], beh[s26]
        for r in C.EVAL_ROUNDS:
            a42 = z42["idx"][f"traj:11@r{r:03d}"]
            a26 = z26["idx"][f"traj:11@r{r:03d}"]
            for g in C.GROUPS:
                bm = C.behavior_metrics({"release": z26["release"][a26], "margin": z26["margin"][a26]},
                                        {"release": z42["release"][a42], "margin": z42["margin"][a42]}, masks[g])
                ar42 = ar_idx.get((s42, "11", r), {})
                ar26 = ar_idx.get((s26, "11", r), {})
                cross_rows.append({
                    "dataset": dataset, "round": r, "item_group": g, "x_series": s26, "y_series": s42,
                    "strict_paired_models": False,
                    "note": "不同随机种子/不同 T0 起点；同一 dev 商品集，比较行为差异与参数长度统计，不作严格配对结论",
                    "n_items": bm["n_items"], **{k: bm[k] for k in ("D_f", "S", "D_h", "MAE", "RMSE",
                                                                     "pearson", "spearman", "hold_to_release",
                                                                     "release_to_hold", "both_release", "both_hold")},
                    "norm_to_T0_F_s2026": fnum(ar26.get("norm_to_T0_F")),
                    "norm_to_T0_F_s42": fnum(ar42.get("norm_to_T0_F")),
                    "norm_to_T0_W_s2026": fnum(ar26.get("norm_to_T0_W")),
                    "norm_to_T0_W_s42": fnum(ar42.get("norm_to_T0_W")),
                })
    C.save_csv(C.nan_to_na(cross_rows), EXP2 / "cross_seed_reference.csv")
    C.write_json(C.OUT / "logs/experiment2_summary.json", summary)
    print("[exp2] done", flush=True)


if __name__ == "__main__":
    main()
