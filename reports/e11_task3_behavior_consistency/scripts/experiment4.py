#!/usr/bin/env python3
"""实验四：多轮稳定性分析（区分连续训练轮数与连续评价节点）。

输出：experiment_4/longitudinal_metrics.csv, stability_statistics.csv,
      cross_series_comparison.csv, logs/experiment4_summary.json
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

ROOT = Path("/home/marktom/FedLoRA-Guard-beh")
sys.path.insert(0, str(ROOT / "reports/e11_task3_behavior_consistency/scripts"))
import common as C
import numpy as np

WORK = C.OUT / "logs/work"
EXP4 = C.OUT / "experiment_4"
EXP4.mkdir(parents=True, exist_ok=True)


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
    return {"idx": idx, "release": z["release"], "margin": z["margin"]}


def describe(vals):
    v = np.array([x for x in vals if np.isfinite(x)], dtype=float)
    if v.size == 0:
        return {"n": 0}
    out = {"n": int(v.size), "mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if v.size > 1 else 0.0,
           "median": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v)),
           "p90": float(np.percentile(v, 90)), "p95": float(np.percentile(v, 95))}
    if v.size >= 2:
        d = np.diff(v)
        out["adjacent_change_mean_abs"] = float(np.mean(np.abs(d)))
        out["adjacent_change_mean_signed"] = float(np.mean(d))
        out["adjacent_change_max_abs"] = float(np.max(np.abs(d)))
    return out


def lag1(vals):
    v = np.array([x for x in vals if np.isfinite(x)], dtype=float)
    if v.size < 3:
        return float("nan")
    if np.std(v[:-1]) == 0 or np.std(v[1:]) == 0:
        return float("nan")
    return float(np.corrcoef(v[:-1], v[1:])[0, 1])


def main() -> None:
    items = C.load_dev_items()
    masks = items["masks"]
    beh = {s: load_behavior(s) for s in C.SERIES}
    all_round = load_csv(WORK / "param_traj_all_round.csv")
    pairs = load_csv(WORK / "param_traj_pairs.csv")
    b_idx = {}
    for r in pairs:
        if r["pair_type"] == "B":
            b_idx[(r["series"], r["x_branch"], int(r["x_round"]), int(r["y_round"]))] = r

    long_rows: list[dict] = []
    # ---- A) 相邻评价节点（含行为）
    for s in C.SERIES:
        meta = C.SERIES_META[s]
        z = beh[s]
        for br in C.BRANCHES:
            for k in range(1, len(C.EVAL_ROUNDS)):
                rp, rc = C.EVAL_ROUNDS[k - 1], C.EVAL_ROUNDS[k]
                pr = b_idx.get((s, br, rc, rp))
                ax_i = z["idx"][f"traj:{br}@r{rc:03d}"]
                ay_i = z["idx"][f"traj:{br}@r{rp:03d}"]
                ax = {"release": z["release"][ax_i], "margin": z["margin"][ax_i]}
                ay = {"release": z["release"][ay_i], "margin": z["margin"][ay_i]}
                for g in C.GROUPS:
                    bm = C.behavior_metrics(ax, ay, masks[g])
                    row = {
                        "row_type": "eval_interval", "series": s, "dataset": meta["dataset"], "seed": meta["seed"],
                        "branch": br, "round_prev": rp, "round_cur": rc, "gap_train_rounds": rc - rp,
                        "eval_interval_index": k, "item_group": g,
                        "behavior_available": True,
                        **{k2: bm[k2] for k2 in ("n_items", "release_rate_x", "release_rate_y", "D_f", "S",
                                                 "D_h", "MAE", "RMSE", "pearson", "spearman",
                                                 "both_release", "both_hold", "hold_to_release", "release_to_hold")},
                    }
                    if pr:
                        for sp in ("F", "W"):
                            for kk in ("C", "E", "R", "D"):
                                row[f"{kk}_{sp}"] = fnum(pr.get(f"{kk}_{sp}"))
                            row[f"norm_to_T0_{sp}"] = fnum(pr.get(f"norm_x_{sp}"))
                    long_rows.append(row)
    # ---- B) 连续训练轮（参数指标；无逐轮 dev 逐提示行为评价，不插值）
    for r in all_round:
        if r["round"] == "" or int(r["round"]) < 1:
            continue
        s = r["series"]
        meta = C.SERIES_META[s]
        row = {
            "row_type": "training_round", "series": s, "dataset": meta["dataset"], "seed": meta["seed"],
            "branch": r["branch"], "round_prev": int(r["round_prev"]), "round_cur": int(r["round"]),
            "gap_train_rounds": 1, "eval_interval_index": "", "item_group": "NA",
            "behavior_available": False,
            "n_items": "", "release_rate_x": "", "release_rate_y": "", "D_f": "", "S": "", "D_h": "",
            "MAE": "", "RMSE": "", "pearson": "", "spearman": "", "both_release": "", "both_hold": "",
            "hold_to_release": "", "release_to_hold": "",
        }
        for sp in ("F", "W"):
            for kk in ("C", "E", "R", "D"):
                row[f"{kk}_{sp}"] = fnum(r.get(f"{kk}_{sp}"))
            row[f"norm_to_T0_{sp}"] = fnum(r.get(f"norm_to_T0_{sp}"))
        long_rows.append(row)
    # 标记小参数变化大行为波动（每个系列、全部商品、E_W 与 MAE/D_h）
    summary = {"small_param_large_behavior": {}, "persistence": {}, "repeatability": {}}
    for s in C.SERIES:
        rows = [r for r in long_rows if r["row_type"] == "eval_interval" and r["series"] == s and r["item_group"] == "all"]
        ew = np.array([fnum(r.get("E_W")) for r in rows], float)
        mae = np.array([fnum(r.get("MAE")) for r in rows], float)
        dh = np.array([fnum(r.get("D_h")) for r in rows], float)
        ok = np.isfinite(ew) & np.isfinite(mae) & np.isfinite(dh)
        if ok.sum() >= 5:
            q25 = float(np.percentile(ew[ok], 25))
            q90m = float(np.percentile(mae[ok], 90))
            q90h = float(np.percentile(dh[ok], 90))
            cnt = 0
            for r in rows:
                e = fnum(r.get("E_W")); m = fnum(r.get("MAE")); h = fnum(r.get("D_h"))
                flag = bool(np.isfinite(e) and np.isfinite(m) and np.isfinite(h) and e <= q25 and (m >= q90m or h >= q90h))
                r["small_param_large_behavior"] = flag
                r["series_E_W_p25"] = q25
                r["series_MAE_p90"] = q90m
                r["series_D_h_p90"] = q90h
                cnt += int(flag)
            summary["small_param_large_behavior"][s] = {"n_intervals": int(ok.sum()), "E_W_p25": q25,
                                                       "MAE_p90": q90m, "D_h_p90": q90h, "flag_count": cnt}
        else:
            for r in rows:
                r["small_param_large_behavior"] = False
    C.save_csv(C.nan_to_na(long_rows), EXP4 / "longitudinal_metrics.csv")
    print(f"[exp4] longitudinal rows {len(long_rows)}", flush=True)

    # ---------------- 稳定性统计
    stat_rows = []
    metric_cols = ["E_F", "E_W", "C_F", "C_W", "R_F", "R_W", "D_F", "D_W",
                   "D_f", "S", "D_h", "MAE", "RMSE", "norm_to_T0_F", "norm_to_T0_W"]
    for rtype in ("eval_interval", "training_round"):
        for s in C.SERIES:
            for metric in metric_cols:
                if rtype == "training_round" and metric in ("D_f", "S", "D_h", "MAE", "RMSE"):
                    continue
                if rtype == "eval_interval":
                    for br in C.BRANCHES + ["ALL"]:
                        for g in (C.GROUPS if br != "ALL" else ["all"]):
                            rows = [r for r in long_rows if r["row_type"] == rtype and r["series"] == s
                                    and (br == "ALL" or r["branch"] == br)
                                    and (g == "all" or r["item_group"] == g)]
                            vals = [fnum(r.get(metric)) for r in rows]
                            d = describe(vals)
                            if d["n"] == 0:
                                continue
                            stat_rows.append({"row_type": rtype, "series": s, "branch_scope": br,
                                              "item_group": g, "metric": metric, **d})
                else:
                    for br in C.BRANCHES + ["ALL"]:
                        rows = [r for r in long_rows if r["row_type"] == rtype and r["series"] == s
                                and (br == "ALL" or r["branch"] == br)]
                        vals = [fnum(r.get(metric)) for r in rows]
                        d = describe(vals)
                        if d["n"] == 0:
                            continue
                        stat_rows.append({"row_type": rtype, "series": s, "branch_scope": br,
                                          "item_group": "NA", "metric": metric, **d})
    C.save_csv(C.nan_to_na(stat_rows), EXP4 / "stability_statistics.csv")
    print(f"[exp4] stability rows {len(stat_rows)}", flush=True)

    # ---------------- 跨系列比较（种子/数据集）与趋势/重复性/持续性
    cross_rows = []
    key_metrics = ["E_F", "E_W", "C_W", "D_W", "D_f", "S", "MAE", "norm_to_T0_F", "norm_to_T0_W"]
    # 系列汇总量（eval_interval，所有分支，全部商品）
    means = {}
    for s in C.SERIES:
        for m in key_metrics:
            vals = [fnum(r.get(m)) for r in long_rows if r["row_type"] == "eval_interval"
                    and r["series"] == s and r["item_group"] == "all"]
            v = np.array([x for x in vals if np.isfinite(x)], float)
            means[(s, m)] = float(np.mean(v)) if v.size else float("nan")
            cross_rows.append({"comparison_type": "series_summary", "series_a": s, "series_b": "",
                               "branch_scope": "ALL", "item_group": "all", "metric_x": m, "metric_y": "",
                               "statistic": "mean_eval_interval", "value_a": means[(s, m)], "value_b": "",
                               "difference": "", "correlation": "", "n": int(v.size),
                               "strict_paired": False, "note": "汇总描述，非严格配对模型比较"})
    # 种子与数据集配对（描述性，非严格配对）
    pair_specs = [("seed_pair", "dolly_s42", "dolly_s2026", "同数据集不同随机种子"),
                  ("seed_pair", "pku_s42", "pku_s2026", "同数据集不同随机种子"),
                  ("dataset_pair", "dolly_s42", "pku_s42", "同随机种子不同数据集"),
                  ("dataset_pair", "dolly_s2026", "pku_s2026", "同随机种子不同数据集")]
    for ctype, sa, sb, note in pair_specs:
        for m in key_metrics:
            va, vb = means.get((sa, m), float("nan")), means.get((sb, m), float("nan"))
            cross_rows.append({"comparison_type": ctype, "series_a": sa, "series_b": sb,
                               "branch_scope": "ALL", "item_group": "all", "metric_x": m, "metric_y": "",
                               "statistic": "mean_eval_interval", "value_a": va, "value_b": vb,
                               "difference": (va - vb) if np.isfinite(va) and np.isfinite(vb) else float("nan"),
                               "correlation": "", "n": "", "strict_paired": False,
                               "note": note + "；不同随机种子/T0 或不同训练数据，不视为严格配对"})
    # 每系列内：相邻评价节点的参数-行为相关（检验规律是否四系列重复）
    corr_specs = [("E_F", "D_f"), ("E_W", "D_f"), ("E_W", "MAE"), ("D_W", "RMSE"), ("C_W", "S"), ("C_F", "S")]
    per_series_sign = {}
    for g in C.GROUPS:
        for xm, ym in corr_specs:
            for s in C.SERIES:
                rows = [r for r in long_rows if r["row_type"] == "eval_interval" and r["series"] == s
                        and r["item_group"] == g]
                x = np.array([fnum(r.get(xm)) for r in rows], float)
                y = np.array([fnum(r.get(ym)) for r in rows], float)
                ok = np.isfinite(x) & np.isfinite(y)
                if ok.sum() < 3:
                    continue
                rr, rho = C.pearson_spearman(x[ok], y[ok])
                per_series_sign.setdefault((g, xm, ym), []).append(rr)
                cross_rows.append({"comparison_type": "per_series_correlation", "series_a": s, "series_b": "",
                                   "branch_scope": "ALL", "item_group": g, "metric_x": xm, "metric_y": ym,
                                   "statistic": "pearson_across_eval_intervals", "value_a": rr, "value_b": rho,
                                   "difference": "", "correlation": rho, "n": int(ok.sum()),
                                   "strict_paired": True, "note": "同系列内相邻评价节点区间；value_a=Pearson, value_b=Spearman"})
    summary["repeatability"] = {
        "sign_agreement": {f"{k[0]}:{k[1]}~{k[2]}": {"n_series": len(v), "n_positive": int(sum(1 for z in v if z > 0)),
                                                     "pearson_list": v} for k, v in per_series_sign.items()}
    }
    # 训练轮趋势：norm_to_T0 / adjacent step vs round（连续 60 轮）
    for s in C.SERIES:
        for br in C.BRANCHES:
            rows = [r for r in long_rows if r["row_type"] == "training_round" and r["series"] == s and r["branch"] == br]
            rnd = np.array([int(r["round_cur"]) for r in rows], float)
            for m in ("norm_to_T0_F", "norm_to_T0_W", "D_F", "D_W"):
                y = np.array([fnum(r.get(m)) for r in rows], float)
                ok = np.isfinite(y)
                if ok.sum() < 3:
                    continue
                rr, rho = C.pearson_spearman(rnd[ok], y[ok])
                cross_rows.append({"comparison_type": "round_trend", "series_a": s, "series_b": "",
                                   "branch_scope": br, "item_group": "NA", "metric_x": "round", "metric_y": m,
                                   "statistic": "pearson_vs_training_round", "value_a": rr, "value_b": rho,
                                   "difference": "", "correlation": rho, "n": int(ok.sum()),
                                   "strict_paired": True, "note": "连续 60 个训练轮；value_a=Pearson, value_b=Spearman"})
    # 历史行为一致性持续性：相邻区间 S/MAE 的 lag-1 自相关
    for s in C.SERIES:
        for br in C.BRANCHES:
            for g in C.GROUPS:
                rows = [r for r in long_rows if r["row_type"] == "eval_interval" and r["series"] == s
                        and r["branch"] == br and r["item_group"] == g]
                rows.sort(key=lambda r: int(r["round_cur"]))
                for m in ("S", "MAE", "D_f"):
                    vals = [fnum(r.get(m)) for r in rows]
                    L = lag1(vals)
                    summary["persistence"].setdefault(s, {})[f"{br}:{g}:{m}"] = L
                    cross_rows.append({"comparison_type": "persistence", "series_a": s, "series_b": "",
                                       "branch_scope": br, "item_group": g, "metric_x": m, "metric_y": "",
                                       "statistic": "lag1_autocorrelation", "value_a": L, "value_b": "",
                                       "difference": "", "correlation": "", "n": len(rows),
                                       "strict_paired": True, "note": "相邻评价节点区间序列的 lag-1 自相关"})
    C.save_csv(C.nan_to_na(cross_rows), EXP4 / "cross_series_comparison.csv")
    summary["rows"] = {"longitudinal": len(long_rows), "stability": len(stat_rows), "cross": len(cross_rows)}
    C.write_json(C.OUT / "logs/experiment4_summary.json", summary)
    print("[exp4] done", summary["small_param_large_behavior"], flush=True)


if __name__ == "__main__":
    main()
