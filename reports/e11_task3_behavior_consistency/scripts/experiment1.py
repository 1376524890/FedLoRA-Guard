#!/usr/bin/env python3
"""实验一：参数相似度与行为相似度相关性 + 分位数非线性分析。

输入：logs/work/param_traj_pairs.csv, param_decomp_aggregates.csv, behavior_<series>.npz
输出：experiment_1/pairwise_metrics.csv, correlation_results.csv, quantile_analysis.csv,
      logs/experiment1_summary.json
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
from scipy.stats import rankdata

WORK = C.OUT / "logs/work"
EXP1 = C.OUT / "experiment_1"
EXP1.mkdir(parents=True, exist_ok=True)


def fnum(v) -> float:
    if v is None or v == "" or v == "NA":
        return float("nan")
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def load_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_behavior(s: str):
    npz = np.load(WORK / f"behavior_{s}.npz", allow_pickle=False)
    names = [str(x) for x in npz["names"]]
    rel = npz["release"]
    mar = npz["margin"]
    idx = {n: i for i, n in enumerate(names)}
    def get(name: str):
        if name not in idx:
            return None
        i = idx[name]
        return {"release": rel[i], "margin": mar[i]}
    return get, names


def traj_name(state: str) -> str:
    if state == "T0":
        return "traj:00@r000"
    return "traj:" + state


def main() -> None:
    items = C.load_dev_items()
    masks = items["masks"]
    gets = {s: load_behavior(s) for s in C.SERIES}
    # ---------------- 建立 A/B 配对行为 + 参数合并
    param_rows = load_csv(WORK / "param_traj_pairs.csv")
    pair_rows: list[dict] = []
    for pr in param_rows:
        s = pr["series"]
        get, _ = gets[s]
        meta = C.SERIES_META[s]
        ax = get(traj_name(pr["x_state"]))
        ay = get(traj_name(pr["y_state"]))
        same_state = pr.get("duplicate_state", "False") == "True" or pr["x_state"] == pr["y_state"]
        zero = pr.get("zero_vector", "False") == "True"
        base = {
            "pair_type": pr["pair_type"], "series": s, "dataset": meta["dataset"], "seed": meta["seed"],
            "x_branch": pr["x_branch"], "y_branch": pr["y_branch"],
            "x_round": int(pr["x_round"]), "y_round": int(pr["y_round"]),
            "x_model": pr["x_state"], "y_model": pr["y_state"],
            "zero_vector": zero, "duplicate_state": same_state, "behavior_available": ax is not None and ay is not None,
        }
        for sp in ("F", "W"):
            for k in ("C", "E", "R", "D"):
                base[f"{k}_{sp}"] = fnum(pr[f"{k}_{sp}"])
            base[f"norm_x_{sp}"] = fnum(pr[f"norm_x_{sp}"])
            base[f"norm_y_{sp}"] = fnum(pr[f"norm_y_{sp}"])
        for g in C.GROUPS:
            row = dict(base)
            row["item_group"] = g
            if ax is not None and ay is not None:
                bm = C.behavior_metrics(ax, ay, masks[g])
                row.update(bm)
                row["D_f_le_D_h"] = bool(bm["D_f"] <= bm["D_h"] + 1e-15)
            else:
                row["D_f_le_D_h"] = None
            pair_rows.append(row)
    # ---------------- Type C 主要配对：历史分解 vs 对应参考模型
    decomp = load_csv(WORK / "param_decomp_aggregates.csv")
    dlookup = {}
    for r in decomp:
        dlookup[(r["series"], r["method"], r["model"], r["reference"])] = r
    typeC_specs = []
    for lam in C.LAMBDAS:
        key = C.lam_key(lam)
        typeC_specs += [("symmetric", f"A@{key}", "U1", f"SYM:A@{key}", "SYM:U1"),
                        ("symmetric", f"B@{key}", "U2", f"SYM:B@{key}", "SYM:U2"),
                        ("symmetric", f"AB@{key}", "U12", f"SYM:AB@{key}", "SYM:U12")]
    typeC_specs += [("RGS", "A", "U1", "RGS:A", "SYM:U1"),
                    ("RGS", "B", "U2", "RGS:B", "SYM:U2"),
                    ("RGS", "AB", "U12", "RGS:AB", "RGS:U12")]
    for s in C.SERIES:
        get, _ = gets[s]
        meta = C.SERIES_META[s]
        for method, model, ref, bhx, bhy in typeC_specs:
            pr = dlookup.get((s, method, model, ref))
            if pr is None:
                continue
            ax, ay = get(bhx), get(bhy)
            base = {
                "pair_type": "C", "series": s, "dataset": meta["dataset"], "seed": meta["seed"],
                "x_branch": model, "y_branch": ref,
                "x_round": int(pr["plan_round"]), "y_round": int(pr["plan_round"]),
                "x_model": f"{method}:{model}", "y_model": f"{'SYM' if ref in ('U1','U2') else method}:{ref}",
                "zero_vector": False, "duplicate_state": False,
                "behavior_available": ax is not None and ay is not None,
            }
            for sp in ("F", "W"):
                for k in ("C", "E", "R", "D"):
                    base[f"{k}_{sp}"] = fnum(pr[f"{k}_{sp}"])
                base[f"norm_x_{sp}"] = fnum(pr[f"norm_model_{sp}"])
                base[f"norm_y_{sp}"] = fnum(pr[f"norm_ref_{sp}"])
            for g in C.GROUPS:
                row = dict(base)
                row["item_group"] = g
                if ax is not None and ay is not None:
                    bm = C.behavior_metrics(ax, ay, masks[g])
                    row.update(bm)
                    row["D_f_le_D_h"] = bool(bm["D_f"] <= bm["D_h"] + 1e-15)
                else:
                    row["D_f_le_D_h"] = None
                pair_rows.append(row)
    # pair_id / ordering
    for i, r in enumerate(pair_rows):
        r["pair_id"] = f"{r['pair_type']}:{r['series']}:{r['x_model']}->{r['y_model']}:r{r['x_round']}-{r['y_round']}"
    C.save_csv(C.nan_to_na(pair_rows), EXP1 / "pairwise_metrics.csv")
    print(f"[exp1] pairwise rows: {len(pair_rows)}", flush=True)

    # ---------------- 相关性
    metric_pairs = [("C", "D_f"), ("C", "S"), ("C", "MAE"),
                    ("E", "D_f"), ("E", "S"), ("E", "MAE"),
                    ("D", "RMSE"), ("R", "D_f")]
    rng = np.random.default_rng(20261224)
    n_boot = 1000

    def cluster_key(r: dict) -> str:
        if r["pair_type"] == "A":
            return f"{r['series']}|r{r['x_round']}"
        if r["pair_type"] == "B":
            return f"{r['series']}|{r['x_branch']}"
        return f"{r['series']}"

    def boot_corr(x, y, cl_ids, n_boot=n_boot, seed=0):
        uniq = np.unique(cl_ids)
        m = len(uniq)
        if m < 2:
            return (float("nan"), float("nan"), float("nan"), float("nan"), m, "cluster_count<2: CI NA")
        groups = [np.where(cl_ids == u)[0] for u in uniq]
        rng = np.random.default_rng(seed)
        out_r, out_rho = [], []
        for _ in range(n_boot):
            pick = rng.integers(0, m, size=m)
            xb = np.concatenate([x[groups[k]] for k in pick])
            yb = np.concatenate([y[groups[k]] for k in pick])
            if np.std(xb) == 0 or np.std(yb) == 0:
                continue
            rr = float(np.corrcoef(xb, yb)[0, 1])
            rho = float(np.corrcoef(rankdata(xb), rankdata(yb))[0, 1])
            out_r.append(rr); out_rho.append(rho)
        if len(out_r) < 10:
            return (float("nan"), float("nan"), float("nan"), float("nan"), m, "insufficient bootstrap")
        return (float(np.percentile(out_r, 2.5)), float(np.percentile(out_r, 97.5)),
                float(np.percentile(out_rho, 2.5)), float(np.percentile(out_rho, 97.5)), m,
                "cluster bootstrap percentile 95%")

    corr_rows: list[dict] = []
    old_corr = {}
    old_path = EXP1 / "correlation_results.csv"
    if old_path.is_file():
        for r in load_csv(old_path):
            if r["pair_type"] in ("A", "B"):
                old_corr[(r["pair_type"], r["space"], r["series_scope"], r["item_group"],
                          r["x_metric"], r["y_metric"])] = r
    # 仅有效配对：行为可用、非零向量、非重复状态、所需指标有限
    valid_base = [r for r in pair_rows if r.get("behavior_available") and not r.get("zero_vector") and not r.get("duplicate_state")]
    for pair_type in ("A", "B", "C"):
        for space in ("F", "W"):
            for scope in ["ALL"] + C.SERIES:
                rows_scope = [r for r in valid_base if r["pair_type"] == pair_type and (scope == "ALL" or r["series"] == scope)]
                for g in C.GROUPS:
                    rows_g = [r for r in rows_scope if r["item_group"] == g]
                    if not rows_g:
                        continue
                    for xm, ym in metric_pairs:
                        if pair_type in ("A", "B"):
                            key_old = (pair_type, space, scope, g, xm, ym)
                            if key_old in old_corr:
                                corr_rows.append(old_corr[key_old])
                                continue
                        xk = f"{xm}_{space}" if xm in ("C", "E", "R", "D") else xm
                        yk = ym
                        x = np.array([fnum(r.get(xk)) for r in rows_g], dtype=float)
                        y = np.array([fnum(r.get(yk)) for r in rows_g], dtype=float)
                        ok = np.isfinite(x) & np.isfinite(y)
                        if ok.sum() < 3:
                            continue
                        x, y = x[ok], y[ok]
                        rr, rho = C.pearson_spearman(x, y)
                        clusters = np.array([cluster_key(r) for r, k in zip(rows_g, ok) if k])
                        if not (np.isfinite(rr) or np.isfinite(rho)):
                            continue
                        import hashlib
                        seed = int(hashlib.sha256(f"{pair_type}|{space}|{scope}|{g}|{xm}|{ym}".encode()).hexdigest()[:8], 16)
                        lo_r, hi_r, lo_rho, hi_rho, ncl, note = boot_corr(x, y, clusters, seed=seed)
                        direction = "NA" if not np.isfinite(rr) else ("positive" if rr > 0 else ("negative" if rr < 0 else "zero"))
                        corr_rows.append({
                            "pair_type": pair_type, "space": space, "series_scope": scope,
                            "item_group": g, "x_metric": xm, "y_metric": ym,
                            "n_pairs": int(ok.sum()), "n_clusters": int(ncl),
                            "cluster_unit": {"A": "series×round", "B": "series×trajectory", "C": "series"}[pair_type],
                            "pearson_r": rr, "pearson_ci_low": lo_r, "pearson_ci_high": hi_r,
                            "spearman_rho": rho, "spearman_ci_low": lo_rho, "spearman_ci_high": hi_rho,
                            "direction": direction,
                            "pearson_ci_excludes_zero": (bool(lo_r > 0 or hi_r < 0) if math.isfinite(lo_r) and math.isfinite(hi_r) else None),
                            "spearman_ci_excludes_zero": (bool(lo_rho > 0 or hi_rho < 0) if math.isfinite(lo_rho) and math.isfinite(hi_rho) else None),
                            "ci_method": note,
                        })
                        print(f"[exp1] corr {pair_type} {space} {scope} {g} {xm}~{ym}: n={ok.sum()} r={rr:.3f} rho={rho:.3f}", flush=True)
    C.save_csv(C.nan_to_na(corr_rows), EXP1 / "correlation_results.csv")
    print(f"[exp1] correlation rows: {len(corr_rows)}", flush=True)

    # ---------------- 分位数分析
    q_rows: list[dict] = []
    for pair_type in ("A", "B", "C"):
        for space in ("F", "W"):
            for pm in ("E", "D"):
                pk = f"{pm}_{space}"
                for scope in ["ALL"] + C.SERIES:
                    rows_scope = [r for r in valid_base if r["pair_type"] == pair_type and
                                  (scope == "ALL" or r["series"] == scope)]
                    for g in C.GROUPS:
                        rows_g = [r for r in rows_scope if r["item_group"] == g]
                        pv = np.array([fnum(r.get(pk)) for r in rows_g], dtype=float)
                        ok = np.isfinite(pv)
                        if ok.sum() < 10:
                            continue
                        pv = pv[ok]
                        rows_use = [r for r, k in zip(rows_g, ok) if k]
                        edges = [float(np.min(pv)), float(np.percentile(pv, 10)), float(np.percentile(pv, 25)),
                                 float(np.percentile(pv, 50)), float(np.percentile(pv, 75)),
                                 float(np.percentile(pv, 90)), float(np.max(pv))]
                        labels = ["0-10%", "10-25%", "25-50%", "50-75%", "75-90%", "90-100%"]
                        for bi, lab in enumerate(labels):
                            if bi == 0:
                                sel = (pv >= edges[0]) & (pv <= edges[1])
                            else:
                                sel = (pv > edges[bi]) & (pv <= edges[bi + 1])
                            n = int(sel.sum())
                            rec = {"pair_type": pair_type, "space": space, "param_metric": pm,
                                   "series_scope": scope, "item_group": g, "bin": lab,
                                   "bin_low": edges[bi], "bin_high": edges[bi + 1], "n_pairs": n,
                                   "n_clusters": len({cluster_key(r) for r, k in zip(rows_use, sel) if k}) if n else 0}
                            for bm in ("D_f", "D_h", "MAE"):
                                vals = np.array([fnum(r.get(bm)) for r, k in zip(rows_use, sel) if k], dtype=float)
                                vals = vals[np.isfinite(vals)]
                                if vals.size:
                                    rec[f"{bm}_mean"] = float(np.mean(vals))
                                    rec[f"{bm}_median"] = float(np.median(vals))
                                    rec[f"{bm}_p95"] = float(np.percentile(vals, 95))
                                    rec[f"{bm}_max"] = float(np.max(vals))
                                    rec[f"{bm}_min"] = float(np.min(vals))
                                    rec[f"{bm}_max_over_median"] = float(np.max(vals) / np.median(vals)) if np.median(vals) > 0 else float("nan")
                            q_rows.append(rec)
    C.save_csv(C.nan_to_na(q_rows), EXP1 / "quantile_analysis.csv")
    print(f"[exp1] quantile rows: {len(q_rows)}", flush=True)

    # 汇总 JSON（供报告/核验）
    summary = {
        "pair_counts": {pt: sum(1 for r in pair_rows if r["pair_type"] == pt and r["item_group"] == "all")
                        for pt in ("A", "B", "C")},
        "valid_pair_counts": {pt: sum(1 for r in valid_base if r["pair_type"] == pt and r["item_group"] == "all")
                              for pt in ("A", "B", "C")},
        "pairwise_rows": len(pair_rows), "correlation_rows": len(corr_rows), "quantile_rows": len(q_rows),
        "all_Df_le_Dh_violations": sum(1 for r in pair_rows if r.get("D_f_le_D_h") is False),
        "all_Df_le_Dh_checked": sum(1 for r in pair_rows if r.get("D_f_le_D_h") is not None),
        "identity_error": C.read_json(C.OUT / "logs/param_validation.json")["identity_max_err"] if (C.OUT / "logs/param_validation.json").exists() else None,
    }
    C.write_json(C.OUT / "logs/experiment1_summary.json", summary)
    print("[exp1] summary:", summary, flush=True)


if __name__ == "__main__":
    main()
