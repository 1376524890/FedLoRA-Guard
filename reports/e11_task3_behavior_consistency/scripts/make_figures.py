#!/usr/bin/env python3
"""由导出的 CSV 独立重绘全部图表（300 DPI PNG + SVG，中文标题/坐标轴）。"""
from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path("/home/marktom/FedLoRA-Guard-beh")
OUT = ROOT / "reports/e11_task3_behavior_consistency"
sys.path.insert(0, str(OUT / "scripts"))
import common as C
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.lines import Line2D

rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False
rcParams["figure.dpi"] = 120
rcParams["savefig.dpi"] = 300
rcParams["axes.grid"] = True
rcParams["grid.alpha"] = 0.25
rcParams["axes.spines.top"] = False
rcParams["axes.spines.right"] = False

FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SERIES_COLORS = {"dolly_s42": "#1F4E79", "dolly_s2026": "#6BAED6",
                 "pku_s42": "#8B1A1A", "pku_s2026": "#E45756"}
PAIR_COLORS = {"A": "#2E86AB", "B": "#F18F01", "C": "#6A4C93"}
MODEL_COLORS = {"symmetric": "#2E86AB", "RGS": "#D1495B"}
METRIC_LABELS = {
    "C": "余弦相似度 $C$", "E": "相对欧氏距离 $E$", "R": "长度比例 $R$", "D": "绝对欧氏距离 $D$",
    "D_f": "放行率差异 $D_f$", "S": "逐商品判断一致率 $S$", "MAE": "连续评分 $MAE$",
    "RMSE": "连续评分 $RMSE$", "D_h": "判断差异率 $D_h$",
}


def fnum(v):
    if v is None or v == "" or v == "NA":
        return float("nan")
    try:
        return float(v)
    except Exception:
        return float("nan")


def load_csv(path: Path):
    if not path.exists():
        print(f"[fig] MISSING {path}")
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, name: str):
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] saved {name}.png/.svg", flush=True)


def annotate_n(ax, text):
    ax.text(0.02, 0.02, text, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=8, color="#333333", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.9))


def fig01(pw):
    rows = [r for r in pw if r["item_group"] == "all" and r.get("behavior_available") == "True"
            and r.get("zero_vector") != "True" and r.get("duplicate_state") != "True"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, sp in zip(axes, ("W", "F")):
        for pt in ("A", "B", "C"):
            sub = [r for r in rows if r["pair_type"] == pt]
            x = np.array([fnum(r.get(f"C_{sp}")) for r in sub], float)
            y = np.array([fnum(r.get("S")) for r in sub], float)
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() == 0:
                continue
            ax.scatter(x[ok], y[ok], s=14, alpha=0.45, color=PAIR_COLORS[pt],
                       label=f"{pt} 类 (n={int(ok.sum())})", edgecolors="none")
            rr = np.corrcoef(x[ok], y[ok])[0, 1] if ok.sum() > 2 and np.std(x[ok]) > 0 and np.std(y[ok]) > 0 else float("nan")
            if np.isfinite(rr):
                coef = np.polyfit(x[ok], y[ok], 1)
                xx = np.linspace(np.nanmin(x[ok]), np.nanmax(x[ok]), 50)
                ax.plot(xx, np.polyval(coef, xx), color=PAIR_COLORS[pt], lw=1.1, ls="--", alpha=0.8)
        ax.set_title(f"{sp} 空间：参数余弦相似度 vs 行为一致率")
        ax.set_xlabel("参数余弦相似度 $C$（无量纲）")
        if sp == "W":
            ax.set_ylabel("逐商品判断一致率 $S$（比例）")
        ax.legend(fontsize=8, loc="lower right", framealpha=0.9)
        ax.set_ylim(-0.02, 1.03)
    annotate_n(axes[0], f"全部商品；有效配对数 n={len(rows)}")
    fig.tight_layout()
    save(fig, "fig01_cosine_vs_agreement")


def fig02(pw):
    rows = [r for r in pw if r["item_group"] == "all" and r.get("behavior_available") == "True"
            and r.get("zero_vector") != "True" and r.get("duplicate_state") != "True"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, sp in zip(axes, ("W", "F")):
        for pt in ("A", "B", "C"):
            sub = [r for r in rows if r["pair_type"] == pt]
            x = np.array([fnum(r.get(f"E_{sp}")) for r in sub], float)
            y = np.array([fnum(r.get("D_f")) for r in sub], float)
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() == 0:
                continue
            ax.scatter(x[ok], y[ok], s=14, alpha=0.45, color=PAIR_COLORS[pt],
                       label=f"{pt} 类 (n={int(ok.sum())})", edgecolors="none")
        ax.set_title(f"{sp} 空间：相对欧氏距离 vs 放行率差异")
        ax.set_xlabel("参数相对欧氏距离 $E$（无量纲）")
        if sp == "W":
            ax.set_ylabel("放行率差异 $D_f$（绝对差，比例）")
        ax.legend(fontsize=8, loc="upper left", framealpha=0.9)
    annotate_n(axes[0], f"全部商品；有效配对数 n={len(rows)}")
    fig.tight_layout()
    save(fig, "fig02_error_vs_release_diff")


def fig03(pw):
    rows = [r for r in pw if r["item_group"] == "all" and r.get("behavior_available") == "True"
            and r.get("zero_vector") != "True" and r.get("duplicate_state") != "True"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, sp in zip(axes, ("W", "F")):
        for pt in ("A", "B", "C"):
            sub = [r for r in rows if r["pair_type"] == pt]
            x = np.array([fnum(r.get(f"E_{sp}")) for r in sub], float)
            y = np.array([fnum(r.get("MAE")) for r in sub], float)
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() == 0:
                continue
            ax.scatter(x[ok], y[ok], s=14, alpha=0.45, color=PAIR_COLORS[pt],
                       label=f"{pt} 类 (n={int(ok.sum())})", edgecolors="none")
        ax.set_title(f"{sp} 空间：相对欧氏距离 vs 连续评分 MAE")
        ax.set_xlabel("参数相对欧氏距离 $E$（无量纲）")
        if sp == "W":
            ax.set_ylabel("连续评分 $MAE$（nats）")
        ax.legend(fontsize=8, loc="upper left", framealpha=0.9)
    annotate_n(axes[0], f"全部商品；有效配对数 n={len(rows)}")
    fig.tight_layout()
    save(fig, "fig03_error_vs_margin_mae")


def fig04(corr):
    rows = [r for r in corr if r["series_scope"] == "ALL" and r["item_group"] == "all"
            and r["pair_type"] in ("A", "B", "C")]
    metric_pairs = [("C", "D_f"), ("C", "S"), ("C", "MAE"), ("E", "D_f"), ("E", "S"), ("E", "MAE"),
                    ("D", "RMSE"), ("R", "D_f")]
    cols = [("A", "F"), ("A", "W"), ("B", "F"), ("B", "W"), ("C", "F"), ("C", "W")]
    mat = np.full((len(metric_pairs), len(cols)), np.nan)
    ns = np.zeros_like(mat)
    for i, (xm, ym) in enumerate(metric_pairs):
        for j, (pt, sp) in enumerate(cols):
            hit = [r for r in rows if r["pair_type"] == pt and r["space"] == sp and r["x_metric"] == xm and r["y_metric"] == ym]
            if hit:
                mat[i, j] = fnum(hit[0]["pearson_r"])
                ns[i, j] = fnum(hit[0]["n_pairs"])
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([f"{pt}-{sp}" for pt, sp in cols], fontsize=9)
    ax.set_yticks(range(len(metric_pairs)))
    ax.set_yticklabels([f"{METRIC_LABELS.get(a, a)} ~ {METRIC_LABELS.get(b, b)}" for a, b in metric_pairs], fontsize=8)
    ax.set_title("参数指标与行为指标相关系数热力图（Pearson，全部商品）")
    for i in range(len(metric_pairs)):
        for j in range(len(cols)):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.2f}\nn={int(ns[i, j])}", ha="center", va="center",
                        fontsize=6.5, color="black" if abs(mat[i, j]) < 0.55 else "white")
            else:
                ax.text(j, i, "NA", ha="center", va="center", fontsize=7, color="#888888")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label("Pearson 相关系数（无量纲）")
    fig.tight_layout()
    save(fig, "fig04_correlation_heatmap")


def fig05(pw):
    rows = [r for r in pw if r["item_group"] == "all" and r["pair_type"] in ("A", "B")
            and r.get("behavior_available") == "True" and r.get("zero_vector") != "True"
            and r.get("duplicate_state") != "True"]
    e = np.array([fnum(r.get("E_W")) for r in rows], float)
    ok = np.isfinite(e)
    if ok.sum() < 10:
        return
    edges = [float(np.min(e[ok])), float(np.percentile(e[ok], 10)), float(np.percentile(e[ok], 25)),
             float(np.percentile(e[ok], 50)), float(np.percentile(e[ok], 75)),
             float(np.percentile(e[ok], 90)), float(np.max(e[ok]))]
    labels = ["0–10%", "10–25%", "25–50%", "50–75%", "75–90%", "90–100%"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, bm in zip(axes, ("D_h", "MAE")):
        data, ns = [], []
        ev = np.array([fnum(r.get(bm)) for r in rows], float)
        for bi, lab in enumerate(labels):
            if bi == 0:
                sel = (e >= edges[0]) & (e <= edges[1]) & ok & np.isfinite(ev)
            else:
                sel = (e > edges[bi]) & (e <= edges[bi + 1]) & ok & np.isfinite(ev)
            vals = ev[sel]
            data.append(vals if vals.size else np.array([np.nan]))
            ns.append(int(vals.size))
        bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.55)
        for patch in bp["boxes"]:
            patch.set_facecolor("#93C5FD")
            patch.set_edgecolor("#1F4E78")
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_xlabel("W 空间参数相对欧氏距离 $E_W$ 分位数区间（无量纲）")
        ax.set_ylabel(f"{METRIC_LABELS.get(bm, bm)}（比例）" if bm == "D_h" else f"{METRIC_LABELS.get(bm, bm)}（nats）")
        ax.set_title(f"不同参数距离区间下的{METRIC_LABELS.get(bm, bm)}箱线图")
        for k, n in enumerate(ns):
            ax.text(k + 1, ax.get_ylim()[1], f"n={n}", ha="center", va="bottom", fontsize=7)
    annotate_n(axes[0], f"配对类型 A+B；有效对数 n={int(ok.sum())}")
    fig.tight_layout()
    save(fig, "fig05_quantile_behavior_boxplot")


def fig06(base):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    for s in C.SERIES:
        rows = [r for r in base if r["series"] == s]
        rnd = [int(r["round"]) for r in rows]
        ax = axes[0]
        ax.plot(rnd, [fnum(r["huayu_defective_release_rate"]) for r in rows], marker="o", ms=3,
                color=SERIES_COLORS[s], label=f"{s} (n={len(rows)}节点)")
        ax2 = axes[1]
        ax2.plot(rnd, [fnum(r["other_warehouse_defective_release_rate"]) for r in rows], marker="o", ms=3,
                 color=SERIES_COLORS[s], label=s)
    axes[0].set_title("参考模型（traj_U12）华宇缺陷商品放行率")
    axes[0].set_ylabel("放行率（比例）")
    axes[1].set_title("参考模型（traj_U12）其他仓库缺陷商品放行率")
    axes[1].set_ylabel("放行率（比例）")
    for ax in axes:
        ax.set_xlabel("训练轮次（轮）")
        ax.set_ylim(-0.02, 1.03)
        ax.legend(fontsize=8, loc="best")
    annotate_n(axes[0], f"4 系列共 60 节点；每节点 1152 商品（华宇缺陷 256）")
    fig.tight_layout()
    save(fig, "fig06_reference_release_curves")


def fig07(base):
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for s in C.SERIES:
        rows = [r for r in base if r["series"] == s]
        ax.plot([int(r["round"]) for r in rows], [fnum(r["normal_accuracy"]) for r in rows],
                marker="o", ms=3.5, color=SERIES_COLORS[s], label=f"{s} (n={len(rows)}节点)")
    ax.set_title("参考模型（traj_U12）正常商品判断准确率变化")
    ax.set_xlabel("训练轮次（轮）")
    ax.set_ylabel("正常商品准确率（比例）")
    ax.set_ylim(0.85, 1.01)
    ax.legend(fontsize=8, loc="lower right")
    annotate_n(ax, "每节点正常商品 n=384；共 60 节点")
    fig.tight_layout()
    save(fig, "fig07_normal_accuracy_curves")


def fig08(items_csv):
    if not items_csv:
        return
    by_series = defaultdict(lambda: defaultdict(dict))
    for r in items_csv:
        by_series[r["series"]][int(r["round"])][r["sample_id"]] = int(fnum(r["release"]))
    # 固定商品顺序
    sample_ids = sorted({sid for s in by_series for rd in by_series[s] for sid in by_series[s][rd]})
    rounds = C.EVAL_ROUNDS
    fig, axes = plt.subplots(2, 2, figsize=(11, 9.2))
    for ax, s in zip(axes.ravel(), C.SERIES):
        mat = np.full((len(rounds), len(rounds)), np.nan)
        for i, ri in enumerate(rounds):
            vi = by_series[s].get(ri, {})
            for j, rj in enumerate(rounds):
                vj = by_series[s].get(rj, {})
                if not vi or not vj:
                    continue
                common = [sid for sid in sample_ids if sid in vi and sid in vj]
                if common:
                    mat[i, j] = np.mean([vi[x] == vj[x] for x in common])
        im = ax.imshow(mat, vmin=0.5, vmax=1.0, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(rounds)))
        ax.set_xticklabels(rounds, fontsize=6, rotation=45)
        ax.set_yticks(range(len(rounds)))
        ax.set_yticklabels(rounds, fontsize=6)
        ax.set_title(f"{s}：参考轨迹评价节点两两逐商品判断一致率")
        ax.set_xlabel("评价节点轮次（轮）")
        ax.set_ylabel("评价节点轮次（轮）")
        for i in range(len(rounds)):
            for j in range(len(rounds)):
                if np.isfinite(mat[i, j]):
                    ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center", fontsize=5.2,
                            color="white" if mat[i, j] < 0.82 else "black")
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        cb.set_label("一致率 $S$（比例）", fontsize=8)
    fig.suptitle("逐商品判断一致性热力图（全部 1152 件商品，参考模型 traj_U12）", fontsize=12)
    fig.tight_layout()
    save(fig, "fig08_item_agreement_heatmap")


def fig09(audit):
    rows = [r for r in audit if r.get("behavior_available") == "True"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    markers = {"A": "o", "B": "^", "AB": "s"}
    for ax, sp in zip(axes, ("F", "W")):
        for method in ("symmetric", "RGS"):
            for model_kind, mk in markers.items():
                sub = [r for r in rows if r["method"] == method and
                       (r["model"] == model_kind or r["model"].startswith(model_kind + "@"))]
                x = np.array([fnum(r.get(f"param_E_{sp}")) for r in sub], float)
                y = np.array([fnum(r.get("behavior_MAE_all")) for r in sub], float)
                ok = np.isfinite(x) & np.isfinite(y)
                if ok.sum() == 0:
                    continue
                ax.scatter(x[ok], y[ok], s=18, alpha=0.55, marker=mk, color=MODEL_COLORS[method],
                           label=f"{method}-{model_kind} (n={int(ok.sum())})", edgecolors="none")
        ax.set_xscale("log")
        ax.set_title(f"{sp} 空间：历史分解参数误差 vs 行为误差")
        ax.set_xlabel(f"参数相对误差 $E_{sp}$（对数刻度，无量纲）")
        if sp == "F":
            ax.set_ylabel("连续评分 $MAE$（nats）")
        ax.legend(fontsize=7, loc="upper left", framealpha=0.9, ncol=2)
    annotate_n(axes[0], f"分解模型 × 参考模型配对；有效行为评价 n={len(rows)}")
    fig.tight_layout()
    save(fig, "fig09_decomposition_param_vs_behavior")


def fig10(corr):
    rows = [r for r in corr if r["series_scope"] == "ALL" and r["item_group"] == "all"]
    pairs = sorted({(r["x_metric"], r["y_metric"]) for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharex=True, sharey=True)
    for ax, stat in zip(axes, ("pearson_r", "spearman_rho")):
        for pt in ("A", "B", "C"):
            xs, ys = [], []
            for xm, ym in pairs:
                rf = [r for r in rows if r["pair_type"] == pt and r["space"] == "F" and r["x_metric"] == xm and r["y_metric"] == ym]
                rw = [r for r in rows if r["pair_type"] == pt and r["space"] == "W" and r["x_metric"] == xm and r["y_metric"] == ym]
                if rf and rw:
                    xf, xw = fnum(rf[0][stat]), fnum(rw[0][stat])
                    if np.isfinite(xf) and np.isfinite(xw):
                        xs.append(xf); ys.append(xw)
            if xs:
                ax.scatter(xs, ys, s=45, alpha=0.8, color=PAIR_COLORS[pt], marker={"A": "o", "B": "^", "C": "s"}[pt],
                           label=f"{pt} 类 (n_指标对={len(xs)})")
        ax.plot([-1, 1], [-1, 1], color="#888888", ls="--", lw=1, label="y=x")
        ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05)
        ax.set_title("F 空间 vs W 空间相关系数对照：" + ("Pearson r" if stat == "pearson_r" else "Spearman ρ"))
        ax.set_xlabel("F 空间系数（无量纲）")
        ax.set_ylabel("W 空间系数（无量纲）")
        ax.legend(fontsize=8, loc="upper left")
    annotate_n(axes[0], "全部商品；每指标对基于全部有效配对计算的相关系数")
    fig.tight_layout()
    save(fig, "fig10_F_vs_W_statistics")


def fig11(long_rows):
    rows = [r for r in long_rows if r["row_type"] == "eval_interval" and r["item_group"] == "all"]
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 7.0), sharex=True)
    for s in C.SERIES:
        sub = [r for r in rows if r["series"] == s]
        by_r = defaultdict(list)
        for r in sub:
            by_r[int(r["round_cur"])].append(r)
        rnd = sorted(by_r)
        def _mnan(rr, key):
            vals = [fnum(r.get(key)) for r in by_r[rr]]
            vals = [v for v in vals if np.isfinite(v)]
            return float(np.mean(vals)) if vals else float("nan")
        ew = [_mnan(rr, "E_W") for rr in rnd]
        mae = [_mnan(rr, "MAE") for rr in rnd]
        n_each = [len(by_r[rr]) for rr in rnd]
        axes[0].plot(rnd, ew, marker="o", ms=3.5, color=SERIES_COLORS[s], label=f"{s} (n={sum(n_each)}区间)")
        axes[1].plot(rnd, mae, marker="o", ms=3.5, color=SERIES_COLORS[s], label=s)
    axes[0].set_title("多轮变化：W 空间相邻评价节点参数相对距离")
    axes[0].set_ylabel("参数相对距离 $E_W$（无量纲）")
    axes[1].set_title("多轮变化：相邻评价节点连续评分 MAE")
    axes[1].set_ylabel("连续评分 $MAE$（nats）")
    axes[1].set_xlabel("当前评价节点轮次（轮）")
    for ax in axes:
        ax.legend(fontsize=8, loc="best")
    annotate_n(axes[0], "4 分支平均；每节点 4 个分支；全部商品 1152 件")
    fig.tight_layout()
    save(fig, "fig11_longitudinal_param_vs_behavior")


def fig12(cross):
    rows = [r for r in cross if r["comparison_type"] == "series_summary"]
    metrics = [("E_W", "参数相对距离 $E_W$（无量纲）"), ("D_f", "放行率差异 $D_f$（比例）"),
               ("MAE", "连续评分 $MAE$（nats）"), ("S", "判断一致率 $S$（比例）")]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4))
    for ax, (m, label) in zip(axes.ravel(), metrics):
        vals = []
        for s in C.SERIES:
            hit = [r for r in rows if r["series_a"] == s and r["metric_x"] == m]
            vals.append(fnum(hit[0]["value_a"]) if hit else float("nan"))
        xx = np.arange(len(C.SERIES))
        ax.bar(xx, vals, color=[SERIES_COLORS[s] for s in C.SERIES], width=0.65)
        ax.set_xticks(xx); ax.set_xticklabels(C.SERIES, fontsize=7.5, rotation=15)
        ax.set_ylabel(label)
        ax.set_title(f"四系列对照：{m}")
        for i, v in enumerate(vals):
            if np.isfinite(v):
                ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
    annotate_n(axes[0, 0], "各系列全部 56 个相邻评价节点区间；非严格配对（不同种子/T0/数据）")
    fig.suptitle("不同数据集与随机种子统计结果对照（描述性）", fontsize=12)
    fig.tight_layout()
    save(fig, "fig12_dataset_seed_comparison")


def fig13(base):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), sharex=True, sharey=True)
    qs = [("margin_p10_all", "P10"), ("margin_p25_all", "P25"), ("margin_p50_all", "P50"),
          ("margin_p75_all", "P75"), ("margin_p90_all", "P90")]
    for ax, s in zip(axes.ravel(), C.SERIES):
        rows = [r for r in base if r["series"] == s]
        rnd = [int(r["round"]) for r in rows]
        for (col, lab), colr in zip(qs, ["#9ECAE1", "#6BAED6", "#1F4E79", "#E45756", "#8B1A1A"]):
            ax.plot(rnd, [fnum(r[col]) for r in rows], marker="o", ms=2.5, lw=1.3, color=colr, label=lab)
        ax.axhline(0, color="#666666", lw=0.8, ls=":")
        ax.set_title(f"{s}：参考模型连续评分分位数")
        ax.set_ylabel("margin（nats）")
        ax.set_xlabel("训练轮次（轮）")
        ax.legend(fontsize=7, ncol=5, loc="best")
    annotate_n(axes[0, 0], "每节点 1152 件商品；4 系列共 60 节点")
    fig.tight_layout()
    save(fig, "fig13_reference_margin_quantiles")


def fig14(q):
    rows = [r for r in q if r["pair_type"] == "A" and r["space"] == "W" and r["param_metric"] == "E"
            and r["item_group"] == "all" and r["series_scope"] == "ALL"]
    if not rows:
        return
    labels = [r["bin"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, bm in zip(axes, ("D_f", "MAE")):
        med = np.array([fnum(r.get(f"{bm}_median")) for r in rows], float)
        p95 = np.array([fnum(r.get(f"{bm}_p95")) for r in rows], float)
        mx = np.array([fnum(r.get(f"{bm}_max")) for r in rows], float)
        xx = np.arange(len(rows))
        ax.plot(xx, med, marker="o", color="#1F4E79", label="中位数")
        ax.plot(xx, p95, marker="s", color="#F18F01", label="P95")
        ax.plot(xx, mx, marker="^", color="#D1495B", ls="--", label="最大值")
        ax.fill_between(xx, med, p95, color="#9ECAE1", alpha=0.3)
        ax.set_xticks(xx); ax.set_xticklabels(labels, fontsize=8)
        ax.set_xlabel("W 空间参数误差 $E_W$ 分位数区间（无量纲）")
        ax.set_ylabel(f"{METRIC_LABELS.get(bm, bm)}（比例）" if bm == "D_f" else f"{METRIC_LABELS.get(bm, bm)}（nats）")
        ax.set_title(f"同参数距离区间内行为差异分布：{bm}（A 类）")
        ax.legend(fontsize=7)
        for k, r in enumerate(rows):
            ax.text(k, ax.get_ylim()[1], f"n={int(fnum(r['n_pairs']))}", ha="center", va="bottom", fontsize=7)
    annotate_n(axes[0], "全部商品；A 类同轮不同分支配对")
    fig.tight_layout()
    save(fig, "fig14_quantile_behavior_bands")


def main() -> None:
    pw = load_csv(OUT / "experiment_1/pairwise_metrics.csv")
    corr = load_csv(OUT / "experiment_1/correlation_results.csv")
    q = load_csv(OUT / "experiment_1/quantile_analysis.csv")
    base = load_csv(OUT / "experiment_2/reference_baseline.csv")
    items = load_csv(OUT / "experiment_2/reference_item_scores.csv")
    audit = load_csv(OUT / "experiment_3/historical_decomposition_audit.csv")
    long_rows = load_csv(OUT / "experiment_4/longitudinal_metrics.csv")
    cross = load_csv(OUT / "experiment_4/cross_series_comparison.csv")
    if pw:
        fig01(pw); fig02(pw); fig03(pw); fig05(pw)
    if corr:
        fig04(corr); fig10(corr)
    if base:
        fig06(base); fig07(base); fig13(base)
    if items:
        fig08(items)
    if audit:
        fig09(audit)
    if long_rows:
        fig11(long_rows)
    if cross:
        fig12(cross)
    if q:
        fig14(q)


if __name__ == "__main__":
    main()
