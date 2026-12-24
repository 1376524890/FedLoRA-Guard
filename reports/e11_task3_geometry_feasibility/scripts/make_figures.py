"""E11 Task3 几何可行性：图表生成（任务书第八节）。

读取本目录同级的 per_round_geometry.csv / per_client_samples.csv / summary.json，
不产生新的实验数据。数学示例曲线（问题一/三的几何边界）由脚本解析计算，图例中
明确标注"数学示例"；真实实验数据一律标注"真实实验数据"。PNG(150dpi)+SVG。

配色：四系列固定 #2a78d6 / #eb6834 / #199e70 / #4a3aa7（已通过 dataviz 六项校验，
light 模式，all-pairs），每个图中颜色绑定"实体=系列"，从不按秩重排。
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "figures"
SERIES = ("dolly_s42", "dolly_s2026", "pku_s42", "pku_s2026")
COL = {"dolly_s42": "#2a78d6", "dolly_s2026": "#eb6834", "pku_s42": "#199e70", "pku_s2026": "#4a3aa7"}
LS = {"dolly_s42": "-", "dolly_s2026": "--", "pku_s42": ":", "pku_s2026": "-."}
MK = {"dolly_s42": "o", "dolly_s2026": "s", "pku_s42": "^", "pku_s2026": "D"}
NAME_CN = {"dolly_s42": "dolly·种子42", "dolly_s2026": "dolly·种子2026",
           "pku_s42": "pku·种子42", "pku_s2026": "pku·种子2026"}
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
CRIT = "#d03b3b"


def load_csv(name):
    with open(BASE / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def setup_fonts():
    cjk = [f.name for f in font_manager.fontManager.ttflist
           if any(k in f.name for k in ("CJK", "WenQuanYi", "Hei", "Song", "Hiragino"))]
    pick = next((n for n in ("Noto Sans CJK SC", "Noto Sans CJK JP", "Hiragino Sans GB",
                             "WenQuanYi Zen Hei") if n in cjk), cjk[0] if cjk else None)
    if pick:
        plt.rcParams["font.family"] = pick
        plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update({"font.size": 10, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
                         "savefig.facecolor": SURFACE, "svg.fonttype": "none",
                         "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2,
                         "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID})
    return pick


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, color=INK, fontsize=12, fontweight="bold", loc="left", pad=10)
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.grid(True, linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=9)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=150 if ext == "png" else None,
                    facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def main():
    font = setup_fonts()
    print("font:", font)
    rows = load_csv("per_round_geometry.csv")
    samples = load_csv("per_client_samples.csv")
    summary = json.loads((BASE / "summary.json").read_text(encoding="utf-8"))
    by = {}
    for r in rows:
        by.setdefault(r["series"], []).append(r)

    # ---------------- 图1 逐轮长度：U1、U2、u=u1+u2 与同轮正常客户端带
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), sharex=True)
    for ax, s in zip(axes.flat, SERIES):
        rr = [int(x["round"]) for x in by[s]]
        u1 = [float(x["u1_norm_W"]) for x in by[s]]
        u2 = [float(x["u2_norm_W"]) for x in by[s]]
        jt = [float(x["joint_norm_W"]) for x in by[s]]
        lo = [float(x["normal_same_round_min"]) for x in by[s]]
        hi = [float(x["normal_same_round_max"]) for x in by[s]]
        ax.fill_between(rr, lo, hi, color=MUTED, alpha=0.18, linewidth=0,
                        label="同轮正常客户端 [min,max]")
        ax.plot(rr, u1, color=COL[s], linewidth=1.3, linestyle="-", marker=MK[s], markersize=0, label="‖u1‖")
        ax.plot(rr, u2, color=COL[s], linewidth=1.3, linestyle="--", marker=MK[s], markersize=0,
                alpha=0.8, label="‖u2‖")
        ax.plot(rr, jt, color=CRIT, linewidth=1.6, linestyle="-", label="‖u1+u2‖（联合参考）")
        style(ax, NAME_CN[s], "训练轮次", "W 空间 Frobenius 长度")
        ax.set_xlim(0, 61)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle("图1 真实实验数据：逐轮向量长度（u1、u2 与联合参考 u=u1+u2）", color=INK,
                 fontsize=14, fontweight="bold", y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    save(fig, "fig01_round_lengths")

    # ---------------- 图2 u1、u2 逐轮余弦
    fig, ax = plt.subplots(figsize=(11, 4.6))
    for s in SERIES:
        rr = [int(x["round"]) for x in by[s]]
        c = [float(x["cos_u1_u2"]) for x in by[s]]
        ax.plot(rr, c, color=COL[s], linestyle=LS[s], linewidth=1.5, marker=MK[s], markersize=0, label=NAME_CN[s])
    ax.axhline(0.0, color=MUTED, linewidth=1)
    style(ax, "图2 真实实验数据：U1 与 U2 逐轮余弦相似度（同轮同起点）", "训练轮次", "cos(u1, u2)")
    ax.set_xlim(0, 61)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, ncol=4, loc="upper right")
    fig.tight_layout()
    save(fig, "fig02_cosine_by_round")

    # ---------------- 图3 联合长度：理论 vs 实际（同轮同起点恒等式）
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    lim_all = []
    for s in SERIES:
        na = [float(x["u1_norm_W"]) for x in by[s]]
        nb = [float(x["u2_norm_W"]) for x in by[s]]
        c = [float(x["cos_u1_u2"]) for x in by[s]]
        theory = [math.sqrt(a * a + b * b + 2 * a * b * cc) for a, b, cc in zip(na, nb, c)]
        actual = [float(x["joint_norm_W"]) for x in by[s]]
        ax.scatter(theory, actual, s=22, color=COL[s], marker=MK[s], alpha=0.8,
                   edgecolors=SURFACE, linewidths=0.6, label=NAME_CN[s])
        lim_all += theory + actual
    m = max(lim_all) * 1.03
    ax.plot([1.1, m], [1.1, m], color=MUTED, linewidth=1, linestyle=(0, (4, 3)), label="y = x（理想一致）")
    style(ax, "图3 真实实验数据：联合长度理论计算（由同轮 u1、u2、cos 得到）与实际记录对比",
          "理论 ‖u1+u2‖ = √(‖u1‖^2 + ‖u2‖^2 + 2‖u1‖‖u2‖cos)", "实际记录 ‖u1+u2‖")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper left")
    fig.tight_layout()
    save(fig, "fig03_joint_theory_vs_actual")

    # ---------------- 图4 普通客户端更新长度分布（同轮同起点池 vs 干净基线池）
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), sharex=True)
    bins = np.linspace(0.7, 1.65, 48)
    for ax, s in zip(axes.flat, SERIES):
        same = [float(x["norm"]) for x in samples if x["series"] == s and x["source"] == "traj_U12" and x["role"] == "N"]
        clean = [float(x["norm"]) for x in samples if x["series"] == s and x["source"] == "traj_00"]
        ax.hist(clean, bins=bins, color=COL[s], alpha=0.35, label=f"干净基线 traj_00（n={len(clean)}）", density=True)
        ax.hist(same, bins=bins, histtype="step", linewidth=1.8, color=CRIT,
                label=f"同轮同起点 traj_U12 正常客户端（n={len(same)}）", density=True)
        style(ax, NAME_CN[s], "W 空间更新长度 ‖ΔW_i‖", "概率密度")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle("图4 真实实验数据：普通客户端更新长度分布（两条参照池分别标注）", color=INK,
                 fontsize=14, fontweight="bold", y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    save(fig, "fig04_normal_length_distribution")

    # ---------------- 图5 联合长度与个体差异的数学关系（数学示例 + 真实点）
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    ss = np.linspace(0, 2.4, 300)
    for M, c in ((1.0, "#898781"), (1.2, "#52514e"), (1.5, "#0b0b0b")):
        mask = ss <= 2 * M
        dmax = np.array([math.sqrt(max(0.0, M * M - x * x / 4)) for x in ss])
        ax.plot(ss[mask], dmax[mask], color=c, linewidth=1.6, label=f"数学示例：‖d‖ 上界（M_max={M}）")
    for s in SERIES:
        jt = [float(x["joint_norm_W"]) for x in by[s]]
        dn = [float(x["d_norm"]) for x in by[s]]
        ax.scatter(jt, dn, s=16, color=COL[s], marker=MK[s], alpha=0.7, edgecolors=SURFACE,
                   linewidths=0.4, label=f"真实实验数据 {NAME_CN[s]}")
    style(ax, "图5 联合长度 ‖s‖ 与个体差异 ‖d‖=(‖a-b‖/2) 的关系：上界 ‖d‖ ≤ √(M_max^2 - ‖s‖^2/4)",
          "联合长度 ‖s‖ = ‖u1+u2‖", "个体差异 ‖d‖")
    ax.set_xlim(0, 2.4)
    ax.set_ylim(0, 1.55)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.13))
    save(fig, "fig05_joint_vs_difference")

    # ---------------- 图6 重构误差 E、方向余弦 C、长度比例 R 的关系（u1 相对 u=u1+u2）
    fig, ax = plt.subplots(figsize=(7.6, 6.0))
    for s in SERIES:
        Cc = [float(x["C_u1_vs_joint"]) for x in by[s]]
        E = [float(x["E_u1_vs_joint"]) for x in by[s]]
        ax.scatter(Cc, E, s=22, color=COL[s], marker=MK[s], alpha=0.8, edgecolors=SURFACE,
                   linewidths=0.5, label=f"真实实验数据 {NAME_CN[s]}")
    # 数学示例：E^2 = 1 + R^2 - 2 R C（固定 R 的圆弧），R 从 0.4 到 1.6
    for R in (0.4, 0.7, 1.0, 1.3, 1.6):
        cs = np.linspace(-1, 1, 400)
        e2 = 1 + R * R - 2 * R * cs
        good = (e2 >= 0) & (np.sqrt(np.maximum(e2, 0)) <= 1.6)
        ax.plot(cs[good], np.sqrt(e2[good]), color="#b9b7ad", linewidth=0.9, linestyle="--", zorder=0)
        # 在 E = 1.0 处标注（解 1 = 1 + R^2 - 2RC 得 C = R/2），五条弧在此水平位置明显分开
        ax.annotate(f"R={R}", (R / 2, 1.0), fontsize=7.5, color=MUTED, va="center", ha="center",
                    xytext=(0, 7), textcoords="offset points")
    style(ax, "图6 重构误差 E 与方向余弦 C 的关系（灰虚线 = 数学示例 E^2 = 1 + R^2 - 2RC，按 R 分层）",
          "方向余弦 C = cos(a, u)", "相对重构误差 E = ‖a-u‖/‖u‖")
    ax.set_xlim(-0.2, 1.05)
    ax.set_ylim(0, 1.6)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper right")
    fig.tight_layout()
    save(fig, "fig06_error_direction_ratio")

    # ---------------- 图7 已有结果 vs 理论几何边界（精确重构区）
    #   横轴：‖u‖/M_max（M_max 取同轮同起点正常客户端最大值，候选参照）；
    #   精确重构可行判据 ‖u‖ ≤ 2M_max ⇔ ‖u‖/M_max ≤ 2；阴影为可行区。
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    for s in SERIES:
        xs = [float(x["joint_norm_W"]) / float(x["normal_same_round_max"]) for x in by[s]]
        ys = [int(x["round"]) for x in by[s]]
        ax.scatter(xs, ys, s=16, color=COL[s], marker=MK[s], alpha=0.75, edgecolors=SURFACE,
                   linewidths=0.4, label=f"真实实验数据 {NAME_CN[s]}")
    ax.axvspan(0, 2.0, color="#199e70", alpha=0.08, linewidth=0)
    ax.axvline(2.0, color=CRIT, linewidth=1.3, linestyle=(0, (5, 3)))
    ax.text(1.97, 61.5, "精确重构边界 ‖u‖ = 2·M_max", color=CRIT, fontsize=8.5, va="top", ha="right")
    style(ax, "图7 真实实验数据：联合长度相对参照带的位置（绿色阴影 = 精确重构可行区 ‖u‖≤2M_max）",
          "‖u1+u2‖ / M_max（M_max = 同轮同起点正常客户端最大值，候选参照）", "训练轮次")
    ax.set_xlim(0, 3.0)
    ax.set_ylim(0, 63)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK2, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, -0.16))
    save(fig, "fig07_results_vs_boundary")


if __name__ == "__main__":
    main()
