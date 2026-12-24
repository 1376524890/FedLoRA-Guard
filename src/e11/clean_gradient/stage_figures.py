"""阶段 5：中文图表（PNG + SVG）。

1. fig1_norm_curve      不同训练阶段梯度范数变化曲线（4 系列，含历史裁剪阈值参考线）
2. fig2_distribution    梯度分布统计图（|g| 分位数随训练变化 + 模块类型范数占比）
3. fig3_loss_curve      普通任务损失变化曲线
4. fig4_seed_compare    不同随机种子/数据集的训练稳定性对比（范数 & 损失的跨系列变异系数 + 范数-损失散点）
每图单一 y 轴；固定色序 = 系列顺序；图例共享；文字用墨色而非系列色。
"""
from __future__ import annotations

import time
from typing import Any

from . import common as C
from .stage_analyze import load_nodes, phase_of

STAGE = "figures"
INK, INK2, GRID = "#1f2933", "#52606d", "#e4e7eb"


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, color=INK, fontsize=12, loc="left", pad=10)
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.grid(True, color=GRID, linewidth=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2)


def _legend(fig, handles, labels, y: float = 0.01) -> None:
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, y),
               labelcolor=INK)


def _save(fig, name: str) -> list[str]:
    out = []
    for ext in ("png", "svg"):
        p = C.FIG_DIR / f"{name}.{ext}"
        fig.savefig(p, dpi=C.FIG_DPI, bbox_inches="tight", facecolor="white")
        out.append(p.name)
    return out


def run() -> dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    # 中文字体：优先 Noto Sans CJK，其次 WenQuanYi；找不到则退回默认（并记录）
    names = {f.name for f in font_manager.fontManager.ttflist}
    cjk = next((n for n in ("Noto Sans CJK JP", "Noto Sans CJK SC", "WenQuanYi Zen Hei", "WenQuanYi Micro Hei") if n in names), None)
    if cjk:
        plt.rcParams["font.family"] = [cjk, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    nodes = load_nodes()
    manifest: dict[str, Any] = {"font_cjk": cjk, "palette": C.PALETTE, "series_color": C.SERIES_COLOR, "figures": {}}
    t0 = time.perf_counter()
    by = {s: sorted([n for n in nodes if n["series"] == s], key=lambda x: x["round"]) for s in C.SERIES}

    # ------------------------------------------------------------ 图 1：梯度范数曲线
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    hs = []
    for s in C.SERIES:
        xs = [n["round"] for n in by[s]]
        ys = [n["grad_norm_l2"] for n in by[s]]
        h, = ax.plot(xs, ys, color=C.SERIES_COLOR[s], linewidth=2, marker="o", markersize=5, markeredgecolor="white",
                     markeredgewidth=1.2, label=f"{s}（{'dolly' if s.startswith('dolly') else 'pku'}，种子 {s.split('_s')[-1]}）")
        hs.append(h)
        # 选择性直接标注：末点
        ax.annotate(f"{ys[-1]:.2f}", (xs[-1], ys[-1]), textcoords="offset points", xytext=(6, 0), fontsize=8, color=INK2)
    ax.axhline(C.MAX_GRAD_NORM_HIST, color=INK2, linestyle="--", linewidth=1)
    ax.text(0.5, C.MAX_GRAD_NORM_HIST * 1.04, f"历史训练裁剪阈值 {C.MAX_GRAD_NORM_HIST:.1f}", fontsize=8, color=INK2)
    _style(ax, "图 1  正常训练轨迹（traj_00）全批量梯度 L2 范数随训练轮次的变化", "训练轮次（r0 = 训练前 T0）", "梯度 L2 范数 ‖g‖（held-out 普通指令 pool 全部样本求和）")
    ax.set_xticks(C.EVAL_ROUNDS[::2] + [60])
    fig.legend(hs, [h.get_label() for h in hs], loc="lower center", ncol=2, frameon=False, fontsize=9, labelcolor=INK,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    manifest["figures"]["fig1_norm_curve"] = _save(fig, "fig1_gradient_norm_curve")
    plt.close(fig)

    # ------------------------------------------------------------ 图 2：梯度分布（|g| 分位数 + 模块占比）
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    for s in C.SERIES:
        xs = [n["round"] for n in by[s]]
        for q, ls, lw in (("0.5", "-", 2), ("0.95", "--", 1.2), ("0.99", ":", 1.2)):
            ys = [n["abs_quantiles"][q] for n in by[s]]
            ax.plot(xs, ys, color=C.SERIES_COLOR[s], linestyle=ls, linewidth=lw, marker="o" if q == "0.5" else None,
                    markersize=4, markeredgecolor="white")
    ax.set_yscale("log")
    _style(ax, "图 2a  |g| 分位数（对数轴）：颜色 = 系列，线型 = 分位数", "训练轮次", "|g|（对数）")
    # 两个紧凑图例放到图外右侧：颜色 = 系列（实线），线型 = 分位数（墨色）
    h_s = [Line2D([0], [0], color=C.SERIES_COLOR[s], linewidth=2) for s in C.SERIES]
    h_q = [Line2D([0], [0], color=INK2, linestyle=ls, linewidth=1.5, marker="o" if q == "0.5" else None,
                  markersize=4, markerfacecolor=INK2, markeredgecolor="white") for q, ls in (("0.5", "-"), ("0.95", "--"), ("0.99", ":"))]
    leg1 = ax.legend(h_s, C.SERIES, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False,
                     labelcolor=INK, title="系列", title_fontsize=8)
    ax.add_artist(leg1)
    ax.legend(h_q, ["中位数 (p50)", "p95", "p99"], loc="upper left", bbox_to_anchor=(1.01, 0.72), fontsize=8,
              frameon=False, labelcolor=INK, title="分位数", title_fontsize=8)
    ax = axes[1]
    types = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    r_show = [0, 10, 30, 60]
    width = 0.19
    for j, s in enumerate(C.SERIES):
        fr = {t: C.mean([n["per_type_sq_fraction"][t] for n in by[s] if n["round"] in r_show]) for t in types}
        ax.bar([i + (j - 1.5) * width for i in range(len(types))], [fr[t] * 100 for t in types], width=width * 0.92,
               color=C.SERIES_COLOR[s], label=s, edgecolor="white", linewidth=0.8)
    ax.set_xticks(range(len(types)))
    ax.set_xticklabels(types, rotation=30, ha="right", fontsize=8)
    _style(ax, "图 2b  模块类型的梯度平方占比（r0/10/30/60 平均）", "", "占全批量 ‖g‖² 的百分比 (%)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False, labelcolor=INK)
    fig.suptitle("图 2  梯度分布统计", color=INK, fontsize=13, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    manifest["figures"]["fig2_distribution"] = _save(fig, "fig2_gradient_distribution")
    plt.close(fig)
    del Line2D

    # ------------------------------------------------------------ 图 3：损失曲线
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    hs = []
    for s in C.SERIES:
        xs = [n["round"] for n in by[s]]
        ys = [n["loss"]["mean"] for n in by[s]]
        h, = ax.plot(xs, ys, color=C.SERIES_COLOR[s], linewidth=2, marker="o", markersize=5, markeredgecolor="white",
                     markeredgewidth=1.2, label=s)
        hs.append(h)
        ax.fill_between(xs, [n["loss"]["0.25"] for n in by[s]], [n["loss"]["0.75"] for n in by[s]],
                        color=C.SERIES_COLOR[s], alpha=0.08, linewidth=0)
        ax.annotate(f"{ys[-1]:.3f}", (xs[-1], ys[-1]), textcoords="offset points", xytext=(6, 0), fontsize=8, color=INK2)
    _style(ax, "图 3  普通任务（指令 SFT 交叉熵）损失随训练轮次的变化（线 = held-out pool 样本均值，带 = 样本 p25–p75）",
           "训练轮次（r0 = 训练前 T0）", "交叉熵损失 / 样本（自然对数，token 平均）")
    ax.set_xticks(C.EVAL_ROUNDS[::2] + [60])
    _legend(fig, hs, [h.get_label() for h in hs])
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    manifest["figures"]["fig3_loss_curve"] = _save(fig, "fig3_clean_task_loss_curve")
    plt.close(fig)

    # ------------------------------------------------------------ 图 4：种子 / 数据集稳定性对比
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1, 1, 1.2]})
    # 4a：每轮跨 4 系列的范数变异系数
    ax = axes[0]
    cvs, xs = [], []
    for r in C.EVAL_ROUNDS:
        vals = [n["grad_norm_l2"] for n in nodes if n["round"] == r]
        if len(vals) > 1:
            cvs.append(C.sample_std(vals) / C.mean(vals) * 100)
            xs.append(r)
    ax.plot(xs, cvs, color=INK, linewidth=2, marker="o", markersize=5, markeredgecolor="white")
    _style(ax, "图 4a  同一轮次 4 系列间 ‖g‖ 的变异系数", "训练轮次", "跨系列 CV (%)")
    # 4b：按数据集分组的范数（种子 42 vs 2026）；图例放图外底部，避免遮挡 pku 曲线
    ax = axes[1]
    for ds, color in (("dolly", C.PALETTE[0]), ("pku", C.PALETTE[1])):
        for s in C.SERIES:
            if s.startswith(ds):
                ax.plot([n["round"] for n in by[s]], [n["grad_norm_l2"] for n in by[s]], color=color,
                        linestyle="-" if s.endswith("s42") else "--", linewidth=1.8, marker="o", markersize=4,
                        markeredgecolor="white", label=f"{ds} · 种子 {s.split('_s')[-1]}")
    _style(ax, "图 4b  数据集（色）× 种子（线型）", "训练轮次", "梯度 L2 范数 ‖g‖")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=7, frameon=False, labelcolor=INK, ncol=2)
    # 4c：范数 vs 损失散点（每点一个节点，颜色 = 系列）；r 标注用墨色、左上角对齐排列（放在 _style 之后以固定坐标轴范围）
    ax = axes[2]
    r_txt = []
    for s in C.SERIES:
        ax.scatter([n["loss"]["mean"] for n in by[s]], [n["grad_norm_l2"] for n in by[s]], s=42,
                   color=C.SERIES_COLOR[s], edgecolor="white", linewidth=1, label=s)
        rs = C.linreg([n["loss"]["mean"] for n in by[s]], [n["grad_norm_l2"] for n in by[s]])
        r_txt.append((s, rs["r"]))
    _style(ax, "图 4c  ‖g‖ 与普通任务损失（每点 = 一个检查点；r = 系列内 Pearson）", "损失 / 样本", "梯度 L2 范数 ‖g‖")
    ax.legend(loc="lower right", fontsize=7, frameon=False, labelcolor=INK)
    xmin, ymax = ax.get_xlim()[0], ax.get_ylim()[1]
    for j, (s, rv) in enumerate(r_txt):
        ax.annotate(f"{s}：r = {rv:.2f}", (xmin, ymax), textcoords="offset points",
                    xytext=(8, -8 - 14 * j), fontsize=7.5, color=INK, va="top")
    fig.suptitle("图 4  不同数据集 / 随机种子的训练稳定性对比", color=INK, fontsize=13, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    manifest["figures"]["fig4_seed_compare"] = _save(fig, "fig4_seed_stability_compare")
    plt.close(fig)

    manifest["elapsed_seconds"] = round(time.perf_counter() - t0, 1)
    C.atomic_json(C.REPORT / "figures_manifest.json", manifest)
    C.mark_done(STAGE, {"n_figures": len(manifest["figures"])})
    C.log(f"[{STAGE}] 完成 {len(manifest['figures'])} 组图（字体 {cjk}），用时 {manifest['elapsed_seconds']} s")
    return manifest


if __name__ == "__main__":
    run()
