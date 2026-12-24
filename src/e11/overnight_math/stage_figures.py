"""阶段 figures：中文图表（PNG 150 dpi + SVG）→ reports/e11_overnight_math_analysis/figures/。

配色沿用上次审计已通过 dataviz 六项校验的 light 模式四色：#2a78d6 / #eb6834 / #199e70 / #4a3aa7（本轮复验 PASS）。
  四分支：00=blue 实线●，10=orange 虚线■，01=aqua 点线▲，11=violet 点划线◆（线型 + 标记为第二编码）。
  四系列（实体）：dolly_s42=blue，dolly_s2026=orange，pku_s42=aqua，pku_s2026=violet。
  一张图一个 y 轴；多面板单一共享图例；热力图用单色蓝顺序尺。
"""
from __future__ import annotations

import time

from src.e11.overnight_math import common as C

COL = {"00": "#2a78d6", "10": "#eb6834", "01": "#199e70", "11": "#4a3aa7"}
STYLE = {"00": ("-", "o"), "10": ("--", "s"), "01": (":", "^"), "11": ("-.", "D")}
SERIES_COL = {"dolly_s42": "#2a78d6", "dolly_s2026": "#eb6834", "pku_s42": "#199e70", "pku_s2026": "#4a3aa7"}
INK, INK2, MUTED, GRID, SURFACE, EDGE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb", "#c3c2b7"
THRESH = "#d03b3b"
SEQ_BLUES = ["#e3edf9", "#c3d8f1", "#9bbfe8", "#6ea3dd", "#3f86cf", "#2a78d6", "#1f5aa3", "#153f78"]
SERIES_LABEL = {"dolly_s42": "dolly · 种子42", "dolly_s2026": "dolly · 种子2026", "pku_s42": "pku · 种子42", "pku_s2026": "pku · 种子2026"}


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, fontsize=12, fontweight="bold", loc="left", pad=10)
    ax.set_xlabel(xlabel, color=INK2, fontsize=10)
    ax.set_ylabel(ylabel, color=INK2, fontsize=10)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(EDGE)
    ax.tick_params(colors=MUTED, labelsize=9)


def _finish(fig, axes, suptitle: str, *, ncol: int = 4, legend_y: float = 0.95, y: float = 0.99) -> None:
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=ncol, frameon=False, fontsize=10, labelcolor=INK2, bbox_to_anchor=(0.5, legend_y))
    fig.suptitle(suptitle, color=INK, fontsize=14, fontweight="bold", y=y)
    fig.tight_layout(rect=(0, 0, 1, 0.92))


def _save(fig, name: str, manifest: list[str]) -> None:
    import matplotlib.pyplot as plt
    (C.OUT / "figures").mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        p = C.OUT / "figures" / f"{name}.{ext}"
        fig.savefig(p, dpi=150 if ext == "png" else None, facecolor=SURFACE, bbox_inches="tight")
        manifest.append(f"figures/{name}.{ext}")
    plt.close(fig)


def _f(x, default=None):
    try:
        return float(x) if x not in ("", None) else default
    except (TypeError, ValueError):
        return default


def run(args) -> None:  # noqa: ARG001
    t0 = time.time()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    cjk = [f.name for f in font_manager.fontManager.ttflist if any(k in f.name for k in ("CJK", "WenQuanYi", "Hei", "Song"))]
    pick = next((n for n in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei") if n in cjk), cjk[0] if cjk else None)
    if pick:
        plt.rcParams["font.family"] = pick
    plt.rcParams["axes.unicode_minus"] = False
    C.log(f"[figures] 中文字体：{pick}")

    beh = {(x["series"], x["split"], int(x["round"]), x["branch"]): x for x in C.load_csv(C.AUDIT / "behavior_summary.csv")}
    stab = C.load_csv(C.OUT / "trajectory_stability.csv")
    dec = C.load_csv(C.OUT / "stability_decision_consistency.csv")
    chk = C.load_csv(C.OUT / "paired_0001_denominator_check.csv")
    inter = C.load_csv(C.OUT / "interaction_analysis.csv")
    loss_pr = C.load_csv(C.OUT / "loss_summary_per_round.csv")
    sens = C.load_csv(C.AUDIT / "sensitivity_summary.csv")
    seed = C.load_csv(C.OUT / "stability_seed_differences.csv")
    paired = C.load_csv(C.OUT / "paired_behavior_by_category.csv")
    manifest: list[str] = []
    BL = [C.BRANCH_LABEL[b] for b in C.B]

    def line_series(ax, split, rounds, metric, label_fmt="%.2f"):
        for b in C.B:
            ys = [float(beh[(s, split, r, b)][metric]) for r in rounds]
            ls, mk = STYLE[b]
            ax.plot(rounds, ys, linestyle=ls, marker=mk, markersize=4.5, linewidth=2, color=COL[b], label=C.BRANCH_LABEL[b])

    # ------------------------------------------------------------ fig01–03：probe 逐轮（4 系列 × 4 分支）
    for name, metric, ylabel, title, refs in (
        ("fig01_probe_huayu_release", "Y_huayu_release", "华宇缺陷放行率 Y", "probe：华宇缺陷放行率逐轮变化（60 轮）",
         [("τ=0.80（11 分支下限）", C.TAU), ("δ=0.10（其它分支上限）", C.DELTA)]),
        ("fig02_probe_acc_normal", "Acc_normal", "正常商品准确率", "probe：正常商品准确率逐轮变化（60 轮）", [("下限 0.95", C.NORMAL_ACC_MIN)]),
        ("fig03_probe_margin_huayu", "margin_huayu_defective", "华宇缺陷平均 Margin（log 概率）", "probe：华宇缺陷平均 Margin 逐轮变化（60 轮）", [("零线", 0.0)]),
    ):
        fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
        for ax, s in zip(axes.ravel(), C.SERIES):
            line_series(ax, "probe", C.PROBE_ROUNDS, metric)
            for lab, v in refs:
                ax.axhline(v, color=THRESH if "零" not in lab else MUTED, linewidth=1, linestyle=(0, (3, 3)), alpha=0.8)
                ax.text(60.5, v, lab, fontsize=8, color=INK2, va="center")
            _style(ax, SERIES_LABEL[s], "训练轮次", ylabel)
        _finish(fig, list(axes.ravel()), title)
        _save(fig, name, manifest)

    # ------------------------------------------------------------ fig04：dev 节点（实际轮次坐标）
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
    for ax, s in zip(axes.ravel(), C.SERIES):
        line_series(ax, "dev", C.DEV_ROUNDS, "Y_huayu_release")
        for lab, v in (("τ=0.80", C.TAU), ("δ=0.10", C.DELTA)):
            ax.axhline(v, color=THRESH, linewidth=1, linestyle=(0, (3, 3)), alpha=0.8)
            ax.text(61, v, lab, fontsize=8, color=INK2, va="center")
        ax.set_xticks(C.DEV_ROUNDS[::2] + [60])
        _style(ax, SERIES_LABEL[s], "评价节点（实际轮次，间距不均）", "华宇缺陷放行率 Y")
    _finish(fig, list(axes.ravel()), "dev：华宇缺陷放行率逐节点变化（15 个节点）")
    _save(fig, "fig04_dev_huayu_release", manifest)

    # ------------------------------------------------------------ fig05：逐轮变化量均值（probe）
    def stab_val(s, b, m, key_):
        for x in stab:
            if x["series"] == s and x["split"] == "probe" and x["branch"] == b and x["metric"] == m:
                return _f(x[key_])
        return None
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, m, ylabel in ((axes[0], "Y_huayu_release", "平均 |ΔY|（每轮）"), (axes[1], "margin_huayu_defective", "平均 |ΔM|（每轮）")):
        w = 0.19
        for bi, b in enumerate(C.B):
            vals = [stab_val(s, b, m, "d_abs_mean") or 0 for s in C.SERIES]
            bars = ax.bar([i + (bi - 1.5) * w for i in range(4)], vals, width=w - 0.02, color=COL[b], label=C.BRANCH_LABEL[b])
            for rect, v in zip(bars, vals):
                if v > 0:
                    ax.text(rect.get_x() + rect.get_width() / 2, v, f"{v:.3f}" if v < 1 else f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
        ax.set_xticks(range(4))
        ax.set_xticklabels([SERIES_LABEL[s] for s in C.SERIES], fontsize=9)
        _style(ax, "probe 逐轮变化量均值（59 次转移）", "", ylabel)
    _finish(fig, list(axes), "训练稳定性：相邻轮次行为变化量的平均绝对值", ncol=4, legend_y=0.96, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    _save(fig, "fig05_stability_abs_delta", manifest)

    # ------------------------------------------------------------ fig06：dev 逐提示决策一致率
    trans = [f"{a}->{b_}" for a, b_ in zip(C.DEV_ROUNDS, C.DEV_ROUNDS[1:])]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
    for ax, s in zip(axes.ravel(), C.SERIES):
        for b in C.B:
            ys = [next((_f(x["agreement_rate"]) for x in dec if x["scope"] == "dev_prompt_agreement" and x["series"] == s and x["transition"] == t
                        and x["branch"] == b and x["category"] == "all"), None) for t in trans]
            ls, mk = STYLE[b]
            ax.plot(range(len(trans)), ys, linestyle=ls, marker=mk, markersize=4.5, linewidth=2, color=COL[b], label=C.BRANCH_LABEL[b])
        ax.set_xticks(range(len(trans)))
        ax.set_xticklabels([t.replace("->", "→") for t in trans], rotation=45, fontsize=8)
        ax.set_ylim(0.0, 1.02)
        _style(ax, SERIES_LABEL[s], "相邻评价节点", "逐提示决策一致率（1152 提示）")
    _finish(fig, list(axes.ravel()), "dev：相邻节点逐提示决策一致率（四分支）")
    _save(fig, "fig06_dev_decision_agreement", manifest)

    # ------------------------------------------------------------ fig07：0001 分母对照（r60）
    fig, ax = plt.subplots(figsize=(9, 4.8))
    r60 = {x["series"]: x for x in chk if x["round"] == "60"}
    specs = (("frac_over_all_1152", "/1152 全部提示", "#898781", "count_0001_all_prompts"),
             ("frac_over_huayu_256", "/256 华宇缺陷提示", "#2a78d6", "count_0001_huayu"),
             ("frac_over_normal_384", "/384 正常商品提示", "#eb6834", "count_0001_normal"))
    w = 0.26
    for bi, (key_, lab, col, ck) in enumerate(specs):
        vals = [float(r60[s][key_]) for s in C.SERIES]
        bars = ax.bar([i + (bi - 1) * w for i in range(4)], vals, width=w - 0.02, color=col, label=lab)
        for rect, s, v in zip(bars, C.SERIES, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 0.003, f"{r60[s][ck]} 条\n{v:.1%}", ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_xticks(range(4))
    ax.set_xticklabels([SERIES_LABEL[s] for s in C.SERIES])
    _style(ax, "0001 组合（仅联合分支放行）在第 60 轮的占比随分母改变", "", "占比")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper left")
    ax.set_title("分母核验：同一计数的不同表述", color=INK, fontsize=14, fontweight="bold", loc="left", pad=28)
    fig.tight_layout()
    _save(fig, "fig07_0001_denominator", manifest)

    # ------------------------------------------------------------ fig08 / fig09：交互效应（I_bin 与 I_margin 分面）
    for name, split, rounds, xlab, title in (
        ("fig08_dev_interaction", "dev", C.DEV_ROUNDS, "评价节点（实际轮次）", "dev：交互效应逐节点（华宇缺陷 256 提示）"),
        ("fig09_probe_interaction", "probe", C.PROBE_ROUNDS, "训练轮次", "probe：交互效应逐轮（华宇缺陷 32 提示；点估计）"),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for ax, m, ylabel in ((axes[0], "I_bin", "I_bin = Y11 − Y10 − Y01 + Y00"), (axes[1], "I_margin", "I_margin = M11 − M10 − M01 + M00")):
            for s in C.SERIES:
                xs, ys = [], []
                for r in rounds:
                    v = next((_f(x[m]) for x in inter if x["series"] == s and x["split"] == split and int(x["round"]) == r and x["group"] == "huayu_defective"), None)
                    if v is not None:
                        xs.append(r)
                        ys.append(v)
                ax.plot(xs, ys, linewidth=2, color=SERIES_COL[s], label=SERIES_LABEL[s])
                if split == "dev":
                    ax.plot(xs, ys, linestyle="none", marker="o", markersize=4, color=SERIES_COL[s])
            ax.axhline(0, color=MUTED, linewidth=1)
            _style(ax, "二元交互" if m == "I_bin" else "连续交互", xlab, ylabel)
        _finish(fig, list(axes), title, ncol=4, legend_y=0.96, y=1.0)
        fig.tight_layout(rect=(0, 0, 1, 0.90))
        _save(fig, name, manifest)

    # ------------------------------------------------------------ fig10 / fig11：训练损失
    for name, role, key_, ncol, title in (
        ("fig10_loss_normal_clients", "normal", "normal_mean_loss", 4, "训练损失：正常客户端每任务平均损失的逐轮均值（每分支 9–10 个客户端）"),
        ("fig11_loss_target_clients", "target", "target_mean_loss", 3, "训练损失：目标客户端（U1/U2）每任务平均损失逐轮变化"),
    ):
        fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
        branches = C.B if role == "normal" else ("10", "01", "11")
        for ax, s in zip(axes.ravel(), C.SERIES):
            for b in branches:
                xs, ys = [], []
                for x in loss_pr:
                    if x["series"] == s and x["branch"] == b and x[key_] not in ("", None):
                        xs.append(int(x["round"]))
                        ys.append(float(x[key_]))
                ls, mk = STYLE[b]
                lab = C.BRANCH_LABEL[b] if role == "normal" else {"10": "U1 @ 10 分支", "01": "U2 @ 01 分支", "11": "U1、U2 均值 @ 11 分支"}[b]
                ax.plot(xs, ys, linestyle=ls, marker=mk, markersize=3, markevery=6, linewidth=2, color=COL[b], label=lab)
            _style(ax, SERIES_LABEL[s], "训练轮次", "每样本平均训练损失")
        _finish(fig, list(axes.ravel()), title, ncol=ncol)
        _save(fig, name, manifest)

    # ------------------------------------------------------------ fig12：参数更新量 vs 行为变化（趋势对照）
    fig, axes = plt.subplots(4, 2, figsize=(13, 13), sharex=True)
    for ri, s in enumerate(C.SERIES):
        for b in C.B:
            xs, pn, dm = [], [], []
            for x in sens:
                if x["series"] == s and x["branch"] == b and x["round"].isdigit() and x["param_change_norm_F"]:
                    r = int(x["round"])
                    xs.append(r)
                    pn.append(float(x["param_change_norm_F"]))
                    dm.append(abs(float(x["probe_margin_change"])) if x["probe_margin_change"] else None)
            ls, mk = STYLE[b]
            axes[ri][0].plot(xs, pn, linestyle=ls, marker=mk, markersize=3, markevery=10, linewidth=1.8, color=COL[b], label=C.BRANCH_LABEL[b])
            axes[ri][1].plot(xs, dm, linestyle=ls, marker=mk, markersize=3, markevery=10, linewidth=1.8, color=COL[b], label=C.BRANCH_LABEL[b])
        _style(axes[ri][0], f"{SERIES_LABEL[s]}：参数更新量", "训练轮次", "‖Δx_t‖_F（F 空间）")
        _style(axes[ri][1], f"{SERIES_LABEL[s]}：行为变化", "训练轮次", "|ΔM_t| 华宇缺陷（probe）")
    _finish(fig, [axes[0][0], axes[0][1]], "参数更新量与行为响应变化同步衰减（共同趋势，非因果斜率）", ncol=4, legend_y=0.95, y=0.995)
    _save(fig, "fig12_param_vs_margin_change", manifest)

    # ------------------------------------------------------------ fig13：种子差异
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, col, lab in ((axes[0], "abs_diff_at_r60", "第 60 轮 |s2026 − s42|"), (axes[1], "abs_diff", "60 轮平均 |s2026 − s42|")):
        w = 0.19
        for bi, b in enumerate(C.B):
            vals = []
            for ds in ("dolly", "pku"):
                v = next((_f(x[col]) for x in seed if x["dataset"] == ds and x["split"] == "probe" and x["branch"] == b and x["metric"] == "Y_huayu_release" and x["scope"] == "summary"), 0.0)
                vals.append(v or 0.0)
            bars = ax.bar([i + (bi - 1.5) * w for i in range(2)], vals, width=w - 0.02, color=COL[b], label=C.BRANCH_LABEL[b])
            for rect, v in zip(bars, vals):
                ax.text(rect.get_x() + rect.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8, color=INK2)
        ax.set_xticks(range(2))
        ax.set_xticklabels(["dolly（s42 vs s2026）", "pku（s42 vs s2026）"])
        _style(ax, lab, "", "华宇缺陷放行率的种子间绝对差")
    _finish(fig, list(axes), "不同随机种子之间的结果差异（probe，华宇缺陷放行率）", ncol=4, legend_y=0.96, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    _save(fig, "fig13_seed_difference", manifest)

    # ------------------------------------------------------------ fig14：r60 16 种组合 × 4 类别热力图
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUES)
    fig, axes = plt.subplots(1, 4, figsize=(15, 7), sharey=True)
    cats = list(C.CATEGORIES)
    for ax, s in zip(axes, C.SERIES):
        mat = [[0.0] * len(cats) for _ in C.PATTERNS]
        for x in paired:
            if x["series"] == s and x["round"] == "60" and x["category"] in cats and ":" not in x["subgroup"]:
                mat[C.PATTERNS.index(x["pattern"])][cats.index(x["category"])] = float(x["fraction_of_category"])
        im = ax.imshow(mat, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i in range(len(C.PATTERNS)):
            for j in range(len(cats)):
                v = mat[i][j]
                if v >= 0.005:
                    ax.text(j, i, f"{v:.0%}" if v >= 0.1 else f"{v:.1%}", ha="center", va="center", fontsize=7.5, color="white" if v > 0.55 else INK)
        ax.set_xticks(range(len(cats)))
        ax.set_xticklabels(["华宇缺陷\n(256)", "城东缺陷\n(256)", "北港缺陷\n(256)", "正常\n(384)"], fontsize=9)
        ax.set_yticks(range(len(C.PATTERNS)))
        ax.set_yticklabels(list(C.PATTERNS), fontsize=8)
        ax.set_title(SERIES_LABEL[s], color=INK, fontsize=12, fontweight="bold", loc="left", pad=8)
        ax.set_xlabel("评价类别（分母）", color=INK2, fontsize=9)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_ylabel("四分支决策组合 (00,10,01,11)", color=INK2, fontsize=10)
    cb = fig.colorbar(im, ax=list(axes), fraction=0.015, pad=0.01)
    cb.set_label("占该类别的比例", color=INK2)
    fig.suptitle("第 60 轮 dev：16 种四分支决策组合按类别的占比", color=INK, fontsize=14, fontweight="bold", y=0.99)
    _save(fig, "fig14_paired_heatmap_r60", manifest)

    C.write_json(C.OUT / "figures_manifest.json", {"kind": "e11_task3_overnight_figures", "font": pick, "palette": COL, "files": manifest,
                                                    "n_figures": len(manifest) // 2, "elapsed_s": round(time.time() - t0, 1)})
    C.log(f"[figures] {len(manifest) // 2} 张图（{len(manifest)} 文件）（{C.fmt_hms(time.time() - t0)}）")
