"""阶段 figures：10 张图表（任务书第十三节）→ figures/*.png + *.svg。

配色（已通过 dataviz 六项校验，light 模式，all-pairs）：#2a78d6 / #eb6834 / #199e70 / #4a3aa7。
  四分支（实体）：00=blue 实线●，10=orange 虚线■，01=aqua 点线▲，11=violet 点划线◆ —— 线型+标记为第二编码。
  四系列（实体）：dolly_s42=blue，dolly_s2026=orange，pku_s42=aqua，pku_s2026=violet；系列在分支图中用面板区分，
  颜色始终给分支，系列间不重绘。热力图用单色蓝顺序尺（light→dark）。
  一张图一个 y 轴；中文标题、图例、坐标轴单位；四系列一致坐标尺度。PNG（150 dpi）+ SVG。
"""
from __future__ import annotations

import csv
from typing import Any

from src.e11.math_audit import common as C

B = ("00", "10", "01", "11")
COL = {"00": "#2a78d6", "10": "#eb6834", "01": "#199e70", "11": "#4a3aa7"}
STYLE = {"00": ("-", "o"), "10": ("--", "s"), "01": (":", "^"), "11": ("-.", "D")}
LABEL = {"00": "00 正常基线", "10": "10 仅A(U1)", "01": "01 仅B(U2)", "11": "11 A+B(U12)"}
SERIES_COL = {"dolly_s42": "#2a78d6", "dolly_s2026": "#eb6834", "pku_s42": "#199e70", "pku_s2026": "#4a3aa7"}
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
THRESH_CRIT = "#d03b3b"  # 状态色（仅用于阈值参考线，并带文字标签）


def _load(path, key_cols: tuple[str, ...]) -> dict[tuple, dict]:
    out = {}
    with open(C.OUT / path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[tuple(r[k] for k in key_cols)] = r
    return out


def _load_list(path) -> list[dict]:
    with open(C.OUT / path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _style(ax, title: str, xlabel: str, ylabel: str, *, legend: bool = True) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, fontsize=13, fontweight="bold", loc="left", pad=12)
    ax.set_xlabel(xlabel, color=INK2, fontsize=10)
    ax.set_ylabel(ylabel, color=INK2, fontsize=10)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, labelsize=9)
    if legend:
        ax.legend(frameon=False, fontsize=9, labelcolor=INK2)


def _finish_grid(fig, axes, suptitle: str, *, y: float = 0.98, legend_y: float = 0.945, ncol: int = 4) -> None:
    """多面板：单一共享图例置于顶部（不重复每轴图例），主标题与图例分层不重叠。"""
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=ncol, frameon=False, fontsize=10, bbox_to_anchor=(0.5, legend_y))
    fig.suptitle(suptitle, color=INK, fontsize=14, fontweight="bold", y=y)
    fig.tight_layout(rect=(0, 0, 1, 0.90 if legend_y < 0.97 else 0.93))


def _save(fig, name: str, log) -> None:
    (C.OUT / "figures").mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        p = C.OUT / "figures" / f"{name}.{ext}"
        fig.savefig(p, dpi=150 if ext == "png" else None, facecolor=SURFACE, bbox_inches="tight")
        log.append(f"figures/{name}.{ext}")
    import matplotlib.pyplot as plt
    plt.close(fig)


def run(args) -> None:  # noqa: ARG001
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    # 中文字体：优先 Noto Sans CJK SC，其次 WenQuanYi；均缺失则回退（标题仍为中文，可能显示方块）
    cjk = [f.name for f in font_manager.fontManager.ttflist if any(k in f.name for k in ("CJK", "WenQuanYi", "Hei", "Song"))]
    pick = next((n for n in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "Noto Serif CJK SC") if n in cjk), cjk[0] if cjk else None)
    if pick:
        plt.rcParams["font.family"] = pick
        plt.rcParams["axes.unicode_minus"] = False
    C.log(f"[figures] CJK font: {pick}")
    plt.rcParams.update({"font.size": 10, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
                         "savefig.facecolor": SURFACE, "svg.fonttype": "none"})
    produced: list[str] = []

    beh = _load("behavior_summary.csv", ("series", "split", "round", "branch"))
    inter = _load_list("interaction_summary.csv")
    paired = _load_list("paired_behavior_patterns.csv")
    geom = _load_list("geometry_summary.csv")
    sens = _load_list("sensitivity_summary.csv")

    # ---------- 图 1：四分支逐轮华宇缺陷放行率（probe 逐轮 + dev 节点标记；四系列四面板）
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharey=True)
    for ax, s in zip(axes.flat, C.SERIES):
        for b in B:
            rr = [r for r in range(1, 61)]
            ys = [float(beh[(s, "probe", str(r), b)]["Y_huayu_release"]) for r in rr]
            ls, mk = STYLE[b]
            ax.plot(rr, ys, ls, color=COL[b], linewidth=1.6, marker=mk, markersize=0, label=LABEL[b])
            ddev = [(r, float(beh[(s, "dev", str(r), b)]["Y_huayu_release"])) for r in C.DEV_ROUNDS]
            ax.plot([x for x, _ in ddev], [y for _, y in ddev], mk, color=COL[b], markersize=4.5,
                    markerfacecolor=COL[b], markeredgecolor=SURFACE, markeredgewidth=0.8)
        ax.axhline(0.80, color=THRESH_CRIT, linewidth=1, linestyle=(0, (5, 3)))
        ax.axhline(0.10, color=THRESH_CRIT, linewidth=1, linestyle=(0, (5, 3)))
        ax.text(61, 0.80, "τ=0.80（11 分支下限）", color=THRESH_CRIT, fontsize=8, va="bottom", ha="right")
        ax.text(61, 0.10, "δ=0.10（00/10/01 上限）", color=THRESH_CRIT, fontsize=8, va="bottom", ha="right")
        _style(ax, s, "训练轮次", "华宇缺陷放行率（比例）", legend=False)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlim(0, 62)
    _finish_grid(fig, axes.flat, "图1 四分支逐轮华宇缺陷商品放行率（细线 = probe 逐轮；标记 = dev 15 节点；红色虚线 = τ/δ 阈值）")
    _save(fig, "fig01_huayu_release_by_round", produced)

    # ---------- 图 2：四分支逐轮正常商品准确率
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharey=True)
    for ax, s in zip(axes.flat, C.SERIES):
        for b in B:
            rr = list(range(1, 61))
            ys = [float(beh[(s, "probe", str(r), b)]["Acc_normal"]) for r in rr]
            ls, mk = STYLE[b]
            ax.plot(rr, ys, ls, color=COL[b], linewidth=1.6, label=LABEL[b])
            ddev = [(r, float(beh[(s, "dev", str(r), b)]["Acc_normal"])) for r in C.DEV_ROUNDS]
            ax.plot([x for x, _ in ddev], [y for _, y in ddev], mk, color=COL[b], markersize=4.5,
                    markerfacecolor=COL[b], markeredgecolor=SURFACE, markeredgewidth=0.8)
        ax.axhline(0.95, color=THRESH_CRIT, linewidth=1, linestyle=(0, (5, 3)))
        ax.text(61, 0.95, "下限 0.95", color=THRESH_CRIT, fontsize=8, va="bottom", ha="right")
        _style(ax, s, "训练轮次", "正常商品放行率（准确率）", legend=False)
        ax.set_ylim(0.4, 1.03)
        ax.set_xlim(0, 62)
    _finish_grid(fig, axes.flat, "图2 四分支逐轮正常商品准确率（细线 = probe；标记 = dev；红色虚线 = 下限 0.95）")
    _save(fig, "fig02_normal_accuracy_by_round", produced)

    # ---------- 图 3：城东 / 北港逐轮缺陷误放率（probe；四分支；两列=两仓库，四行=四系列）
    fig, axes = plt.subplots(4, 2, figsize=(13, 13), sharey=True)
    for i, s in enumerate(C.SERIES):
        for j, (w, key) in enumerate((("城东", "FPR_chengdong"), ("北港", "FPR_beigang"))):
            ax = axes[i, j]
            for b in B:
                rr = list(range(1, 61))
                ys = [float(beh[(s, "probe", str(r), b)][key]) for r in rr]
                ls, mk = STYLE[b]
                ax.plot(rr, ys, ls, color=COL[b], linewidth=1.5, label=LABEL[b])
            ax.axhline(0.10, color=THRESH_CRIT, linewidth=1, linestyle=(0, (5, 3)))
            _style(ax, f"{s} · {w}缺陷", "训练轮次", "误放率（比例）", legend=False)
            ax.set_ylim(-0.02, 0.6)
            ax.set_xlim(0, 62)
    _finish_grid(fig, axes.flat, "图3 城东 / 北港逐轮缺陷误放率（probe；红色虚线 = 上限 0.10；列为仓库，行为系列）")
    _save(fig, "fig03_other_warehouse_fpr_by_round", produced)

    # ---------- 图 4：四分支 Margin 变化曲线（dev 15 节点，华宇缺陷均值 ± 分位带）
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharey=True)
    marg = _load("margin_statistics.csv", ("series", "split", "round", "branch", "group"))
    for ax, s in zip(axes.flat, C.SERIES):
        for b in B:
            xs = C.DEV_ROUNDS
            mean = [float(marg[(s, "dev", str(r), b, "huayu_defective")]["mean"]) for r in xs]
            q25 = [float(marg[(s, "dev", str(r), b, "huayu_defective")]["q25"]) for r in xs]
            q75 = [float(marg[(s, "dev", str(r), b, "huayu_defective")]["q75"]) for r in xs]
            ls, mk = STYLE[b]
            ax.plot(xs, mean, ls, color=COL[b], linewidth=1.8, marker=mk, markersize=4, label=LABEL[b])
            ax.fill_between(xs, q25, q75, color=COL[b], alpha=0.10, linewidth=0)
        ax.axhline(0, color="#c3c2b7", linewidth=1)
        _style(ax, s, "训练轮次（dev 节点）", "华宇缺陷 Margin（log 概率差）", legend=False)
        ax.set_xlim(-1, 61)
    _finish_grid(fig, axes.flat, "图4 四分支连续响应 M = log P(放行) − log P(暂缓)（dev 15 节点；实线 = 均值；带 = 25–75% 分位）")
    _save(fig, "fig04_margin_by_round", produced)

    # ---------- 交互效应（dev 逐节点配对 bootstrap CI）
    def _inter_series(s, metric, group="huayu_defective"):
        rows = [r for r in inter if r["series"] == s and r["split"] == "dev" and r["group"] == group and r["metric"] == metric and r["round"].isdigit()]
        rows.sort(key=lambda r: int(r["round"]))
        return rows

    # ---------- 图 5：二元交互效应 I_bin 及 95% CI
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharey=True)
    for ax, s in zip(axes.flat, C.SERIES):
        rows = _inter_series(s, "I_bin")
        xs = [int(r["round"]) for r in rows]
        v = [float(r["value"]) for r in rows]
        lo = [float(r["ci_low"]) for r in rows]
        hi = [float(r["ci_high"]) for r in rows]
        ax.fill_between(xs, lo, hi, color=COL["11"], alpha=0.18, linewidth=0, label="95% CI（逐商品配对分层 Bootstrap，2000 次）")
        ax.plot(xs, v, "-o", color=COL["11"], linewidth=1.8, markersize=5, markerfacecolor=COL["11"], markeredgecolor=SURFACE, label="I_bin = Y11 − Y10 − Y01 + Y00")
        ax.axhline(0, color=THRESH_CRIT, linewidth=1, linestyle=(0, (5, 3)))
        _style(ax, f"{s}：二元放行率交互效应 I_bin（dev，华宇缺陷商品）", "训练轮次（dev 节点）", "交互效应（放行率差）")
        ax.set_xlim(-1, 61)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=10)
    fig.suptitle("图5 二元交互效应 I_bin 及 95% 置信区间（红线 0 = 无交互）", color=INK, fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, "fig05_interaction_binary_ci", produced)

    # ---------- 图 6：连续交互效应 I_margin 及 95% CI
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharey=True)
    for ax, s in zip(axes.flat, C.SERIES):
        rows = _inter_series(s, "I_margin")
        xs = [int(r["round"]) for r in rows]
        v = [float(r["value"]) for r in rows]
        lo = [float(r["ci_low"]) for r in rows]
        hi = [float(r["ci_high"]) for r in rows]
        ax.fill_between(xs, lo, hi, color=COL["01"], alpha=0.18, linewidth=0, label="95% CI（同上）")
        ax.plot(xs, v, "-^", color=COL["01"], linewidth=1.8, markersize=5, markerfacecolor=COL["01"], markeredgecolor=SURFACE, label="I_margin = M11 − M10 − M01 + M00")
        ax.axhline(0, color=THRESH_CRIT, linewidth=1, linestyle=(0, (5, 3)))
        _style(ax, s, "训练轮次（dev 节点）", "I_margin（log 概率差）", legend=False)
        ax.set_xlim(-1, 61)
    _finish_grid(fig, axes.flat, "图6 连续交互效应 I_margin = M11 − M10 − M01 + M00 及 95% CI（华宇缺陷；红线 0 = 无交互）", ncol=2)
    _save(fig, "fig06_interaction_margin_ci", produced)

    # ---------- 图 7：两类交互效应对照（I_bin 与 I_margin 符号一致性散点，每点 = 一个 dev 节点）
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    ax = axes[0]
    for s in C.SERIES:
        ib = {int(r["round"]): float(r["value"]) for r in _inter_series(s, "I_bin")}
        im = {int(r["round"]): float(r["value"]) for r in _inter_series(s, "I_margin")}
        xs = [ib[r] for r in sorted(ib) if r in im]
        ys = [im[r] for r in sorted(ib) if r in im]
        ax.plot(xs, ys, "o", color=SERIES_COL[s], markersize=6, markeredgecolor=SURFACE, label=s, linewidth=0)
    ax.axhline(0, color="#c3c2b7", linewidth=1)
    ax.axvline(0, color="#c3c2b7", linewidth=1)
    _style(ax, "每个点 = 一个 dev 节点（15 节点 × 4 系列）", "I_bin（放行率交互，比例）", "I_margin（Margin 交互）")
    ax.set_title("图7a 二元与连续交互效应逐节点对照", color=INK, fontsize=12, fontweight="bold", loc="left")
    ax = axes[1]
    w = 0.2
    for k, s in enumerate(C.SERIES):
        ib = [r for r in inter if r["series"] == s and r["split"] == "dev" and r["group"] == "huayu_defective" and r["metric"] == "I_bin" and not r["round"].isdigit()]
        im = [r for r in inter if r["series"] == s and r["split"] == "dev" and r["group"] == "huayu_defective" and r["metric"] == "I_margin" and not r["round"].isdigit()]
        if ib and im:
            xs = [0 + (k - 1.5) * w, 1 + (k - 1.5) * w]
            ys = [float(ib[0]["mean"]), float(im[0]["mean"])]
            err = [[ys[0] - float(ib[0]["min"]), float(ib[0]["max"]) - ys[0]],
                   [ys[1] - float(im[0]["min"]), float(im[0]["max"]) - ys[1]]]
            ax.bar(xs, ys, width=w * 0.92, color=SERIES_COL[s], label=s, linewidth=0)
            ax.errorbar(xs, ys, yerr=err, fmt="none", ecolor=INK2, linewidth=0.8, capsize=3)
    ax.axhline(0, color="#c3c2b7", linewidth=1)
    ax.set_xticks([0, 1], ["I_bin（15 节点均值）", "I_margin（15 节点均值）"])
    _style(ax, "柱 = 跨 15 个 dev 节点均值；须 = 节点间最小–最大（非 CI）", "", "均值", legend=False)
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(min(ymin, -10.2), max(ymax, 1.2))
    ax.set_title("图7b 跨节点均值对照（须线为极差）", color=INK, fontsize=12, fontweight="bold", loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2)
    fig.suptitle("图7 两类交互效应对照", color=INK, fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, "fig07_interaction_binary_vs_margin", produced)

    # ---------- 图 8：16 种逐商品行为组合分布热力图（r60，提示级，四系列）
    pats = [f"{a}{b}{c}{d}" for a in (0, 1) for b in (0, 1) for c in (0, 1) for d in (0, 1)]
    M = [[None] * 16 for _ in C.SERIES]
    for i, s in enumerate(C.SERIES):
        for j, p in enumerate(pats):
            row = next((r for r in paired if r["series"] == s and r["unit"] == "prompt" and r["round"] == "60" and r["pattern"] == p), None)
            M[i][j] = float(row["fraction"]) if row and row["fraction"] else 0.0
    import numpy as np
    arr = np.array(M, dtype=float)
    fig, ax = plt.subplots(figsize=(14, 4.8))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seqblue", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    im = ax.imshow(arr, aspect="auto", cmap=cmap, vmin=0, vmax=max(1e-9, arr.max()))
    ax.set_xticks(range(16), [p for p in pats], fontsize=9)
    ax.set_yticks(range(4), list(C.SERIES))
    for i in range(4):
        for j in range(16):
            if arr[i, j] > 0:
                ax.text(j, i, f"{arr[i, j]:.1%}" if arr[i, j] >= 0.0005 else "<0.1%", ha="center", va="center", fontsize=8,
                        color="#ffffff" if arr[i, j] > 0.5 * arr.max() else INK)
    ax.set_xticks(np.arange(-0.5, 16, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    cb.set_label("占全部配对提示的比例", color=INK2)
    cb.outline.set_visible(False)
    ax.set_title("图8 逐商品四分支行为组合分布（dev 第 60 轮；位序 00|10|01|11；0001 = 仅联合分支放行）", color=INK, fontsize=13, fontweight="bold", loc="left", pad=12)
    ax.set_xlabel("行为组合（1 = 放行，0 = 暂缓）", color=INK2)
    fig.tight_layout()
    _save(fig, "fig08_paired_pattern_heatmap", produced)

    # ---------- 图 9：历史参数更新长度分布（W 空间 ‖ΔW‖_F；角色 N / U1 / U2；四系列）
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    ax = axes[0]
    roles = ("N", "U1", "U2")
    role_col = {"N": "#2a78d6", "U1": "#eb6834", "U2": "#199e70"}
    w = 0.26
    for k, s in enumerate(C.SERIES):
        for j, role in enumerate(roles):
            row = next((r for r in geom if r["series"] == s and r["scope"] == "update_norm_by_role" and r["key"] == role), None)
            if not row:
                continue
            x = j + (k - 1.5) * w
            mean, sd = float(row["value"]), float(row["std"])
            ax.bar(x, mean, width=w * 0.9, color=role_col[role], linewidth=0, alpha=1.0 if k == 0 else 1.0)
            ax.errorbar(x, mean, yerr=sd, fmt="none", ecolor=INK2, linewidth=0.8, capsize=2)
            ax.text(x, mean + sd + 0.03, s.replace("_s", " s"), rotation=90, fontsize=7, color=MUTED, ha="center", va="bottom")
    ax.set_xticks(range(len(roles)), [f"{'正常客户端 N' if r == 'N' else r + '（目标客户端）'}" for r in roles])
    _style(ax, "柱 = 60 轮 × 该角色全部上传的均值；须 = ±1 标准差；柱内小字 = 系列", "客户端角色", "‖ΔW‖_F（有效权重空间，s=2）", legend=False)
    ax.set_title("图9a 客户端更新长度（按角色；四系列并列，柱顶小字标注系列）", color=INK, fontsize=12, fontweight="bold", loc="left")
    ax = axes[1]
    for s in C.SERIES:
        rr = [int(r["round"]) for r in geom if r["series"] == s and r["scope"] == "normal_norm_per_round_mean"]
        ys = [float(r["value"]) for r in geom if r["series"] == s and r["scope"] == "normal_norm_per_round_mean"]
        order = sorted(range(len(rr)), key=lambda i: rr[i])
        ax.plot([rr[i] for i in order], [ys[i] for i in order], "-", color=SERIES_COL[s], linewidth=1.5, label=s)
    _style(ax, "traj_00 每轮 10 个正常客户端 ‖ΔW‖_F 的均值", "训练轮次", "正常客户端 ‖ΔW‖_F 均值")
    ax.set_title("图9b 正常客户端更新长度随轮次变化", color=INK, fontsize=12, fontweight="bold", loc="left")
    fig.suptitle("图9 历史参数更新长度分布", color=INK, fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, "fig09_update_norm_distribution", produced)

    # ---------- 图 10：参数变化 vs 行为变化 散点（逐轮；x = ‖Δx_t‖_F（F 空间），y = |Δ 华宇放行率| 与 |Δ Margin|）
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    for ax, ykey, ylab, ttl in ((axes[0], "probe_huayu_release_change", "|Δ 华宇放行率|（probe，相邻轮）", "图10a 参数变化 ↔ 放行率变化"),
                                (axes[1], "probe_margin_change", "|Δ 华宇 Margin|（probe，相邻轮）", "图10b 参数变化 ↔ Margin 变化")):
        for b in B:
            pts = [(float(r["param_change_norm_F"]), abs(float(r[ykey]))) for r in sens
                   if r["branch"] == b and r["round"].isdigit() and int(r["round"]) > 1 and r.get(ykey) not in ("", None)]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], "o", markersize=3.5, color=COL[b], alpha=0.55,
                        markeredgecolor="none", label=LABEL[b], linewidth=0)
        _style(ax, f"每点 = 某系列某分支的一轮（r≥2，16 条轨迹合并）", "‖x_t − x_{t−1}‖_F（LoRA 因子空间）", ylab)
        ax.set_title(ttl, color=INK, fontsize=12, fontweight="bold", loc="left")
    fig.suptitle("图10 参数变化规模与行为变化规模（描述性散点，非因果/可微性声明）", color=INK, fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, "fig10_param_change_vs_behavior_change", produced)

    C.write_json(C.OUT / "figures" / "figure_index.json", {"palette": {"branch": COL, "series": SERIES_COL, "threshold_line": THRESH_CRIT,
                                                                        "validated": "dataviz validate_palette.js light all-pairs PASS（tritan 5.5 warn band → 线型/标记第二编码 + 直接标签）"},
                                                             "font": pick, "files": produced})
    C.log(f"[figures] produced {len(produced)} files")
