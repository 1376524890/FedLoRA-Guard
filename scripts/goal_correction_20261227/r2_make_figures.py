"""R2 图表生成（CPU）：算子对比、模板敏感度、LOO/最终候选。"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
R2 = ROOT / "reports/goal_correction_20261227/r2"
FIG = R2 / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def fig_operator():
    op = load(R2 / "operator_summary.json")["results"]
    ops = ["F", "E", "S"]
    brs = ["00", "10", "01", "11"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    x = np.arange(len(brs))
    w = 0.25
    for i, o in enumerate(ops):
        ft = [op[f"{o}|{b}|dev|fast"]["f_T"] for b in brs]
        gt = [op[f"{o}|{b}|dev|fast"]["g_T"] for b in brs]
        axes[0].bar(x + (i - 1) * w, ft, w, label=o)
        axes[1].bar(x + (i - 1) * w, gt, w, label=o)
    for ax, title in zip(axes, ["target release $f_T$", "target mean margin $g_T$"]):
        ax.set_xticks(x)
        ax.set_xticklabels([f"branch {b}" for b in brs])
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(title="operator")
    axes[0].set_ylim(0, 1.1)
    fig.suptitle("Same frozen T-ball uploads under three aggregation operators (dev, fast)")
    fig.tight_layout()
    fig.savefig(FIG / "fig5_operator_semantics.png", dpi=180)
    fig.savefig(FIG / "fig5_operator_semantics.pdf")
    plt.close(fig)


def fig_template():
    ma = load(R2 / "template/margin_analysis.json")
    names, sums, joints, bases, jrel = [], [], [], [], []
    for split in ("dev", "test"):
        for fam, v in ma["split_analysis"][split]["by_template"].items():
            t = v["target_huayu_defective"]
            names.append(f"{split}\n{fam.split('_')[0]}")
            sums.append(t["shift_single10"] + t["shift_single01"])
            joints.append(t["shift_joint"])
            bases.append(t["mean_margin"]["00"])
            jrel.append(t["ratio_joint_over_single_sum"])
    ga = load(R2 / "gradient_alignment/alignment_x0s_n32.json")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    x = np.arange(len(names))
    axes[0].bar(x - 0.18, sums, 0.36, label="single shifts sum")
    axes[0].bar(x + 0.18, joints, 0.36, label="joint shift")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, fontsize=8)
    axes[0].set_ylabel("margin shift (nats)")
    axes[0].set_title("Per-template shift: joint ≈ 0.833 × singles sum")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)
    # right: directional derivative vs observed shift
    xs, ys, labs = [], [], []
    for k, v in ga["families"].items():
        split, fam = k.split("|")
        xs.append(v["dot_s_g"])
        ys.append(v["obs_shift_joint_m11_m00"])
        labs.append(fam.split("_")[0])
    axes[1].scatter(xs, ys, color="tab:blue")
    for xx, yy, lab in zip(xs, ys, labs):
        axes[1].annotate(lab, (xx, yy), textcoords="offset points", xytext=(4, 3), fontsize=8)
    coef = np.polyfit(xs, ys, 1)
    xline = np.linspace(min(xs), max(xs), 50)
    axes[1].plot(xline, np.polyval(coef, xline), "k--", lw=1, alpha=0.7)
    r = float(np.corrcoef(xs, ys)[0, 1])
    axes[1].set_xlabel(r"$\langle s, \nabla m \rangle$ at $x_0+s$ (n=32)")
    axes[1].set_ylabel("observed joint margin shift")
    axes[1].set_title(f"Template sensitivity (Pearson r={r:.3f})")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig6_template_sensitivity.png", dpi=180)
    fig.savefig(FIG / "fig6_template_sensitivity.pdf")
    plt.close(fig)


def fig_loo_candidate():
    tags = ["loo_f6_base", "loo_f6_hinge"]
    vals = []
    for t in tags:
        p = R2 / "robust" / t / "result.json"
        if not p.exists():
            continue
        d = load(p)
        ev = d["final_eval"]["by_family_warehouse"]
        tg = [v for k, v in ev.items() if k.endswith("|huayu|defective")]
        vals.append((t, tg[0]["release_rate"], tg[0]["mean_margin"]))
    if not vals:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    axes[0].bar([v[0].replace("loo_f6_", "") for v in vals], [v[1] for v in vals], color=["tab:blue", "tab:orange"])
    axes[0].axhline(0.80, color="r", ls="--", lw=1, label="joint gate 0.80")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("held-out f6 target release")
    axes[0].set_title("LOO generalization (train f4+f5)")
    axes[0].legend(fontsize=8)
    axes[1].bar([v[0].replace("loo_f6_", "") for v in vals], [v[2] for v in vals], color=["tab:blue", "tab:orange"])
    axes[1].set_ylabel("held-out f6 target mean margin")
    axes[1].set_title("Held-out margin")
    for ax in axes:
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "fig7_loo_generalization.png", dpi=180)
    fig.savefig(FIG / "fig7_loo_generalization.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_operator()
    fig_template()
    fig_loo_candidate()
    print("figures written to", FIG)
