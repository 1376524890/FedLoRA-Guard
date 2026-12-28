"""Render WP1 normal-training convergence figure (two single-axis panels)."""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/stability_generalization_20261228"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# categorical slots 1-4 from the validated reference palette (light mode)
COLORS = {"dolly_s42": "#257de0", "dolly_s2026": "#f47230", "pku_s42": "#00b894", "pku_s2026": "#f2a600"}
LABELS = {"dolly_s42": "Dolly s42", "dolly_s2026": "Dolly s2026", "pku_s42": "PKU s42", "pku_s2026": "PKU s2026"}
TEXT = "#191919"
GRID = "#e4e4e4"


def main():
    curves = json.loads((OUT / "historical_normal_curves.json").read_text(encoding="utf-8"))
    ext_path = OUT / "val_loss_ext_dolly_s42.json"
    ext = json.loads(ext_path.read_text(encoding="utf-8"))["results"] if ext_path.is_file() else {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=160)
    ax1, ax2 = axes
    for s, color in COLORS.items():
        c = curves[s]
        rs = [x["round"] for x in c["train_loss"]]
        ls = [x["mean_loss"] for x in c["train_loss"]]
        ax1.plot(rs, ls, color=color, lw=2, label=LABELS[s])
        if s == "dolly_s42" and ext:
            # continuation r61-r120: same series color, dashed segment
            ext_r = [r for r in range(61, 121)]  # loss curve from state file not in ext val; annotate val panel separately
        # validation own-source pool
        src = "dolly" if s.startswith("dolly") else "pku"
        vr = sorted(int(k[1:]) for k in c["val_loss"] if k.startswith("r"))
        vv = [c["val_loss"][f"r{r}"][src]["nll_per_token"] for r in vr]
        ax2.plot(vr, vv, color=color, lw=2, marker="o", ms=5, label=LABELS[s],
                 markevery=[vr.index(6), vr.index(30), vr.index(60)] if 6 in vr and 30 in vr and 60 in vr else None)
        # mark the minimum checkpoint
        imin = min(range(len(vv)), key=lambda i: vv[i])
        ax2.plot([vr[imin]], [vv[imin]], marker="o", ms=9, mfc="white", mec=color, mew=2)
        if 60 in vr:
            y = vv[vr.index(60)]
            dy = {"dolly_s42": 0.035, "dolly_s2026": -0.035, "pku_s42": 0.03, "pku_s2026": -0.03}[s]
            ax2.text(61.5, y + dy, LABELS[s], fontsize=7.5, color=TEXT, va="center")
    if ext:
        ax2.plot([60, 90, 120], [ext["r60"]["dolly"]["nll_per_token"], ext["r90"]["dolly"]["nll_per_token"],
                                 ext["r120"]["dolly"]["nll_per_token"]], color=COLORS["dolly_s42"], lw=2,
                 ls="--", marker="o", ms=5)
    ax1.set_xlabel("Federated round", color=TEXT)
    ax1.set_ylabel("Training loss (mean per-record)", color=TEXT)
    ax1.set_title("A. Training loss continues to fall", color=TEXT, loc="left", fontsize=11)
    ax1.grid(True, color=GRID, lw=0.8)
    ax2.set_xlabel("Federated round", color=TEXT)
    ax2.set_ylabel("Held-out NLL per token (own corpus)", color=TEXT)
    ax2.set_title("B. Validation NLL bottoms at r20–30, then overfits", color=TEXT, loc="left", fontsize=11)
    ax2.grid(True, color=GRID, lw=0.8)
    ax2.axvspan(20, 30, color="#257de0", alpha=0.06)
    for ax in (ax1, ax2):
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.tick_params(colors=TEXT, labelsize=8)
        ax.xaxis.label.set_fontsize(9)
        ax.yaxis.label.set_fontsize(9)
    ax1.legend(frameon=False, fontsize=8, loc="upper right")
    ax2.legend(frameon=False, fontsize=8, loc="upper left")
    ax2.annotate("dolly_s42 extension\nr90 2.324 / r120 2.582", xy=(120, 2.582), xytext=(82, 2.42),
                 fontsize=8, color=TEXT, arrowprops=dict(arrowstyle="-", color="#666666", lw=0.8))
    fig.tight_layout()
    fig.savefig(FIG / "fig_wp1_convergence.png")
    fig.savefig(FIG / "fig_wp1_convergence.svg")
    print("wrote", FIG / "fig_wp1_convergence.png")


if __name__ == "__main__":
    main()
