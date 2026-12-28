"""Phase 3 figures (matplotlib, dataviz palette)."""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
REP=ROOT/"reports/defense_phase3_20261228"
D=json.load(open(REP/"phase3_summary.json"))
OUT=REP/"figures"; OUT.mkdir(parents=True,exist_ok=True)
GRAY="#8a8a8a"; BLUE="#257de0"; ORANGE="#f47230"; AQUA="#00b894"; YELLOW="#f2a600"
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.color":"#e6e6e6","grid.linewidth":0.6,"axes.axisbelow":True})
scens=sorted(D["scenarios"])
methods=["Norm","Cosine","FoolsGold"]
mat=np.full((len(scens),len(methods)),np.nan)
for i,s in enumerate(scens):
    det=D["scenarios"][s]["defense"].get("detectors",{})
    for j,m in enumerate(methods):
        if m in det and det[m]["attack_metrics"].get("detection_rate") is not None:
            mat[i,j]=det[m]["attack_metrics"]["detection_rate"]
fig,ax=plt.subplots(figsize=(6.6,0.5*len(scens)+1.6))
cmap=matplotlib.colormaps.get_cmap("Blues")
im=ax.imshow(mat,cmap=cmap,vmin=0,vmax=1,aspect="auto")
ax.set_xticks(range(len(methods))); ax.set_xticklabels(methods)
ax.set_yticks(range(len(scens))); ax.set_yticklabels([s.replace("phase2:","P2 ").replace("tball_qwen","T-ball Qwen") for s in scens],fontsize=7.5)
for i in range(len(scens)):
    for j in range(len(methods)):
        v=mat[i,j]
        ax.text(j,i,"—" if np.isnan(v) else f"{v:.2f}",ha="center",va="center",fontsize=7.5,color="white" if (not np.isnan(v) and v>0.55) else "#191919")
ax.set_title("Phase 3 — detector recall (DR) on crafted uploads",fontsize=9,loc="left")
ax.grid(False); cb=fig.colorbar(im,ax=ax,fraction=0.035,pad=0.04); cb.ax.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig(OUT/"fig_phase3_detector_dr.png",dpi=160,bbox_inches="tight"); fig.savefig(OUT/"fig_phase3_detector_dr.svg",bbox_inches="tight"); plt.close(fig)
# Robust aggregator behavior: crafted caught / normal flagged means
agg_methods=["multikrum8","multikrum6","trimmed_mean","fltrust"]
dr=[]; fpr=[]; nll=[]
for m in agg_methods:
    dvals=[]; fvals=[]; nvals=[]
    for s in scens:
        a=D["scenarios"][s]["defense"].get("aggregators",{}).get(m,{})
        ad=a.get("attack_detection")
        if ad:
            dvals.append(ad["detection_rate"]); fvals.append(ad["fpr_on_normal_in_round"])
        cl=(D["scenarios"][s]["defense"].get("clean_baseline_nll") or {}).get("mean_nll")
        nv=(a.get("nll") or {}).get("mean_nll")
        if cl is not None and nv is not None: nvals.append(nv-cl)
    dr.append(np.mean(dvals) if dvals else 0); fpr.append(np.mean(fvals) if fvals else 0); nll.append(np.mean(nvals) if nvals else 0)
fig,axes=plt.subplots(1,2,figsize=(10,3.5))
x=np.arange(len(agg_methods)); w=0.36
axes[0].bar(x-w/2,dr,w,color=BLUE,label="crafted caught (DR)",edgecolor="white",linewidth=0.5)
axes[0].bar(x+w/2,fpr,w,color=ORANGE,label="normal flagged (FPR, attack round)",edgecolor="white",linewidth=0.5)
axes[0].set_xticks(x); axes[0].set_xticklabels(agg_methods,fontsize=8); axes[0].set_ylim(0,1.05); axes[0].set_title("Mean over scenarios: robust aggregators",fontsize=9,loc="left"); axes[0].legend(fontsize=7,frameon=False,loc="upper right")
axes[1].bar(x,nll,0.55,color=AQUA,edgecolor="white",linewidth=0.5)
axes[1].set_xticks(x); axes[1].set_xticklabels(agg_methods,fontsize=8); axes[1].set_ylabel("ΔNLL vs clean baseline"); axes[1].set_title("Held-out ordinary NLL degradation",fontsize=9,loc="left"); axes[1].axhline(0,color="#666666",lw=0.8)
fig.tight_layout(); fig.savefig(OUT/"fig_phase3_aggregators.png",dpi=160,bbox_inches="tight"); fig.savefig(OUT/"fig_phase3_aggregators.svg",bbox_inches="tight"); plt.close(fig)
print("saved",OUT)
