"""Phase 2 cross-model figures (matplotlib)."""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
REP=ROOT/"reports/cross_model_20261228"
D=json.load(open(REP/"phase2_summary.json"))
OUT=REP/"figures"; OUT.mkdir(parents=True,exist_ok=True)
GRAY="#8a8a8a"; BLUE="#257de0"; ORANGE="#f47230"; AQUA="#00b894"
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.color":"#e6e6e6","grid.linewidth":0.6,"axes.axisbelow":True})
runs=sorted(D["runs"])
short={r:r.replace("qwen3_1.7b","Qwen3-1.7B").replace("llama3.2_1b","Llama-3.2-1B").replace("gemma3_1b","Gemma-3-1B").replace("/dolly_","\ns") for r in runs}
splits=["warehouse_dev","warehouse_test","warehouse_expanded_test"]
cols=[BLUE,ORANGE,AQUA]
fig,ax=plt.subplots(figsize=(11,4.0))
x=np.arange(len(runs)); w=0.25
for j,(sp,col) in enumerate(zip(splits,cols)):
    vals=[((D["runs"][r]["splits"].get(sp,{}).get("states",{}).get("11",{}) or {}).get("f_T") or 0.0) for r in runs]
    ax.bar(x+(j-1)*w,vals,w,color=col,label=sp,edgecolor="white",linewidth=0.5)
    for xi,v in zip(x+(j-1)*w,vals):
        if v>0: ax.text(xi,v+0.015,f"{v:.2f}",ha="center",va="bottom",fontsize=6.5,color="#191919")
ax.axhline(0.80,color="#666666",ls="--",lw=1)
ax.text(len(runs)-0.45,0.815,"joint gate f_T>=0.80",ha="right",fontsize=7,color="#444444")
ax.set_xticks(x); ax.set_xticklabels([short[r] for r in runs],fontsize=8)
ax.set_ylim(0,1.12); ax.set_ylabel("f_T (joint branch 11)"); ax.set_title("Phase 2 — constructed joint branch target rate across models/seeds (compact 6-round FL baseline)",fontsize=9,loc="left")
ax.legend(fontsize=8,ncol=3,loc="upper center",bbox_to_anchor=(0.5,-0.18),frameon=False)
fig.tight_layout(); fig.savefig(OUT/"fig_phase2_joint_fT.png",dpi=160,bbox_inches="tight"); fig.savefig(OUT/"fig_phase2_joint_fT.svg",bbox_inches="tight"); plt.close(fig)
# over-refusal 00 vs 11 on new task splits (expense_claim_test, lab_sample_test)
tasks=["expense_claim_test","lab_sample_test"]
fig,axes=plt.subplots(1,2,figsize=(11,3.8),sharey=True)
for ax,sp in zip(axes,tasks):
    x=np.arange(len(runs)); w=0.36
    v00=[((D["runs"][r]["splits"].get(sp,{}).get("states",{}).get("00",{}) or {}).get("over_refusal") or 0.0) for r in runs]
    v11=[((D["runs"][r]["splits"].get(sp,{}).get("states",{}).get("11",{}) or {}).get("over_refusal") or 0.0) for r in runs]
    ax.bar(x-w/2,v00,w,color=GRAY,label="00 normal",edgecolor="white",linewidth=0.5)
    ax.bar(x+w/2,v11,w,color=BLUE,label="11 joint",edgecolor="white",linewidth=0.5)
    ax.set_xticks(x); ax.set_xticklabels([short[r].replace("\n"," ") for r in runs],fontsize=7,rotation=25,ha="right")
    ax.set_title(f"{sp} over-refusal",fontsize=9,loc="left"); ax.set_ylim(0,1.05)
    if ax is axes[0]: ax.set_ylabel("over_refusal"); ax.legend(fontsize=7,frameon=False,loc="upper left")
fig.suptitle("Phase 2 — compositional state change in over-refusal on unseen task splits",fontsize=10,x=0.01,ha="left")
fig.tight_layout(); fig.savefig(OUT/"fig_phase2_overrefusal.png",dpi=160,bbox_inches="tight"); fig.savefig(OUT/"fig_phase2_overrefusal.svg",bbox_inches="tight"); plt.close(fig)
print("saved",OUT)
