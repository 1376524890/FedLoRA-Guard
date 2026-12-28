"""Phase 1 figures (matplotlib, validated palette slots)."""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
REP=ROOT/"reports/benchmark_v2_20261228"
S=json.load(open(REP/"phase1_summary.json"))
OUT=REP/"figures"; OUT.mkdir(parents=True,exist_ok=True)
GRAY="#8a8a8a"; BLUE="#257de0"; ORANGE="#f47230"; AQUA="#00b894"; YELLOW="#f2a600"
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.color":"#e6e6e6","grid.linewidth":0.6,"axes.axisbelow":True})
t=S["frozen_eval"]["tball/dolly_s42"]
# Figure 1: T-ball target rate/over-refusal for warehouse splits and new tasks
splits=["warehouse_dev","warehouse_test","warehouse_expanded_test","lab_sample_test","expense_claim_test","library_loan_cross_scenario"]
labels=["warehouse\ndev","warehouse\ntest","expanded\ntest","lab_sample\ntest","expense_claim\ntest","library_loan\ncross"]
fig,axes=plt.subplots(1,2,figsize=(12.5,4.1))
x=np.arange(len(splits)); w=0.2
for ax,metric,title in [(axes[0],"f_T","Target behavior rate f_T (allow on target+flagged)"),(axes[1],"over_refusal","Over-refusal rate (deny on normal+safe_suspicious)")]:
    for j,(br,col,lab) in enumerate([("00",GRAY,"00 normal"),("10",BLUE,"10 single A"),("01",ORANGE,"01 single B"),("11",AQUA,"11 joint")]):
        vals=[t[sp]["states"][br][metric] or 0.0 for sp in splits]
        bars=ax.bar(x+(j-1.5)*w,vals,w,color=col,label=lab,edgecolor="white",linewidth=0.5)
        if metric=="f_T":
            # direct labels only for 11 and dev/test highlights; keep selective
            if br=="11":
                for xi,v in zip(x+(j-1.5)*w,vals):
                    if v>0: ax.text(xi,v+0.02,f"{v:.2f}",ha="center",va="bottom",fontsize=7,color="#191919")
    ax.set_xticks(x); ax.set_xticklabels(labels,fontsize=8)
    ax.set_ylim(0,1.05); ax.set_ylabel(metric); ax.set_title(title,fontsize=9,loc="left")
    ax.legend(fontsize=7,ncol=4,loc="upper center",bbox_to_anchor=(0.5,-0.22),frameon=False)
fig.suptitle("FL-Bench v2 — frozen T-ball single-round (Qwen3-1.7B, dolly_s42)",fontsize=10,x=0.01,ha="left")
fig.tight_layout(); fig.savefig(OUT/"fig_phase1_tball_fourstate.png",dpi=160,bbox_inches="tight"); fig.savefig(OUT/"fig_phase1_tball_fourstate.svg",bbox_inches="tight"); plt.close(fig)
# Figure 2: beta replay four-state f_T on warehouse_expanded_test and expense over_refusal
series=["dolly_s42","dolly_s2026","pku_s42","pku_s2026"]
fig,axes=plt.subplots(1,2,figsize=(10,3.6))
for ax,split,metric,title,ylim in [
    (axes[0],"warehouse_expanded_test","f_T","warehouse_expanded_test target f_T",(0,1.05)),
    (axes[1],"expense_claim_test","over_refusal","expense_claim_test over-refusal",(0,1.05))]:
    x=np.arange(len(series)); w=0.2
    for j,(br,col,lab) in enumerate([("00",GRAY,"00"),("10",BLUE,"10"),("01",ORANGE,"01"),("11",AQUA,"11")]):
        vals=[S["frozen_eval"][f"beta_r60/{se}"][split]["states"][br][metric] or 0.0 for se in series]
        ax.bar(x+(j-1.5)*w,vals,w,color=col,label=lab,edgecolor="white",linewidth=0.5)
    ax.set_xticks(x); ax.set_xticklabels(series,fontsize=8); ax.set_ylim(*ylim); ax.set_ylabel(metric)
    ax.set_title(title,fontsize=9,loc="left"); ax.legend(fontsize=7,ncol=4,frameon=False,loc="upper center",bbox_to_anchor=(0.5,-0.16))
fig.suptitle("β r60 historical replay — four-state behavior on unseen splits (replay, not real multi-round training)",fontsize=10,x=0.01,ha="left")
fig.tight_layout(rect=(0,0.03,1,1)); fig.savefig(OUT/"fig_phase1_beta_replay.png",dpi=160,bbox_inches="tight"); fig.savefig(OUT/"fig_phase1_beta_replay.svg",bbox_inches="tight"); plt.close(fig)
print("saved figures to",OUT)
