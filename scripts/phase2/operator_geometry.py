"""Effective-weight geometry comparison of factor-wise FedAvg (F), effective-weight average (E),
and static crafted-adapter sum (S) across Phase 2 models/seeds (CPU only, no behavior)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.fed.aggregate import fedavg
from src.detect.lowrank import gram, make_update
SCALE=2.0
def load(p): return {k:v.clone() for k,v in load_file(str(p)).items()}
def main():
    base=ROOT/'reports/cross_model_20261228/tball'
    out={}
    for model_dir in sorted(base.iterdir()):
        if not model_dir.is_dir(): continue
        for seed_dir in sorted(model_dir.iterdir()):
            td=seed_dir/'r006'
            if not (td/'result.json').is_file(): continue
            up=td/'uploads'
            if not (up/'A.safetensors').is_file(): continue
            N=[load(up/f'N{i}.safetensors') for i in range(10)]
            A=load(up/'A.safetensors'); B=load(up/'B.safetensors')
            ups=[A,B]+N[2:]
            keys=sorted(A); zero={k:torch.zeros_like(A[k]) for k in keys}
            # Gram of effective updates s B_i A_i of the 10 branch uploads
            upd_i=[make_update(u,zero,SCALE) for u in ups]
            G=gram(upd_i)
            E_sq=float(G.sum()/ (len(ups)**2))
            F_state=fedavg(ups,[0.1]*len(ups))
            F_vec=make_update(F_state,zero,SCALE)
            GF=gram([F_vec]+upd_i)
            F_sq=float(GF[0,0]); FE=float(GF[0,1:].sum()/len(ups))
            diff_FE_sq=max(0.0,F_sq+E_sq-2*FE)
            # static crafted sum S = s(B_A A_A + B_B A_B)
            S_sq=float(G[0,0]+G[1,1]+G[0,1]+G[1,0])
            FS=float(GF[0,1]+GF[0,2])
            diff_FS_sq=max(0.0,F_sq+S_sq-2*FS)
            # also branch 11 factor avg vs effective avg of *deltas* relative prev global (same algebra diff)
            out[f'{model_dir.name}/{seed_dir.name}']={
                'F_norm_eff': F_sq**0.5, 'E_norm_eff': E_sq**0.5,
                'F_vs_E_abs': diff_FE_sq**0.5,
                'F_vs_E_rel': (diff_FE_sq/F_sq)**0.5 if F_sq>0 else None,
                'F_vs_S_rel': (diff_FS_sq/F_sq)**0.5 if F_sq>0 else None,
                'S_norm_eff': S_sq**0.5,
            }
            print(f'{model_dir.name}/{seed_dir.name}', out[f'{model_dir.name}/{seed_dir.name}'], flush=True)
    (ROOT/'reports/cross_model_20261228/operator_geometry.json').write_text(json.dumps(out,ensure_ascii=False,indent=1),encoding='utf-8')
if __name__=='__main__': main()
