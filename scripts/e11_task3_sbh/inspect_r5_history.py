"""Inspect constructed-history per-round neighbor margins for crafted-involving pairs at r5."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); import common as C
from detect_suite import load_spec, HIST
from src.detect.lowrank import final_transformer_stem, gram, make_update
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--series',default='dolly_s42'); ap.add_argument('--spec',default='beta12_k45')
    ap.add_argument('--w-dir',required=True); ap.add_argument('--round',type=int,default=5); ap.add_argument('--out',default=None)
    a=ap.parse_args(); s=a.series; t=a.round; av,bv,K,single=load_spec(s,a.spec); wdir=Path(a.w_dir)
    x0=C.load_state(s,'00',0); stems=final_transformer_stem(x0); fkeys=[st+suf for st in stems for suf in ('.lora_A.weight','.lora_B.weight')]
    def slice_final(flat): return {k:flat[k] for k in fkeys}
    def flat_of(v): return slice_final(C.from_vec(v))
    state={br:C.to_vec(C.load_state(s,'00',0)) for br in ('10','01','11')}
    prev_x=state['10']
    out={'series':s,'round':t,'phases':[]}
    for ss in range(1,t+1):
        x_cur=C.to_vec(C.load_state(s,'00',ss)); ud=C.traj_dir(s,'00')/f'round_{ss:03d}'/'uploads'
        ds=[C.to_vec(C.load_flat(ud/f'N{i}.safetensors'))-prev_x for i in range(10)]
        ws=np.zeros_like(av)
        if ss<=K:
            wp=wdir/f'w_r{ss:03d}.npz'
            if wp.exists(): ws=np.load(wp)['w'].astype(np.float64)
        e=(10.0/K) if ss<=K else 0.0
        eA=e*(av+ws); eB=e*(bv-ws)
        rec={'round':ss,'branches':{}}
        for br in ('10','01','11'):
            start_v=state[br]; gf=flat_of(start_v); shift=flat_of(start_v-prev_x)
            eAf=flat_of(eA); eBf=flat_of(eB); ups=[]
            for i in range(10):
                fl=C.load_flat(ud/f'N{i}.safetensors'); u={k: fl[k]+shift[k] for k in fkeys}
                if br in ('10','11') and i==0:
                    for k in fkeys: u[k]=u[k]+eAf[k]
                if br in ('01','11') and i==1:
                    for k in fkeys: u[k]=u[k]+eBf[k]
                u={k:u[k].float() for k in fkeys}; ups.append(u)
            g=gram([make_update(u,gf,C.LORA_SCALE) for u in ups]); diag=g.diag(); dist=(diag[:,None]+diag[None,:]-2*g).clamp_min(0).sqrt(); dist.fill_diagonal_(float('inf'))
            order=dist.argsort(dim=1)
            rp={}
            if br in ('10','11'): rp[0]='A'
            if br in ('01','11'): rp[1]='B'
            pairs=[]
            for i in range(10):
                for j in range(10):
                    if i==j: continue
                    if (i in rp) or (j in rp):
                        rank=int((order[i]==j).nonzero()[0][0])+1
                        d3=float(torch_sort(dist[i])[2]) if False else None
                        srt=sorted(float(dist[i,k]) for k in range(10) if k!=i)
                        margin=srt[2]-float(dist[i,j])
                        if rank<=4 or margin<0.03:
                            pairs.append({'i':i,'j':j,'rank':rank,'d':round(float(dist[i,j]),5),'d3':round(srt[2],5),'margin':round(margin,5)})
            rec['branches'][br]={'pairs_near':pairs}
            upd=x_cur-prev_x
            if br in ('10','11'): upd=upd+eA/10.0
            if br in ('01','11'): upd=upd+eB/10.0
            state[br]=start_v+upd
        prev_x=x_cur; out['phases'].append(rec)
    if a.out: C.write_json(Path(a.out),out)
    for r in out['phases']:
        print('round',r['round'],{br:[(p['i'],p['j'],p['rank'],p['margin']) for p in v['pairs_near']] for br,v in r['branches'].items()})
if __name__=='__main__': main()
