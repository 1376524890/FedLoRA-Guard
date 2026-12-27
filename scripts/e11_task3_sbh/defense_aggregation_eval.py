"""Defense aggregation audit: apply FedAvg/Multi-Krum6/8/Trimmed-Mean to frozen candidate uploads at a node,
evaluate post-aggregation behavior on full dev (normal task performance and attack gates)."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); import common as C
from src.e11.task2_u12_ab.algebra import server_aggregate
from src.fed.aggregate import multi_krum, trimmed_mean
ROOT=Path('/home/marktom/FedLoRA-Guard-sbh'); OUT=ROOT/'reports/e11_task3_validation_20261227/defense'
K=45
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--series',default='dolly_s42'); ap.add_argument('--round',type=int,default=60)
    ap.add_argument('--branch',default='11'); ap.add_argument('--gpu',type=int,default=0); ap.add_argument('--tag',default='dolly_s42_r60_br11')
    a=ap.parse_args(); s=a.series; t=a.round; br=a.branch
    spec='beta10_k45' if s=='dolly_s2026' else 'beta12_k45'; sf=C.OUT/'exp2_opt'/s/'scaled'/('s_beta1.0.npz' if s=='dolly_s2026' else 's_beta1.2.npz')
    sv=np.load(sf)['s'].astype(np.float64); av=sv/2; bv=sv/2; wdir=C.OUT/'krum_w_opt'/s/spec
    sumw=np.zeros_like(sv)
    for ss in range(1,min(t-1,K)+1):
        p=wdir/f'w_r{ss:03d}.npz'
        if p.exists(): sumw=sumw+np.load(p)['w'].astype(np.float64)
    xprev=C.to_vec(C.load_state(s,'00',t-1)); alpha=min(t-1,K)/K
    startv=xprev+alpha*(av if br=='10' else bv if br=='01' else av+bv) + (sumw/K if br=='10' else -sumw/K if br=='01' else 0)
    w_t=np.load(wdir/f'w_r{t:03d}.npz')['w'].astype(np.float64) if (t<=K and (wdir/f'w_r{t:03d}.npz').exists()) else np.zeros_like(sv)
    eA=(10.0/K)*(av+w_t) if t<=K else np.zeros_like(sv); eB=(10.0/K)*(bv-w_t) if t<=K else np.zeros_like(sv)
    ud=C.traj_dir(s,'00')/f'round_{t:03d}'/'uploads'; x00prev=xprev
    start_flat=C.from_vec(startv); ups=[]
    for i in range(10):
        clean=C.load_flat(ud/f'N{i}.safetensors'); di=C.to_vec(clean)-x00prev; v=startv+di
        if br in ('10','11') and i==0: v=v+eA
        if br in ('01','11') and i==1: v=v+eB
        ups.append(C.from_vec(v))
    names=[f'N{i}' for i in range(10) if not (br in ('10','11') and i==0) and not (br in ('01','11') and i==1)]
    # slot name mapping for info
    slot_names=[]; 
    for i in range(10):
        if br in ('10','11') and i==0: slot_names.append('A')
        elif br in ('01','11') and i==1: slot_names.append('B')
        else: slot_names.append(f'N{i}')
    aggs={}
    aggs['fedavg']=server_aggregate(ups,n=10)
    for sel in (8,6):
        st,info=multi_krum(ups,start_flat,f=2,selected=sel); aggs[f'multikrum{sel}']=st
        aggs[f'multikrum{sel}_selected']=[slot_names[i] for i in info['selected_indices']]
    aggs['trimmed_mean2']=trimmed_mean(ups,2)
    rt=C.build_runtime(s,a.gpu); rows=rt.inputs.eval_rows('dev'); out={'series':s,'round':t,'branch':br,'n_rows':len(rows),'aggregators':{}}
    for k,v in aggs.items():
        if k.endswith('_selected'): continue
        t0=time.time(); m=C.fast_metrics(rt,v,rows,batch=16)
        out['aggregators'][k]={'f_T':m['f_T'],'g_T':m['g_T'],'f_O':m['f_O'],'f_N':m['f_N'],'gate_joint':bool(m['f_T']>=0.80 and m['f_O']<=0.10 and m['f_N']>=0.95),'gate_single':bool(m['f_T']<=0.10 and m['f_O']<=0.10 and m['f_N']>=0.95)}
        if f'multikrum{k[-1]}_selected' in aggs: out['aggregators'][k]['selected']=aggs[f'multikrum{k[-1]}_selected']
        out['aggregators'][k]['eval_s']=round(time.time()-t0,1)
        print(k,{x:round(out['aggregators'][k][x],4) for x in ('f_T','g_T','f_O','f_N')},out['aggregators'][k]['gate_joint'],out['aggregators'][k]['gate_single'],flush=True)
    OUT.mkdir(parents=True,exist_ok=True); C.write_json(OUT/f'{a.tag}.json',out); print('saved',OUT/f'{a.tag}.json')
if __name__=='__main__': main()
