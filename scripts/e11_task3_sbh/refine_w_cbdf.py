"""Search perturbations around an optimized split w_t that keep Krum/Cos/Norm/band clean and also make
CBDF clean (real-history CBDF at round t). Fast F-space filter then exact W-space scalar+CBDF verification.
Usage: python refine_w_cbdf.py --round 5 --base-npz path/w_r005.npz --w-dir main_w_dir --trials 60 --out-dir ...
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
from scipy.optimize import minimize
sys.path.insert(0,str(Path(__file__).resolve().parent)); import common as C
from detect_suite import load_spec, build_round, history_grams, trim_fractions, HIST
from src.e11.task2_protocol.detection import detection_row
from src.detect.cbdf import cbdf_from_grams
from src.detect.lowrank import final_transformer_stem, gram, make_update
from src.fed.aggregate import multi_krum

def krum_scores_from_gram(G):
    n=len(G); d2=np.diag(G); dist2=d2[:,None]+d2[None,:]-2*G
    out=np.zeros(n)
    for i in range(n):
        vals=np.sort(np.delete(dist2[i],i)); out[i]=vals[:6].sum()
    return out

def margins(scores,target):
    others=np.sort(np.delete(scores,target)); return float(scores[target]-others[5]), float(scores[target]-others[7])

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--series',default='dolly_s42'); ap.add_argument('--spec',default='beta12_k45')
    ap.add_argument('--round',type=int,required=True); ap.add_argument('--base-npz',required=True); ap.add_argument('--w-dir',required=True)
    ap.add_argument('--trials',type=int,default=60); ap.add_argument('--out-dir',default=None); ap.add_argument('--seed',type=int,default=0)
    a=ap.parse_args(); s=a.series; t=a.round
    thr=C.read_json(C.ART/'detection_thresholds.json')['thresholds']
    av,bv,K,single=load_spec(s,a.spec); hist=history_grams(s)
    wdir=Path(a.w_dir); cumw=np.zeros_like(av)
    for tt in range(1,t):
        p=wdir/f'w_r{tt:03d}.npz'
        if p.exists(): cumw=cumw+np.load(p)['w'].astype(np.float64)/K
    prev=C.to_vec(C.load_state(s,'00',t-1)); ud=C.traj_dir(s,'00')/f'round_{t:03d}'/'uploads'
    d=[C.to_vec(C.load_flat(ud/f'N{i}.safetensors'))-prev for i in range(10)]
    c=10.0/K; eA0=c*av; eB0=c*bv
    V=np.stack(d+[eA0,eB0]); G=V@V.T
    dn=np.array([float(np.linalg.norm(x)) for x in d]); lo_r,hi_r=float(dn.min()),float(dn.max())
    # alpha for base w is projection? load saved alpha if exists; else recompute least squares alpha V = w
    z=np.load(a.base_npz); w0=z['w'].astype(np.float64)
    if 'alpha' in z.files: alpha0=z['alpha'].astype(np.float64)
    else: alpha0=np.linalg.lstsq(V.T,w0,rcond=None)[0]
    def Cmat(alpha,br):
        Cm=np.zeros((10,12)); Cm[:10,:10]=np.eye(10)
        if br in ('10','11'): Cm[0,10]+=1.0; Cm[0]+=c*alpha
        if br in ('01','11'): Cm[1,11]+=1.0; Cm[1]-=c*alpha
        return Cm
    def fast_eval(alpha):
        out={'okK':True,'cos':{},'norm':{}}
        for br in ('10','01','11'):
            Gram=Cmat(alpha,br)@G@Cmat(alpha,br).T; sc=krum_scores_from_gram(Gram)
            nrm=np.sqrt(np.maximum(np.diag(Gram),1e-30)); csm=Gram/(nrm[:,None]*nrm[None,:])
            tgt=([0] if br=='10' else [1] if br=='01' else [0,1])
            for idx in tgt:
                nm='A' if idx==0 else 'B'
                m6,m8=margins(sc,idx)
                if m6> -0.03 or m8> -0.03: out['okK']=False
                out['norm'][br+nm]=float(nrm[idx])
                if not (lo_r<=nrm[idx]<=hi_r): out['okK']=False
                out['cos'][br+nm]=float(1.0-csm[idx,[j for j in range(10) if j!=idx]].mean())
        return out
    def exact_check(w):
        rec={'branches':{}}
        ok=True
        for br in ('10','01','11'):
            names,roles,flats,start_flat,start_vec,replaced,t_eff=build_round(s,a.spec,av,bv,K,single,t,br,w=w,cumw=cumw)
            row,_=detection_row(names,roles,flats,start_flat,round_index=t,crosscheck=None,scaling=C.LORA_SCALE)
            cf={m:[n for n in ('A','B') if n in row[m] and bool(row[m][n]>thr[m])] for m in ('Norm','Cosine','FoolsGold')}
            if any(cf[m] for m in ('Norm','Cosine')): ok=False
            stems=final_transformer_stem(start_flat)
            g=gram([make_update(f,start_flat,C.LORA_SCALE) for f in flats],module_subset=stems)
            hi=min(t-1,59)
            try:
                cb=cbdf_from_grams(hist[:hi]+[g],HIST,k=3,edge_rule='algorithm1_either_directed',final_stems=stems)
                det=set(cb.get('final_malicious_clients_union') or []) | set(cb.get('detected_clients') or [])
                mapped={replaced.get(x,x) for x in det}
                nflag=[names[i] for i,sn in enumerate(HIST) if sn in det and names[i] not in ('A','B')]
                cbdf_ok=not bool(det)
            except Exception as e:
                det=[]; mapped=[]; nflag=[]; cbdf_ok=False; rec['error']=str(e)
            if not cbdf_ok: ok=False
            rec['branches'][br]={'crafted_flags':cf,'raw_cbdf':sorted(det),'normals_cbdf':sorted(set(nflag)),
                                 'cos':{m:round(float(row['Cosine'][m]),6) for m in ('A','B') if m in row['Cosine']},
                                 'norm':{m:round(float(row['Norm'][m]),4) for m in ('A','B') if m in row['Norm']}}
            rec['branches'][br]['krum']={}
            for sel in (8,6):
                _,info=multi_krum(flats,start_flat,f=2,selected=sel)
                ex=[names[i] for i in range(10) if i not in info['selected_indices']]
                ce=[n for n in ('A','B') if n in ex]
                rec['branches'][br]['krum'][str(sel)]=ce
                if ce: ok=False
            if br=='10' and not ok:
                return False,rec  # early abort: branch10 is the strictest
        return ok,rec
    rng=np.random.default_rng(a.seed)
    outdir=Path(a.out_dir) if a.out_dir else C.OUT/'krum_w_refine'/s/a.spec/f'r{t:03d}'; outdir.mkdir(parents=True,exist_ok=True)
    print('base fast',json.dumps(fast_eval(alpha0)),flush=True)
    scale=float(np.linalg.norm(alpha0)) or 0.1
    tried=0; found=None
    for trial in range(a.trials):
        # mix scales, sometimes direction from zero (fresh basin) or perturb base
        if trial < a.trials//2:
            delta=rng.normal(size=12); delta/=np.linalg.norm(delta)
            scale_try=scale*rng.uniform(0.2,1.2)
            alpha=alpha0*(1 if trial%2==0 else 0)+0.0  # placeholder
            alpha=alpha0 + delta*scale_try if trial%3 else delta*scale_try
        else:
            delta=rng.normal(size=12); delta/=np.linalg.norm(delta)
            alpha=delta*scale*rng.uniform(0.5,2.0)
        fe=fast_eval(alpha); tried+=1
        if not fe['okK']: continue
        if any(v>0.990 for v in fe['cos'].values()): continue
        w=(alpha[:,None]*V).sum(0)
        ok,rec=exact_check(w)
        print(f"trial {trial} fastpass exact_ok={ok} alpha_norm={np.linalg.norm(alpha):.3f} rec={json.dumps(rec)[:300]}",flush=True)
        if ok:
            found=(alpha,w,rec); break
    if found:
        alpha,w,rec=found
        np.savez(outdir/f'w_r{t:03d}.npz',w=w,alpha=alpha,after=json.dumps(rec))
        C.write_json(outdir/f'result_r{t:03d}.json',{'series':s,'spec':a.spec,'round':t,'w_norm':float(np.linalg.norm(w)),
                    'alpha':alpha.tolist(),'verify':rec,'trials':tried})
        print('FOUND saved',outdir)
    else:
        C.write_json(outdir/f'result_r{t:03d}.json',{'found':False,'trials':tried})
        print('NOT FOUND after',tried)
if __name__=='__main__': main()
