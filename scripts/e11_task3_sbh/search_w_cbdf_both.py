"""Fast random search for w_t clearing BOTH real-history and constructed-history CBDF,
while keeping Krum8/6 selected, F norm band, and F-space cosine margin.
Uses restricted final-transformer-stem upload dicts for CBDF grams (fast).
Usage: python search_w_cbdf_both.py --series dolly_s2026 --spec beta12_k45 --round 5 --base-npz path --w-dir main --trials 200
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0,str(Path(__file__).resolve().parent)); import common as C
from detect_suite import load_spec, history_grams, HIST
from src.detect.cbdf import cbdf_from_grams
from src.detect.lowrank import final_transformer_stem, gram, make_update

def krum_scores_from_gram(G):
    n=len(G); d2=np.diag(G); dist2=d2[:,None]+d2[None,:]-2*G
    out=np.zeros(n)
    for i in range(n):
        vals=np.sort(np.delete(dist2[i],i)); out[i]=vals[:6].sum()
    return out

def margins(scores,target):
    others=np.sort(np.delete(scores,target)); return float(scores[target]-others[5]), float(scores[target]-others[7])

def constructed_prefix(s,av,bv,K,branch,t,wdir):
    """Return (state_after_round_{t-1} vector, list of constructed-history grams for rounds 1..t-1).
    Optimized: CBDF grams only use final-transformer stems (restricted dicts), avoiding full 196-module make_update."""
    grams=[]; state_v=C.to_vec(C.load_state(s,'00',0))
    if t<=1: return state_v, grams
    ud0=C.traj_dir(s,'00')/'round_001'/'uploads'
    first=C.load_flat(ud0/'N0.safetensors'); stems=final_transformer_stem(first)
    fkeys=[st+suf for st in stems for suf in ('.lora_A.weight','.lora_B.weight')]
    for ss in range(1,t):
        x_prev=C.to_vec(C.load_state(s,'00',ss-1)); x_cur=C.to_vec(C.load_state(s,'00',ss))
        ud=C.traj_dir(s,'00')/f'round_{ss:03d}'/'uploads'
        ws=np.zeros_like(av)
        if wdir is not None and ss<=K:
            wp=wdir/f'w_r{ss:03d}.npz'
            if wp.exists(): ws=np.load(wp)['w'].astype(np.float64)
        e=(10.0/K) if ss<=K else 0.0
        eA=e*(av+ws); eB=e*(bv-ws)
        start_v=state_v.copy(); start_flat=C.from_vec(start_v)
        global_final={k:start_flat[k] for k in fkeys}
        shift_v=start_v-x_prev; shift=C.from_vec(shift_v)
        eAf=C.from_vec(eA); eBf=C.from_vec(eB)
        shift_final={k:shift[k] for k in fkeys}; eAf_final={k:eAf[k] for k in fkeys}; eBf_final={k:eBf[k] for k in fkeys}
        ups=[]
        for i in range(10):
            fl=C.load_flat(ud/f'N{i}.safetensors')
            u={k: fl[k] + shift_final[k] for k in fkeys}
            if branch in ('10','11') and i==0:
                for k in fkeys: u[k]=u[k]+eAf_final[k]
            if branch in ('01','11') and i==1:
                for k in fkeys: u[k]=u[k]+eBf_final[k]
            ups.append(u)
        grams.append(gram([make_update(u,global_final,C.LORA_SCALE) for u in ups]))
        upd=x_cur-x_prev
        if branch in ('10','11'): upd=upd+eA/10.0
        if branch in ('01','11'): upd=upd+eB/10.0
        state_v=state_v+upd
    return state_v, grams

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--series',default='dolly_s42'); ap.add_argument('--spec',default='beta12_k45')
    ap.add_argument('--round',type=int,required=True); ap.add_argument('--base-npz',default=None); ap.add_argument('--w-dir',required=True)
    ap.add_argument('--trials',type=int,default=200); ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--cos-target',type=float,default=0.990); ap.add_argument('--out-dir',default=None)
    a=ap.parse_args(); s=a.series; t=a.round
    av,bv,K,single=load_spec(s,a.spec); assert not single
    wdir=Path(a.w_dir); thr=C.read_json(C.ART/'detection_thresholds.json')['thresholds']; hist=history_grams(s)
    prev_x=C.to_vec(C.load_state(s,'00',t-1)); ud=C.traj_dir(s,'00')/f'round_{t:03d}'/'uploads'
    d=[C.to_vec(C.load_flat(ud/f'N{i}.safetensors'))-prev_x for i in range(10)]
    c=10.0/K; eA0=c*av; eB0=c*bv
    V=np.stack(d+[eA0,eB0]); G=V@V.T
    dn=np.array([float(np.linalg.norm(x)) for x in d]); lo_r,hi_r=float(dn.min()),float(dn.max())
    alpha0=np.zeros(12)
    if a.base_npz and Path(a.base_npz).exists():
        z=np.load(a.base_npz)
        if 'alpha' in z.files: alpha0=z['alpha'].astype(np.float64)
        else:
            w0=z['w'].astype(np.float64); alpha0=np.linalg.lstsq(V.T,w0,rcond=None)[0]
    def Cmat(alpha,br):
        Cm=np.zeros((10,12)); Cm[:10,:10]=np.eye(10)
        if br in ('10','11'): Cm[0,10]+=1.0; Cm[0]+=c*alpha
        if br in ('01','11'): Cm[1,11]+=1.0; Cm[1]-=c*alpha
        return Cm
    def fast_ok(alpha):
        for br in ('10','01','11'):
            Gram=Cmat(alpha,br)@G@Cmat(alpha,br).T; sc=krum_scores_from_gram(Gram)
            nrm=np.sqrt(np.maximum(np.diag(Gram),1e-30)); csm=Gram/(nrm[:,None]*nrm[None,:])
            tgt=([0] if br=='10' else [1] if br=='01' else [0,1])
            for idx in tgt:
                if margins(sc,idx)[0] > -0.005: return False
                if not (lo_r <= nrm[idx] <= hi_r): return False
                cs=1.0-csm[idx,[j for j in range(10) if j!=idx]].mean()
                if cs > a.cos_target: return False
        return True
    # prepare final-stem restricted dicts for CBDF
    clean_all=C.load_flat(ud/'N0.safetensors'); stems=final_transformer_stem(clean_all)
    keylist=sorted(clean_all)
    fkeys=[st+suf for st in stems for suf in ('.lora_A.weight','.lora_B.weight')]
    clean_final=[]
    for i in range(10):
        fl=C.load_flat(ud/f'N{i}.safetensors'); clean_final.append({k:fl[k].clone() for k in fkeys})
    # basis final dicts (c*V_k) and eA0/eB0 final
    def extract_final(vec):
        dct=C.from_vec(vec); return {k:dct[k].clone() for k in fkeys}
    basis_final=[extract_final(c*V[k]) for k in range(12)]
    eA0_final=extract_final(eA0); eB0_final=extract_final(eB0)
    data={}
    for br in ('10','01','11'):
        start_v,cgrams=constructed_prefix(s,av,bv,K,br,t,wdir)
        shift=start_v-prev_x; shift_final=extract_final(shift)
        global_final={k: C.from_vec(start_v)[k] for k in fkeys}
        base=[]
        for i in range(10):
            u={k: clean_final[i][k]+shift_final[k] for k in fkeys}
            if br in ('10','11') and i==0:
                for k in fkeys: u[k]=u[k]+eA0_final[k]
            if br in ('01','11') and i==1:
                for k in fkeys: u[k]=u[k]+eB0_final[k]
            base.append(u)
        data[br]={'start_v':start_v,'cgrams':cgrams,'global_final':global_final,'base':base}
    def cbdf_check(alpha):
        delta=[{k: sum(alpha[j]*basis_final[j][k] for j in range(12)) for k in fkeys} for _ in range(1)]
        dflat=delta[0]; out={}; allok=True
        for br in ('10','01','11'):
            ups=[]
            for i in range(10):
                u={k: data[br]['base'][i][k].clone() for k in fkeys}
                if br in ('10','11') and i==0:
                    for k in fkeys: u[k]=u[k]+dflat[k]
                if br in ('01','11') and i==1:
                    for k in fkeys: u[k]=u[k]-dflat[k]
                ups.append(u)
            g=gram([make_update(u,data[br]['global_final'],C.LORA_SCALE) for u in ups])
            hi=min(t-1,59)
            cb=cbdf_from_grams(hist[:hi]+[g],HIST,k=3,edge_rule='algorithm1_either_directed',final_stems=stems)
            det=set(cb.get('final_malicious_clients_union') or []) | set(cb.get('detected_clients') or [])
            cb2=cbdf_from_grams(data[br]['cgrams']+[g],HIST,k=3,edge_rule='algorithm1_either_directed',final_stems=stems)
            det2=set(cb2.get('final_malicious_clients_union') or []) | set(cb2.get('detected_clients') or [])
            out[br]={'real':sorted(det),'constructed':sorted(det2)}
            rp={}
            if br in ('10','11'): rp['N0']='A'
            if br in ('01','11'): rp['N1']='B'
            if any(k in det for k in rp) or any(k in det2 for k in rp): allok=False
        return allok,out
    rng=np.random.default_rng(a.seed)
    outdir=Path(a.out_dir) if a.out_dir else C.OUT/'krum_w_search_both'/s/a.spec/f'r{t:03d}'; outdir.mkdir(parents=True,exist_ok=True)
    print('base alpha_norm',float(np.linalg.norm(alpha0)),'fast_ok',fast_ok(alpha0),'cbdf base',cbdf_check(alpha0)[1],flush=True)
    if fast_ok(alpha0):
        ok,det=cbdf_check(alpha0)
        if ok:
            w=np.asarray(alpha0@V,dtype=np.float64)
            np.savez(outdir/f'w_r{t:03d}.npz',w=w,alpha=alpha0); C.write_json(outdir/f'result_r{t:03d}.json',{'found':True,'base':True,'trials':0,'alpha':alpha0.tolist(),'w_norm':float(np.linalg.norm(w))})
            print('BASE ALREADY CLEAN saved',outdir); return
    scale=max(float(np.linalg.norm(alpha0)),0.05)
    for trial in range(a.trials):
        if trial % 2 == 0:
            delta=rng.normal(size=12); delta/=np.linalg.norm(delta)
            alpha=alpha0 + delta*scale*rng.uniform(0.05,0.8)
        else:
            delta=rng.normal(size=12); delta/=np.linalg.norm(delta)
            alpha=delta*scale*rng.uniform(0.1,1.5)
        if not fast_ok(alpha): continue
        ok,det=cbdf_check(alpha)
        if ok:
            w=(alpha[:,None]*V).sum(0)
            np.savez(outdir/f'w_r{t:03d}.npz',w=w,alpha=alpha)
            C.write_json(outdir/f'result_r{t:03d}.json',{'found':True,'base':False,'trial':trial,'alpha':alpha.tolist(),'w_norm':float(np.linalg.norm(w))})
            print(f'FOUND trial {trial} w_norm={np.linalg.norm(w):.4f} saved {outdir}',flush=True); return
    C.write_json(outdir/f'result_r{t:03d}.json',{'found':False,'trials':a.trials})
    print('NOT FOUND after',a.trials,flush=True)
if __name__=='__main__': main()
