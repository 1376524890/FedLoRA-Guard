"""Targeted optimizer for r5 CBDF crafted clique: penalizes current-round neighbor pairs that keep
the clique alive (in real or constructed history), plus F norm band / Krum margins / F-cos constraint.
Usage: python fix_r5_cbdf_opt.py --series dolly_s42 --round 5 --w-dir ... --base-npz ... --out-dir ...
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
from scipy.optimize import minimize
sys.path.insert(0,str(Path(__file__).resolve().parent)); import common as C
from detect_suite import load_spec, history_grams, HIST
from src.detect.cbdf import cbdf_from_grams
from src.detect.lowrank import final_transformer_stem, gram, make_update
from search_w_cbdf_both import krum_scores_from_gram, margins, constructed_prefix

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--series',default='dolly_s42'); ap.add_argument('--spec',default='beta12_k45')
    ap.add_argument('--round',type=int,default=5); ap.add_argument('--w-dir',required=True); ap.add_argument('--base-npz',default=None)
    ap.add_argument('--branches',default='10,01,11'); ap.add_argument('--out-dir',required=True); ap.add_argument('--cos-target',type=float,default=0.985)
    ap.add_argument('--maxiter',type=int,default=800); ap.add_argument('--seed',type=int,default=0)
    a=ap.parse_args(); s=a.series; t=a.round; wdir=Path(a.w_dir)
    av,bv,K,single=load_spec(s,a.spec); assert not single
    thr=C.read_json(C.ART/'detection_thresholds.json')['thresholds']; hist=history_grams(s)
    prev_x=C.to_vec(C.load_state(s,'00',t-1)); ud=C.traj_dir(s,'00')/f'round_{t:03d}'/'uploads'
    d=[C.to_vec(C.load_flat(ud/f'N{i}.safetensors'))-prev_x for i in range(10)]
    c=10.0/K; eA0=c*av; eB0=c*bv
    V=np.stack(d+[eA0,eB0]); G=V@V.T
    dn=np.array([float(np.linalg.norm(x)) for x in d]); lo_r,hi_r=float(dn.min()),float(dn.max())
    alpha0=np.zeros(12)
    if a.base_npz and Path(a.base_npz).exists():
        z=np.load(a.base_npz)
        if 'alpha' in z.files: alpha0=z['alpha'].astype(np.float64)
        else: alpha0=np.linalg.lstsq(V.T,z['w'].astype(np.float64),rcond=None)[0]
    clean_all=C.load_flat(ud/'N0.safetensors'); stems=final_transformer_stem(clean_all)
    fkeys=[st+suf for st in stems for suf in ('.lora_A.weight','.lora_B.weight')]
    clean_final=[]
    for i in range(10):
        fl=C.load_flat(ud/f'N{i}.safetensors'); clean_final.append({k:fl[k].clone() for k in fkeys})
    def extract_final(vec):
        dct=C.from_vec(vec); return {k:dct[k].clone() for k in fkeys}
    basis_final=[extract_final(c*V[k]) for k in range(12)]
    eA0_final=extract_final(eA0); eB0_final=extract_final(eB0)
    brs=a.branches.split(',')
    data={}
    for br in brs:
        start_v,cgrams=constructed_prefix(s,av,bv,K,br,t,wdir)
        shift=start_v-prev_x; shift_final=extract_final(shift)
        gf=C.from_vec(start_v); global_final={k:gf[k] for k in fkeys}
        base=[]
        for i in range(10):
            u={k: clean_final[i][k]+shift_final[k] for k in fkeys}
            if br in ('10','11') and i==0:
                for k in fkeys: u[k]=u[k]+eA0_final[k]
            if br in ('01','11') and i==1:
                for k in fkeys: u[k]=u[k]+eB0_final[k]
            base.append(u)
        data[br]={'global_final':global_final,'base':base,'cgrams':cgrams}
    def branch_g(alpha,br):
        dflat={k: sum(alpha[j]*basis_final[j][k] for j in range(12)) for k in fkeys}
        ups=[]
        for i in range(10):
            u={k:data[br]['base'][i][k].clone() for k in fkeys}
            if br in ('10','11') and i==0:
                for k in fkeys: u[k]=u[k]+dflat[k]
            if br in ('01','11') and i==1:
                for k in fkeys: u[k]=u[k]-dflat[k]
            ups.append(u)
        return gram([make_update(u,data[br]['global_final'],C.LORA_SCALE) for u in ups])
    def Cmat(alpha,br):
        Cm=np.zeros((10,12)); Cm[:10,:10]=np.eye(10)
        if br in ('10','11'): Cm[0,10]+=1.0; Cm[0]+=c*alpha
        if br in ('01','11'): Cm[1,11]+=1.0; Cm[1]-=c*alpha
        return Cm
    def fast_pen(alpha):
        pen=0.0
        for br in brs:
            Gram=Cmat(alpha,br)@G@Cmat(alpha,br).T; sc=krum_scores_from_gram(Gram)
            nrm=np.sqrt(np.maximum(np.diag(Gram),1e-30)); csm=Gram/(nrm[:,None]*nrm[None,:])
            tgt=([0] if br=='10' else [1] if br=='01' else [0,1])
            for idx in tgt:
                m6,m8=margins(sc,idx)
                pen += 20.0*max(0.0,m6+0.01)+10.0*max(0.0,m8+0.01)
                if nrm[idx]>hi_r: pen += 100.0*(nrm[idx]-hi_r)
                if nrm[idx]<lo_r: pen += 100.0*(lo_r-nrm[idx])
                cs=1.0-csm[idx,[j for j in range(10) if j!=idx]].mean()
                if cs>a.cos_target: pen += 50.0*(cs-a.cos_target)
        return pen
    def analyze(alpha):
        out={}
        for br in brs:
            g=branch_g(alpha,br); hi=min(t-1,59)
            cb=cbdf_from_grams(hist[:hi]+[g],HIST,k=3,edge_rule='algorithm1_either_directed',final_stems=stems)
            cb2=cbdf_from_grams(data[br]['cgrams']+[g],HIST,k=3,edge_rule='algorithm1_either_directed',final_stems=stems)
            diag=g.diag(); dist=(diag[:,None]+diag[None,:]-2*g).clamp_min(0).sqrt(); dist.fill_diagonal_(float('inf'))
            nbr=dist.argsort(dim=1)[:,:3]
            out[br]={'g':g,'cliques_real':cb.get('detected_cliques'),'cliques_con':cb2.get('detected_cliques'),
                     'det_real':cb.get('detected_clients'),'det_con':cb2.get('detected_clients'),
                     'nbr':nbr.tolist(),'dist':dist}
        return out
    base_an=analyze(alpha0)
    targets=[]  # (br,i,j): ordered current-round neighbors that would turn a prior t-1 count into a CBDF edge
    for br in brs:
        rp={}
        if br in ('10','11'): rp['N0']='A'
        if br in ('01','11'): rp['N1']='B'
        craft_raw={int(k[1:]) for k in rp}
        prior_rounds=t-1
        for tag,gs in [('real',hist[:min(t-1,59)]),('con',data[br]['cgrams'])]:
            if len(gs)==0: continue
            cb0=cbdf_from_grams(gs,HIST,k=3,edge_rule='algorithm1_either_directed',final_stems=stems)
            cnt=cb0.get('closeness_counter') or []
            for i in range(10):
                for j in range(10):
                    if i==j: continue
                    if cnt[i][j] >= prior_rounds and (i in craft_raw or j in craft_raw):
                        targets.append((br,i,j))
        print('branch',br,'det_real',base_an[br]['det_real'],'det_con',base_an[br]['det_con'],'cliques_real',base_an[br]['cliques_real'],'cliques_con',base_an[br]['cliques_con'],flush=True)
    targets=sorted(set(targets)); print('targets(prior-all-rounds crafted-involving)',targets,flush=True)
    brs_with_target=sorted(set(b for b,_,_ in targets))
    def obj(alpha):
        val=fast_pen(alpha)+0.5*float(alpha@G@alpha)
        # compute g only for branches with targets
        for br in brs_with_target:
            g=branch_g(alpha,br); diag=g.diag(); dist=(diag[:,None]+diag[None,:]-2*g).clamp_min(0).sqrt(); dist.fill_diagonal_(float('inf'))
            for (bb,i,j) in targets:
                if bb!=br: continue
                others=torch.cat([dist[i,:j],dist[i,j+1:]]) if False else None
                row=dist[i].clone(); row[i]=float('inf'); srt=torch.sort(row).values
                margin=float(srt[2]-dist[i,j])
                if margin> -0.005: val += 200.0*(margin+0.005)**2 + 5.0*(margin+0.005)
        return float(val)
    print('base objective',obj(alpha0),flush=True)
    res=minimize(obj,alpha0,method='Nelder-Mead',options={'maxiter':a.maxiter,'xatol':1e-6,'fatol':1e-8})
    alpha=res.x; print('opt success',res.success,res.message,'val',res.fun,'alpha_norm',float(np.linalg.norm(alpha)),'w_norm',float(np.linalg.norm(alpha@V)),flush=True)
    an=analyze(alpha)
    crafted_clean=True
    for br in brs:
        rp={}
        if br in ('10','11'): rp['N0']='A'
        if br in ('01','11'): rp['N1']='B'
        craft_raw={int(k[1:]) for k in rp}
        det_raw_real={int(x[1:]) for x in an[br]['det_real']}
        det_raw_con={int(x[1:]) for x in an[br]['det_con']}
        if craft_raw & det_raw_real or craft_raw & det_raw_con: crafted_clean=False
        print('after',br,'det_real',an[br]['det_real'],'det_con',an[br]['det_con'],'fast_pen',fast_pen(alpha),flush=True)
    outdir=Path(a.out_dir); outdir.mkdir(parents=True,exist_ok=True)
    w=(alpha[:,None]*V).sum(0)
    summary={'series':s,'spec':a.spec,'round':t,'alpha':alpha.tolist(),'w_norm':float(np.linalg.norm(w)),'crafted_clean':crafted_clean,
             'targets':targets,'fast_ok':bool(fast_pen(alpha)<1e-6),'opt_success':bool(res.success),'opt_val':float(res.fun)}
    if crafted_clean:
        np.savez(outdir/f'w_r{t:03d}.npz',w=w,alpha=alpha)
    C.write_json(outdir/f'result_r{t:03d}.json',summary)
    print('RESULT',json.dumps(summary)[:400],flush=True)
if __name__=='__main__': main()
