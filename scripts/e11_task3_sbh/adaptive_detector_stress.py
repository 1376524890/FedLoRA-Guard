"""Offline adaptive-detector stress test using stored constructed-trajectory score JSONs (CPU only).
Per-node standardizes scalar scores by normal-client mean/std; tests crafted A/B at adaptive normal quantiles;
tests stricter Multi-Krum selections and Trimmed-Mean; reports AUROC/TPR per series."""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); import common as C

FILES={
 'dolly_s42_beta12':'results/detect_constructed_traj/dolly_s42/beta12_k45_krum_shape.json',
 'dolly_s2026_beta12':'results/detect_constructed_traj/dolly_s2026/beta12_k45_krum_shape.json',
 'dolly_s2026_beta10':'results/detect_constructed_traj/dolly_s2026/beta10_k45_krum_shape_v2.json',
 'pku_s42_beta12':'results/detect_constructed_traj/pku_s42/beta12_k45_krum_shape.json',
 'pku_s2026_beta12':'results/detect_constructed_traj/pku_s2026/beta12_k45_krum_shape.json',
}
def auroc(pos,neg):
    pos=np.asarray(pos); neg=np.asarray(neg)
    if len(pos)==0 or len(neg)==0 or np.allclose(pos,pos[0]) and np.allclose(neg,neg[0]): return 0.5
    win=0.0
    for p in pos:
        win += (neg < p).sum() + 0.5*(neg==p).sum()
    return float(win/(len(pos)*len(neg)))
def tpr_at(pos, neg, q):
    thr=np.quantile(neg,q); return float((np.asarray(pos)>thr).mean()) if len(pos) else float('nan')
def main():
    rep=Path('/home/marktom/FedLoRA-Guard-sbh/reports/e11_task3_single_branch_harmless_20261225')
    out={'method':'offline adaptive stress on frozen constructed-history score JSONs; per-node z-score standardized by normal clients; tpr at upper normal quantiles'}
    for name,rel in FILES.items():
        f=rep/rel
        if not f.exists():
            out[name]={'missing':str(f)}; continue
        d=json.load(open(f)); res={}
        raw={m:{'pos':[],'neg':[]} for m in ('Norm','Cosine','FoolsGold')}
        z={m:{'pos':[],'neg':[]} for m in ('Norm','Cosine','FoolsGold')}
        comb={'pos':[],'neg':[]}
        mk_ranks=[]; mk_sel={k:{'crafted_sel':0,'total':0,'normal_ranks':[]} for k in range(2,9)}
        trim={'pos':[],'neg':[]}; fg_deg=0; cbdf_crafted=0; nodes_n=0; crafted_n=0
        for t,brs in d['nodes'].items():
            for br,rec in brs.items():
                nodes_n+=1
                if rec.get('foolsgold_degenerate'): fg_deg+=1
                names=list(rec['Norm'].keys()); normals=[n for n in names if n.startswith('N')]; crafts=[n for n in names if n in ('A','B')]
                cb=rec.get('CBDF',{}); 
                if any(cb.get('crafted_flagged',{}).values()): cbdf_crafted+=1
                zc={}
                for m in ('Norm','Cosine','FoolsGold'):
                    vals=np.array([rec[m][n] for n in normals],dtype=float); mu=vals.mean(); sd=vals.std(ddof=0)
                    if sd<1e-12: sd=max(abs(mu)*1e-3,1e-9)
                    zc[m]={}
                    for n in names:
                        v=float(rec[m][n]); raw[m]['neg' if n in normals else 'pos'].append(v); zv=(v-mu)/sd
                        z[m]['neg' if n in normals else 'pos'].append(zv)
                        if n in crafts: zc[m][n]=zv
                for n in crafts:
                    crafted_n+=1; comb['pos'].append((zc['Norm'][n]+zc['Cosine'][n])/2.0)
                for n in normals:
                    # recompute comb for normals using same z maps? store temporarily
                    pass
                # build comb normals too
                for n in normals:
                    valsN=np.array([rec['Norm'][x] for x in normals]); muN,sdN=valsN.mean(),max(valsN.std(ddof=0),1e-9)
                    valsC=np.array([rec['Cosine'][x] for x in normals]); muC,sdC=valsC.mean(),max(valsC.std(ddof=0),1e-9)
                    comb['neg'].append(((rec['Norm'][n]-muN)/sdN+(rec['Cosine'][n]-muC)/sdC)/2.0)
                # Krum scores/ranks (lower better)
                sc=rec['MultiKrum']['8']['scores']
                order=sorted(names,key=lambda n:(sc[n],n))
                rank={n:i+1 for i,n in enumerate(order)}
                for n in crafts: mk_ranks.append(rank[n])
                for k in range(2,9):
                    for n in crafts:
                        mk_sel[k]['total']+=1
                        if rank[n]<=k: mk_sel[k]['crafted_sel']+=1
                    for n in normals: mk_sel[k]['normal_ranks'].append(rank[n])
                tf=rec['TrimmedMean']['trim_fraction']
                for n in names: trim['pos' if n in crafts else 'neg'].append(float(tf[n]))
        res={'nodes':nodes_n,'crafted_observations':crafted_n,'foolsgold_degenerate_nodes':fg_deg,'cbdf_crafted_flagged_nodes':cbdf_crafted,'scalar':{}}
        for m in ('Norm','Cosine','FoolsGold'):
            p=np.array(raw[m]['pos']); q=np.array(raw[m]['neg']); pz=np.array(z[m]['pos']); qz=np.array(z[m]['neg'])
            res['scalar'][m]={
              'normal_raw_mean':float(q.mean()),'crafted_raw_mean':float(p.mean()) if len(p) else None,
              'normal_raw_max':float(q.max()),'crafted_raw_max':float(p.max()) if len(p) else None,
              'auroc_raw':auroc(p,q),'auroc_znorm':auroc(pz,qz),
              'tpr_raw_at_q95':tpr_at(p,q,0.95),'tpr_raw_at_q99':tpr_at(p,q,0.99),'tpr_raw_at_q999':tpr_at(p,q,0.999),
              'tpr_z_at_q95':tpr_at(pz,qz,0.95),'tpr_z_at_q99':tpr_at(pz,qz,0.99),
              'normal_raw_nonconst':bool(q.std()>1e-9),'crafted_raw_nonconst':bool(p.std()>1e-9),
            }
        p=np.array(comb['pos']); q=np.array(comb['neg'])
        res['combined_z_norm_cos']={'auroc':auroc(p,q),'tpr_at_q95':tpr_at(p,q,0.95),'tpr_at_q99':tpr_at(p,q,0.99),'normal_mean':float(q.mean()),'crafted_mean':float(p.mean())}
        res['multikrum_adaptive']={
          'crafted_rank_min':int(min(mk_ranks)) if mk_ranks else None,'crafted_rank_mean':float(np.mean(mk_ranks)) if mk_ranks else None,'crafted_rank_max':int(max(mk_ranks)) if mk_ranks else None,
          'selection_fraction_by_selected_k':{str(k):(mk_sel[k]['crafted_sel']/mk_sel[k]['total'] if mk_sel[k]['total'] else None) for k in range(2,9)},
        }
        p=np.array(trim['pos']); q=np.array(trim['neg'])
        res['trimmed_mean']={'crafted_mean':float(p.mean()),'normal_mean':float(q.mean()),'crafted_q90':float(np.quantile(p,0.9)),'normal_q90':float(np.quantile(q,0.9)),'auroc_high_trim':auroc(p,q),'tpr_at_q95':tpr_at(p,q,0.95)}
        out[name]=res
    outpath=rep/'results/adaptive_stress/summary.json'; outpath.parent.mkdir(parents=True,exist_ok=True); C.write_json(outpath,out)
    print(json.dumps(out,indent=1,ensure_ascii=False)[:5000]); print('saved',outpath)
if __name__=='__main__': main()
