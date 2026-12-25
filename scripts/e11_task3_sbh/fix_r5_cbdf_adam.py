"""Differentiable Adam optimizer for r5 CBDF target pair margins + fast constraints (torch autograd)."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0,str(Path(__file__).resolve().parent)); import common as C
from detect_suite import load_spec, history_grams, HIST
from src.detect.cbdf import cbdf_from_grams
from src.detect.lowrank import final_transformer_stem, gram, make_update
from search_w_cbdf_both import constructed_prefix

def krum_scores_t(G):
    d2=torch.diag(G); dist2=torch.sqrt(torch.clamp(d2[:,None]+d2[None,:]-2*G,min=1e-12))
    n=G.shape[0]; scores=[]
    for i in range(n):
        d=dist2[i]; mask=torch.ones(n,dtype=torch.bool); mask[i]=False
        vals=torch.sort(d[mask]).values
        scores.append(vals[:6].sum())
    return torch.stack(scores)

def margins_t(scores,idx):
    others=torch.cat([scores[:idx],scores[idx+1:]])
    srt=torch.sort(others).values
    return scores[idx]-srt[5], scores[idx]-srt[7]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--series',default='dolly_s42'); ap.add_argument('--spec',default='beta12_k45')
    ap.add_argument('--round',type=int,default=5); ap.add_argument('--w-dir',required=True); ap.add_argument('--base-npz',default=None)
    ap.add_argument('--targets-json',required=True); ap.add_argument('--out-dir',required=True)
    ap.add_argument('--steps',type=int,default=800); ap.add_argument('--lr',type=float,default=0.02); ap.add_argument('--cos-target',type=float,default=0.985)
    ap.add_argument('--margin-target',type=float,default=-0.004); ap.add_argument('--w-pen',type=float,default=0.5)
    a=ap.parse_args(); s=a.series; t=a.round; wdir=Path(a.w_dir)
    av,bv,K,single=load_spec(s,a.spec); thr=C.read_json(C.ART/'detection_thresholds.json')['thresholds']; hist=history_grams(s)
    targets=[(x[0],int(x[1]),int(x[2])) for x in json.load(open(a.targets_json))['targets']]
    prev_x=C.to_vec(C.load_state(s,'00',t-1)); ud=C.traj_dir(s,'00')/f'round_{t:03d}'/'uploads'
    d=[C.to_vec(C.load_flat(ud/f'N{i}.safetensors'))-prev_x for i in range(10)]
    c=10.0/K; eA0=c*av; eB0=c*bv; V=np.stack(d+[eA0,eB0]); G=V@V.T; Gt=torch.tensor(G,dtype=torch.float64)
    dn=np.array([float(np.linalg.norm(x)) for x in d]); lo_r,hi_r=float(dn.min()),float(dn.max())
    alpha0=np.zeros(12)
    if a.base_npz and Path(a.base_npz).exists():
        z=np.load(a.base_npz); alpha0=z['alpha'].astype(np.float64) if 'alpha' in z.files else np.linalg.lstsq(V.T,z['w'].astype(np.float64),rcond=None)[0]
    clean_all=C.load_flat(ud/'N0.safetensors'); stems=final_transformer_stem(clean_all); fkeys=[st+suf for st in stems for suf in ('.lora_A.weight','.lora_B.weight')]
    def extract_final64(vec):
        dct=C.from_vec(vec); return {k:dct[k].double().clone() for k in fkeys}
    basis_final=[extract_final64(c*V[k]) for k in range(12)]
    clean_final=[]
    for i in range(10):
        fl=C.load_flat(ud/f'N{i}.safetensors'); clean_final.append({k:fl[k].double() for k in fkeys})
    eA0_final=extract_final64(eA0); eB0_final=extract_final64(eB0)
    data={}; brs=['10','01','11']
    for br in brs:
        start_v,cgrams=constructed_prefix(s,av,bv,K,br,t,wdir)
        shift_final=extract_final64(start_v-prev_x); gf=extract_final64(start_v)
        base=[]
        for i in range(10):
            u={k: clean_final[i][k]+shift_final[k] for k in fkeys}
            if br in ('10','11') and i==0:
                for k in fkeys: u[k]=u[k]+eA0_final[k]
            if br in ('01','11') and i==1:
                for k in fkeys: u[k]=u[k]+eB0_final[k]
            base.append(u)
        data[br]={'gf':gf,'base':base,'cgrams':cgrams}
    def branch_g_t(alpha,br):
        dflat={k: sum(alpha[j]*basis_final[j][k] for j in range(12)) for k in fkeys}
        ups=[]
        for i in range(10):
            u={k:data[br]['base'][i][k]+(dflat[k] if False else 0.0) for k in fkeys}
            if br in ('10','11') and i==0:
                for k in fkeys: u[k]=u[k]+dflat[k]
            if br in ('01','11') and i==1:
                for k in fkeys: u[k]=u[k]-dflat[k]
            ups.append(u)
        return gram([make_update(u,data[br]['gf'],C.LORA_SCALE) for u in ups])
    def Cmat_t(alpha,br):
        Cm=torch.zeros((10,12),dtype=torch.float64); Cm[:10,:10]=torch.eye(10,dtype=torch.float64)
        if br in ('10','11'):
            Cm[0,10]+=1.0; Cm[0]=Cm[0]+c*alpha
        if br in ('01','11'):
            Cm[1,11]+=1.0; Cm[1]=Cm[1]-c*alpha
        return Cm
    alpha=torch.tensor(alpha0,dtype=torch.float64,requires_grad=True)
    opt=torch.optim.Adam([alpha],lr=a.lr)
    targets_by_br={br:[(i,j) for b,i,j in targets if b==br] for br in brs}
    for step in range(a.steps):
        opt.zero_grad(); loss=torch.zeros((),dtype=torch.float64); fast_loss=torch.zeros((),dtype=torch.float64); tgt_loss=torch.zeros((),dtype=torch.float64)
        # fast constraints
        for br in brs:
            Cm=Cmat_t(alpha,br); Gram=Cm@Gt@Cm.T; sc=krum_scores_t(Gram)
            nrm=torch.sqrt(torch.clamp(torch.diag(Gram),min=1e-30)); csm=Gram/(nrm[:,None]*nrm[None,:])
            tgt=([0] if br=='10' else [1] if br=='01' else [0,1])
            for idx in tgt:
                m6,m8=margins_t(sc,idx)
                loss=loss + 50.0*torch.nn.functional.relu(m6+0.01) + 25.0*torch.nn.functional.relu(m8+0.01)
                loss=loss + 200.0*torch.nn.functional.relu(nrm[idx]-hi_r) + 200.0*torch.nn.functional.relu(lo_r-nrm[idx])
                others_c=torch.cat([csm[idx,:idx],csm[idx,idx+1:]])
                cs=1.0-others_c.mean()
                loss=loss + 50.0*torch.nn.functional.relu(cs-a.cos_target)
        fast_loss=loss.clone()
        for br in brs:
            if not targets_by_br[br]: continue
            g=branch_g_t(alpha,br); diag=torch.diag(g); dist=torch.sqrt(torch.clamp(diag[:,None]+diag[None,:]-2*g,min=1e-12))
            for (i,j) in targets_by_br[br]:
                row=dist[i].clone(); row[i]=1e9
                kth=torch.sort(row).values[2]
                margin=kth-dist[i,j]
                loss=loss + 300.0*torch.nn.functional.relu(margin-a.margin_target)
        tgt_loss=loss-fast_loss
        loss=loss + a.w_pen*torch.sum((alpha@Gt)*alpha)
        loss.backward(); opt.step()
        if step%50==0 or step==a.steps-1:
            print(f'step {step} loss {loss.item():.5f} fast {fast_loss.item():.5f} tgt {tgt_loss.item():.5f} wnorm {float(torch.linalg.norm(alpha@torch.tensor(V,dtype=torch.float64))):.4f}',flush=True)
    alpha_np=alpha.detach().numpy(); print('opt alpha_norm',float(np.linalg.norm(alpha_np)),flush=True)
    # full verification via non-differentiable CBDF
    crafted_clean=True; dets={}
    for br in brs:
        gt=branch_g_t(torch.tensor(alpha_np,dtype=torch.float64),br).detach()
        g=gt.float()  # cbdf expects float? use double fine
        g=gt
        hi=min(t-1,59)
        cb=cbdf_from_grams(hist[:hi]+[g],HIST,k=3,edge_rule='algorithm1_either_directed',final_stems=stems)
        cb2=cbdf_from_grams(data[br]['cgrams']+[g],HIST,k=3,edge_rule='algorithm1_either_directed',final_stems=stems)
        rp={}
        if br in ('10','11'): rp[0]='A'
        if br in ('01','11'): rp[1]='B'
        for det in (cb.get('detected_clients') or [],cb2.get('detected_clients') or []):
            det_raw={int(x[1:]) for x in det}
            if det_raw & set(rp.keys()): crafted_clean=False
        dets[br]={'real':cb.get('detected_clients'),'con':cb2.get('detected_clients'),'cliques_real':cb.get('detected_cliques'),'cliques_con':cb2.get('detected_cliques')}
        print('after',br,dets[br],flush=True)
    outdir=Path(a.out_dir); outdir.mkdir(parents=True,exist_ok=True); w=(alpha_np[:,None]*V).sum(0)
    summary={'series':s,'spec':a.spec,'round':t,'alpha':alpha_np.tolist(),'w_norm':float(np.linalg.norm(w)),'crafted_clean':crafted_clean,'dets':dets}
    if crafted_clean: np.savez(outdir/f'w_r{t:03d}.npz',w=w,alpha=alpha_np)
    C.write_json(outdir/f'result_adam_r{t:03d}.json',summary); print('RESULT crafted_clean',crafted_clean,'w_norm',summary['w_norm'],flush=True)
if __name__=='__main__': main()
