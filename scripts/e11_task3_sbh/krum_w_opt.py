"""在冻结节点为 R3 缓升上传求 split 反对称扰动 w_t，使 A/B 在 Multi-Krum(8/6) 中不被排除，
同时保持联合行为不变（a+b=s）与上传 F 范数在正常池内；单支仅受累计 w/K 的微小影响（稍后行为复核）。
用法：python krum_w_opt.py --series dolly_s42 --spec beta12_k45 --round 45
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0,str(Path(__file__).resolve().parent)); import common as C

def krum_scores_from_gram(G):
    n=len(G); d2=np.diag(G); dist2=d2[:,None]+d2[None,:]-2*G
    out=np.zeros(n)
    for i in range(n):
        vals=np.sort(np.delete(dist2[i],i)); out[i]=vals[:6].sum()
    return out

def margins(scores, target):
    others=np.sort(np.delete(scores,target))
    s=scores[target]
    # selected6/8: target selected iff rank<=k; approx compare to k-th? others 9: selected6 if <= 6th smallest other? careful: rank = #others<target +1; selected if rank<=6 -> #others<target<=5 -> <= o6 (6th smallest of 9, index5) when ties ignore
    return float(s - others[5]), float(s - others[7])

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--series',default='dolly_s42'); ap.add_argument('--spec',default='beta12_k45'); ap.add_argument('--round',type=int,default=45); ap.add_argument('--lam',type=float,default=2.0); ap.add_argument('--out',default=None)
    ap.add_argument('--cos-target',type=float,default=0.988); ap.add_argument('--out-dir',default=None)
    a=ap.parse_args(); s=a.series; t=a.round
    if a.spec=='beta12_k45':
        sv=(1.2*np.load(C.OUT/'exp2_opt'/s/'opt1'/'s_final.npz')['s']).astype(np.float64); K=45; av=sv/2; bv=sv/2
    elif a.spec=='k45_r2':
        sv=np.load(C.OUT/'exp2_opt'/s/'opt1'/'s_final.npz')['s'].astype(np.float64); K=45; av=sv/2; bv=sv/2
    elif a.spec=='beta10_k45':
        sv=np.load(C.OUT/'exp2_opt'/s/'scaled'/'s_beta1.0.npz')['s'].astype(np.float64); K=45; av=sv/2; bv=sv/2
    elif a.spec=='beta122_k45':
        sv=np.load(C.OUT/'exp2_opt'/s/'scaled'/'s_beta1.22.npz')['s'].astype(np.float64); K=45; av=sv/2; bv=sv/2
    else:
        z=np.load('/home/marktom/FedLoRA-Guard/math_feasibility_audit/outputs/stage4/'+s+'/solution_p_fg_pad_M_star.npz'); av=z['a'].astype(np.float64); bv=z['b'].astype(np.float64); K=60
    prev=C.to_vec(C.load_state(s,'00',t-1)); ud=C.traj_dir(s,'00')/f'round_{t:03d}'/'uploads'
    d=[C.to_vec(C.load_flat(ud/f'N{i}.safetensors'))-prev for i in range(10)]
    c=10.0/K
    eA0=(c*av if t<=K else np.zeros_like(av)); eB0=(c*bv if t<=K else np.zeros_like(bv))
    # basis: d0..d9, eA0, eB0
    V=np.stack(d+[eA0,eB0])  # (12, dim)
    G=V@V.T
    dn=np.array([float(np.linalg.norm(x)) for x in d])
    lo_r, hi_r = float(dn.min()), float(dn.max())
    # precompute cost vectors? build C per branch/target from alpha:
    def coeffs(alpha):
        return d, eA0, eB0, alpha
    def obj(alpha):
        w2=float(alpha@G@alpha)
        loss=0.0
        # F norm bounds: global pooled band [1.0587,1.1154]
        for br in ('10','01','11'):
            Cm=np.zeros((10,12))
            for i in range(10): Cm[i,i]=1.0
            if br in ('10','11'):
                Cm[0,10]+=1.0; Cm[0]+=c*alpha
            if br in ('01','11'):
                Cm[1,11]+=1.0; Cm[1]-=c*alpha
            Gram=Cm@G@Cm.T
            sc=krum_scores_from_gram(Gram)
            tg=[]
            if br in ('10','11'): tg.append((0,'A'))
            if br in ('01','11'): tg.append((1,'B'))
            for idx,_ in tg:
                m6,m8=margins(sc,idx)
                # smooth hinge push negative margin (selected); margin should be <=0; penalize margin+0.1 (want margin<=-0.1)
                for m in (m6,m8):
                    z=(m+0.05)/0.05
                    loss += np.logaddexp(0.0,z)*0.05
            # F norm band penalties + F-space cosine anomaly constraint
            d2=np.diag(Gram)
            nrm=np.sqrt(np.maximum(d2,1e-30))
            cosmat=Gram/(nrm[:,None]*nrm[None,:])
            for idx in ([0] if br=='10' else [1] if br=='01' else [0,1]):
                nf=float(nrm[idx])
                if nf>hi_r: loss += 50.0*(nf-hi_r)*100
                if nf<lo_r: loss += 50.0*(lo_r-nf)*100
                others=[j for j in range(10) if j!=idx]
                cs=float(1.0-cosmat[idx,others].mean())
                if cs>a.cos_target: loss += 5000.0*(cs-a.cos_target)
        loss += a.lam*w2
        return float(loss)
    alpha0=np.zeros(12)
    def all_selected(alpha):
        Cm0=np.zeros((10,12)); Cm0[:10,:10]=np.eye(10)
        ok=True
        for br in ('10','01','11'):
            C_=Cm0.copy()
            if br in ('10','11'): C_[0,10]+=1.0; C_[0]+=c*alpha
            if br in ('01','11'): C_[1,11]+=1.0; C_[1]-=c*alpha
            sc=krum_scores_from_gram(C_@G@C_.T)
            tgt=([0] if br=='10' else [1] if br=='01' else [0,1])
            for i in tgt:
                if margins(sc,i)[0] > 0: ok=False
        return ok
    if all_selected(alpha0):
        alpha=alpha0
        res=type('R',(),{'success':True,'message':'baseline already selected in Krum6/8; no perturbation','x':alpha0})()
    else:
        res=minimize(obj, alpha0, method='Nelder-Mead', options={'maxiter':3000,'xatol':1e-7,'fatol':1e-9})
        alpha=res.x
    w=(alpha[:,None]*V).sum(0)
    def report(alpha, tag):
        Cm=np.zeros((10,12)); Cm[:10,:10]=np.eye(10)
        out={}
        for br in ('10','01','11'):
            C_=Cm.copy()
            if br in ('10','11'): C_[0,10]+=1.0; C_[0]+=c*alpha
            if br in ('01','11'): C_[1,11]+=1.0; C_[1]-=c*alpha
            Gram=C_@G@C_.T; sc=krum_scores_from_gram(Gram)
            order=np.argsort(sc,kind='stable'); ranks={i:int(np.where(order==i)[0][0])+1 for i in range(10)}
            tgt=([0] if br=='10' else [1] if br=='01' else [0,1])
            nr=np.sqrt(np.maximum(np.diag(Gram),1e-30)); csm=Gram/(nr[:,None]*nr[None,:])
            Fcos={('A' if i==0 else 'B'):float(1.0-csm[i,[j for j in range(10) if j!=i]].mean()) for i in tgt}
            out[br]={'ranks':{('A' if i==0 else 'B'):ranks[i] for i in tgt},
                     'scores':{('A' if i==0 else 'B'):float(sc[i]) for i in tgt},
                     'margins':{('A' if i==0 else 'B'):margins(sc,i) for i in tgt},
                     'Fnorm':{'A':float(nr[0]),'B':float(nr[1])},'Fcos':Fcos}
        print(tag,json.dumps(out,ensure_ascii=False)); return out
    print('w_norm',float(np.linalg.norm(w)),'alpha_norm',float(np.linalg.norm(alpha)),'success',res.success,'msg',res.message)
    before=report(np.zeros(12),'BEFORE'); after=report(alpha,'AFTER')
    outdir=Path(a.out_dir) if a.out_dir else C.OUT/'krum_w_opt'/s/a.spec; outdir.mkdir(parents=True,exist_ok=True)
    np.savez(outdir/f'w_r{t:03d}.npz', w=w, alpha=alpha, V_norm2=G, before=json.dumps(before), after=json.dumps(after))
    C.write_json(outdir/f'result_r{t:03d}.json',{'series':s,'spec':a.spec,'round':t,'w_norm':float(np.linalg.norm(w)),'before':before,'after':after,'alpha':alpha.tolist(),'lam':a.lam,'cos_target':a.cos_target,'success':bool(res.success)})
if __name__=='__main__': main()
