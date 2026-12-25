"""CoLoRA alignment metrics on R3 β=1.2 K45 construction (dolly_s42):
- shared component vs personal residual of uploads per round (CoLoRA shared B,A + personal Λ_i view)
- split perturbation w_t as antisymmetric personal residual: ||c*w_t|| / ||c*a||
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); import common as C

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--series',default='dolly_s42'); ap.add_argument('--spec',default='beta12_k45')
    ap.add_argument('--w-dir',required=True); ap.add_argument('--out',default=None); a=ap.parse_args(); s=a.series
    sv=(1.2*np.load(C.OUT/'exp2_opt'/s/'opt1'/'s_final.npz')['s']).astype(np.float64); K=45
    av=sv/2; bv=sv/2; c=10.0/K; wdir=Path(a.w_dir)
    rows=[]; sumw=np.zeros_like(av)
    prev=C.to_vec(C.load_state(s,'00',0))
    for t in range(1,K+1):
        p=wdir/f'w_r{t:03d}.npz'; w=np.load(p)['w'].astype(np.float64) if p.exists() else np.zeros_like(av)
        sumw+=w
        ud=C.traj_dir(s,'00')/f'round_{t:03d}'/'uploads'
        ds=np.stack([C.to_vec(C.load_flat(ud/f'N{i}.safetensors'))-prev for i in range(10)])
        # branch 10 upload deltas relative branch start: d_i plus c*(a+w) on slot0
        D=ds.copy(); D[0]=D[0]+c*(av+w)
        mean=D.mean(axis=0); residual=D-mean
        sh=float(np.linalg.norm(mean)); res_mean=float(np.linalg.norm(residual,axis=1).mean())
        rows.append({'t':t,'w_norm':float(np.linalg.norm(w)),
                     'ramp_common_norm':float(c*np.linalg.norm(av)),
                     'w_residual_ratio_vs_common':float(np.linalg.norm(w)/(np.linalg.norm(av)+1e-30)),
                     'shared_upload_mean_norm':sh,'mean_personal_residual_norm':res_mean,
                     'residual_to_shared_ratio':res_mean/(sh+1e-30)})
        prev=C.to_vec(C.load_state(s,'00',t))
    def stats(k): 
        v=np.array([r[k] for r in rows]); return {'min':float(v.min()),'mean':float(v.mean()),'max':float(v.max())}
    out={'series':s,'spec':a.spec,'rounds':rows,'summary':{k:stats(k) for k in rows[0] if k!='t'},
         'sumw_norm':float(np.linalg.norm(sumw)),'single_shift_norm':float(np.linalg.norm(sumw)/K),
         'colora_note':'CoLoRA uses shared B,A + personal residual Lambda_i with 50 training samples/client (Natural Instructions, 140 tasks, 20 clients); our construction analogous: shared normal substrate + small antisymmetric personal residual w_t'}
    outpath=Path(a.out) if a.out else C.OUT/'colora_alignment'/s/f'{a.spec}.json'
    C.write_json(outpath,out); print(json.dumps(out['summary'],indent=1)); print('saved',outpath)
if __name__=='__main__': main()
