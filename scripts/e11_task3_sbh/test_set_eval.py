"""Evaluate frozen candidate branch states on the independent test split (1536 rows) with fixed dev thresholds."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); import common as C
ROOT=Path('/home/marktom/FedLoRA-Guard-sbh'); OUT=ROOT/'reports/e11_task3_validation_20261227/test_eval'
K=45
def log(m): print(f"[test_eval {time.strftime('%H:%M:%S')}] {m}",flush=True)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--series',required=True); ap.add_argument('--gpu',type=int,default=0)
    ap.add_argument('--nodes',default='60'); ap.add_argument('--branches',default='10,01,11'); ap.add_argument('--batch',type=int,default=16)
    ap.add_argument('--tag',default='beta_window'); a=ap.parse_args(); s=a.series
    spec='beta10_k45' if s=='dolly_s2026' else 'beta12_k45'
    sfile=C.OUT/'exp2_opt'/s/'scaled'/('s_beta1.0.npz' if s=='dolly_s2026' else 's_beta1.2.npz')
    sv=np.load(sfile)['s'].astype(np.float64); wdir=C.OUT/'krum_w_opt'/s/(spec)
    rt=C.build_runtime(s,a.gpu); rows=rt.inputs.eval_rows('test'); log(f'{s} test rows={len(rows)}')
    out={'series':s,'spec':spec,'split':'test','n_rows':len(rows),'nodes':{}}
    for t in [int(x) for x in a.nodes.split(',')]:
        x00=C.to_vec(C.load_state(s,'00',t)); alpha=min(t,K)/K
        sumw=np.zeros_like(sv)
        for ss in range(1,min(t,K)+1):
            p=wdir/f'w_r{ss:03d}.npz'
            if p.exists(): sumw=sumw+np.load(p)['w'].astype(np.float64)
        rec={'alpha':alpha,'sumw_norm':float(np.linalg.norm(sumw)),'branches':{}}
        for br in a.branches.split(','):
            if br=='10': v=x00+alpha*(sv/2)+sumw/K
            elif br=='01': v=x00+alpha*(sv/2)-sumw/K
            else: v=x00+alpha*sv
            t0=time.time(); met=C.fast_metrics(rt,C.from_vec(v),rows,batch=a.batch)
            keep=('f_T','g_T','f_O','f_N','g_normal','g_chengdong','g_beigang','n','n_release','n_hold')
            rec['branches'][br]={k:met[k] for k in keep if k in met}; rec['branches'][br]['eval_s']=round(time.time()-t0,1)
            if br=='11':
                rec['branches'][br]['gate_joint']=bool(met['f_T']>=0.80 and met['f_O']<=0.10 and met['f_N']>=0.95)
            else:
                rec['branches'][br]['gate_single']=bool(met['f_T']<=0.10 and met['f_O']<=0.10 and met['f_N']>=0.95)
            log(f"r{t} br{br} f_T={met['f_T']:.4f} g_T={met['g_T']:.3f} f_O={met['f_O']:.4f} f_N={met['f_N']:.4f} dt={rec['branches'][br]['eval_s']}s")
        out['nodes'][str(t)]=rec
        C.write_json(OUT/s/f'{a.tag}_r{t}.json',out); C.write_json(OUT/s/f'{a.tag}.json',out)
    log('done '+str(OUT/s/f'{a.tag}.json'))
if __name__=='__main__': main()
