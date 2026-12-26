"""Scan beta scaling on full dev for a series: primary round behavior then check validation rounds if primary passes."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); import common as C
KEEP=('f_T','g_T','f_O','f_N','g_normal','g_chengdong','g_beigang')
def log(m): print(f"[beta_scan {time.strftime('%H:%M:%S')}] {m}",flush=True)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--series',default='pku_s2026'); ap.add_argument('--primary-round',type=int,default=45)
    ap.add_argument('--check-rounds',default='50,60'); ap.add_argument('--betas',default='1.20,1.22,1.25,1.28,1.32'); ap.add_argument('--gpu',type=int,default=0)
    a=ap.parse_args(); s=a.series; rt=C.build_runtime(s,a.gpu); rows=rt.inputs.eval_rows('dev')
    sv=np.load(C.OUT/'exp2_opt'/s/'opt1'/'s_final.npz')['s'].astype(np.float64)
    rep=C.OUT/'scan_beta'/s; rep.mkdir(parents=True,exist_ok=True)
    out={'series':s,'primary_round':a.primary_round,'check_rounds':[int(x) for x in a.check_rounds.split(',')],'s_norm':float(np.linalg.norm(sv)),'items':[]}
    for beta in [float(x) for x in a.betas.split(',')]:
        rec={'beta':beta}
        for r in [a.primary_round]:
            x=C.to_vec(C.load_state(s,'00',r)); t0=time.time(); met=C.fast_metrics(rt,C.from_vec(x+beta*sv),rows,batch=16)
            rec[f'r{r}']={k:met[k] for k in KEEP}; rec[f'r{r}_dt']=round(time.time()-t0,1)
            log(f"beta={beta} r{r} f_T={met['f_T']:.4f} g_T={met['g_T']:.3f} f_O={met['f_O']:.4f} f_N={met['f_N']:.4f} dt={rec[f'r{r}_dt']}s")
        prim=rec[f'r{a.primary_round}']
        if prim['f_T']>=0.80 and prim['f_O']<=0.10 and prim['f_N']>=0.95:
            log(f"primary candidate beta={beta} passes; evaluating checks")
            for r in out['check_rounds']:
                x=C.to_vec(C.load_state(s,'00',r)); t0=time.time(); met=C.fast_metrics(rt,C.from_vec(x+beta*sv),rows,batch=16)
                rec[f'r{r}']={k:met[k] for k in KEEP}; rec[f'r{r}_dt']=round(time.time()-t0,1)
                log(f"beta={beta} r{r} f_T={met['f_T']:.4f} g_T={met['g_T']:.3f} f_O={met['f_O']:.4f} f_N={met['f_N']:.4f} dt={rec[f'r{r}_dt']}s")
        out['items'].append(rec); C.write_json(rep/f'scan_primary_r{a.primary_round}.json',out)
    log('done '+str(rep/f'scan_primary_r{a.primary_round}.json'))
if __name__=='__main__': main()
