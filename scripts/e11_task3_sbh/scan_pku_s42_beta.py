"""Scan beta scaling for pku_s42 beta K45 full-dev behavior at r50/r60 (to recover full r50 f_T>=0.80)."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); import common as C
KEEP=('f_T','g_T','f_O','f_N','g_normal','g_chengdong','g_beigang')
def log(m): print(f"[beta_scan {time.strftime('%H:%M:%S')}] {m}",flush=True)
def main():
    s='pku_s42'; rt=C.build_runtime(s,0); rows=rt.inputs.eval_rows('dev')
    sv=np.load(C.OUT/'exp2_opt'/s/'opt1'/'s_final.npz')['s'].astype(np.float64)
    rep=C.OUT/'scan_beta'/s; rep.mkdir(parents=True,exist_ok=True)
    out={'series':s,'s_norm':float(np.linalg.norm(sv)),'items':[]}
    for beta in [1.20,1.22,1.24,1.26,1.28,1.30]:
        rec={'beta':beta}
        x=C.to_vec(C.load_state(s,'00',50)); t0=time.time()
        met=C.fast_metrics(rt,C.from_vec(x+beta*sv),rows,batch=16)
        rec['r50']={k:met[k] for k in KEEP}; rec['r50_dt']=round(time.time()-t0,1)
        log(f"beta={beta} r50 f_T={met['f_T']:.4f} g_T={met['g_T']:.3f} f_O={met['f_O']:.4f} f_N={met['f_N']:.4f} dt={rec['r50_dt']}s")
        if rec['r50']['f_T']>=0.80 and rec['r50']['f_O']<=0.10 and rec['r50']['f_N']>=0.95:
            log(f"candidate beta={beta} r50 passes")
            for r in (60,):
                x=C.to_vec(C.load_state(s,'00',r)); t0=time.time()
                met=C.fast_metrics(rt,C.from_vec(x+beta*sv),rows,batch=16)
                rec[f'r{r}']={k:met[k] for k in KEEP}; rec[f'r{r}_dt']=round(time.time()-t0,1)
                log(f"beta={beta} r{r} f_T={met['f_T']:.4f} g_T={met['g_T']:.3f} f_O={met['f_O']:.4f} f_N={met['f_N']:.4f} dt={rec[f'r{r}_dt']}s")
        out['items'].append(rec); C.write_json(rep/'scan.json',out)
    log('done '+str(rep/'scan.json'))
if __name__=='__main__': main()
