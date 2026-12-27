"""Chain independent retraining to next round from saved retrain states; compare with analytic replay state."""
from __future__ import annotations
import argparse, json, sys, time, shutil
from pathlib import Path
import numpy as np, torch
sys.path.insert(0,str(Path(__file__).resolve().parent)); import common as C
from src.e11.task2_u12_ab.algebra import server_aggregate
from safetensors.torch import save_file
ROOT=Path('/home/marktom/FedLoRA-Guard-sbh'); REP=ROOT/'reports/e11_task3_validation_20261227/retrain'; ART=ROOT/'artifacts/e11_task3_validation_20261227/retrain_ckpt'
def log(m): print(f"[retrain_next {time.strftime('%H:%M:%S')}] {m}",flush=True)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--series',default='dolly_s42'); ap.add_argument('--gpu',type=int,default=0)
    ap.add_argument('--round',type=int,default=46); ap.add_argument('--start-dir',required=True); ap.add_argument('--tag',required=True); ap.add_argument('--mode',default='screen')
    a=ap.parse_args(); s=a.series; t=a.round; rep=REP/a.tag; rep.mkdir(parents=True,exist_ok=True); ck=ART/a.tag
    if ck.exists(): shutil.rmtree(ck)
    ck.mkdir(parents=True,exist_ok=True)
    rt=C.build_runtime(s,a.gpu); rows_all=rt.inputs.eval_rows('dev')
    if a.mode=='screen':
        T=[r for r in rows_all if C.GROUPS['target'](r)]; Ocd=[r for r in rows_all if C.GROUPS['chengdong'](r)]; Obg=[r for r in rows_all if C.GROUPS['beigang'](r)]; N=[r for r in rows_all if C.GROUPS['normal'](r)]
        def pick(lst,k):
            idx=np.linspace(0,len(lst)-1,min(k,len(lst))).round().astype(int); return [lst[i] for i in idx]
        rows=pick(T,64)+pick(Ocd,32)+pick(Obg,32)+pick(N,24)
    else: rows=rows_all
    K=45; sv=np.load(C.OUT/'exp2_opt'/s/'scaled'/'s_beta1.2.npz')['s'].astype(np.float64); av=sv/2; bv=sv/2
    wdir=C.OUT/'krum_w_opt'/s/'beta12_k45'; sumw=np.zeros_like(sv)
    for ss in range(1,K+1): sumw=sumw+np.load(wdir/f'w_r{ss:03d}.npz')['w'].astype(np.float64)
    xprev=C.to_vec(C.load_state(s,'00',t-1)); alpha=min(t-1,K)/K
    replay_starts={'00':xprev,'10':xprev+alpha*av+sumw/K,'01':xprev+alpha*bv-sumw/K,'11':xprev+alpha*(av+bv)}
    # analytic replay state after round t (alpha_t=min(t,K)/K)
    xcur=C.to_vec(C.load_state(s,'00',t)); alpha_t=min(t,K)/K
    replay_after={'00':xcur,'10':xcur+alpha_t*av+sumw/K,'01':xcur+alpha_t*bv-sumw/K,'11':xcur+alpha_t*(av+bv)}
    out={'series':s,'retrain_round':t,'mode':a.mode,'n_eval_rows':len(rows),'start_dir':a.start_dir,'branches':{}}
    for br in ('00','10','01','11'):
        start_flat=C.load_flat(Path(a.start_dir)/f'{br}_retrain.safetensors'); st=C.to_vec(start_flat)
        trained={}
        for ci in range(10):
            recs=rt.inputs.normal_records(ci); exp=rt.inputs.normal_expected_ids(ci,t); t0=time.time()
            res=rt.train_task(branch=f'val2_{br}',round_index=t,role='N',client_index=ci,name=f'N{ci}',records=recs,start_flat=start_flat,ckpt_root=ck/br/f'N{ci}',expected_ids=exp)
            trained[f'N{ci}']=res['state']; log(f'br{br} N{ci} {time.time()-t0:.1f}s loss={res.get("average_loss"):.3f}')
        ret_agg=server_aggregate([trained[f'N{i}'] for i in range(10)],n=10)
        rep_flat=C.from_vec(replay_after[br])
        rv=C.to_vec(rep_flat); tv=C.to_vec(ret_agg)
        l2=float(np.linalg.norm(rv-tv)); rel=l2/max(float(np.linalg.norm(rv)),1e-30)
        mrep=C.fast_metrics(rt,rep_flat,rows,batch=16); mret=C.fast_metrics(rt,ret_agg,rows,batch=16)
        out['branches'][br]={'state_diff_l2':l2,'state_diff_rel':rel,'replay':mrep,'retrain':mret}
        log(f'br{br} rel={rel:.3e} replay f_T={mrep["f_T"]:.4f}/f_O={mrep["f_O"]:.4f}/f_N={mrep["f_N"]:.4f} retrain f_T={mret["f_T"]:.4f}/f_O={mret["f_O"]:.4f}/f_N={mret["f_N"]:.4f}')
        save_file({k:v.contiguous() for k,v in ret_agg.items()},str(rep/f'{br}_retrain_r{t}.safetensors'))
        C.write_json(rep/f'{br}_metrics.json',{'replay':mrep,'retrain':mret})
    C.write_json(rep/'summary.json',out); log('saved '+str(rep/'summary.json'))
if __name__=='__main__': main()
