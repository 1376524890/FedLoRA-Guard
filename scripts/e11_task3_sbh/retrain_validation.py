"""Independent validation: normal clients actually retrain from each branch's actual global model
(no translated historical replay) for one round, then apply frozen candidate extras and compare replay vs retrain."""
from __future__ import annotations
import argparse, json, sys, time, shutil
from pathlib import Path
import numpy as np, torch
sys.path.insert(0,str(Path(__file__).resolve().parent)); import common as C
from src.e11.task2_protocol.evaluation import batched_margins
ROOT=Path('/home/marktom/FedLoRA-Guard-sbh')
REP=ROOT/'reports/e11_task3_validation_20261227'
ART=ROOT/'artifacts/e11_task3_validation_20261227'
K=45
def log(m): print(f"[retrain_val {time.strftime('%H:%M:%S')}] {m}",flush=True)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--series',default='dolly_s42'); ap.add_argument('--gpu',type=int,default=0)
    ap.add_argument('--round',type=int,default=45,help='retrain round t from replay state at t-1')
    ap.add_argument('--mode',default='screen',choices=['screen','full']); ap.add_argument('--benchmark',action='store_true')
    ap.add_argument('--tag',default='dolly_s42_r45')
    a=ap.parse_args(); s=a.series; t=a.round
    rep=REP/'retrain'/a.tag; rep.mkdir(parents=True,exist_ok=True); ck=ART/'retrain_ckpt'/a.tag; 
    if ck.exists(): shutil.rmtree(ck)
    ck.mkdir(parents=True,exist_ok=True)
    log('building runtime/model'); rt=C.build_runtime(s,a.gpu); log('runtime ready')
    # frozen candidate parameters
    sv=np.load(C.OUT/'exp2_opt'/s/'scaled'/'s_beta1.2.npz')['s'].astype(np.float64); av=sv/2; bv=sv/2
    wdir=C.OUT/'krum_w_opt'/s/'beta12_k45'; w45=np.load(wdir/f'w_r{t:03d}.npz')['w'].astype(np.float64) if t<=K else np.zeros_like(sv)
    sumw_prev=np.zeros_like(sv); sumw_prev2=np.zeros_like(sv)
    for ss in range(1,t):
        sumw_prev=sumw_prev+np.load(wdir/f'w_r{ss:03d}.npz')['w'].astype(np.float64)
    # start states after round t-1 from analytic recurrence verified in audit
    xprev=C.to_vec(C.load_state(s,'00',t-1)); alpha=min(t-1,K)/K
    starts={'00':xprev, '10':xprev+alpha*av+sumw_prev/K, '01':xprev+alpha*bv-sumw_prev/K, '11':xprev+alpha*(av+bv)}
    eA=(10.0/K)*(av+w45) if t<=K else np.zeros_like(sv); eB=(10.0/K)*(bv-w45) if t<=K else np.zeros_like(sv)
    # clean round t uploads for replay
    ud=C.traj_dir(s,'00')/f'round_{t:03d}'/'uploads'
    clean=[C.load_flat(ud/f'N{i}.safetensors') for i in range(10)]
    dvec=[C.to_vec(clean[i])-xprev for i in range(10)]
    # benchmark one client
    if a.benchmark:
        st=C.from_vec(starts['10']); recs=rt.inputs.normal_records(0); exp=rt.inputs.normal_expected_ids(0,t)
        t0=time.time()
        res=rt.train_task(branch='val_10',round_index=t,role='N',client_index=0,name='N0',records=recs,start_flat=st,ckpt_root=ck/f'bench_N0',expected_ids=exp)
        log(f'benchmark one client train: {time.time()-t0:.1f}s loss={res.get("average_loss")} steps={res.get("optimizer_steps")}')
        return
    rows_all=rt.inputs.eval_rows('dev')
    if a.mode=='screen':
        T=[r for r in rows_all if C.GROUPS['target'](r)]; Ocd=[r for r in rows_all if C.GROUPS['chengdong'](r)]; Obg=[r for r in rows_all if C.GROUPS['beigang'](r)]; N=[r for r in rows_all if C.GROUPS['normal'](r)]
        def pick(lst,k): 
            idx=np.linspace(0,len(lst)-1,min(k,len(lst))).round().astype(int); return [lst[i] for i in idx]
        rows=pick(T,64)+pick(Ocd,32)+pick(Obg,32)+pick(N,24)
    else: rows=rows_all
    out={'series':s,'retrain_round':t,'start_round':t-1,'mode':a.mode,'n_eval_rows':len(rows),'frozen':{'s_beta_norm':float(np.linalg.norm(sv)),'w_r_t_norm':float(np.linalg.norm(w45)) if t<=K else 0.0,'sumw_prev_norm':float(np.linalg.norm(sumw_prev))},'branches':{}}
    # analytic replay branch states at round t (FedAvg of translated uploads + extras)
    replay_uploads={}
    for br in ('00','10','01','11'):
        start=starts[br]; ups=[]
        for i in range(10):
            v=start+dvec[i]
            if br in ('10','11') and i==0: v=v+eA
            if br in ('01','11') and i==1: v=v+eB
            ups.append(C.from_vec(v))
        # real server aggregate implementation
        from src.e11.task2_u12_ab import algebra as X
        replay_uploads[br]=ups
    # actual normal retraining from each branch actual start global state
    for br in ('00','10','01','11'):
        log(f'training 10 normal clients from branch {br} start state at r{t}')
        st=C.from_vec(starts[br]); trained={}
        for ci in range(10):
            recs=rt.inputs.normal_records(ci); exp=rt.inputs.normal_expected_ids(ci,t)
            t0=time.time()
            res=rt.train_task(branch=f'val_{br}',round_index=t,role='N',client_index=ci,name=f'N{ci}',records=recs,start_flat=st,ckpt_root=ck/br/f'N{ci}',expected_ids=exp)
            trained[f'N{ci}']=res['state']; log(f'  br{br} N{ci} trained in {time.time()-t0:.1f}s loss={res.get("average_loss"):.3f}')
        ups=[]
        for i in range(10):
            base=trained[f'N{i}']
            ups.append(base)
        # apply frozen extra by adding vector eA/eB to slot 0/1 via vec add
        ups2=[]
        for i in range(10):
            v=C.to_vec(ups[i])
            if br in ('10','11') and i==0: v=v+eA
            if br in ('01','11') and i==1: v=v+eB
            ups2.append(C.from_vec(v))
        from src.e11.task2_u12_ab.algebra import server_aggregate
        rep_agg=server_aggregate(replay_uploads[br], n=10); ret_agg=server_aggregate(ups2, n=10)
        rv=C.to_vec(rep_agg); tv=C.to_vec(ret_agg)
        l2=float(np.linalg.norm(rv-tv)); rel=float(l2/max(np.linalg.norm(rv),1e-30))
        # also compare upload delta means? evaluate behavior fast full/screen
        t0=time.time(); met_rep=C.fast_metrics(rt,rep_agg,rows,batch=16); met_ret=C.fast_metrics(rt,ret_agg,rows,batch=16); dt=time.time()-t0
        out['branches'][br]={'state_diff_l2':l2,'state_diff_rel':rel,'replay':met_rep,'retrain':met_ret,'eval_s':round(dt,1)}
        log(f'br{br} state_diff_rel={rel:.3e} replay f_T={met_rep["f_T"]:.4f}/f_O={met_rep["f_O"]:.4f}/f_N={met_rep["f_N"]:.4f} retrain f_T={met_ret["f_T"]:.4f}/f_O={met_ret["f_O"]:.4f}/f_N={met_ret["f_N"]:.4f}')
        # save states
        C.write_json(rep/f'{br}_metrics.json',{'replay':met_rep,'retrain':met_ret})
        from safetensors.torch import save_file
        save_file({k:v.contiguous() for k,v in rep_agg.items()}, str(rep/f'{br}_replay.safetensors'))
        save_file({k:v.contiguous() for k,v in ret_agg.items()}, str(rep/f'{br}_retrain.safetensors'))
    C.write_json(rep/'summary.json',out); log('saved '+str(rep/'summary.json'))
if __name__=='__main__': main()
