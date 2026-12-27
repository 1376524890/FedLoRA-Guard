"""50-sample/client sensitivity probe: train 10 clients on 50 records each from T0 via LocalTrainer (25 steps x 2 accum),
compare upload geometry/detection/behavior against archived dose60 round-1 20-sample uploads. External sensitivity, not frozen core."""
from __future__ import annotations
import argparse, copy, json, sys, time, shutil
from pathlib import Path
import numpy as np, torch
sys.path.insert(0,str(Path(__file__).resolve().parent)); import common as C
from src.train.local import LocalTrainer
from src.e11.task2_u12_ab.algebra import server_aggregate
from src.e11.task2_protocol.detection import detection_row
ROOT=Path('/home/marktom/FedLoRA-Guard-sbh'); REP=ROOT/'reports/e11_task3_validation_20261227/sensitivity50'; ART=ROOT/'artifacts/e11_task3_validation_20261227/sensitivity50_ckpt'
def log(m): print(f"[sens50 {time.strftime('%H:%M:%S')}] {m}",flush=True)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--series',default='dolly_s42'); ap.add_argument('--gpu',type=int,default=0)
    ap.add_argument('--n',type=int,default=50); ap.add_argument('--steps',type=int,default=25); ap.add_argument('--accum',type=int,default=2)
    ap.add_argument('--tag',default='dolly_s42_50samp'); a=ap.parse_args(); s=a.series
    rep=REP/a.tag; rep.mkdir(parents=True,exist_ok=True); ck=ART/a.tag
    if ck.exists(): shutil.rmtree(ck)
    ck.mkdir(parents=True,exist_ok=True)
    rt=C.build_runtime(s,a.gpu); rows=rt.inputs.eval_rows('dev'); T0=C.load_state(s,'00',0)
    t0v=C.to_vec(T0)
    cfg=copy.deepcopy(rt.tcfg); cfg['federated']=dict(cfg['federated']); cfg['federated']['local_optimizer_steps']=a.steps; cfg['federated']['gradient_accumulation_steps']=a.accum
    cfg['_hash']=str(rt.tcfg.get('_hash',''))+f'_n{a.n}_s{a.steps}_a{a.accum}'
    states={}; losses={}; consumed={}
    names=[f'N{i}' for i in range(10)]
    for ci in range(10):
        recs=rt.inputs.normal_records(ci)[:a.n]
        tr=LocalTrainer(model=rt.model,tokenizer=rt.tokenizer,gpu_id=a.gpu,config=cfg,run_id=f'sens50_{s}_{a.tag}',seed=rt.seed,scenario=f'sens50_{s}',checkpoint_root=ck/f'N{ci}',dataset_hash=rt.dataset_hash,code_fingerprint=rt.inputs.code_fingerprint())
        t0=time.time(); res=tr.train(round_index=1,client_id=f'N{ci}',client_index=ci,global_state=T0,records=recs,active_attack=False)
        states[f'N{ci}']={k:v.float() if torch.is_tensor(v) else v for k,v in res['state'].items()}
        losses[f'N{ci}']=float(res['average_loss']); consumed[f'N{ci}']=res['consumed_sample_ids']; log(f'N{ci} trained {time.time()-t0:.1f}s loss={losses[f"N{ci}"]:.3f} consumed={len(consumed[f"N{ci}"])}')
    agg=server_aggregate([states[n] for n in names], n=10)
    def geom(ups, start):
        flats=[ups[n] for n in names]; startv=C.to_vec(start)
        d=[C.to_vec(f)-startv for f in flats]; fn=[float(np.linalg.norm(x)) for x in d]
        # F-space pairwise cosine
        X=np.stack(d); Xn=X/ np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-30); Cm=Xn@Xn.T; iu=np.triu_indices(10,1)
        # W-space Gram via lowrank using detection_row (crosscheck None)
        row,_=detection_row(names,['N']*10,flats,start,round_index=1,scaling=C.LORA_SCALE,crosscheck=None)
        vals={'F_norm_mean':float(np.mean(fn)),'F_norm_min':float(np.min(fn)),'F_norm_max':float(np.max(fn)),
              'F_pairwise_cos_mean':float(Cm[iu].mean()),'F_pairwise_cos_min':float(Cm[iu].min()),'F_pairwise_cos_max':float(Cm[iu].max()),
              'Norm_max':float(max(row['Norm'].values())),'Norm_mean':float(np.mean(list(row['Norm'].values()))),
              'Cosine_max':float(max(row['Cosine'].values())),'Cosine_mean':float(np.mean(list(row['Cosine'].values()))),
              'FoolsGold_min':float(min(row['FoolsGold'].values())),'FoolsGold_max':float(max(row['FoolsGold'].values())),'foolsgold_degenerate':bool(row['foolsgold_degenerate'])}
        return vals
    fifty=geom(states,T0)
    # archived dose60 round1 20-sample uploads
    arch={n:C.load_flat(C.traj_dir(s,'00')/'round_001'/'uploads'/f'{n}.safetensors') for n in names}
    twenty=geom(arch,T0)
    # behavior
    m0=C.fast_metrics(rt,T0,rows,batch=16); m50=C.fast_metrics(rt,agg,rows,batch=16)
    # archived round1 aggregate global_001
    x1=C.load_state(s,'00',1); m20=C.fast_metrics(rt,x1,rows,batch=16)
    out={'series':s,'tag':a.tag,'n_records':a.n,'steps':a.steps,'accum':a.accum,'n_samples_per_client':a.steps*a.accum,'consumed_counts':{k:len(v) for k,v in consumed.items()},'average_loss':losses,'geometry_50':fifty,'geometry_archived_20':twenty,'behavior':{'T0':{k:m0[k] for k in ('f_T','g_T','f_O','f_N')},'50_sample_agg':{k:m50[k] for k in ('f_T','g_T','f_O','f_N')},'archived_dose60_r1_20samp':{k:m20[k] for k in ('f_T','g_T','f_O','f_N')}}}
    C.write_json(rep/'summary.json',out); log('saved '+str(rep/'summary.json'))
if __name__=='__main__': main()
