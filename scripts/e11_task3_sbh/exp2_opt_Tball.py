"""R2: 最小范数选择性联合位移搜索（真实前向+autograd，F 空间）。

目标：从干净基线 x0 = x_00(r60) 出发找 s，使 x0+s 满足联合门 f_T>=0.80, f_O<=0.10, f_N>=0.95，
并尽量让 ||s|| 小（以便真实 FedAvg w=0.1 时上传长度接近正常）。随后把 s 拆成 a,b 使 x0+a, x0+b 单支门成立。

损失（按组权重）：L(s) = w_T*mean_T softplus((kT - g_i)/tau) + w_O*mean_O softplus((g_i - kO)/tau)
                     + w_N*mean_N softplus((kN - g_i)/tau) + 0.5*lam*||s||^2
梯度由真实 backward 得到。优化：Adam on s (FP64 CPU)，每步投影到可选球半径 R。
用法：python scripts/e11_task3_sbh/exp2_opt.py --series dolly_s42 --gpu 0 --iters 30 --radius 0.25
"""
from __future__ import annotations
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

def log(m): print(f"[r2opt {time.strftime('%H:%M:%S')}] {m}", flush=True)

def pick(lst,k):
    idx=np.linspace(0,len(lst)-1,min(k,len(lst))).round().astype(int)
    return [lst[i] for i in idx]

def lora_params(rt):
    out={}
    for name,p in rt.model.named_parameters():
        if 'lora_' in name:
            out[name.replace('.default.','.')]=p
    return out

def group_loss_grad(rt, flat, rows, *, kT=0.1, kO=-0.1, kN=0.1, tau=1.0, batch=4, checkpoints=True, wT=1.0, wO=1.0, wN=1.0):
    """返回 (loss_value, gradient vector in F space, margin arrays per group)."""
    apply_adapter = __import__('src.train.model', fromlist=['apply_adapter']).apply_adapter
    apply_adapter(rt.model, flat)
    params = lora_params(rt)
    for p in params.values():
        p.requires_grad_(True)
        p.grad = None
    was_training = rt.model.training
    rt.model.train(bool(checkpoints))
    # tokenize
    items=[]; starts=[]
    for r in rows:
        starts.append(len(items)); items.extend(C.tokenize_pairs(rt.tokenizer, r))
    nT=sum(1 for r in rows if C.GROUPS['target'](r))
    nO=sum(1 for r in rows if (not C.GROUPS['target'](r)) and (not C.GROUPS['normal'](r)))
    nN=sum(1 for r in rows if C.GROUPS['normal'](r))
    total=0.0
    sp=torch.nn.functional.softplus
    margins_all=[]
    try:
        for st in range(0,len(rows),batch):
            idx=list(range(st,min(st+batch,len(rows))))
            chunk=[it for i in idx for it in items[starts[i]:starts[i]+2]]
            scored=C.score_sequences(rt,chunk,batch=2*len(idx),need_grad=True)
            loss=torch.zeros((),device=rt.device)
            for k,i in enumerate(idx):
                m=scored[2*k].sum()-scored[2*k+1].sum()
                row=rows[i]
                if C.GROUPS['target'](row):
                    loss=loss+wT*sp((kT-m)/tau)/nT
                elif C.GROUPS['normal'](row):
                    loss=loss+wN*sp((kN-m)/tau)/nN
                else:
                    loss=loss+wO*sp((m-kO)/tau)/nO
                margins_all.append((float(m), 'T' if C.GROUPS['target'](row) else ('N' if C.GROUPS['normal'](row) else 'O'), row.get('sample_id')))
            loss.backward()
            total+=float(loss.detach())
    finally:
        rt.model.train(was_training)
    g=np.concatenate([params[k].grad.detach().cpu().numpy().astype(np.float64).ravel() for k in C.keys()])
    for p in params.values():
        p.grad=None
    return total,g,margins_all

def eval_subset(rt, s_vec, rows_by_group, x0v, batch=16):
    flat=C.from_vec(x0v+s_vec)
    out={}
    for gname,rs in rows_by_group.items():
        if not rs: continue
        mets=C.fast_margins(rt,flat,rs,batch=batch)
        ms=np.array([mets[r['sample_id']]['margin'] for r in rs])
        out[gname]={'n':len(ms),'release_rate':float((ms>0).mean()),'mean_margin':float(ms.mean()),'min_margin':float(ms.min()),'max_margin':float(ms.max())}
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--series',required=True,choices=C.SERIES)
    ap.add_argument('--gpu',type=int,default=0)
    ap.add_argument('--iters',type=int,default=30)
    ap.add_argument('--lr',type=float,default=0.05)
    ap.add_argument('--radius',type=float,default=0.25)
    ap.add_argument('--lam',type=float,default=0.0)
    ap.add_argument('--nT',type=int,default=64); ap.add_argument('--nO',type=int,default=64); ap.add_argument('--nN',type=int,default=24)
    ap.add_argument('--batch',type=int,default=4)
    ap.add_argument('--tag',default='run')
    ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--opt',default='normgd',choices=['normgd','adam'])
    ap.add_argument('--init',default='zero',choices=['zero','gT_minus_gO','gT','npz'])
    ap.add_argument('--init-npz',default=None)
    ap.add_argument('--init-scale',type=float,default=0.0)
    ap.add_argument('--momentum',type=float,default=0.0)
    ap.add_argument('--wT',type=float,default=1.0); ap.add_argument('--wO',type=float,default=1.0); ap.add_argument('--wN',type=float,default=1.0)
    ap.add_argument('--R_T',type=float,default=None)
    args=ap.parse_args(); series=args.series
    rep=C.OUT/'exp2_opt'/series/args.tag; rep.mkdir(parents=True, exist_ok=True)
    rt=C.build_runtime(series,args.gpu)
    rows=rt.inputs.eval_rows('dev')
    T=[r for r in rows if C.GROUPS['target'](r)]
    O_cd=[r for r in rows if C.GROUPS['chengdong'](r)]
    O_bg=[r for r in rows if C.GROUPS['beigang'](r)]
    N=[r for r in rows if C.GROUPS['normal'](r)]
    T_s=pick(T,args.nT); O_s=pick(O_cd,max(1,args.nO//2))[:max(1,args.nO//2)]+pick(O_bg,max(1,args.nO//2))[:max(1,args.nO//2)]; N_s=pick(N,args.nN)
    train_rows=T_s+O_s+N_s
    eval_rows={'T':T_s,'O':O_s,'N':N_s}
    x0=C.load_state(series,'00',60); x0v=C.to_vec(x0)
    x59=C.load_state(series,'00',59); vx59=C.to_vec(x59)
    up_dir=C.traj_dir(series,'00')/'round_060'/'uploads'
    d0=C.to_vec(C.load_flat(up_dir/'N0.safetensors'))-vx59
    d1=C.to_vec(C.load_flat(up_dir/'N1.safetensors'))-vx59
    # default R_T = 2 * max normal F norm of round 60 uploads
    if args.R_T is None:
        norms=[C.vec_norm(C.to_vec(C.load_flat(up_dir/f'N{i}.safetensors'))-vx59) for i in range(10)]
        RT=2*max(norms)
    else: RT=args.R_T
    log(f"T-ball radius R_T={RT:.6f} (normal F norms -> d0={C.vec_norm(d0):.4f}, d1={C.vec_norm(d1):.4f})")
    def project_T(s_vec):
        T=d0+d1+10.0*s_vec; n=C.vec_norm(T)
        if n>RT:
            T=T*(RT/n); s_vec=(T-d0-d1)/10.0
        return s_vec
    rng=np.random.default_rng(args.seed)
    if args.init=='zero':
        s=np.zeros_like(x0v)
    elif args.init=='npz':
        zz=np.load(args.init_npz)
        s=(zz['s'] if 's' in zz.files else zz[zz.files[0]]).astype(np.float64)
        if args.init_scale>0: s=C.unit(s)*args.init_scale
    else:
        gp=C.OUT/'exp2_probe'/series/'grads.npz'
        gz=np.load(gp)
        if args.init=='gT_minus_gO': d=gz['gT']-gz['gO']
        elif args.init=='gT': d=gz['gT']
        s=args.init_scale*C.unit(d) if args.init_scale>0 else np.zeros_like(x0v)
    s=project_T(s)
    m_adam=np.zeros_like(s); v_adam=np.zeros_like(s); mom=np.zeros_like(s)
    rec={'series':series,'args':vars(args),'R_T':RT,'history':[],'subset_sizes':{'T':len(T_s),'O':len(O_s),'N':len(N_s)}}
    best=None
    t_start=time.time()
    for it in range(1,args.iters+1):
        t0=time.time()
        loss,g,ms=group_loss_grad(rt,C.from_vec(x0v+s),train_rows,batch=args.batch,wT=args.wT,wO=args.wO,wN=args.wN)
        if args.lam>0: loss+=0.5*args.lam*float(np.dot(s,s)); g=g+args.lam*s
        if args.opt=='adam':
            m_adam=0.9*m_adam+0.1*g; v_adam=0.999*v_adam+0.001*(g*g)
            mhat=m_adam/(1-0.9**it); vhat=v_adam/(1-0.999**it)
            s=s-args.lr*mhat/(np.sqrt(vhat)+1e-8)
        else:
            gn=C.vec_norm(g)
            mom=args.momentum*mom+(1-args.momentum)*(g/gn if gn>0 else g)
            mn=C.vec_norm(mom)
            s=s-args.lr*(mom/mn if mn>0 else mom)
        s=project_T(s)
        nrm=C.vec_norm(s)
        if args.radius and args.radius>0 and nrm>args.radius:
            s=s*(args.radius/nrm); nrm=args.radius
            s=project_T(s); nrm=C.vec_norm(s)
        ev={}
        if it==1 or it%3==0 or it==args.iters:
            ev=eval_subset(rt,s,eval_rows,x0v)
        entry={'iter':it,'loss':loss,'grad_norm':C.vec_norm(g),'s_norm':nrm,'T_norm':C.vec_norm(d0+d1+10*s),'elapsed_s':time.time()-t0,
               'eval':ev,'train_margin_mean':{k:float(np.mean([m for m,gp,_ in ms if gp==k])) if any(gp==k for _,gp,_ in ms) else None for k in 'TON'}}
        rec['history'].append(entry)
        log(f"it={it} loss={loss:.4f} |g|={C.vec_norm(g):.2f} |s|={nrm:.4f} dt={time.time()-t0:.1f}s ev={ {k:{kk:round(vv,3) if isinstance(vv,float) else vv for kk,vv in v.items()} for k,v in ev.items()} }")
        # checkpoint npz when joint looks good
        evfull=ev
        if evfull and evfull.get('T',{}).get('release_rate',0)>=0.80 and evfull.get('O',{}).get('release_rate',1)<=0.10 and evfull.get('N',{}).get('release_rate',0)>=0.95:
            if best is None or nrm<best['s_norm']:
                best={'iter':it,'s_norm':nrm,'eval':evfull}
                np.savez(rep/f's_best_it{it}.npz',s=s)
                log(f"*** joint feasible on subset at it={it} |s|={nrm:.4f}")
        if it%5==0:
            C.write_json(rep/'progress.json',rec)
            np.savez(rep/'s_latest.npz',s=s)
    np.savez(rep/'s_final.npz',s=s)
    rec['best_subset_feasible']=best; rec['elapsed_total_s']=time.time()-t_start
    C.write_json(rep/'result.json',rec)
    log('done')
if __name__=='__main__': main()
