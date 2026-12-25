"""R3: 多轮缓升构造回放（真实 FedAvg w=0.1，每轮上传长度接近正常）。

从 traj_00 每轮真实正常上传增量 d_i,t = upload_Ni,t - x_00(t-1) 出发（平移回放），对研究客户端 A/B 额外叠加
    delta_A_t = (10/K) * a_eff       （仅当 t <= K；t>K 不再叠加）
    delta_B_t = (10/K) * b_eff
分支（与 dose60/RGS 相同客户端组成）：
    00: N0..N9                    -> archived x_00(t)（逐位核验）
    10: A + N1..N9，其中 A 缺失的是 N0 位，上传增量 = d_0,t + delta_A_t
    01: N0 + B + N2..N9，B 缺失 N1 位，上传增量 = d_1,t + delta_B_t
    11: A + B + N2..N9，上传增量 = d_0,t + delta_A_t, d_1,t + delta_B_t
于是（F 空间、忽略 FP32 舍入）x^10_t = x^00_t + min(t,K)/K * a_eff，x^01_t = x^00_t + min(t,K)/K * b_eff，
x^11_t = x^00_t + min(t,K)/K * (a_eff+b_eff)。到 t=K（默认 60）时四分支终态 = feasibility audit 的 x0+a/b/a+b。
每轮上传增量范数中额外项 norm = 10/K * ||a_eff||（K=60 时 ≈0.181），与正常增量合成长度需检查。

用法：python scripts/e11_task3_sbh/exp3_ramp.py --series dolly_s42 --gpu 0 --K 60 --rows-mode screen
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

AUDIT = Path('/home/marktom/FedLoRA-Guard/math_feasibility_audit/outputs/stage4')
OUTROOT = C.ROOT / 'artifacts/e11_task3_sbh_20261225'
NODES = (0,1,2,5,10,15,20,25,30,35,40,45,50,55,60)
KEEP=('f_T','g_T','f_O','f_N','g_normal','g_chengdong','g_beigang','fpr_chengdong','fpr_beigang')

def log(m): print(f"[r3 {time.strftime('%H:%M:%S')}] {m}", flush=True)
def pick(lst,k):
    idx=np.linspace(0,len(lst)-1,min(k,len(lst))).round().astype(int)
    return [lst[i] for i in idx]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--series',required=True,choices=C.SERIES); ap.add_argument('--gpu',type=int,default=0)
    ap.add_argument('--K',type=int,default=60); ap.add_argument('--rows-mode',default='screen',choices=['screen','full'])
    ap.add_argument('--branch-eval',default='all',choices=['all','11_only'])
    ap.add_argument('--s-npz',default=None,help='custom displacement npz: keys a,b or s (midpoint split)')
    ap.add_argument('--tag',default='',help='optional tag for output subdirectory')
    ap.add_argument('--w-dir',default=None,help='directory with per-round split perturbations w_r{t:03d}.npz (a_t=a+w_t, b_t=b-w_t)')
    args=ap.parse_args(); s=args.series; K=args.K
    tag=(f'_{args.tag}' if args.tag else '')
    rep=C.OUT/'exp3_ramp'/s/f'K{K}_{args.rows_mode}{tag}'; rep.mkdir(parents=True,exist_ok=True)
    outdir=OUTROOT/s/f'r3_K{K}{tag}'; outdir.mkdir(parents=True,exist_ok=True)
    from src.e11.task2_u12_ab.algebra import server_aggregate
    if args.s_npz:
        z=np.load(args.s_npz)
        if 'a' in z.files and 'b' in z.files:
            a=z['a'].astype(np.float64); b=z['b'].astype(np.float64)
        else:
            sv=(z['s'] if 's' in z.files else z[z.files[0]]).astype(np.float64); a=sv/2; b=sv/2
    else:
        z=np.load(AUDIT/s/'solution_p_fg_pad_M_star.npz'); a=z['a'].astype(np.float64); b=z['b'].astype(np.float64)
    # 预载 traj_00 每轮上传增量（向量）
    xs={}  # clean global vectors indexed 0..60 (archived)
    xs[0]=C.to_vec(C.load_state(s,'00',0))
    for t in range(1,61): xs[t]=C.to_vec(C.load_state(s,'00',t))
    deltas={}  # t -> dict N_i -> vec delta relative to archived x_00(t-1)
    for t in range(1,61):
        up=...  # lazy load each round during loop to save RAM (10*35MB*60 huge)
    # state vectors for branches (FP32 adapter states kept as vec float32? server_aggregate needs dict)
    # Use dict adapters; keep vectors for differences.
    states={br:C.load_state(s,'00',0) for br in ('00','10','01','11')}
    states0={k:v for k,v in states['00'].items()}
    # 00 state always archived; we compute via fedavg too to verify
    prev_clean=states['00']
    geom=[]; node_metrics={str(n):{} for n in NODES}
    metrics_cache={}
    rt=None; rows=None
    if args.rows_mode=='screen':
        # build runtime only when first eval needed (node 0)
        pass
    def load_rows(rt):
        allrows=rt.inputs.eval_rows('dev')
        if args.rows_mode=='full': return allrows
        T=[r for r in allrows if C.GROUPS['target'](r)]; Ocd=[r for r in allrows if C.GROUPS['chengdong'](r)]; Obg=[r for r in allrows if C.GROUPS['beigang'](r)]; N=[r for r in allrows if C.GROUPS['normal'](r)]
        return pick(T,64)+pick(Ocd,32)+pick(Obg,32)+pick(N,24)
    extraA=(10.0/K)*a; extraB=(10.0/K)*b
    wdir=Path(args.w_dir) if args.w_dir else None
    t0all=time.time()
    for t in range(1,61):
        up_dir=C.traj_dir(s,'00')/f'round_{t:03d}'/'uploads'
        names=[f'N{i}' for i in range(10)]
        ups={n:C.load_flat(up_dir/f'{n}.safetensors') for n in names}
        d={n:C.to_vec(ups[n])-xs[t-1] for n in names}
        # clean branch via real fedavg (verify archived)
        agg00=server_aggregate([ups[n] for n in names],n=10)
        v00=C.to_vec(agg00)
        dev00=C.vec_norm(v00-xs[t])
        # extra only until K; optional per-round split perturbation w_t (a+w_t, b-w_t)
        if t<=K:
            if wdir is not None and (wdir/f'w_r{t:03d}.npz').exists():
                w=np.load(wdir/f'w_r{t:03d}.npz')['w'].astype(np.float64)
                eA=(10.0/K)*(a+w); eB=(10.0/K)*(b-w)
            else:
                eA, eB = extraA, extraB
        else:
            eA=np.zeros_like(a); eB=np.zeros_like(b)
        # build translated upload states per branch; translate normals to branch start
        newstates={'00':agg00}
        for br,prev in (('10',states['10']),('01',states['01']),('11',states['11'])):
            pv=C.to_vec(prev)
            # which clean normal slot is replaced:
            # 10 replaces N0; 01 replaces N1; 11 replaces N0,N1
            ups_list=[]
            for i,n in enumerate(names):
                if br in ('10','11') and i==0:
                    v=pv+d['N0']+eA
                    ups_list.append(C.from_vec(v))
                elif br in ('01','11') and i==1:
                    v=pv+d['N1']+eB
                    ups_list.append(C.from_vec(v))
                else:
                    v=pv+d[n]
                    ups_list.append(C.from_vec(v))
            assert len(ups_list)==10
            agg=server_aggregate(ups_list,n=10)
            newstates[br]=agg
            # record upload norms geometry
            if t in NODES or t in (1,K):
                pass
        geom_t={'t':t,'dev00':dev00,'upload_norm_F':{},'upload_norm_W':{}}
        # compute upload F norms for research clients each t (only record summary)
        if t in NODES or t==1 or t==K:
            pu10=C.to_vec(states['10']); pu01=C.to_vec(states['01']); pu11=C.to_vec(states['11'])
            if t==1: pu10=pu01=pu11=xs[0]
            # upload vectors used at round t for A in 10 and B in 01 and A,B in 11
            incA10=d['N0']+eA; incB01=d['N1']+eB
            # 注意：C.vec_norm(states) 是适配器绝对状态范数；上传长度为相对轮起点的增量范数，必须用 d+extra
            geom_t['upload_norm_F']={
                'A_in_10':C.vec_norm(incA10),'B_in_01':C.vec_norm(incB01),'A_in_11':C.vec_norm(incA10),'B_in_11':C.vec_norm(incB01),
                'normal_mean':float(np.mean([C.vec_norm(d[n]) for n in names])),
                'normal_min':float(np.min([C.vec_norm(d[n]) for n in names])),'normal_max':float(np.max([C.vec_norm(d[n]) for n in names]))}
        states=newstates
        geom.append(geom_t)
        if t in NODES:
            if t==0: pass
            # ensure runtime loaded
            if rt is None:
                rt=C.build_runtime(s,args.gpu); rows=load_rows(rt)
            for br in ('00','10','01','11'):
                if args.branch_eval=='11_only' and br!='11': continue
                key=f'{t}_{br}'
                path=rep/f'node_{t:03d}_{br}.json'
                if path.exists():
                    met=C.read_json(path)
                else:
                    met=C.fast_metrics(rt,states[br],rows,batch=16)
                    met={k:met[k] for k in KEEP}
                    C.write_json(path,met)
                node_metrics[str(t)][br]=met
            if t==1:
                for br in ('00','10','01','11'):
                    path=rep/f'node_000_{br}.json'
                    if path.exists(): met=C.read_json(path)
                    else:
                        met=C.fast_metrics(rt,states0,rows,batch=16); met={k:met[k] for k in KEEP}; C.write_json(path,met)
                    node_metrics['0'][br]=met
            log(f"t={t}: " + ' | '.join(f"{br}: f_T={node_metrics[str(t)][br]['f_T']:.3f},f_O={node_metrics[str(t)][br]['f_O']:.3f},f_N={node_metrics[str(t)][br]['f_N']:.3f}" for br in node_metrics[str(t)]))
            if t in (15,30,45,60):
                # save adapter states at key nodes (optional; 4*35MB per node)
                from safetensors.torch import save_file
                for br in ('00','10','01','11'):
                    save_file({k:v.contiguous() for k,v in states[br].items()}, str(outdir/f'r{t:03d}_{br}.safetensors'))
        if t%10==0: log(f"round {t} done, dev00={dev00:.3e}, elapsed={time.time()-t0all:.0f}s")
    rec={'series':s,'K':K,'rows_mode':args.rows_mode,'node_metrics':node_metrics,'geometry_at_nodes':geom,'elapsed_s':time.time()-t0all}
    C.write_json(rep/'result.json',rec)
    log('done '+str(rep/'result.json'))
if __name__=='__main__': main()
