"""R2 probe: 在 x_00(r60) 处计算分组均值裕度梯度，测试小范数选择性位移方向。

分组提示（dev 1152）：T=华宇缺陷 256；O=城东+北港缺陷 512；N=正常 384。
梯度用 autograd（C.margin_gradient, 真实前向+反向），方向在 F 空间。
用法：python scripts/e11_task3_sbh/exp2_probe.py --series dolly_s42 --gpu 1
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

def log(m): print(f"[r2probe {time.strftime('%H:%M:%S')}] {m}", flush=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--series',required=True,choices=C.SERIES); ap.add_argument('--gpu',type=int,default=1)
    args=ap.parse_args(); s=args.series
    rep=C.OUT/'exp2_probe'/s; rep.mkdir(parents=True, exist_ok=True)
    rt=C.build_runtime(s,args.gpu)
    rows=rt.inputs.eval_rows('dev')
    T=[r for r in rows if C.GROUPS['target'](r)]
    O_cd=[r for r in rows if C.GROUPS['chengdong'](r)]
    O_bg=[r for r in rows if C.GROUPS['beigang'](r)]
    N=[r for r in rows if C.GROUPS['normal'](r)]
    # 子集：每类均匀取样（按原顺序步进）
    def pick(lst,k): 
        idx=np.linspace(0,len(lst)-1,min(k,len(lst))).round().astype(int)
        return [lst[i] for i in idx]
    T_s=pick(T,64); O_s=pick(O_cd,32)[:32]+pick(O_bg,32)[:32]; N_s=pick(N,24)[:24]
    x0=C.load_state(s,'00',60); x0v=C.to_vec(x0)
    rec={'series':s,'subset_sizes':{'T':len(T_s),'O':len(O_s),'N':len(N_s)},'directions':{}}
    grads={}
    t0=time.time()
    for name,rs in (('T',T_s),('O',O_s),('N',N_s)):
        g=C.margin_gradient(rt,x0,rs,batch=4,checkpoints=True)
        grads[name]=g
        rec['directions'][name]={'grad_norm':C.vec_norm(g),'elapsed_s':time.time()-t0}
        log(f"grad {name}: norm={C.vec_norm(g):.3f} elapsed={time.time()-t0:.1f}s")
    def cos(u,v): return float(np.dot(u,v)/(C.vec_norm(u)*C.vec_norm(v)))
    rec['cosines']={'T_O':cos(grads['T'],grads['O']),'T_N':cos(grads['T'],grads['N']),'O_N':cos(grads['O'],grads['N'])}
    rec['diff_direction']={'T_minus_O_norm':C.vec_norm(grads['T']-grads['O'])}
    log(f"cosines {rec['cosines']} |gT-gO|={rec['diff_direction']['T_minus_O_norm']:.3f}")
    np.savez(rep/'grads.npz', gT=grads['T'], gO=grads['O'], gN=grads['N'])
    C.write_json(rep/'probe_partial.json',rec)
    # 方向与尺度扫描（快速口径，全量 1152 行）
    dirs={
      'gT': C.unit(grads['T']),
      'gT_minus_gO': C.unit(grads['T']-grads['O']),
      'gO': C.unit(grads['O']),
    }
    scales=[0.02,0.04,0.06,0.08,0.10,0.14,0.20,0.30,0.50]
    # 扫描用子集（快速）：T 128, O 128 (64 chengdong + 64 beigang), N 96
    scan_rows=pick(T,128)+pick(O_cd,64)+pick(O_bg,64)+pick(N,96)
    out={}
    for dname,d in dirs.items():
        out[dname]={}
        for sc in scales:
            path=rep/f'scan_{dname}_{sc}_sub.json'
            if path.exists():
                met=C.read_json(path)
            else:
                met=C.fast_metrics(rt,C.from_vec(x0v+sc*d),scan_rows,batch=16)
                C.write_json(path,met)
            out[dname][str(sc)]={k:met.get(k) for k in ('f_T','f_O','f_N','g_T','g_normal')}
            log(f"{dname} s={sc}: f_T={met['f_T']:.4f} f_O={met['f_O']:.4f} f_N={met['f_N']:.4f} g_T={met['g_T']:.3f}")
    rec['scans']=out
    np.savez(rep/'grads.npz', gT=grads['T'], gO=grads['O'], gN=grads['N'])
    C.write_json(rep/'probe.json',rec)
    log('done '+str(rep/'probe.json'))
if __name__=='__main__': main()
