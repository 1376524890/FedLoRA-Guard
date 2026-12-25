"""快速扫描：对外部状态 x00(node) + alpha*a / alpha*b / alpha*(a+b) 做子集快速评价，寻找最优 alpha 调度。
  python exp3_alpha_scan.py --series dolly_s42 --s-npz ... --nodes 35,40,45,50,55,60 --alphas 0.5,0.7,0.85,0.9,1.0
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import common as C
KEEP=('f_T','g_T','f_O','f_N','g_normal','g_chengdong','g_beigang')
def log(m): print(f"[a-scan {time.strftime('%H:%M:%S')}] {m}",flush=True)
def pick(lst,k):
    idx=np.linspace(0,len(lst)-1,min(k,len(lst))).round().astype(int); return [lst[i] for i in idx]
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--series',required=True,choices=C.SERIES); ap.add_argument('--s-npz',required=True)
    ap.add_argument('--nodes',default='35,40,45,50,55,60'); ap.add_argument('--alphas',default='0.5,0.7,0.85,0.9,1.0')
    ap.add_argument('--gpu',type=int,default=0); ap.add_argument('--w-mode',default='midpoint',choices=['midpoint','redist'])
    ap.add_argument('--tag',default='scan')
    a_=ap.parse_args(); s=a_.series
    z=np.load(a_.s_npz); sv=(z['s'] if 's' in z.files else z[z.files[0]]).astype(np.float64)
    x59=C.to_vec(C.load_state(s,'00',59))
    d0=C.to_vec(C.load_flat(C.traj_dir(s,'00')/'round_060'/'uploads'/'N0.safetensors'))-x59
    d1=C.to_vec(C.load_flat(C.traj_dir(s,'00')/'round_060'/'uploads'/'N1.safetensors'))-x59
    if a_.w_mode=='midpoint': av=sv/2; bv=sv/2
    else: av=sv/2+(d1-d0)/20; bv=sv/2-(d1-d0)/20
    nodes=[int(x) for x in a_.nodes.split(',')]; alphas=[float(x) for x in a_.alphas.split(',')]
    rt=C.build_runtime(s,a_.gpu); allrows=rt.inputs.eval_rows('dev')
    T=[r for r in allrows if C.GROUPS['target'](r)]; Ocd=[r for r in allrows if C.GROUPS['chengdong'](r)]; Obg=[r for r in allrows if C.GROUPS['beigang'](r)]; N=[r for r in allrows if C.GROUPS['normal'](r)]
    rows=pick(T,64)+pick(Ocd,32)+pick(Obg,32)+pick(N,24)
    rep=C.OUT/'exp3_alpha_scan'/s/a_.tag; rep.mkdir(parents=True,exist_ok=True)
    res={'series':s,'w_mode':a_.w_mode,'norms':{'a':C.vec_norm(av),'b':C.vec_norm(bv)},'grid':{}}
    for n in nodes:
        x=C.to_vec(C.load_state(s,'00',n)); res['grid'][str(n)]={}
        for al in alphas:
            rec={}
            for nm,v in (('a',av),('b',bv),('ab',av+bv)):
                path=rep/f'n{n}_al{str(al).replace(".","p")}_{nm}.json'
                if path.exists(): met=C.read_json(path)
                else:
                    met=C.fast_metrics(rt,C.from_vec(x+al*v),rows,batch=16); met={k:met[k] for k in KEEP}; C.write_json(path,met)
                rec[nm]={k:met[k] for k in KEEP}
            res['grid'][str(n)][str(al)]=rec
            log(f"n={n} al={al}: single_a fT={rec['a']['f_T']:.3f}/fO={rec['a']['f_O']:.3f}; single_b fT={rec['b']['f_T']:.3f}/fO={rec['b']['f_O']:.3f}; joint fT={rec['ab']['f_T']:.3f}/fO={rec['ab']['f_O']:.3f}/fN={rec['ab']['f_N']:.3f}")
    C.write_json(rep/'result.json',res); log('done')
if __name__=='__main__': main()
