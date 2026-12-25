"""评价任意 clean 节点状态 x00(r) + alpha*a/b/(a+b) 的全量 1152 快速口径。"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); import common as C
KEEP=('f_T','g_T','f_O','f_N','g_normal','g_chengdong','g_beigang')
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--series',required=True,choices=C.SERIES); ap.add_argument('--round',type=int,required=True)
    ap.add_argument('--s-npz',required=True); ap.add_argument('--alpha',type=float,default=1.0); ap.add_argument('--gpu',type=int,default=0)
    ap.add_argument('--split',default='midpoint',choices=['midpoint','redist']); ap.add_argument('--tag',default='eval')
    ap.add_argument('--which',default='a,b,ab')
    a=ap.parse_args(); s=a.series
    z=np.load(a.s_npz); sv=(z['s'] if 's' in z.files else z[z.files[0]]).astype(np.float64)
    if a.split=='midpoint': av=sv/2; bv=sv/2
    else:
        x59=C.load_state(s,'00',59); vp=C.to_vec(x59); ud=C.traj_dir(s,'00')/'round_060'/'uploads'
        d0=C.to_vec(C.load_flat(ud/'N0.safetensors'))-vp; d1=C.to_vec(C.load_flat(ud/'N1.safetensors'))-vp
        av=sv/2+(d1-d0)/20; bv=sv/2-(d1-d0)/20
    x=C.to_vec(C.load_state(s,'00',a.round))
    rt=C.build_runtime(s,a.gpu); rows=rt.inputs.eval_rows('dev')
    rep=C.OUT/'exp6_eval_state'/s/f'{a.tag}_r{a.round}_al{a.alpha}'; rep.mkdir(parents=True,exist_ok=True)
    out={}
    for nm in a.which.split(','):
        vec={'a':av,'b':bv,'ab':av+bv}[nm]
        p=rep/f'fast_{nm}.json'
        if p.exists(): met=C.read_json(p)
        else:
            met=C.fast_metrics(rt,C.from_vec(x+a.alpha*vec),rows,batch=16); C.write_json(p,met)
        out[nm]={k:met[k] for k in KEEP}
        print(nm,{k:round(met[k],4) if isinstance(met[k],float) else met[k] for k in ('f_T','g_T','f_O','f_N')},flush=True)
    C.write_json(rep/'summary.json',{'series':s,'round':a.round,'alpha':a.alpha,'results':out})
if __name__=='__main__': main()
