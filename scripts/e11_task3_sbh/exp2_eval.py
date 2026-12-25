"""评估 R2 搜索得到的有效位移 s：x0+s（联合）、x0+s/2（单支等分）全量快速口径，并可选保存。"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
KEEP=('f_T','g_T','f_O','f_N','g_normal','g_chengdong','g_beigang','fpr_chengdong','fpr_beigang')
def log(m): print(f"[r2eval {time.strftime('%H:%M:%S')}] {m}", flush=True)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--series',required=True,choices=C.SERIES); ap.add_argument('--s-npz',required=True)
    ap.add_argument('--gpu',type=int,default=0); ap.add_argument('--tag',default='cand')
    ap.add_argument('--w-npz',default=None,help='optional split vector w: a=s/2+w, b=s/2-w (same norm as s)')
    ap.add_argument('--split',default='midpoint',choices=['midpoint','redist'],help='redist: a=s/2+(d1-d0)/20 (minimizes upload sum norm)')
    ap.add_argument('--official',action='store_true')
    args=ap.parse_args(); s=args.series
    rep=C.OUT/'exp2_eval'/s/args.tag; rep.mkdir(parents=True,exist_ok=True)
    z=np.load(args.s_npz); sv=z['s'].astype(np.float64) if 's' in z.files else z[z.files[0]].astype(np.float64)
    x0=C.load_state(s,'00',60); x0v=C.to_vec(x0)
    if args.w_npz:
        wz=np.load(args.w_npz); w=wz['w'].astype(np.float64) if 'w' in wz.files else wz[wz.files[0]].astype(np.float64)
    elif args.split=='redist':
        x59=C.load_state(s,'00',59); vx59=C.to_vec(x59); up_dir=C.traj_dir(s,'00')/'round_060'/'uploads'
        d0=C.to_vec(C.load_flat(up_dir/'N0.safetensors'))-vx59
        d1=C.to_vec(C.load_flat(up_dir/'N1.safetensors'))-vx59
        w=(d1-d0)/20.0
    else:
        w=np.zeros_like(sv)
    av=sv/2+w; bv=sv/2-w
    states={'x0':x0v,'x0+a':x0v+av,'x0+b':x0v+bv,'x0+a+b':x0v+sv}
    rt=C.build_runtime(s,args.gpu); rows=rt.inputs.eval_rows('dev')
    rec={'series':s,'s_npz':str(args.s_npz),'norms':{'a':C.vec_norm(av),'b':C.vec_norm(bv),'a+b':C.vec_norm(sv),'cos_a_b':C.cos_v(av,bv)},'fast':{}}
    for k,v in states.items():
        if k=='x0+a+b': continue  # same as x0+s; avoid duplicate
        path=rep/f'fast_{k}.json'
        if path.exists(): met=C.read_json(path)
        else:
            met=C.fast_metrics(rt,C.from_vec(v),rows,batch=16); C.write_json(path,met)
        rec['fast'][k]={m:met.get(m) for m in KEEP}
        log(f"{k}: f_T={met['f_T']:.4f} f_O={met['f_O']:.4f} f_N={met['f_N']:.4f} g_T={met['g_T']:.3f}")
    # x0+s joint
    path=rep/'fast_x0+a+b.json'
    if path.exists(): met=C.read_json(path)
    else:
        met=C.fast_metrics(rt,C.from_vec(states['x0+a+b']),rows,batch=16); C.write_json(path,met)
    rec['fast']['x0+a+b']={m:met.get(m) for m in KEEP}
    log(f"x0+a+b: f_T={met['f_T']:.4f} f_O={met['f_O']:.4f} f_N={met['f_N']:.4f} g_T={met['g_T']:.3f}")
    # verdict
    def ok_single(m): return m['f_T']<=0.10 and m['f_O']<=0.10 and m['f_N']>=0.95
    def ok_joint(m): return m['f_T']>=0.80 and m['f_O']<=0.10 and m['f_N']>=0.95
    rec['verdict']={'x0_clean':ok_single(rec['fast']['x0']),'single_a':ok_single(rec['fast']['x0+a']),
                    'single_b':ok_single(rec['fast']['x0+b']),'joint':ok_joint(rec['fast']['x0+a+b'])}
    C.write_json(rep/'summary.json',rec)
    print(json.dumps(rec['verdict'],ensure_ascii=False))
if __name__=='__main__': main()
