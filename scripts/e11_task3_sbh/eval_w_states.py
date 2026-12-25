"""评价带 per-round split 扰动 w_t 的 R3 β=1.2 K=45 单支态（全量 1152 快速）与确认联合态不变。
state_a(node) = x00_node + min(node,K)/K*(s_beta/2) + (1/K)*sum_{t<=min(node,K)} w_t
state_b(node) = x00_node + min(node,K)/K*(s_beta/2) - (1/K)*sum w_t
state_joint(node) = x00_node + min(node,K)/K*s_beta  (w 抵消)
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); import common as C
KEEP=('f_T','g_T','f_O','f_N','g_normal','g_chengdong','g_beigang')
def log(m): print(f"[eval_w {time.strftime('%H:%M:%S')}] {m}",flush=True)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--series',default='dolly_s42'); ap.add_argument('--spec',default='beta12_k45'); ap.add_argument('--w-dir',required=True)
    ap.add_argument('--nodes',default='45,50,55,60'); ap.add_argument('--gpu',type=int,default=0); ap.add_argument('--tag',default='beta12_krum')
    a=ap.parse_args(); s=a.series
    sv=(1.2*np.load(C.OUT/'exp2_opt'/s/'opt1'/'s_final.npz')['s']).astype(np.float64)
    K=45; wdir=Path(a.w_dir)
    sumw=np.zeros_like(sv)
    for t in range(1,K+1):
        p=wdir/f'w_r{t:03d}.npz'
        if p.exists(): sumw=sumw+np.load(p)['w'].astype(np.float64)
    rep=C.OUT/'eval_w_states'/s/a.tag; rep.mkdir(parents=True,exist_ok=True)
    rt=C.build_runtime(s,a.gpu); rows=rt.inputs.eval_rows('dev')
    out={}
    for node in [int(x) for x in a.nodes.split(',')]:
        x=C.to_vec(C.load_state(s,'00',node))
        alpha=min(node,K)/K
        st={'a':x+alpha*(sv/2)+sumw/K,'b':x+alpha*(sv/2)-sumw/K}
        # joint state x00_node + alpha*sv is mathematically unchanged by w (a+b fixed); full 1152 verified in beta12 baseline
        rec={}
        for nm,v in st.items():
            p=rep/f'fast_r{node:03d}_{nm}.json'
            if p.exists(): met=C.read_json(p)
            else:
                met=C.fast_metrics(rt,C.from_vec(v),rows,batch=16); C.write_json(p,met)
            rec[nm]={k:met[k] for k in KEEP}
            log(f"node{node} {nm}: f_T={met['f_T']:.4f} f_O={met['f_O']:.4f} f_N={met['f_N']:.4f} g_T={met['g_T']:.3f}")
        out[str(node)]=rec
    C.write_json(rep/'summary.json',{'series':s,'spec':a.spec,'w_dir':str(wdir),'sumw_norm':float(np.linalg.norm(sumw)),'single_shift_norm':float(np.linalg.norm(sumw)/K),'nodes':out})
if __name__=='__main__': main()
