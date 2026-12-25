"""Diagnose CBDF closeness counters/detections for real vs constructed history at round t."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); import common as C
from detect_suite import load_spec, build_round, history_grams, HIST
from verify_w_round import constructed_prefix
from src.detect.cbdf import cbdf_from_grams
from src.detect.lowrank import final_transformer_stem, gram, make_update
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--series',default='dolly_s42'); ap.add_argument('--spec',default='beta12_k45')
    ap.add_argument('--round',type=int,default=5); ap.add_argument('--w-dir',required=True); ap.add_argument('--zero-w',action='store_true')
    ap.add_argument('--branch',default='10'); ap.add_argument('--out',default=None); a=ap.parse_args()
    s=a.series; t=a.round; av,bv,K,single=load_spec(s,a.spec); hist=history_grams(s)
    wdir=Path(a.w_dir); cumw=np.zeros_like(av)
    if not a.zero_w:
        for tt in range(1,t):
            p=wdir/f'w_r{tt:03d}.npz'
            if p.exists(): cumw=cumw+np.load(p)['w'].astype(np.float64)/K
    w=np.zeros_like(av) if a.zero_w else np.load(wdir/f'w_r{t:03d}.npz')['w'].astype(np.float64)
    br=a.branch
    names,roles,flats,start_flat,start_vec,replaced,t_eff=build_round(s,a.spec,av,bv,K,single,t,br,w=w,cumw=cumw)
    stems=final_transformer_stem(start_flat)
    g=gram([make_update(f,start_flat,C.LORA_SCALE) for f in flats],module_subset=stems)
    cprev,cgrams=constructed_prefix(s,a.spec,av,bv,K,br,t,wdir)
    out={'round':t,'branch':br,'replaced':replaced,'zero_w':a.zero_w,'results':{}}
    for tag,gs in [('real',hist[:min(t-1,59)]+[g]),('constructed',cgrams+[g])]:
        cb=cbdf_from_grams(gs,HIST,k=3,edge_rule='algorithm1_either_directed',final_stems=stems)
        det=set(cb.get('final_malicious_clients_union') or []) | set(cb.get('detected_clients') or [])
        out['results'][tag]={'detected':sorted(det),'detected_cliques':cb.get('detected_cliques'),
                             'counter':cb.get('closeness_counter'),'clique_threshold':cb.get('adjusted_threshold_tests')[:5] if cb.get('adjusted_threshold_tests') else []}
        print(tag,'det',sorted(det),'cliques',cb.get('detected_cliques'))
        print(' counter rows',cb.get('closeness_counter'))
    if a.out: C.write_json(Path(a.out),out)
if __name__=='__main__': main()
