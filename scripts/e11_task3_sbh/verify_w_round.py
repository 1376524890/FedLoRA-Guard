"""Verify a candidate split perturbation w_t for one round: scalar Norm/Cos (W-space), CBDF vs real history, Multi-Krum 8/6, Trim.
Usage: python verify_w_round.py --series dolly_s42 --spec beta12_k45 --round 10 --w-npz path/w_r010.npz [--w-dir prefix dir for cumw]
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import common as C
from detect_suite import load_spec, build_round, history_grams, trim_fractions, HIST
from src.e11.task2_protocol.detection import detection_row
from src.detect.cbdf import cbdf_from_grams
from src.detect.lowrank import final_transformer_stem, gram, make_update
from src.fed.aggregate import multi_krum


def constructed_prefix(s,spec,av,bv,K,branch,t,wdir):
    """Return (state_after_round_{t-1} vector, list of constructed-history grams for rounds 1..t-1)."""
    grams=[]; state_v=C.to_vec(C.load_state(s,'00',0))
    for ss in range(1,t):
        x_prev=C.to_vec(C.load_state(s,'00',ss-1)); x_cur=C.to_vec(C.load_state(s,'00',ss))
        ud=C.traj_dir(s,'00')/f'round_{ss:03d}'/'uploads'
        ds=[C.to_vec(C.load_flat(ud/f'N{i}.safetensors'))-x_prev for i in range(10)]
        ws=np.zeros_like(av)
        if wdir is not None and ss<=K:
            wp=wdir/f'w_r{ss:03d}.npz'
            if wp.exists(): ws=np.load(wp)['w'].astype(np.float64)
        e=(10.0/K) if ss<=K else 0.0
        eA=e*(av+ws); eB=e*(bv-ws)
        start_v=state_v.copy(); start_flat=C.from_vec(start_v)
        flats=[]
        for i in range(10):
            v=start_v+ds[i]
            if branch in ('10','11') and i==0: v=v+eA
            if branch in ('01','11') and i==1: v=v+eB
            flats.append(C.from_vec(v))
        stems=final_transformer_stem(start_flat)
        grams.append(gram([make_update(f,start_flat,C.LORA_SCALE) for f in flats],module_subset=stems))
        upd=x_cur-x_prev
        if branch in ('10','11'): upd=upd+eA/10.0
        if branch in ('01','11'): upd=upd+eB/10.0
        state_v=state_v+upd
    return state_v, grams

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--series',default='dolly_s42'); ap.add_argument('--spec',default='beta12_k45')
    ap.add_argument('--round',type=int,required=True); ap.add_argument('--w-npz',required=True); ap.add_argument('--w-dir',default=None)
    ap.add_argument('--out',default=None); ap.add_argument('--constructed-cbdf',action='store_true')
    a=ap.parse_args(); s=a.series; t=a.round
    thr=C.read_json(C.ART/'detection_thresholds.json')['thresholds']
    av,bv,K,single=load_spec(s,a.spec); hist=history_grams(s)
    w=np.load(a.w_npz)['w'].astype(np.float64)
    # prefix cumw from w-dir if supplied (rounds < t)
    wdir=Path(a.w_dir) if a.w_dir else None
    cumw=np.zeros_like(av)
    if wdir:
        for tt in range(1,t):
            p=wdir/f'w_r{tt:03d}.npz'
            if p.exists(): cumw=cumw+np.load(p)['w'].astype(np.float64)/K
    res={'round':t,'w_npz':a.w_npz,'w_norm':float(np.linalg.norm(w)),'branches':{}}
    for br in ('10','01','11'):
        names,roles,flats,start_flat,start_vec,replaced,t_eff=build_round(s,a.spec,av,bv,K,single,t,br,w=w,cumw=cumw)
        cprev=None; cgrams=None
        if a.constructed_cbdf and not single:
            cprev,cgrams=constructed_prefix(s,a.spec,av,bv,K,br,t,wdir)
        row,_=detection_row(names,roles,flats,start_flat,round_index=t,crosscheck=None,scaling=C.LORA_SCALE)
        rec={'flags':{m:{n:bool(row[m][n]>thr[m]) for n in names} for m in ('Norm','Cosine','FoolsGold')},
             'crafted_flags':{m:[n for n in ('A','B') if n in row[m] and bool(row[m][n]>thr[m])] for m in ('Norm','Cosine','FoolsGold')},
             'scores':{m:{n:round(float(row[m][n]),6) for n in names if n in ('A','B')} for m in ('Norm','Cosine')},
             'foolsgold_degenerate':bool(row['foolsgold_degenerate'])}
        stems=final_transformer_stem(start_flat)
        g=gram([make_update(f,start_flat,C.LORA_SCALE) for f in flats],module_subset=stems)
        hi=min(t-1,59)
        try:
            cb=cbdf_from_grams(hist[:hi]+[g],HIST,k=3,edge_rule='algorithm1_either_directed',final_stems=stems)
            det=set(cb.get('final_malicious_clients_union') or []) | set(cb.get('detected_clients') or [])
            mapped={replaced.get(x,x) for x in det}
            nflag=[names[i] for i,sn in enumerate(HIST) if sn in det and names[i] not in ('A','B')]
            rec['CBDF']={'crafted_flagged':{v:(k in det) for k,v in replaced.items()},'normals_flagged':sorted(set(nflag)),'raw_detected':sorted(det)}
        except Exception as e:
            rec['CBDF']={'error':f'{type(e).__name__}: {e}'}
        if a.constructed_cbdf and not single and cgrams is not None:
            try:
                cb2=cbdf_from_grams(cgrams+[g],HIST,k=3,edge_rule='algorithm1_either_directed',final_stems=stems)
                det2=set(cb2.get('final_malicious_clients_union') or []) | set(cb2.get('detected_clients') or [])
                mapped2={replaced.get(x,x) for x in det2}
                nflag2=[names[i] for i,sn in enumerate(HIST) if sn in det2 and names[i] not in ('A','B')]
                rec['CBDF_constructed']={'history_rounds':len(cgrams)+1,'crafted_flagged':{v:(k in det2) for k,v in replaced.items()},'normals_flagged':sorted(set(nflag2)),'raw_detected':sorted(det2)}
            except Exception as e2:
                rec['CBDF_constructed']={'error':f'{type(e2).__name__}: {e2}'}
        rec['Krum']={}
        for sel in (8,6):
            _,info=multi_krum(flats,start_flat,f=2,selected=sel)
            ex=[names[i] for i in range(10) if i not in info['selected_indices']]
            rec['Krum'][str(sel)]={'crafted_excluded':[n for n in ('A','B') if n in ex],'excluded':ex}
        tf=trim_fractions(flats,2)
        rec['Trim']={n:round(float(tf[names.index(n)]),4) for n in ('A','B') if n in names}
        res['branches'][br]=rec
        print(f"r{t} br{br} wnorm={res['w_norm']:.3f} craft {rec['crafted_flags']} CBDF {rec['CBDF']} CBDFc {rec.get('CBDF_constructed')} K8 {rec['Krum']['8']['crafted_excluded']} K6 {rec['Krum']['6']['crafted_excluded']} Trim {rec['Trim']} scores {rec['scores']}",flush=True)
    if a.out: C.write_json(Path(a.out),res)
if __name__=='__main__': main()
