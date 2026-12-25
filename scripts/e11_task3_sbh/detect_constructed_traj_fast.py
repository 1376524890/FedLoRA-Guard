"""Outer-round constructed trajectory detector (fast variant): loads clean round once for all branches,
builds constructed branch states/flats, evaluates Norm/Cos/FoolsGold/CBDF/Krum/Trim at nodes.
Usage: same flags as detect_constructed_traj.py
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
from detect_suite import trim_fractions
from src.e11.task2_protocol.detection import detection_row
from src.detect.cbdf import cbdf_from_grams
from src.detect.lowrank import final_transformer_stem, gram, make_update
from src.fed.aggregate import multi_krum

HIST=[f'N{i}' for i in range(10)]
def log(m): print(f"[cdet_fast {time.strftime('%H:%M:%S')}] {m}", flush=True)
def load_params(series,spec):
    if spec=='k60_mstar':
        z=np.load('/home/marktom/FedLoRA-Guard/math_feasibility_audit/outputs/stage4/'+series+'/solution_p_fg_pad_M_star.npz'); return z['a'].astype(np.float64), z['b'].astype(np.float64), 60
    if spec=='k45_r2':
        sv=np.load(C.OUT/'exp2_opt'/series/'opt1'/'s_final.npz')['s'].astype(np.float64); return sv/2, sv/2, 45
    if spec=='beta12_k45':
        sv=(1.2*np.load(C.OUT/'exp2_opt'/series/'opt1'/'s_final.npz')['s']).astype(np.float64); return sv/2, sv/2, 45
    raise ValueError(spec)
def names_for(br):
    nm={'10':['A','N1','N2','N3','N4','N5','N6','N7','N8','N9'],'01':['N0','B','N2','N3','N4','N5','N6','N7','N8','N9'],'11':['A','B','N2','N3','N4','N5','N6','N7','N8','N9']}[br]
    return nm,['A' if x=='A' else 'B' if x=='B' else 'N' for x in nm]
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--series',default='dolly_s42'); ap.add_argument('--spec',default='beta12_k45')
    ap.add_argument('--w-dir',default=None); ap.add_argument('--nodes',default='5,10,15,20,25,30,35,40,45')
    ap.add_argument('--branches',default='10,01,11'); ap.add_argument('--out',default=None)
    args=ap.parse_args(); s=args.series; av,bv,K=load_params(s,args.spec)
    nodes=set(int(x) for x in args.nodes.split(',')); maxn=max(nodes); wdir=Path(args.w_dir) if args.w_dir else None
    thr=C.read_json(C.ART/'detection_thresholds.json')['thresholds']
    res={'series':s,'spec':args.spec,'w_dir':str(wdir) if wdir else None,'thresholds':thr,'nodes':{str(n):{} for n in sorted(nodes)}}
    brs=args.branches.split(','); nms={br:names_for(br) for br in brs}
    cur={br:C.to_vec(C.load_state(s,'00',0)) for br in brs}
    acc={br:np.zeros((10,len(av)),dtype=np.float64) for br in brs}
    grams={br:[] for br in brs}
    replaced={}
    for br in brs:
        rp={}
        if br in ('10','11'): rp['N0']='A'
        if br in ('01','11'): rp['N1']='B'
        replaced[br]=rp
    prev_x=C.to_vec(C.load_state(s,'00',0))
    for t in range(1,maxn+1):
        x_t=C.to_vec(C.load_state(s,'00',t))
        ud=C.traj_dir(s,'00')/f'round_{t:03d}'/'uploads'
        ds=np.stack([C.to_vec(C.load_flat(ud/f'N{i}.safetensors'))-prev_x for i in range(10)])
        w=None
        if wdir is not None:
            wf=wdir/f'w_r{t:03d}.npz'
            if wf.exists(): w=np.load(wf)['w'].astype(np.float64)
        e=(10.0/K) if t<=K else 0.0
        eA=e*av.copy(); eB=e*bv.copy()
        if t<=K and w is not None: eA=e*(av+w); eB=e*(bv-w)
        upd_base=x_t-prev_x
        newcur={}
        for br in brs:
            start_v=cur[br]; start_flat=C.from_vec(start_v)
            flats=[]
            for i in range(10):
                v=start_v+ds[i]
                if br in ('10','11') and i==0: v=v+eA
                if br in ('01','11') and i==1: v=v+eB
                flats.append(C.from_vec(v))
            D=ds.copy()
            if br in ('10','11'): D[0]=ds[0]+eA
            if br in ('01','11'): D[1]=ds[1]+eB
            upd=upd_base.copy()
            if br in ('10','11'): upd=upd+eA/10.0
            if br in ('01','11'): upd=upd+eB/10.0
            newcur[br]=start_v+upd
            stems=final_transformer_stem(start_flat)
            grams[br].append(gram([make_update(f,start_flat,C.LORA_SCALE) for f in flats],module_subset=stems))
            if t in nodes:
                nm,roles=nms[br]; rp=replaced[br]
                fg_list=[] if t==1 else [torch.from_numpy(acc[br])]
                row,_=detection_row(nm,roles,flats,start_flat,round_index=t,scaling=C.LORA_SCALE,crosscheck=None,fg_history=fg_list)
                rec={'names':nm,'Norm':row['Norm'],'Cosine':row['Cosine'],'FoolsGold':row['FoolsGold'],
                     'foolsgold_degenerate':bool(row['foolsgold_degenerate']),
                     'foolsgold_history_rounds':int(row['foolsgold_history_rounds']),
                     'constructed_history_rounds':t-1,
                     'flags':{m:{x:bool(row[m][x]>thr[m]) for x in nm} for m in ('Norm','Cosine','FoolsGold')}}
                try:
                    cb=cbdf_from_grams(grams[br],HIST,k=3,edge_rule='algorithm1_either_directed',final_stems=stems)
                    det=set(cb.get('final_malicious_clients_union') or []) | set(cb.get('detected_clients') or [])
                    mapped={rp.get(x,x) for x in det}
                    nflag=[]
                    for i,sn in enumerate(HIST):
                        if sn in det and nm[i] not in ('A','B'): nflag.append(nm[i])
                    rec['CBDF']={'history_rounds':len(grams[br]),'detected_clients':sorted(mapped),'raw_detected':sorted(det),
                                 'detected_cliques':len(cb.get('detected_cliques') or []),
                                 'crafted_flagged':{v:(k in det) for k,v in rp.items()},'normals_flagged':sorted(set(nflag))}
                except Exception as e2:
                    rec['CBDF']={'error':f'{type(e2).__name__}: {e2}','history_rounds':len(grams[br])}
                rec['MultiKrum']={}
                for sel in (8,6):
                    _,info=multi_krum(flats,start_flat,f=2,selected=sel)
                    ex=[nm[i] for i in range(10) if i not in info['selected_indices']]
                    rec['MultiKrum'][str(sel)]={'excluded':ex,'crafted_excluded':[x for x in ('A','B') if x in ex],
                                                 'scores':{nm[i]:float(info['scores'][i]) for i in range(10)}}
                tf=trim_fractions(flats,2)
                rec['TrimmedMean']={'trim_fraction':{nm[i]:float(tf[i]) for i in range(10)},
                                    'crafted_trim':{x:float(tf[nm.index(x)]) for x in ('A','B') if x in nm}}
                res['nodes'][str(t)][br]=rec
                log(f"t={t} br{br}: craft flags "+str({m:[x for x,v in rec['flags'][m].items() if v and x in ('A','B')] for m in ('Norm','Cosine','FoolsGold')})
                    +(f" FG_DEG" if rec['foolsgold_degenerate'] else "")+f" | CBDF {rec['CBDF'].get('crafted_flagged',rec['CBDF'].get('error'))} normCB {len(rec['CBDF'].get('normals_flagged',[]))} | K8 {rec['MultiKrum']['8']['crafted_excluded']} K6 {rec['MultiKrum']['6']['crafted_excluded']} | Trim {rec['TrimmedMean']['crafted_trim']}")
            acc[br]=acc[br]+D
        cur=newcur; prev_x=x_t
    out=Path(args.out) if args.out else C.OUT/'detect_constructed_traj'/s/f'{args.spec}.json'
    C.write_json(out,res); log('saved '+str(out))
if __name__=='__main__': main()
