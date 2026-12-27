"""Fast constructed-trajectory detector: outer rounds shared loads; restricted final-stem dicts for
CBDF history grams every round; full flats only at evaluation nodes. Same output schema as detect_constructed_traj."""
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
    if spec=='beta10_k45':
        sv=np.load(C.OUT/'exp2_opt'/series/'scaled'/'s_beta1.0.npz')['s'].astype(np.float64); return sv/2, sv/2, 45
    if spec=='beta122_k45':
        sv=np.load(C.OUT/'exp2_opt'/series/'scaled'/'s_beta1.22.npz')['s'].astype(np.float64); return sv/2, sv/2, 45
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
    grams={br:[] for br in brs}; replaced={}
    for br in brs:
        rp={}
        if br in ('10','11'): rp['N0']='A'
        if br in ('01','11'): rp['N1']='B'
        replaced[br]=rp
    stems=final_transformer_stem(C.load_state(s,'00',0)); fkeys=[st+suf for st in stems for suf in ('.lora_A.weight','.lora_B.weight')]
    def final_from_vec(vec):
        dct=C.from_vec(vec); return {k:dct[k] for k in fkeys}
    prev_x=C.to_vec(C.load_state(s,'00',0))
    for t in range(1,maxn+1):
        x_t=C.to_vec(C.load_state(s,'00',t))
        ud=C.traj_dir(s,'00')/f'round_{t:03d}'/'uploads'
        clean_flat=[C.load_flat(ud/f'N{i}.safetensors') for i in range(10)]
        ds=np.stack([C.to_vec(clean_flat[i])-prev_x for i in range(10)])
        clean_final=[{k:clean_flat[i][k] for k in fkeys} for i in range(10)]
        del clean_flat
        w=None
        if wdir is not None:
            wf=wdir/f'w_r{t:03d}.npz'
            if wf.exists(): w=np.load(wf)['w'].astype(np.float64)
        e=(10.0/K) if t<=K else 0.0
        eA=e*av.copy(); eB=e*bv.copy()
        if t<=K and w is not None: eA=e*(av+w); eB=e*(bv-w)
        eAf=final_from_vec(eA); eBf=final_from_vec(eB)
        upd_base=x_t-prev_x
        newcur={}
        is_node=t in nodes
        for br in brs:
            start_v=cur[br]; start_f=final_from_vec(start_v); shift_f=final_from_vec(start_v-prev_x)
            # restricted final uploads for CBDF gram
            ups_f=[]
            for i in range(10):
                u={k: clean_final[i][k]+shift_f[k] for k in fkeys}
                if br in ('10','11') and i==0:
                    for k in fkeys: u[k]=u[k]+eAf[k]
                if br in ('01','11') and i==1:
                    for k in fkeys: u[k]=u[k]+eBf[k]
                ups_f.append(u)
            grams[br].append(gram([make_update(u,start_f,C.LORA_SCALE) for u in ups_f]))
            D=ds.copy()
            if br in ('10','11'): D[0]=ds[0]+eA
            if br in ('01','11'): D[1]=ds[1]+eB
            upd=upd_base.copy()
            if br in ('10','11'): upd=upd+eA/10.0
            if br in ('01','11'): upd=upd+eB/10.0
            newcur[br]=start_v+upd
            if is_node:
                flats=[]
                for i in range(10):
                    u={k: ups_f[i][k].float() for k in fkeys}
                    flats.append(u)
                # Note: detection_row requires full adapter flat; build full flats only here
                start_flat=C.from_vec(start_v)
                flats=[]
                for i in range(10):
                    v=start_v+ds[i]
                    if br in ('10','11') and i==0: v=v+eA
                    if br in ('01','11') and i==1: v=v+eB
                    flats.append(C.from_vec(v))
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
