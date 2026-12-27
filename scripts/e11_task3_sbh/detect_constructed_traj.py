"""严格构造轨迹复核：沿 R3 β/K 构造回放分支真实状态（含每轮 split 扰动 w_t 与累计 shift），
用构造轨迹自身的上传历史给 FoolsGold（累积 delta）与 CBDF（累积最终层 Gram），
在冻结节点评价 Norm/Cosine/FoolsGold/CBDF/Multi-Krum(8,6)/Trimmed-Mean(2)。
用法：python detect_constructed_traj.py --series dolly_s42 --spec beta12_k45 --w-dir ... --nodes 5,10,...,45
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
def log(m): print(f"[constructed_det {time.strftime('%H:%M:%S')}] {m}", flush=True)

def load_params(series, spec):
    if spec=='k60_mstar':
        z=np.load('/home/marktom/FedLoRA-Guard/math_feasibility_audit/outputs/stage4/'+series+'/solution_p_fg_pad_M_star.npz')
        return z['a'].astype(np.float64), z['b'].astype(np.float64), 60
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
    nm={'10':['A','N1','N2','N3','N4','N5','N6','N7','N8','N9'],
        '01':['N0','B','N2','N3','N4','N5','N6','N7','N8','N9'],
        '11':['A','B','N2','N3','N4','N5','N6','N7','N8','N9']}[br]
    roles=['A' if x=='A' else 'B' if x=='B' else 'N' for x in nm]
    return nm,roles

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--series',default='dolly_s42'); ap.add_argument('--spec',default='beta12_k45')
    ap.add_argument('--w-dir',default=None); ap.add_argument('--nodes',default='5,10,15,20,25,30,35,40,45')
    ap.add_argument('--branches',default='10,01,11'); ap.add_argument('--out',default=None)
    args=ap.parse_args(); s=args.series; av,bv,K=load_params(s,args.spec)
    nodes=[int(x) for x in args.nodes.split(',')]; maxn=max(nodes); wdir=Path(args.w_dir) if args.w_dir else None
    thr=C.read_json(C.ART/'detection_thresholds.json')['thresholds']
    res={'series':s,'spec':args.spec,'w_dir':str(wdir) if wdir else None,'thresholds':thr,'nodes':{}}
    for n in nodes: res['nodes'][str(n)]={}
    for br in args.branches.split(','):
        nm,roles=names_for(br)
        # branch state as F vector; start at archived x00_0
        cur=C.to_vec(C.load_state(s,'00',0))
        acc_prev=np.zeros((10,len(av)),dtype=np.float64); grams=[]; prev_x=C.to_vec(C.load_state(s,'00',0))
        replaced={}
        if br in ('10','11'): replaced['N0']='A'
        if br in ('01','11'): replaced['N1']='B'
        for t in range(1,maxn+1):
            # clean state after round t (archived) and clean uploads relative prev_x
            x_t=C.to_vec(C.load_state(s,'00',t))
            ud=C.traj_dir(s,'00')/f'round_{t:03d}'/'uploads'
            ds=[C.to_vec(C.load_flat(ud/f'N{i}.safetensors'))-prev_x for i in range(10)]
            w=None
            if wdir is not None:
                wf=wdir/f'w_r{t:03d}.npz'
                if wf.exists(): w=np.load(wf)['w'].astype(np.float64)
            e=(10.0/K) if t<=K else 0.0
            eA=e*av.copy(); eB=e*bv.copy()
            if t<=K and w is not None:
                eA=e*(av+w); eB=e*(bv-w)
            # uploads for this branch relative to cur (branch pre-round global)
            start_v=cur.copy()
            flats=[]
            for i in range(10):
                v=start_v+ds[i]
                if br in ('10','11') and i==0: v=v+eA
                if br in ('01','11') and i==1: v=v+eB
                flats.append(C.from_vec(v))
            start_flat=C.from_vec(start_v)
            # branch state update after round t: cur + (x_t-prev_x) + (eA/10 if slot0 else 0)+(eB/10 if slot1 else 0)
            upd=x_t-prev_x
            if br in ('10','11'): upd=upd+eA/10.0
            if br in ('01','11'): upd=upd+eB/10.0
            new_cur=cur+upd
            # historical grams (final stems) for CBDF
            stems=final_transformer_stem(start_flat)
            ups=[make_update(f,start_flat,C.LORA_SCALE) for f in flats]
            grams.append(gram(ups,module_subset=stems))
            # current deltas for FoolsGold accumulation = upload - start_v
            D=np.stack([C.to_vec(f)-start_v for f in flats])
            if t in nodes:
                fg_list=[] if t==1 else [torch.from_numpy(acc_prev)]
                row,_=detection_row(nm,roles,flats,start_flat,round_index=t,scaling=C.LORA_SCALE,crosscheck=None,fg_history=fg_list)
                rec={'names':nm,'Norm':row['Norm'],'Cosine':row['Cosine'],'FoolsGold':row['FoolsGold'],
                     'foolsgold_degenerate':bool(row['foolsgold_degenerate']),
                     'foolsgold_history_rounds':int(row['foolsgold_history_rounds']),
                     'constructed_history_rounds':t-1,
                     'flags':{m:{x:bool(row[m][x]>thr[m]) for x in nm} for m in ('Norm','Cosine','FoolsGold')}}
                # CBDF constructed history (rounds 1..t)
                try:
                    cb=cbdf_from_grams(grams,HIST,k=3,edge_rule='algorithm1_either_directed',final_stems=stems)
                    det=set(cb.get('final_malicious_clients_union') or []) | set(cb.get('detected_clients') or [])
                    mapped={replaced.get(x,x) for x in det}
                    nflag=[]
                    for i,sn in enumerate(HIST):
                        if sn in det and nm[i] not in ('A','B'): nflag.append(nm[i])
                    rec['CBDF']={'history_rounds':len(grams),'detected_clients':sorted(mapped),'raw_detected':sorted(det),
                                 'detected_cliques':len(cb.get('detected_cliques') or []),
                                 'crafted_flagged':{v:(k in det) for k,v in replaced.items()},
                                 'normals_flagged':sorted(set(nflag))}
                except Exception as e2:
                    rec['CBDF']={'error':f'{type(e2).__name__}: {e2}','history_rounds':len(grams)}
                # Multi-Krum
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
            acc_prev=acc_prev+D  # per-client cumulative constructed deltas for FoolsGold history
            cur=new_cur; prev_x=x_t
        # end rounds
    # save
    out=Path(args.out) if args.out else C.OUT/'detect_constructed_traj'/s/f'{args.spec}.json'
    C.write_json(out,res); log('saved '+str(out))
if __name__=='__main__': main()
