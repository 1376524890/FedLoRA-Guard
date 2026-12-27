"""带真实构造历史的检测复核（Norm/Cosine/FoolsGold）：沿 R3 β/K 构造回放，FoolsGold 累积历史来自构造轨迹
（而非仅真实 traj_00），在冻结节点上评价 A/B 是否被标。支持 per-round split 扰动 w_t。
用法：python detect_trajectory_history.py --series dolly_s42 --spec beta12_k45 --w-dir ... --nodes 1,2,5,10,15,20,25,30,35,40,45
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0,str(Path(__file__).resolve().parent)); import common as C
from src.e11.task2_protocol.detection import detection_row

def log(m): print(f"[traj_det {time.strftime('%H:%M:%S')}] {m}",flush=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--series',default='dolly_s42'); ap.add_argument('--spec',default='beta12_k45')
    ap.add_argument('--w-dir',default=None); ap.add_argument('--nodes',default='1,2,5,10,15,20,25,30,35,40,45'); ap.add_argument('--out',default=None)
    a=ap.parse_args(); s=a.series
    if a.spec=='beta12_k45':
        sv=(1.2*np.load(C.OUT/'exp2_opt'/s/'opt1'/'s_final.npz')['s']).astype(np.float64); K=45; av=sv/2; bv=sv/2
    elif a.spec=='k45_r2':
        sv=np.load(C.OUT/'exp2_opt'/s/'opt1'/'s_final.npz')['s'].astype(np.float64); K=45; av=sv/2; bv=sv/2
    elif a.spec=='beta10_k45':
        sv=np.load(C.OUT/'exp2_opt'/s/'scaled'/'s_beta1.0.npz')['s'].astype(np.float64); K=45; av=sv/2; bv=sv/2
    elif a.spec=='beta122_k45':
        sv=np.load(C.OUT/'exp2_opt'/s/'scaled'/'s_beta1.22.npz')['s'].astype(np.float64); K=45; av=sv/2; bv=sv/2
    else:
        z=np.load('/home/marktom/FedLoRA-Guard/math_feasibility_audit/outputs/stage4/'+s+'/solution_p_fg_pad_M_star.npz'); av=z['a'].astype(np.float64); bv=z['b'].astype(np.float64); K=60; sv=av+bv
    nodes=[int(x) for x in a.nodes.split(',')]; maxn=max(nodes)
    thr=C.read_json(C.ART/'detection_thresholds.json')['thresholds']; wdir=Path(a.w_dir) if a.w_dir else None
    # branch states cumw tracking and fg accumulated deltas (numpy fold)
    acc={'10':None,'01':None,'11':None}; cumw={'10':np.zeros_like(sv),'01':np.zeros_like(sv)}
    prev=[C.to_vec(C.load_state(s,'00',t)) for t in range(maxn)]  # x00_0..x00_{maxn-1}
    res={}
    names_map={'10':['A','N1','N2','N3','N4','N5','N6','N7','N8','N9'],
               '01':['N0','B','N2','N3','N4','N5','N6','N7','N8','N9'],
               '11':['A','B','N2','N3','N4','N5','N6','N7','N8','N9']}
    for t in range(1,maxn+1):
        xprev=C.to_vec(C.load_state(s,'00',t-1)); ud=C.traj_dir(s,'00')/f'round_{t:03d}'/'uploads'
        d=np.stack([C.to_vec(C.load_flat(ud/f'N{i}.safetensors'))-xprev for i in range(10)])
        e=10.0/K if t<=K else 0.0
        w=None
        if wdir is not None and (wdir/f'w_r{t:03d}.npz').exists(): w=np.load(wdir/f'w_r{t:03d}.npz')['w'].astype(np.float64)
        if t<=K:
            eA=e*(av + (w if w is not None else 0)); eB=e*(bv - (w if w is not None else 0))
        else:
            eA=np.zeros_like(av); eB=np.zeros_like(bv)
        alpha_prev=min(t-1,K)/K
        # start state of round t includes shifts from w_1..w_{t-1} only
        starts={'10':xprev+alpha_prev*av+cumw['10'],'01':xprev+alpha_prev*bv+cumw['01'],'11':xprev+alpha_prev*(av+bv)}
        if t<=K and w is not None:
            cumw['10']=cumw['10']+w/K; cumw['01']=cumw['01']-w/K
        # deltas relative start per branch (order: slots as names_map; internally base d order replaced)
        Ds={}
        for br in ('10','01','11'):
            D=d.copy()
            if br in ('10','11'): D[0]=d[0]+eA
            if br in ('01','11'): D[1]=d[1]+eB
            Ds[br]=D
            acc[br]=D if acc[br] is None else acc[br]+D
        if t in nodes:
            res[str(t)]={}
            for br in ('10','01','11'):
                names=names_map[br]; roles=['N']*10
                for i,n in enumerate(names):
                    if n=='A': roles[i]='A'
                    if n=='B': roles[i]='B'
                start_flat=C.from_vec(starts[br])
                flats=[C.from_vec(starts[br]+Ds[br][i]) for i in range(10)]
                hist_list=[] if t==1 else [torch.from_numpy(acc[br]-Ds[br])] # sum previous constructed rounds
                row,_=detection_row(names,roles,flats,start_flat,round_index=t,scaling=C.LORA_SCALE,crosscheck=None,fg_history=hist_list)
                rec={'Norm':row['Norm'],'Cosine':row['Cosine'],'FoolsGold':row['FoolsGold'],
                     'foolsgold_degenerate':bool(row['foolsgold_degenerate']),
                     'foolsgold_history_rounds':row['foolsgold_history_rounds'],
                     'constructed_history_rounds':t-1,
                     'flags':{m:{n:bool(row[m][n]>thr[m]) for n in names} for m in ('Norm','Cosine','FoolsGold')}}
                res[str(t)][br]=rec
                log(f"t={t} br{br}: crafted flags "+str({m:{n:rec['flags'][m][n] for n in names if n in ('A','B')} for m in ('Norm','Cosine','FoolsGold')})+' FG hist rounds '+str(rec['foolsgold_history_rounds'])+(' FG_DEGENERATE_INVALID' if rec['foolsgold_degenerate'] else ''))
    out=Path(a.out) if a.out else C.OUT/'detect_trajectory_history'/s/f'{a.spec}.json'
    C.write_json(out,{'series':s,'spec':a.spec,'w_dir':str(wdir) if wdir else None,'thresholds':thr,'nodes':res})
    log('saved '+str(out))
if __name__=='__main__': main()
