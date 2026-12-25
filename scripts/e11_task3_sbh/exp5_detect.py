"""次级评价：对 R3 (多轮缓升 K=60) 第 60 轮与 R2 (单轮最小范数, 中点拆分) 的构造上传做 Norm/Cosine/FoolsGold 检测。"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import common as C
from src.e11.task2_protocol.detection import detection_row
AUDIT=Path('/home/marktom/FedLoRA-Guard/math_feasibility_audit/outputs/stage4')
def run_det(series, names, roles, flats, received, tag, threshold):
    row,_=detection_row(names,roles,flats,received,round_index=60,scaling=C.LORA_SCALE,crosscheck=None)
    res={'tag':tag,'names':names,'Norm':row['Norm'],'Cosine':row['Cosine'],'FoolsGold':row['FoolsGold']}
    res['flags']={}
    for m in ('Norm','Cosine','FoolsGold'):
        res['flags'][m]={n:bool(row[m][n]>threshold[m]) for n in names}
    return res
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--series',default='dolly_s42',choices=C.SERIES); ap.add_argument('--out',default=None); ap.add_argument('--rounds',default='60'); ap.add_argument('--s-npz',default=None); ap.add_argument('--K',type=int,default=60)
    a=ap.parse_args(); s=a.series
    thr=C.read_json(C.ART/'detection_thresholds.json')['thresholds']
    if a.s_npz:
        z=np.load(a.s_npz)
        if 'a' in z.files and 'b' in z.files: ae=z['a'].astype(np.float64); be=z['b'].astype(np.float64)
        else:
            sv=z['s'].astype(np.float64); ae=sv/2; be=sv/2
    else:
        z=np.load(AUDIT/s/'solution_p_fg_pad_M_star.npz'); ae=z['a'].astype(np.float64); be=z['b'].astype(np.float64)
    r2=C.OUT/'exp2_opt'/s/'opt1'/'s_final.npz'; sv=np.load(r2)['s'].astype(np.float64) if r2.exists() else None
    out={}
    # R3 K=60 at selected rounds
    K=a.K
    for t in [int(x) for x in a.rounds.split(',')]:
        alpha=(t-1)/K; eta=10.0/K
        xprev=C.load_state(s,'00',t-1); vprev=C.to_vec(xprev)
        up_dir=C.traj_dir(s,'00')/f'round_{t:03d}'/'uploads'
        real={f'N{i}':C.load_flat(up_dir/f'N{i}.safetensors') for i in range(10)}
        d={n:C.to_vec(real[n])-vprev for n in real}
        starts={'10':vprev+alpha*ae,'01':vprev+alpha*be,'11':vprev+alpha*(ae+be)}
        for br,stvec in starts.items():
            start=C.from_vec(stvec)
            names=[]; flats=[]; roles=[]
            for i,n in enumerate([f'N{i}' for i in range(10)]):
                names.append(n); roles.append('N')
                v=stvec+d[n]
                if br in ('10','11') and i==0:
                    v=v+eta*ae; names[-1]='A'; roles[-1]='A'
                elif br in ('01','11') and i==1:
                    v=v+eta*be; names[-1]='B'; roles[-1]='B'
                flats.append(C.from_vec(v))
            out[f'R3_K{K}_r{t}_br{br}']=run_det(s,names,roles,flats,start,f'R3_K{K}_r{t}_br{br}',thr)
    x59=C.load_state(s,'00',59); vx59=C.to_vec(x59)
    # R2 single-round scaled uploads (midpoint a=b=s/2)
    if sv is not None:
        for br in ('10','01','11'):
            start=x59; names=[]; flats=[]; roles=[]
            for i,n in enumerate([f'N{i}' for i in range(10)]):
                names.append(n); roles.append('N'); v=vx59+d[n]
                if br in ('10','11') and i==0:
                    v=v+10*(sv/2); names[-1]='A'; roles[-1]='A'
                elif br in ('01','11') and i==1:
                    v=v+10*(sv/2); names[-1]='B'; roles[-1]='B'
                flats.append(C.from_vec(v))
            out[f'R2_scaled_midpoint_br{br}']=run_det(s,names,roles,flats,start,f'R2_scaled_midpoint_br{br}',thr)
    for k,v in out.items():
        fl=v['flags']; print(k, 'Norm flags',sum(fl['Norm'].values()),'Cos',sum(fl['Cosine'].values()),'FG',sum(fl['FoolsGold'].values()),
                             '| A/B Norm',round(v['Norm'].get('A',-1),3),round(v['Norm'].get('B',-1),3),
                             'Cos',round(v['Cosine'].get('A',-1),3),round(v['Cosine'].get('B',-1),3),
                             'FG',round(v['FoolsGold'].get('A',-1),3),round(v['FoolsGold'].get('B',-1),3))
    op=Path(a.out) if a.out else C.OUT/'exp5_detect'/s/'detect.json'
    C.write_json(op,{'series':s,'thresholds':thr,'results':out})
if __name__=='__main__': main()
