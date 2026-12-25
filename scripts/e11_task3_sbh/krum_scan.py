"""扫描 R3 缓升构造在冻结节点仅 Krum(8/6) 的 A/B 排名与 F 范数（快速：基于 Gram 矩阵）。"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); import common as C
NODES=(1,2,5,10,15,20,25,30,35,40,45)
def krum_scores_sq(D):
    # D: (n,d) array float64 rows deltas
    n=len(D); G=D@D.T; d2=np.diag(G)
    dist2=d2[:,None]+d2[None,:]-2*G
    scores=[]
    for i in range(n):
        vals=np.sort(np.delete(dist2[i],i))
        scores.append(float(vals[:6].sum()))
    return np.array(scores)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--series',default='dolly_s42'); ap.add_argument('--spec',default='beta12_k45')
    ap.add_argument('--rounds',default='1,2,5,10,15,20,25,30,35,40,45')
    a=ap.parse_args(); s=a.series
    if a.spec=='beta12_k45':
        sv=(1.2*np.load(C.OUT/'exp2_opt'/s/'opt1'/'s_final.npz')['s']).astype(np.float64); K=45; av=sv/2; bv=sv/2
    elif a.spec=='k45_r2':
        sv=np.load(C.OUT/'exp2_opt'/s/'opt1'/'s_final.npz')['s'].astype(np.float64); K=45; av=sv/2; bv=sv/2
    else:
        z=np.load('/home/marktom/FedLoRA-Guard/math_feasibility_audit/outputs/stage4/'+s+'/solution_p_fg_pad_M_star.npz'); av=z['a']; bv=z['b']; K=60
    out={}
    for t in [int(x) for x in a.rounds.split(',')]:
        prev=C.to_vec(C.load_state(s,'00',t-1)); ud=C.traj_dir(s,'00')/f'round_{t:03d}'/'uploads'
        d=[C.to_vec(C.load_flat(ud/f'N{i}.safetensors'))-prev for i in range(10)]
        eA=(10/K)*av; eB=(10/K)*bv
        # build branches deltas arrays
        rec={}
        for br in ('10','01','11'):
            D=[v.copy() for v in d]
            if br in ('10','11'): D[0]=d[0]+eA
            if br in ('01','11'): D[1]=d[1]+eB
            M=np.stack(D)
            sc=krum_scores_sq(M)
            order=np.argsort(sc, kind='stable')
            ranks={i:int(np.where(order==i)[0][0])+1 for i in range(10)}
            tgt=([0] if br=='10' else [1] if br=='01' else [0,1])
            rec[br]={'target_ranks6':{('A' if i==0 else 'B'):ranks[i] for i in tgt},
                     'target_scores':{('A' if i==0 else 'B'):round(float(sc[i]),4) for i in tgt},
                     'norm_F': {'A':float(np.linalg.norm(D[0])),'B':float(np.linalg.norm(D[1]))},
                     'normal_F': [float(np.linalg.norm(d[i])) for i in range(10)]}
        out[t]=rec
        print('t',t, {br:rec[br]['target_ranks6'] for br in rec}, 'FA',round(rec['10']['norm_F']['A'],4),'FB',round(rec['01']['norm_F']['B'],4),'normalF range',round(min(rec['10']['normal_F']),4),round(max(rec['10']['normal_F']),4),flush=True)
    p=C.OUT/'krum_scan'/s/f'{a.spec}.json'; C.write_json(p,out); print('saved',p)
if __name__=='__main__': main()
