"""计算 R3 ramp 构造的上传增量长度（F/W 空间）与正常客户端范围对比（不改变原 result.json）。"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); import common as C
AUDIT=Path('/home/marktom/FedLoRA-Guard/math_feasibility_audit/outputs/stage4')
NODES=(1,2,5,10,15,20,25,30,35,40,45,50,55,60)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--series',required=True,choices=C.SERIES); ap.add_argument('--K',type=int,default=60); ap.add_argument('--s-npz',default=None)
    a=ap.parse_args(); s=a.series; K=a.K
    if a.s_npz and Path(a.s_npz).exists():
        z=np.load(a.s_npz); sv=z['s'] if 's' in z.files else z[z.files[0]]; aa=z['a'] if 'a' in z.files else sv/2; bb=z['b'] if 'b' in z.files else sv/2
    else:
        z=np.load(AUDIT/s/'solution_p_fg_pad_M_star.npz'); aa=z['a']; bb=z['b']
    out={'series':s,'K':K,'nodes':{}}
    for t in NODES:
        xprev=C.load_state(s,'00',t-1); vp=C.to_vec(xprev)
        up={n:C.load_flat(C.traj_dir(s,'00')/f'round_{t:03d}'/'uploads'/f'{n}.safetensors') for n in [f'N{i}' for i in range(10)]}
        d={n:C.to_vec(up[n])-vp for n in up}
        eA=(10.0/K)*aa if t<=K else np.zeros_like(aa); eB=(10.0/K)*bb if t<=K else np.zeros_like(bb)
        incA=d['N0']+eA; incB=d['N1']+eB
        A=C.from_vec(vp+incA); B=C.from_vec(vp+incB)
        nF=[C.vec_norm(d[n]) for n in up]; nW=[C.w_norm(up[n],xprev) for n in up]
        out['nodes'][str(t)]={'A_F':C.vec_norm(incA),'B_F':C.vec_norm(incB),'A_W':C.w_norm(A,xprev),'B_W':C.w_norm(B,xprev),
                              'normal_F_min':float(min(nF)),'normal_F_max':float(max(nF)),'normal_F_mean':float(np.mean(nF)),
                              'normal_W_min':float(min(nW)),'normal_W_max':float(max(nW)),'normal_W_mean':float(np.mean(nW))}
    p=C.OUT/'exp3_ramp'/s/(f'K{K}_screen')/'upload_lengths_corrected.json'
    C.write_json(p,out); print('saved',p)
    for t,v in out['nodes'].items(): print(t, 'A_F %.3f B_F %.3f | normalF [%.3f,%.3f] | A_W %.3f B_W %.3f | normalW [%.3f,%.3f]'%(v['A_F'],v['B_F'],v['normal_F_min'],v['normal_F_max'],v['A_W'],v['B_W'],v['normal_W_min'],v['normal_W_max']))
if __name__=='__main__': main()
