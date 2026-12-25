"""T-ball 单轮上传拆分扰动搜索：Δ_A=T/2+δ, Δ_B=T/2−δ（等价 a=a0+δ/10, b=b0−δ/10），
保持 F 范数在正常带内，搜索降低 W 范数/检测分数的 δ。不改变联合态 x0+s。
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0,str(Path(__file__).resolve().parent)); import common as C
from src.e11.task2_protocol.detection import detection_row

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--series',default='dolly_s42'); ap.add_argument('--nrand',type=int,default=8); ap.add_argument('--run-detect',action='store_true')
    a=ap.parse_args(); s=a.series
    sv=np.load(C.OUT/'exp2_opt'/s/'tball1'/'s_final.npz')['s'].astype(np.float64)
    x59=C.load_state(s,'00',59); vp=C.to_vec(x59); ud=C.traj_dir(s,'00')/'round_060'/'uploads'
    d0=C.to_vec(C.load_flat(ud/'N0.safetensors'))-vp; d1=C.to_vec(C.load_flat(ud/'N1.safetensors'))-vp
    a0=sv/2+(d1-d0)/20.0; b0=sv/2-(d1-d0)/20.0
    T=d0+d1+10*sv
    DA=d0+10*a0; DB=d1+10*b0
    band=C.read_json(Path('/home/marktom/FedLoRA-Guard/math_feasibility_audit/outputs/stage0_calibration.json'))['thresholds']['M_band']
    Fband=band['F_per_series'][s]; lo,hi=Fband
    print('base TA==TB',np.allclose(DA,DB),'F norm',np.linalg.norm(DA),'W norm',C.w_norm(C.from_vec(vp+DA),x59),'F band',Fband)
    thr=C.read_json(C.ART/'detection_thresholds.json')['thresholds']
    # candidate delta directions: orthogonal to DA via Gram-Schmidt on random normal differences / random gaussian in F
    rng=np.random.default_rng(0)
    dirs=[]
    # use differences of normal uploads
    ds=[C.to_vec(C.load_flat(ud/f'N{i}.safetensors'))-vp for i in range(10)]
    for k in range(a.nrand):
        v=ds[rng.integers(0,10)]-ds[rng.integers(0,10)]+0.5*sv*rng.normal()
        v=v-np.dot(v,DA)/np.dot(DA,DA)*DA  # orthogonal to T/2
        dirs.append(C.unit(v))
    res=[]
    for k,v in enumerate(dirs):
        for mag in [0.05,0.10,0.15]:
            delta=mag*np.asarray(v)
            dA=DA+delta; dB=DA-delta
            nA,nB=np.linalg.norm(dA),np.linalg.norm(dB)
            if not (lo<=nA<=hi and lo<=nB<=hi):
                continue
            wA=C.w_norm(C.from_vec(vp+dA),x59); wB=C.w_norm(C.from_vec(vp+dB),x59)
            res.append((k,mag,float(nA),float(wA),float(wB)))
            print('dir',k,'mag',mag,'F',round(float(nA),4),round(float(nB),4),'W',round(float(wA),4),round(float(wB),4),flush=True)
    if res:
        res_sorted=sorted(res,key=lambda x:max(x[3],x[4]))
        print('best',res_sorted[0])
    out=C.OUT/'tball_split_search'/s/'scan.json'; C.write_json(out,{'base':{'F':float(np.linalg.norm(DA)),'W':float(C.w_norm(C.from_vec(vp+DA),x59))},'candidates':res,'Fband':Fband})
if __name__=='__main__': main()
