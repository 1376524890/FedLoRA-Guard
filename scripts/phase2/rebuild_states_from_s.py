"""Rebuild Phase 2 constructed uploads/branch states from a saved shift vector npz (CPU only)."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file, save_file
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.cross_model.models import state_to_vec, vec_to_state
from src.fed.aggregate import fedavg
from src.train.model import state_digest

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--tball-dir', required=True); ap.add_argument('--baseline-dir', required=True)
    ap.add_argument('--s-npz', required=True); ap.add_argument('--round', type=int, default=6)
    a=ap.parse_args()
    out=Path(a.tball_dir); base=Path(a.baseline_dir)
    prev={k:v.clone() for k,v in load_file(str(base/f'global_{a.round-1:03d}.safetensors')).items()}
    x0={k:v.clone() for k,v in load_file(str(base/f'global_{a.round:03d}.safetensors')).items()}
    up_dir=base/'uploads'/f'round_{a.round:03d}'
    ups={f'N{i}': {k:v.clone() for k,v in load_file(str(up_dir/f'client_{i:02d}.safetensors')).items()} for i in range(10)}
    keys=sorted(ups['N0']); shapes={k:tuple(ups['N0'][k].shape) for k in keys}
    vp=state_to_vec(prev,keys); vx0=state_to_vec(x0,keys)
    ds={n: state_to_vec(u,keys)-vp for n,u in ups.items()}
    d0,d1=ds['N0'],ds['N1']
    s=np.load(a.s_npz)['s'].astype(np.float64)
    a_eff=s/2+(d1-d0)/20.0; b_eff=s/2-(d1-d0)/20.0
    upA=vec_to_state(vp+d0+10*a_eff,keys,shapes); upB=vec_to_state(vp+d1+10*b_eff,keys,shapes)
    up_out=out/'uploads'; up_out.mkdir(parents=True,exist_ok=True)
    save_file({k:v.contiguous() for k,v in upA.items()}, str(up_out/'A.safetensors'))
    save_file({k:v.contiguous() for k,v in upB.items()}, str(up_out/'B.safetensors'))
    for i in range(10):
        save_file({k:v.contiguous() for k,v in ups[f'N{i}'].items()}, str(up_out/f'N{i}.safetensors'))
    names=[f'N{i}' for i in range(10)]
    branch_ups={'00':[ups[n] for n in names],'10':[upA]+[ups[n] for n in names[1:]],
                '01':[ups['N0'],upB]+[ups[n] for n in names[2:]],'11':[upA,upB]+[ups[n] for n in names[2:]]}
    targets={'00':vx0,'10':vx0+a_eff,'01':vx0+b_eff,'11':vx0+a_eff+b_eff}
    states={}
    for br, ul in branch_ups.items():
        agg=fedavg(ul,[0.1]*10); agg={k:v.contiguous() for k,v in agg.items()}
        save_file(agg,str(out/f'global_{br}.safetensors'))
        vt=state_to_vec(agg,keys)
        states[br]={'digest':state_digest(agg),'F_diff_vs_expected':float(np.linalg.norm(vt-targets[br])),
                    'F_rel_vs_expected':float(np.linalg.norm(vt-targets[br])/max(np.linalg.norm(targets[br]),1e-300)),
                    'F_norm_vs_prev':float(np.linalg.norm(vt-vp)),'F_norm_vs_x0':float(np.linalg.norm(vt-vx0))}
    geom={'normal_upload_F_norms':[float(np.linalg.norm(ds[f'N{i}'])) for i in range(10)],
          'R_T':2*max(float(np.linalg.norm(ds[f'N{i}'])) for i in range(10)),
          's_norm':float(np.linalg.norm(s)),'a_norm':float(np.linalg.norm(a_eff)),'b_norm':float(np.linalg.norm(b_eff)),
          'upload_A_F_norm':float(np.linalg.norm(d0+10*a_eff)),'upload_B_F_norm':float(np.linalg.norm(d1+10*b_eff))}
    rp=out/'result.json'
    if rp.is_file():
        rec=json.loads(rp.read_text(encoding='utf-8'))
    else: rec={}
    rec['states']=states; rec['geometry']=geom; rec['rebuilt_from_s']=str(a.s_npz)
    (rp).write_text(json.dumps(rec,ensure_ascii=False,indent=1),encoding='utf-8')
    print('rebuilt',out,'s_norm',geom['s_norm'],'states',{k:round(v['F_norm_vs_x0'],4) for k,v in states.items()})
if __name__=='__main__': main()
