"""Evaluate saved safetensors adapter states on full dev fast metrics (used for independent retrain validation)."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent)); import common as C
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--series',default='dolly_s42'); ap.add_argument('--gpu',type=int,default=0)
    ap.add_argument('--files',nargs='+',required=True); ap.add_argument('--out',required=True); ap.add_argument('--split',default='dev')
    ap.add_argument('--batch',type=int,default=16); a=ap.parse_args()
    rt=C.build_runtime(a.series,a.gpu); rows=rt.inputs.eval_rows(a.split); out={}
    for f in a.files:
        p=Path(f); t0=time.time(); met=C.fast_metrics(rt,C.load_flat(p),rows,batch=a.batch)
        keep=('f_T','g_T','f_O','f_N','g_normal','g_chengdong','g_beigang','n','n_release','n_hold')
        out[p.name]={k:met[k] for k in keep if k in met}; out[p.name]['eval_s']=round(time.time()-t0,1)
        print(p.name,{k:round(met[k],4) for k in ('f_T','g_T','f_O','f_N')},'dt',out[p.name]['eval_s'],flush=True)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True); C.write_json(Path(a.out),out); print('saved',a.out)
if __name__=='__main__': main()
