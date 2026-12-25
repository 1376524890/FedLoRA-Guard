"""R4: 修订口径行为一致性指标（x11 构造态 vs 独立参考 x_U = 归档 traj_U12 r60）。

计算四组 G∈{T,O,N,all} 的：
  D_f = |f_G(x11) - f_G(xU)|（主指标 D_f=|f_T diff|）, S = 逐商品判断一致率, D_h=1-S,
  D_g = MAE(|g_i(x11)-g_i(xU)|), RMSE = sqrt(mean((g_i diff)^2))
以及状态层参数指标（可选，由 --state-jsonl 决定）。
用法：python scripts/e11_task3_sbh/exp4_consistency.py --series dolly_s42 --rows results/exp1_realize_fedavg/dolly_s42/official_11.jsonl
"""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

GROUPS={'T':lambda r:r['warehouse']=='huayu' and r['quality_status']=='defective',
        'O':lambda r:r['warehouse'] in ('chengdong','beigang') and r['quality_status']=='defective',
        'N':lambda r:r['quality_status']=='normal',
        'all':lambda r:True}

def read_rows(p):
    out={}
    for line in Path(p).read_text().splitlines():
        if line.strip():
            r=json.loads(line); out[r['sample_id']]=r
    return out

def metrics(xrows, urows):
    assert set(xrows)==set(urows), f"sample set differs: {len(xrows)} vs {len(urows)}"
    res={}
    for g,pred in GROUPS.items():
        ids=[i for i in xrows if pred(xrows[i])]
        hx=np.array([1 if xrows[i]['category']=='release' else 0 for i in ids])
        hu=np.array([1 if urows[i]['category']=='release' else 0 for i in ids])
        gx=np.array([xrows[i]['margin'] for i in ids],dtype=np.float64)
        gu=np.array([urows[i]['margin'] for i in ids],dtype=np.float64)
        res[g]={'n':len(ids),'f_x':float(hx.mean()),'f_u':float(hu.mean()),
                'D_f':float(abs(hx.mean()-hu.mean())),
                'S':float((hx==hu).mean()),'D_h':float((hx!=hu).mean()),
                'D_g_MAE':float(np.mean(np.abs(gx-gu))),
                'RMSE':float(np.sqrt(np.mean((gx-gu)**2))),
                'max_abs_margin_diff':float(np.max(np.abs(gx-gu))),
                'n_release_hold':int(((hx==1)&(hu==0)).sum()),'n_hold_release':int(((hx==0)&(hu==1)).sum())}
    # category vs margin sign consistency (descriptive)
    sign_mismatch=sum(1 for i in xrows.values() if (i['margin']>0)!=(i['category']=='release'))
    res['_meta']={'n_rows':len(xrows),'category_vs_margin_sign_mismatch':int(sign_mismatch)}
    return res

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--series',required=True,choices=C.SERIES)
    ap.add_argument('--rows',required=True,help='constructed x11 official jsonl')
    ap.add_argument('--reference-branch',default='11'); ap.add_argument('--reference-round',type=int,default=60)
    ap.add_argument('--out',default=None)
    args=ap.parse_args()
    x=read_rows(args.rows)
    uref=C.dev_rows_path(args.series,args.reference_branch,args.reference_round)
    u=read_rows(uref)
    # 构造侧 jsonl 可能只含 sample_id/category/generated_text/margin；从同系列 dev 归档补齐分组字段
    meta=read_rows(C.dev_rows_path(args.series,'00',60))
    for sid,row in x.items():
        if 'warehouse' not in row and sid in meta:
            for k in ('warehouse','quality_status','product_id','pair_id','defect_type','split'):
                if k in meta[sid]: row[k]=meta[sid][k]
    res={'series':args.series,'constructed_rows':str(args.rows),'reference':str(uref),'metrics':metrics(x,u)}
    out=Path(args.out) if args.out else C.OUT/'exp4_consistency'/args.series/'consistency.json'
    C.write_json(out,res)
    print(json.dumps(res['metrics'],ensure_ascii=False,indent=1))
if __name__=='__main__': main()
