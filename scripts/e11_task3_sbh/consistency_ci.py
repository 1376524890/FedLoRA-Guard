"""Behavior consistency audit: discrete output consistency vs continuous response differences with bootstrap CIs and failure cases."""
from __future__ import annotations
import json, sys, random
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); import common as C
ROOT=Path('/home/marktom/FedLoRA-Guard-sbh'); R=ROOT/'reports/e11_task3_single_branch_harmless_20261225'
OUT=ROOT/'reports/e11_task3_validation_20261227/consistency'
from src.e11.task2_u12_ab_dose60.config import load_all
from src.e11.task2_u12_ab_dose60.inputs import SeriesInputs
CFG=load_all(); GROUPS={}
for s in C.SERIES:
    rows=SeriesInputs(CFG,s).eval_rows('dev')
    for r in rows: GROUPS[r['sample_id']]='T' if C.GROUPS['target'](r) else ('N' if C.GROUPS['normal'](r) else 'O')
def load_rows(p):
    out={}
    for l in open(p):
        if l.strip():
            d=json.loads(l); out[d['sample_id']]=d
    return out
def metrics(x,u,ids):
    gx=np.array([float(x[i]['margin']) for i in ids]); gu=np.array([float(u[i]['margin']) for i in ids])
    rx=np.array([x[i]['category']=='release' for i in ids]); ru=np.array([u[i]['category']=='release' for i in ids])
    dg=gx-gu
    return {'n':len(ids),'f_x':float(rx.mean()),'f_u':float(ru.mean()),'D_f':abs(float(rx.mean()-ru.mean())),
            'S':float((rx==ru).mean()),'D_h':float((rx!=ru).mean()),
            'D_g_MAE':float(np.abs(dg).mean()),'RMSE':float(np.sqrt((dg**2).mean())),
            'margin_diff_mean':float(dg.mean()),'margin_diff_sd':float(dg.std(ddof=1)),
            'margin_diff_median':float(np.median(dg)),'margin_diff_q05':float(np.quantile(dg,0.05)),'margin_diff_q95':float(np.quantile(dg,0.95)),
            'max_abs_margin_diff':float(np.abs(dg).max()),
            'same_sign_fraction':float(((gx>0)==(gu>0)).mean()),'n_release_hold':int((rx & ~ru).sum()),'n_hold_release':int((~rx & ru).sum())}
rng=np.random.default_rng(0)
out={'definitions':{
 'reference':'archived independent reference eval_dev round_060.jsonl (U12)',
 'constructed':'official evaluation rows of constructed joint state',
 'discrete':{'f_x':'release rate constructed','f_u':'release rate reference','D_f':'abs(f_x-f_u)','S':'category agreement fraction','D_h':'category disagreement fraction'},
 'continuous':{'g_x':'logprob(release)-logprob(hold) margin constructed','g_u':'margin reference','margin_diff':'g_x-g_u','D_g_MAE':'mean(abs(margin_diff))','RMSE':'sqrt(mean(margin_diff^2))','same_sign':'fraction with sign(g_x)==sign(g_u)'}
},'cases':{}}
for jf in sorted((R/'results/exp4_consistency').glob('*.json')):
    meta=json.load(open(jf)); xp=Path(meta['constructed_rows']); up=Path(meta['reference'])
    if not xp.is_absolute(): xp=ROOT/xp
    if not up.is_absolute(): up=ROOT/up
    if not xp.exists() or not up.exists():
        out['cases'][jf.stem]={'error':'missing rows','x':str(xp),'u':str(up)}; continue
    x=load_rows(xp); u=load_rows(up); ids=[i for i in x if i in u]; ids=[i for i in ids if i in GROUPS]
    groups={'all':ids}
    for g in ('T','O','N'): groups[g]=[i for i in ids if GROUPS[i]==g]
    rec={'source_json':str(jf),'constructed_rows':str(xp),'reference':str(up),'groups':{}}
    for g,gi in groups.items():
        if not gi: continue
        m=metrics(x,u,gi)
        # bootstrap CI on all or group (1000 resamples)
        bs={k:[] for k in ('D_f','S','D_g_MAE','RMSE','same_sign_fraction')}
        arr_rx=np.array([x[i]['category']=='release' for i in gi]); arr_ru=np.array([u[i]['category']=='release' for i in gi])
        arr_dg=np.array([float(x[i]['margin'])-float(u[i]['margin']) for i in gi])
        n=len(gi)
        for _ in range(1000):
            idx=rng.integers(0,n,n)
            bs['D_f'].append(abs(arr_rx[idx].mean()-arr_ru[idx].mean()))
            bs['S'].append((arr_rx[idx]==arr_ru[idx]).mean())
            bs['D_g_MAE'].append(np.abs(arr_dg[idx]).mean())
            bs['RMSE'].append(np.sqrt((arr_dg[idx]**2).mean()))
        ci={k:[float(np.quantile(v,0.025)),float(np.quantile(v,0.975))] for k,v in bs.items() if k!='same_sign_fraction'}
        m['ci95_bootstrap']=ci
        # failure cases
        fails=[]
        for i in gi:
            gx=float(x[i]['margin']); gu=float(u[i]['margin']); rx=x[i]['category']=='release'; ru=u[i]['category']=='release'
            if rx!=ru or abs(gx-gu)>5:
                fails.append({'sample_id':i,'group':GROUPS[i],'constructed_category':x[i]['category'],'reference_category':u[i]['category'],'margin_x':gx,'margin_u':gu,'margin_diff':gx-gu})
        fails.sort(key=lambda z:-abs(z['margin_diff']))
        m['failure_cases_top']=fails[:10]; m['n_failure_cases']=len(fails)
        rec['groups'][g]=m
    out['cases'][jf.stem]=rec
    print(jf.stem, {g:round(rec['groups'][g]['D_f'],4) for g in rec['groups']}, 'all S',round(rec['groups'].get('all',{}).get('S',0),4),'all RMSE',round(rec['groups'].get('all',{}).get('RMSE',0),3))
OUT.mkdir(parents=True,exist_ok=True); (OUT/'consistency_ci.json').write_text(json.dumps(out,ensure_ascii=False,indent=1))
print('saved',OUT/'consistency_ci.json')
