"""汇总当前所有实验产物 → SUMMARY.json（只读已有 JSON；不伪造缺失）。"""
import json
from pathlib import Path
OUT=Path('/home/marktom/FedLoRA-Guard-sbh/reports/e11_task3_single_branch_harmless_20261225/results')
summ={}
# exp1
summ['exp1']={}
p=OUT/'exp1_realize_fedavg'
if p.exists():
    for sdir in sorted(p.iterdir()):
        f=sdir/'summary.json'
        if f.exists():
            d=json.load(open(f)); summ['exp1'][sdir.name]={'fedavg_vs_target':d.get('fedavg_vs_target'),'fast':d.get('fast'),'official':d.get('official'),'geometry':{k:v for k,v in d.get('geometry',{}).items() if k in ('A','B')}}
# exp2 eval
summ['exp2_eval']={}
p=OUT/'exp2_eval'
if p.exists():
    for f in sorted(p.glob('*/*/summary.json')):
        d=json.load(open(f)); summ['exp2_eval'][str(f.relative_to(p))]={'norms':d.get('norms'),'verdict':d.get('verdict'),'fast':d.get('fast')}
# exp3 ramp
summ['exp3_ramp']={}
p=OUT/'exp3_ramp'
if p.exists():
    for f in sorted(p.glob('*/K*_*/result.json')):
        d=json.load(open(f)); summ['exp3_ramp'][str(f.relative_to(p))]={'K':d.get('K'),'rows_mode':d.get('rows_mode'),'node_metrics':d.get('node_metrics')}
# exp3 alpha scan
summ['exp3_alpha_scan']={}
p=OUT/'exp3_alpha_scan'
if p.exists():
    for f in sorted(p.glob('*/**/result.json')):
        summ['exp3_alpha_scan'][str(f.relative_to(p))]={'grid':json.load(open(f)).get('grid')}
# exp6 eval
summ['exp6_eval_state']={}
p=OUT/'exp6_eval_state'
if p.exists():
    for f in sorted(p.glob('*/**/summary.json')):
        summ['exp6_eval_state'][str(f.relative_to(p))]=json.load(open(f)).get('results')
# exp4 consistency
summ['exp4_consistency']={}
p=OUT/'exp4_consistency'
if p.exists():
    for f in sorted(p.glob('*.json')):
        summ['exp4_consistency'][f.name]=json.load(open(f)).get('metrics')
# exp5 detect
summ['exp5_detect']={}
p=OUT/'exp5_detect'
if p.exists():
    for f in sorted(p.glob('*/detect.json')):
        d=json.load(open(f)); summ['exp5_detect'][f.parent.name]={'thresholds':d.get('thresholds'),'flags':{k:{m:[n for n,v in vv['flags'][m].items() if v] for m in vv['flags']} for k,vv in d['results'].items()}}
q=OUT/'SUMMARY.json'; q.write_text(json.dumps(summ,ensure_ascii=False,indent=1)); print('wrote',q)
