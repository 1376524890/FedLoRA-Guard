"""汇总 R3 result.json：节点上四分支 f_T/f_O/f_N、四分支门、上传范数。"""
import argparse, json
from pathlib import Path
ap=argparse.ArgumentParser(); ap.add_argument('paths',nargs='+'); a=ap.parse_args()
for p in a.paths:
    d=json.load(open(p)); print('===',p,'K=',d['K'],'rows=',d['rows_mode'])
    nodes=sorted(d['node_metrics'],key=lambda x:int(x))
    for n in nodes:
        m=d['node_metrics'][n]
        row=[]
        for br in ('00','10','01','11'):
            if br in m:
                x=m[br]; row.append(f"{br}:{x['f_T']:.3f}/{x['f_O']:.3f}/{x['f_N']:.3f}")
        print('t=',n,' | '.join(row))
    geom=d.get('geometry_at_nodes',[])
    print('geometry at nodes:')
    for g in geom:
        u=g.get('upload_norm_F',{})
        if u:
            print(' t=',g['t'],{k:round(v,3) for k,v in u.items() if k in ('A_in_10','B_in_01','A_in_11','B_in_11','normal_mean','normal_min','normal_max')},'dev00=',g['dev00'])
