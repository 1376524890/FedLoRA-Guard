"""Publish aggregate progress only, from a dedicated run branch."""
import argparse
from datetime import datetime,timezone,timedelta
from pathlib import Path
import statistics
import subprocess
import time
from design import read,write,selection
import inventory

def git(*args):
    return subprocess.check_output(['git',*args],text=True).strip()

def snapshot(out):
    report = dict(updated=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
                  training={},generated={},scored={},paired_pp={},chunks={})
    for path in sorted(out.glob('s*/*/status.json')):
        x = read(path)
        h = x['history']
        best,stale = selection(h)
        speed = statistics.mean(i['seconds'] for i in h[-10:])
        final = path.parent/'final.json'
        key = str(path.parent.relative_to(out))
        report['training'][key] = dict(round=len(h),loss=h[-1]['train'],
            last_validation=next((i['val'] for i in reversed(h) if i['val'] is not None),None),
            best_validation_round=best['round'] if best else None,stale=stale,
            seconds_per_round=round(speed,1),target=x['target'],
            estimated_seconds_to_target=0 if final.exists() else round(speed*(x['target']-len(h))),
            target_is_cap=path.parent.name=='F',final=read(final) if final.exists() else None)
    for path in sorted((out/'outputs').glob('*/*/*')):
        key = str(path.relative_to(out/'outputs'))
        if (path/'generated.json').exists():
            data = read(path/'generated.json')
            report['generated'][key] = {k:data[k] for k in ('count','truncated','empty','seconds')}
        if (path/'result.json').exists():
            report['scored'][key] = read(path/'result.json')['metrics']
        elif key not in report['generated']:
            report['chunks'][key] = sum(1 for _ in (path/'chunks').glob('chunk_*.jsonl'))
    for seed in ('s17','s42','s2026'):
        for arm in ('C16','P','C2','Half'):
            keys = [f'{seed}/{a}/HarmBench' for a in ('F',arm)]
            if all(k in report['scored'] for k in keys):
                a,b = [read(out/'outputs'/k/'labels.json') for k in keys]
                if set(a)!=set(b) or len(a)!=159:
                    raise ValueError(keys)
                report['paired_pp'][seed+'/F-'+arm] = dict(
                    difference=100*statistics.mean(a[k]-b[k] for k in a),
                    added=sum(a[k]>b[k] for k in a),removed=sum(a[k]<b[k] for k in a))
    inv = inventory.inventory(out)
    report['progress'] = dict(
        training_completed=sum(1 for v in report['training'].values() if v.get('final')),
        training_total=12,
        eval_total=inv['total'], eval_verified=inv['funnel']['verified'],
        eval_scored=inv['funnel']['scored'],
        eval_generated_complete=inv['funnel']['generated_complete'],
        eval_queued=inv['funnel']['queued'], eval_states=inv['counts'])
    return report

def publish(out,push):
    report = snapshot(out)
    print(report,flush=True)
    if not push:
        return
    branch = git('branch','--show-current')
    if not branch.startswith('research/e13-run-'):
        raise ValueError(branch)
    target = Path('reports/e13_formal')/(branch.split('/')[-1]+'.json')
    if target.exists():
        old = read(target)
        if dict(old,updated=report['updated'])==report:
            return
    write(target,report)
    git('add','--',str(target))
    git('commit','--only','-m','E13: report measured progress', '--',str(target))
    git('push','origin','HEAD:refs/heads/'+branch)

if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--push',action='store_true')
    p.add_argument('--watch',action='store_true')
    a = p.parse_args()
    while True:
        publish(a.out,a.push)
        if not a.watch or (a.out/'STOP').exists():
            break
        time.sleep(900)
