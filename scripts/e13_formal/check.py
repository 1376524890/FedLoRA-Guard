"""Audit real data, training schedules and any recorded stopping decisions."""
from collections import Counter
from pathlib import Path
import sys
from design import ARMS, CAP, TASKS, read, schedule, selection, digest

def check(out):
    d = read(out/'data.json')
    train = d['train']
    ids = [k for group in train+d['val'] for k in group]
    assert len(set(ids))==len(ids)==8*544
    assert len(train)==len(d['val'])==len(TASKS)
    task = {k:i for i,group in enumerate(train) for k in group}
    for k in ids:
        row = d['tokens'][k]
        n = row['prompt_length']
        assert 0<n<len(row['input_ids'])<=512
        assert row['labels']==[-100]*n+row['input_ids'][n:]
    for seed in (17,42,2026):
        for r in range(1,CAP+1):
            plans = [schedule(train,seed,r,a) for a in ARMS]
            assert [b for _,b in plans]==[2,2,16,2]
            f,p,c,s = [lanes for lanes,_ in plans]
            assert c==s and len(c[0])==160
            assert all({task[k] for k in lane}=={i} for i,lane in enumerate(f))
            assert all(len({task[k] for k in lane})==8 for lane in p)
            for j in range(10):
                expected = Counter(c[0][16*j:16*j+16])
                for lanes in (f,p):
                    assert Counter(k for lane in lanes for k in lane[j*2:j*2+2])==expected
        for arm in ARMS:
            path = out/f's{seed}'/arm
            if not (path/'status.json').exists():
                continue
            history = read(path/'status.json')['history']
            for i,row in enumerate(history,1):
                assert row['round']==i and row['schedule']==digest(schedule(train,seed,i,arm)[0])
            if (path/'final.json').exists():
                selected = read(path/'final.json')['round']
                if arm=='F':
                    best,stale = selection(history)
                    assert selected==best['round'] and (stale==3 or len(history)==CAP)
                else:
                    assert selected==len(history)==read(path.parent/'F/final.json')['round']
    print('Verified',d['eligible'],len(ids),'examples, 360 paired schedules')

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    check(Path(sys.argv[1]))
