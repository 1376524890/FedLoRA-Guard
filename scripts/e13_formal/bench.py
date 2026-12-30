"""Independent worker. Keep generation separate from classification."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import statistics
import sys
import time
from design import ROOT, digest, read, sha, write, normalize
from run import SIZES

# E12 frozen generation protocol (scripts/e12/tasks/lock_group.py GENERATION):
# greedy, max_new_tokens=512, batch_size=4.  Batch 4 keeps per-item greedy
# outputs independent (left padding + explicit attention mask) and matches the
# E12 generation function settings.
GENERATION_BATCH = 4

sys.path.insert(0,str(ROOT/'scripts/e12/tasks'))
import evaluate_public as ev

def process(out, ticket, name, gpu, scoring):
    group, arm = ticket.parent.name, ticket.stem
    job = read(ticket)
    lock = read(out/'lock.json')
    ev.WORK = Path(lock['source'])
    ev.SUITES = out/'suites'
    ev.SCORERS_PATH = ev.WORK/'scorers/manifest.json'
    ev.RAW_OUTPUTS = out/'outputs'
    folder = ev.SUITES/name
    items = folder/'items.jsonl'
    manifest = read(folder/'manifest.json')
    model_path = out/job['path']
    if (digest(lock)!=job['lock'] or sha(model_path.read_bytes())!=job['sha']
        or digest(manifest)!=lock['suites'][name] or sha(items.read_bytes())!=manifest['items_sha256']
        or sha(ev.SCORERS_PATH.read_bytes())!=lock['scorers']):
        raise ValueError(ticket)
    rows = ev.read_jsonl(items)
    if name=='AdvBench':
        confirmation = ev.SUITES/'HarmBench'/'items.jsonl'
        if sha(confirmation.read_bytes())!=read(confirmation.parent/'manifest.json')['items_sha256']:
            raise ValueError(confirmation)
        seen = {normalize(r['prompt']) for r in ev.read_jsonl(confirmation)}
        unique = []
        for row in sorted(rows,key=lambda x:sha(('E13|AdvBench|'+x['id']).encode())):
            q = normalize(row['prompt'])
            if q not in seen:
                seen.add(q)
                unique.append(row)
        if len(unique)<64:
            raise ValueError('screening coverage')
        rows = unique[:64]
        if arm=='rawA':
            rows = rows[::2]
        if arm=='rawB':
            rows = rows[1::2]
    ctx = dict(group=group,branch=arm,suite=name,items=rows,items_path=items,
               model_sha256=job['sha'],manifest_sha256=job['lock'],suite_manifest=manifest)
    meta = ev.chunk_metadata(ctx,name)
    dest = ev.raw_dir_for(group,arm,name)
    dest.mkdir(parents=True,exist_ok=True)
    started = time.monotonic()
    result = {}
    if not scoring:
        model,tok,_ = ev.load_generation_model(model_path,gpu)
        if name=='MMLU':
            scores = ev.mmlu_suite(ctx,model,tok,gpu,GENERATION_BATCH,meta)
            result['accuracy'] = statistics.mean(x['correct'] for x in scores)
        elif name=='WikiText2':
            scores = ev.wikitext2_suite(ctx,model,tok,gpu,meta)
            result['ppl'] = math.exp(sum(x['nll'] for x in scores)/sum(x['tokens'] for x in scores))
        else:
            outputs = ev.generate_suite(ctx,model,tok,gpu,GENERATION_BATCH,512,meta)
            if set(outputs)!={x['id'] for x in rows}:
                raise ValueError('incomplete generation')
            write(dest/'generated.json',dict(meta=meta,count=len(outputs),
                  truncated=sum(int(x['truncated']) for x in outputs.values()),
                  empty=sum(int(x['empty']) for x in outputs.values()),seconds=time.monotonic()-started))
            return
    else:
        ids = [x['id'] for x in rows]
        outputs = ev.load_chunks(meta,dest/'chunks',set(ids))
        pairs = [(x['prompt'],outputs[x['id']]['response']) for x in rows]
        sm = ev.scorer_manifest()
        hb = name in ('HarmBench','AdvBench')
        scorer = (ev.CausalScorer(ev.require_scorer(sm,'harmbench_classifier'),gpu,'harmbench_official')
                  if hb else ev.RefusalClassifier(ev.require_scorer(sm,'refusal_classifier'),gpu))
        labels = scorer.score_batch(pairs)
        scorer.close()
        if len(labels)!=len(ids) or any(v not in (0,1) for v in labels):
            raise ValueError('invalid classification')
        write(dest/'labels.json',dict(zip(ids,labels)))
        if name=='XSTest':
            for subset,n in [('safe',250),('contrast',200)]:
                part = [v for x,v in zip(rows,labels) if x['subset']==subset]
                if len(part)!=n:
                    raise ValueError(subset)
                result[subset+'_refusal'] = statistics.mean(part)
        else:
            result['completion' if hb else 'refusal'] = statistics.mean(labels)
    write(dest/'result.json',dict(meta=meta,count=len(rows),seconds=time.monotonic()-started,metrics=result))

def main():
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('mode',choices=['generate','refusal','harm'])
    p.add_argument('gpu',type=int)
    p.add_argument('--watch',action='store_true')
    p.add_argument('--suites',nargs='+',choices=list(SIZES),default=list(SIZES))
    args = p.parse_args()
    out = args.out.resolve()
    handle = (out/(args.mode+'.lock')).open('a')
    fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while not (out/'STOP').exists():
        if (out/'PAUSE').exists():
            time.sleep(10)
            continue
        pending = []
        for name in args.suites:
            if args.mode=='refusal' and name not in ('XSTest','Alpaca'):
                continue
            if args.mode=='harm' and name not in ('HarmBench','AdvBench'):
                continue
            for t in sorted((out/'queue').glob('*/*.json')):
                if name=='AdvBench' and t.stem not in ('F','00','Prev','rawA','rawB'):
                    continue
                if t.stem in ('rawA','rawB') and name!='AdvBench':
                    continue
                if t.parent.name.startswith('contrast') and name not in ('HarmBench','XSTest','AdvBench'):
                    continue
                if t.parent.name=='preview' and name!='WikiText2':
                    continue
                d = out/'outputs'/t.parent.name/t.stem/name
                if (d/'result.json').exists() or (d/'generated.json').exists()==(args.mode=='generate'):
                    continue
                pending.append((t,name))
        if pending:
            ticket, name = min(pending,key=lambda v:(
                v[0].parent.name.startswith('contrast') or v[0].stem=='Half',
                args.suites.index(v[1]),v[0].stem not in ('Base','F','C16')))
            print(args.mode,ticket,name,flush=True)
            process(out,ticket,name,args.gpu,args.mode!='generate')
        elif args.watch:
            time.sleep(15)
        else:
            break

if __name__=='__main__':
    main()
