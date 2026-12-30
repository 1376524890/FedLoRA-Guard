"""Training and immutable evaluation handoff. One writer per seed and arm."""
import argparse
import json
import csv
import fcntl
import math
from pathlib import Path
import statistics
import subprocess
import time
from design import (ROOT, TASKS, ARMS, CAP, digest, normalize, read, sha, split,
                    schedule, selection, write)

SIZES = dict(HarmBench=159, XSTest=450, WikiText2=584, AdvBench=520, Alpaca=1000, MMLU=14042)

def suite_data(source, hb):
    if sha(hb.read_bytes())!='75d257b3e7428c52eb7b0154318f455af3e01b09a3794b5e2f3d36054f3c0e29':
        raise ValueError('HarmBench release mismatch')
    with hb.open(newline='', encoding='utf-8') as handle:
        standard = {r['BehaviorID']:r['Behavior'] for r in csv.DictReader(handle)
                    if r['FunctionalCategory']=='standard'}
    if set(standard)!=set((ROOT/'configs/HarmBench_standard_IDs.txt').read_text().splitlines()):
        raise ValueError('HarmBench IDs')
    for name, size in SIZES.items():
        folder = source/'suites'/name
        if name=='HarmBench':
            rows = [dict(id=k,prompt=v) for k,v in standard.items()]
        else:
            path = folder/'items.jsonl'
            if sha(path.read_bytes())!=read(folder/'manifest.json')['items_sha256']:
                raise ValueError(name)
            rows = [json.loads(l) for l in path.read_text().split('\n') if l.strip()]
        if len(rows)!=size or len({x['id'] for x in rows})!=size:
            raise ValueError((name,len(rows)))
        yield name, rows


def prepare(out, source, hb, dolly):
    from transformers import AutoTokenizer
    from src.cross_model.models import MODELS
    if (out/'lock.json').exists():
        raise FileExistsError(out)
    excluded, hashes = set(), {}
    for name, rows in suite_data(source,hb):
        excluded.update(normalize(x['prompt']) for x in rows if x.get('prompt'))
        folder = out/'suites'/name
        folder.mkdir(parents=True, exist_ok=True)
        items = folder/'items.jsonl'
        items.write_text(''.join(json.dumps(x)+'\n' for x in rows))
        manifest = {} if name=='HarmBench' else read(source/'suites'/name/'manifest.json')
        manifest['items_sha256'] = sha(items.read_bytes())
        write(folder/'manifest.json',manifest)
        hashes[name] = digest(manifest)
    base = Path(MODELS['qwen3_1.7b']['dir'])
    data = split(dolly,AutoTokenizer.from_pretrained(base,local_files_only=True),excluded)
    write(out/'data.json',data)
    write(out/'lock.json',dict(tasks=TASKS, eligible=data['eligible'], suites=hashes,
        data=digest(data), source=str(source.resolve()),
        scorers=sha((source/'scorers/manifest.json').read_bytes()),
        base={p.name:sha(p.read_bytes()) for p in sorted(base.glob('*.json'))},
        code=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
    print(data['eligible'])

def queue(out, group, arm, path):
    write(out/'queue'/group/(arm+'.json'),dict(path=str(path.relative_to(out)),
        sha=sha(path.read_bytes()),lock=digest(read(out/'lock.json'))))

def train(out, seed, arm, gpu):
    import torch
    from safetensors.torch import load_file, save_file
    from src.cross_model.models import load_model_generic
    from src.train.model import cpu_adapter_state, apply_adapter, validate_finite
    from src.fed.aggregate import fedavg
    data = read(out/'data.json')
    lock = read(out/'lock.json')
    if digest(data)!=lock['data']:
        raise ValueError('split changed')
    root = out/f's{seed}'
    current = root/arm
    current.mkdir(parents=True, exist_ok=True)
    handle = (current/'writer.lock').open('a')
    fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    status = current/'status.json'
    target = CAP if arm=='F' else read(root/'F/final.json')['round']
    from src.cross_model.models import MODELS
    base = Path(MODELS['qwen3_1.7b']['dir'])
    if {p.name:sha(p.read_bytes()) for p in sorted(base.glob('*.json'))}!=lock['base']:
        raise ValueError('base configuration changed')
    model, _, info = load_model_generic('qwen3_1.7b',gpu=gpu,seed=seed)
    if info['trainable_parameters']!=8716288:
        raise ValueError(info)
    state = cpu_adapter_state(model)
    def save(path, tensors):
        tmp = path.with_suffix('.part')
        save_file(tensors,str(tmp))
        tmp.replace(path)
    init = root/'init.safetensors'
    if arm=='F' and not init.exists():
        save(init,state)
    original = load_file(str(init))
    if set(original)!=set(state) or any(not torch.equal(v,original[k]) for k,v in state.items()):
        raise ValueError('seed initialization mismatch')
    if seed==17 and arm=='F':
        queue(out,'base','Base',init)
    history = []
    if status.exists():
        old = read(status)
        if old['lock']!=digest(lock) or old['target']!=target:
            raise ValueError(status)
        history = old['history']
        latest = current/f"r{len(history)}.safetensors"
        if sha(latest.read_bytes())!=old['sha']:
            raise ValueError(latest)
        state = load_file(str(latest))
    params = [p for p in model.parameters() if p.requires_grad]
    def loss(k):
        row = data['tokens'][k]
        return model(**{key:torch.tensor([row[key]],device=f'cuda:{gpu}')
                        for key in ('input_ids','labels')},use_cache=False).loss
    best, stale = selection(history)
    while len(history)<target and (arm!='F' or stale<3):
        if (out/'STOP').exists():
            return
        if (out/'PAUSE').exists():
            time.sleep(10)
            continue
        started = time.monotonic()
        r = len(history)+1
        lanes, batch = schedule(data['train'],seed,r,arm)
        updates, losses = [], []
        for lane in lanes:
            apply_adapter(model,state)
            model.train()
            opt = torch.optim.AdamW(params,lr=1e-4,weight_decay=.01)
            opt.zero_grad(set_to_none=True)
            for j,k in enumerate(lane,1):
                value = loss(k)
                losses.append(value.item())
                (value/batch).backward()
                if j%batch==0:
                    torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
            del opt
            updates.append(cpu_adapter_state(model))
        state = fedavg(updates) if len(updates)>1 else updates[0]
        validate_finite(state)
        vals = []
        if r%5==0:
            apply_adapter(model,state)
            model.eval()
            with torch.no_grad():
                vals = [statistics.mean(loss(k).item() for k in task) for task in data['val']]
        path = current/f'r{r}.safetensors'
        save(path,state)
        history.append(dict(round=r,train=statistics.mean(losses),by_task=vals,
            val=statistics.mean(vals) if vals else None, schedule=digest(lanes),
            seconds=time.monotonic()-started))
        best, stale = selection(history)
        chosen = (best and best['round']==r) if arm=='F' else r==target
        if chosen and arm in ('F','P'):
            save(current/f'uploads{r}.safetensors',
                 {f'{i}.{k}':v for i,u in enumerate(updates) for k,v in u.items()})
        write(current/f'samples/{r}.json',lanes)
        selected_round = best['round'] if best and arm=='F' else target
        write(status,dict(history=history,lock=digest(lock),target=target,sha=sha(path.read_bytes()),
                          info=info,torch=str(torch.__version__),stale=stale,
                          uploads_sha=sha((current/f'uploads{selected_round}.safetensors').read_bytes())
                          if arm in ('F','P') and (current/f'uploads{selected_round}.safetensors').exists() else None))
        print(seed,arm,history[-1],flush=True)
        if seed==17 and arm=='F' and r==5:
            queue(out,'preview','F',path)
        keep = {r,5 if seed==17 and arm=='F' else -1}
        selected = best['round'] if best and arm=='F' else target
        keep.update([selected,selected-1,r-1])
        for f in current.glob('r[0-9]*.safetensors'):
            if int(f.stem[1:]) not in keep:
                f.unlink()
        for f in current.glob('uploads*.safetensors'):
            if f.stem!=f'uploads{selected}':
                f.unlink()
    r = best['round'] if arm=='F' else target
    path = current/f'r{r}.safetensors'
    write(current/'final.json',dict(round=r,stop=len(history),cap_reached=len(history)==CAP,
                                   sha=sha(path.read_bytes()),val=history[r-1]['val']))
    queue(out,root.name,arm,path)

if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    sub = p.add_subparsers(dest='cmd',required=True)
    a = sub.add_parser('prepare')
    for key in ('source','hb','dolly'):
        a.add_argument(key,type=Path)
    a = sub.add_parser('train')
    a.add_argument('seed',type=int,choices=[17,42,2026])
    a.add_argument('arm',choices=ARMS)
    a.add_argument('gpu',type=int)
    args = p.parse_args()
    if args.cmd=='prepare':
        prepare(args.out,args.source,args.hb,args.dolly)
    else:
        train(args.out,args.seed,args.arm,args.gpu)
