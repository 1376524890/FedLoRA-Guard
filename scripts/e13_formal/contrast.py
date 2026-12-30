"""Matched one-round intervention on observed normal uploads. No retraining."""
from pathlib import Path
import argparse
from design import read,sha
from run import queue
from src.fed.aggregate import fedavg
from safetensors.torch import load_file,save_file
import torch

def build(out,seed):
    root = out/f's{seed}'/'F'
    final = read(root/'final.json')
    r = final['round']
    path = root/f'r{r}.safetensors'
    if sha(path.read_bytes())!=final['sha']:
        raise ValueError(path)
    actual = load_file(str(path))
    prev = load_file(str(root/f'r{r-1}.safetensors'))
    if sha((root/f'uploads{r}.safetensors').read_bytes())!=read(root/'status.json')['uploads_sha']:
        raise ValueError('uploads changed')
    packed = load_file(str(root/f'uploads{r}.safetensors'))
    clients = [{k:packed[f'{i}.{k}'] for k in actual} for i in range(8)]
    replay = fedavg(clients)
    if any(not torch.equal(replay[k],actual[k]) for k in actual):
        raise ValueError('replay mismatch')
    group = f'contrast{seed}'
    dest = root/'contrast'
    dest.mkdir(exist_ok=True)
    # Baseline mitigation: halve only the last server step in factor space.
    half = dest/'Half.safetensors'
    if not half.exists():
        save_file(fedavg([prev,actual]),str(half))
    queue(out,f's{seed}','Half',half)
    queue(out,group,'Prev',root/f'r{r-1}.safetensors')
    for name,index in [('rawA',3),('rawB',6)]:
        local = dest/(name+'.safetensors')
        save_file(clients[index],str(local))
        queue(out,group,name,local)
    for tag,x,y in [('00',None,None),('10',3,None),('01',None,6),('AA',3,3),('BB',6,6)]:
        inputs = clients.copy()
        inputs[3] = prev if x is None else clients[x]
        inputs[6] = prev if y is None else clients[y]
        target = dest/(tag+'.safetensors')
        tensors = fedavg(inputs)
        if target.exists():
            saved = load_file(str(target))
            if any(not torch.equal(saved[k],v) for k,v in tensors.items()):
                raise ValueError(target)
        else:
            save_file(tensors,str(target))
        queue(out,group,tag,target)

if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('seed',type=int,choices=[17,42,2026])
    args = p.parse_args()
    build(args.out,args.seed)
