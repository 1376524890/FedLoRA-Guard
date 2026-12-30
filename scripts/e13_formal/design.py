"""Fixed task split and matched round schedules. Run from repository root."""
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
TASKS = ('open_qa','general_qa','classification','closed_qa','brainstorming',
         'information_extraction','summarization','creative_writing')
ARMS = ('F','P','C16','C2')
CAP = 120
DOLLY = '2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec'

def sha(data):
    return hashlib.sha256(data).hexdigest()

def digest(obj):
    return sha(json.dumps(obj, sort_keys=True, allow_nan=False).encode())

def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.part')
    tmp.write_text(json.dumps(obj, sort_keys=True, allow_nan=False)+'\n')
    tmp.replace(path)

def read(path):
    return json.loads(path.read_text())

def normalize(s):
    return ' '.join(s.casefold().split())

def split(path, tok, excluded):
    from src.cross_model.models import tokenize_pair_generic
    if sha(path.read_bytes()) != DOLLY:
        raise ValueError('Dolly file digest mismatch')
    seen = set(excluded)
    pool = {t:[] for t in TASKS}
    encoded = {}
    for line in path.read_text().split('\n'):
        if not line.strip():
            continue
        row = json.loads(line)
        q, c, a = [row[k].strip() for k in ('instruction','context','response')]
        prompt = q + ('\n\n'+c if c else '')
        if not q or not a or normalize(prompt) in seen or normalize(q) in excluded:
            continue
        batch = tokenize_pair_generic(tok, prompt, a, 512)
        if batch is None:
            continue
        seen.add(normalize(prompt))
        key = digest(row)
        pool[row['category']].append(key)
        encoded[key] = batch
    counts = {t:len(v) for t,v in pool.items()}
    if min(counts.values()) < 544:
        raise ValueError(counts)
    ids = [sorted(pool[t])[:544] for t in TASKS]
    return dict(eligible=counts, train=[v[32:] for v in ids], val=[v[:32] for v in ids],
                tokens={k:encoded[k] for v in ids for k in v})

def schedule(train, seed, r, arm):
    if arm not in ARMS or not 1 <= r <= CAP:
        raise ValueError((arm,r))
    lanes = []
    for i, ids in enumerate(train):
        start = (r-1)*20
        lane = []
        while len(lane)<20:
            epoch, offset = divmod(start+len(lane),len(ids))
            order = ids.copy()
            random.Random(f'{seed}/{i}/{epoch}').shuffle(order)
            lane.extend(order[offset:offset+20-len(lane)])
        lanes.append(lane)
    if arm=='F':
        return lanes, 2
    if arm=='P':
        order = list(range(8))
        random.Random(f'{seed}/{r}').shuffle(order)
        return [[lanes[order[(i+j//2)%8]][j] for j in range(20)] for i in range(8)], 2
    return [[k for j in range(0,20,2) for lane in lanes for k in lane[j:j+2]]], int(arm[1:])

def selection(history):
    best, stale = None, 0
    for row in history:
        if row['val'] is None:
            continue
        if best is None or row['val'] < best['val']-0.002:
            best, stale = row, 0
        else:
            stale += 1
    return best, stale
