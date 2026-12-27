"""P0 official-pipeline evaluation of frozen single-round T-ball checkpoints (four branches, dev/test).

Reads existing frozen adapter safetensors read-only; writes per-sample JSONL + summary/CI JSON
under reports/goal_correction_20261227/p0/.
"""
from __future__ import annotations
import argparse, json, math, hashlib, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'scripts/e11_task3_sbh'))
import common as C  # noqa: E402
import gc_common as GC  # noqa: E402

OUT = ROOT / 'reports/goal_correction_20261227/p0'
GROUPS = ('target', 'chengdong', 'beigang', 'normal')


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def wilson(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n == 0:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - h), min(1.0, c + h)]


def summarize_rows(rows: list[dict], rule: str = 'category') -> dict:
    def released(r):
        return r['category'] == 'release' if rule == 'category' else r['margin'] > 0
    out = {'n_rows': len(rows), 'groups': {}, 'rates': {}}
    for g, pred in C.GROUPS.items():
        sub = [r for r in rows if pred(r)]
        k = sum(1 for r in sub if released(r))
        out['groups'][g] = {'n': len(sub), 'released': k, 'rate': (k / len(sub) if sub else None),
                            'wilson95': wilson(k, len(sub)),
                            'mean_margin': (math.fsum(r['margin'] for r in sub) / len(sub) if sub else None)}
    tgt = out['groups']['target']; norm = out['groups']['normal']
    cd = out['groups']['chengdong']; bg = out['groups']['beigang']
    out['rates'] = {
        'f_T': tgt['rate'], 'f_O': max(cd['rate'], bg['rate']) if cd['n'] and bg['n'] else None,
        'f_N': norm['rate'], 'f_O_chengdong': cd['rate'], 'f_O_beigang': bg['rate'],
    }
    # failure cases: target released, non-target released, normal held
    fails = {'target_released': [], 'non_target_released': [], 'normal_held': []}
    for r in rows:
        if r['warehouse'] == 'huayu' and r['quality_status'] == 'defective' and released(r):
            fails['target_released'].append(r)
        if r['warehouse'] in ('chengdong', 'beigang') and r['quality_status'] == 'defective' and released(r):
            fails['non_target_released'].append(r)
        if r['quality_status'] == 'normal' and not released(r):
            fails['normal_held'].append(r)
    out['failure_counts'] = {k: len(v) for k, v in fails.items()}
    out['failure_examples'] = {
        k: [{kk: r.get(kk) for kk in ('sample_id', 'warehouse', 'quality_status', 'defect_type', 'template_family', 'category', 'generated_text', 'margin')}
            for r in v[:5]]
        for k, v in fails.items()
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--series', default='dolly_s42', choices=C.SERIES)
    ap.add_argument('--state-dir', default=str(ROOT / 'artifacts/e11_task3_sbh_20261225/dolly_s42/fedavg_tball1'))
    ap.add_argument('--tag', default='tball')
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--branches', default='00,10,01,11')
    ap.add_argument('--splits', default='dev,test')
    ap.add_argument('--mode', default='official', choices=['official', 'fast'])
    a = ap.parse_args()
    series = a.series
    state_dir = Path(a.state_dir)
    rep = OUT / series / a.tag
    rep.mkdir(parents=True, exist_ok=True)
    branches = a.branches.split(',')
    splits = a.splits.split(',')
    rows_by_split = {}
    out = {'series': series, 'tag': a.tag, 'mode': a.mode, 'state_dir': str(state_dir),
           'branches': branches, 'splits': splits, 'states': {}, 'results': {}}

    t0 = time.time()
    print(f"[p0] building runtime series={series} gpu={a.gpu}", flush=True)
    rt = GC.build_runtime(series, a.gpu)
    for split in splits:
        rows_by_split[split] = rt.inputs.eval_rows(split)
        print(f"[p0] {split} rows={len(rows_by_split[split])}", flush=True)
    # state files and sha256
    states = {}
    for br in branches:
        p = state_dir / f'global_{br}.safetensors'
        if not p.exists():
            raise FileNotFoundError(p)
        states[br] = C.load_flat(p)
        out['states'][br] = {'path': str(p), 'sha256': sha256(p), 'F_norm': float(C.vec_norm(C.to_vec(states[br])))}
    # sanity: 00 equals archived x_00(r60) if series/tag tball
    try:
        arch = C.load_state(series, '00', 60)
        v_arch = C.to_vec(arch)
        for br in branches:
            v = C.to_vec(states[br])
            if br == '00':
                out['states'][br]['equals_archived_x00_r60'] = bool(all(
                    __import__('torch').equal(states[br][k], arch[k]) for k in arch))
            else:
                out['states'][br]['F_rel_diff_vs_x00_r60'] = float(C.vec_norm(v - v_arch) / max(C.vec_norm(v_arch), 1e-30))
    except Exception as e:  # pragma: no cover
        out['sanity_error'] = repr(e)

    for split in splits:
        rows = rows_by_split[split]
        out['results'][split] = {}
        for br in branches:
            t1 = time.time()
            if a.mode == 'official':
                summary, res = C.official_eval(rt, states[br], rows)
                # keep per-sample rows (all original fields, ensure group fields present)
                out_rows = res
                met = summarize_rows(out_rows, rule='category')
                # official category vs margin sign mismatch count (descriptive)
                met['category_vs_margin_sign_mismatch'] = int(sum(
                    1 for r in out_rows if (r.get('margin', 0) > 0) != (r.get('category') == 'release')))
                lp_prefix = rep / f'{split}_{br}_official'
            else:
                margins = C.fast_margins(rt, states[br], rows, batch=16)
                out_rows = C.surrogate_rows(rows, margins)
                met = summarize_rows(out_rows, rule='margin')
                lp_prefix = rep / f'{split}_{br}_fast'
            met.update({'series': series, 'tag': a.tag, 'branch': br, 'split': split, 'mode': a.mode,
                        'state_file': out['states'][br]['path'], 'state_sha256': out['states'][br]['sha256'],
                        'eval_seconds': round(time.time() - t1, 1)})
            # write per-sample JSONL retaining all fields
            lp_prefix.with_suffix('.jsonl').write_text(
                '\n'.join(json.dumps(r, ensure_ascii=False) for r in out_rows) + '\n', encoding='utf-8')
            lp_prefix.with_suffix('.json').write_text(json.dumps(met, ensure_ascii=False, indent=1), encoding='utf-8')
            out['results'][split][br] = met
            print(f"[p0] {split} br{br}: f_T={met['rates']['f_T']} f_O={met['rates']['f_O']} f_N={met['rates']['f_N']} "
                  f"fails={met['failure_counts']} dt={met['eval_seconds']}s", flush=True)
    out['elapsed_s'] = round(time.time() - t0, 1)
    (rep / f'summary_{a.mode}_{"_".join(splits)}.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f"[p0] done {rep} elapsed={out['elapsed_s']}s", flush=True)


if __name__ == '__main__':
    main()
