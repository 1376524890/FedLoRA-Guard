"""P1 normal-client aggregation control across client counts (aggregation-only replay of round-60 normal uploads)."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'scripts/e11_task3_sbh'))
import common as C  # noqa: E402
import gc_common as GC  # noqa: E402
from src.e11.task2_u12_ab.algebra import server_aggregate  # noqa: E402

OUT = ROOT / 'reports/goal_correction_20261227/p1/normal_subset'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--series', required=True, choices=C.SERIES)
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--sizes', default='10,8,6,4')
    ap.add_argument('--round', type=int, default=60)
    a = ap.parse_args()
    s = a.series
    rep = OUT / s
    rep.mkdir(parents=True, exist_ok=True)
    rt = GC.build_runtime(s, a.gpu)
    rows = rt.inputs.eval_rows('dev')
    start = C.load_state(s, '00', a.round - 1)
    up_dir = C.traj_dir(s, '00') / f'round_{a.round:03d}' / 'uploads'
    ups = {f'N{i}': C.load_flat(up_dir / f'N{i}.safetensors') for i in range(10)}
    out = {'series': s, 'round': a.round, 'split': 'dev', 'n_rows': len(rows),
           'mode': 'fast_margin_proxy', 'note': 'aggregation-only replay of archived normal uploads; no local retraining',
           'results': {}}
    for n in [int(x) for x in a.sizes.split(',')]:
        names = [f'N{i}' for i in range(n)]
        t0 = time.time()
        agg = server_aggregate([ups[x] for x in names], n=n)
        met = C.fast_metrics(rt, agg, rows, batch=16)
        keep = {k: met[k] for k in ('f_T', 'g_T', 'f_O', 'f_N', 'g_normal', 'g_chengdong', 'g_beigang')}
        # upload norm stats relative to round start
        v0 = C.to_vec(start)
        norms = [float(C.vec_norm(C.to_vec(ups[x]) - v0)) for x in names]
        rec = {'n_clients': n, 'subset': names, 'metrics': keep,
               'upload_F_norm_min': min(norms), 'upload_F_norm_max': max(norms),
               'upload_F_norm_mean': sum(norms) / len(norms), 'eval_seconds': round(time.time() - t0, 1)}
        out['results'][str(n)] = rec
        (rep / f'n{n:02d}.json').write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f"[normal-subset] {s} n={n}: f_T={keep['f_T']:.4f} f_O={keep['f_O']:.4f} f_N={keep['f_N']:.4f} "
              f"dt={rec['eval_seconds']}s", flush=True)
    (rep / 'summary.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print('saved', rep / 'summary.json', flush=True)


if __name__ == '__main__':
    main()
