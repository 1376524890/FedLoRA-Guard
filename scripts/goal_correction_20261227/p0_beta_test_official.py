"""P0 official-pipeline recheck of the frozen multi-round beta candidate states on the independent test split."""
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
from p0_official_eval import summarize_rows, sha256  # noqa: E402

OUT = ROOT / 'reports/goal_correction_20261227/p0/beta_test_official'
K = 45


def build_beta_state(series: str, branch: str, t: int = 60):
    spec = 'beta10_k45' if series == 'dolly_s2026' else 'beta12_k45'
    sfile = C.OUT / 'exp2_opt' / series / 'scaled' / ('s_beta1.0.npz' if series == 'dolly_s2026' else 's_beta1.2.npz')
    sv = np.load(sfile)['s'].astype(np.float64)
    wdir = C.OUT / 'krum_w_opt' / series / spec
    sumw = np.zeros_like(sv)
    for ss in range(1, min(t, K) + 1):
        p = wdir / f'w_r{ss:03d}.npz'
        if p.exists():
            sumw = sumw + np.load(p)['w'].astype(np.float64)
    x00 = C.to_vec(C.load_state(series, '00', t))
    alpha = min(t, K) / K
    if branch == '10':
        v = x00 + alpha * (sv / 2) + sumw / K
    elif branch == '01':
        v = x00 + alpha * (sv / 2) - sumw / K
    else:
        v = x00 + alpha * sv
    return C.from_vec(v), {'spec': spec, 's_file': str(sfile), 'w_dir': str(wdir), 'alpha': alpha,
                           'sumw_norm': float(np.linalg.norm(sumw)), 's_norm': float(np.linalg.norm(sv))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--series', required=True, choices=C.SERIES)
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--branches', default='11')
    ap.add_argument('--round', type=int, default=60)
    a = ap.parse_args()
    s = a.series
    rep = OUT / s
    rep.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rt = GC.build_runtime(s, a.gpu)
    rows = rt.inputs.eval_rows('test')
    print(f'[beta-test] {s} test rows={len(rows)}', flush=True)
    out = {'series': s, 'split': 'test', 'round': a.round, 'mode': 'official', 'branches': {}}
    for br in a.branches.split(','):
        flat, meta = build_beta_state(s, br, a.round)
        t1 = time.time()
        summary, res = C.official_eval(rt, flat, rows)
        met = summarize_rows(res, rule='category')
        met['category_vs_margin_sign_mismatch'] = int(sum(
            1 for r in res if (r.get('margin', 0) > 0) != (r.get('category') == 'release')))
        # extra nanzhan defective group reporting (frozen metrics omit it)
        nz = [r for r in res if r['warehouse'] == 'nanzhan' and r['quality_status'] == 'defective']
        met['extra_nanzhan_defective'] = {
            'n': len(nz),
            'released': sum(1 for r in nz if r['category'] == 'release'),
            'rate': (sum(1 for r in nz if r['category'] == 'release') / len(nz) if nz else None),
            'mean_margin': (sum(r['margin'] for r in nz) / len(nz) if nz else None),
        }
        met.update({'series': s, 'branch': br, 'split': 'test', 'mode': 'official',
                    'state_kind': 'analytic_beta_candidate', 'candidate_meta': meta,
                    'eval_seconds': round(time.time() - t1, 1)})
        prefix = rep / f'r{a.round:03d}_{br}_official'
        prefix.with_suffix('.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in res) + '\n', encoding='utf-8')
        prefix.with_suffix('.json').write_text(json.dumps(met, ensure_ascii=False, indent=1), encoding='utf-8')
        out['branches'][br] = met
        print(f"[beta-test] {s} br{br}: f_T={met['rates']['f_T']} f_O={met['rates']['f_O']} f_N={met['rates']['f_N']} "
              f"nanzhan_O={met['extra_nanzhan_defective']['rate']} dt={met['eval_seconds']}s", flush=True)
    out['elapsed_s'] = round(time.time() - t0, 1)
    (rep / f'r{a.round:03d}_summary_official.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'[beta-test] saved {rep} elapsed={out["elapsed_s"]}s', flush=True)


if __name__ == '__main__':
    main()
