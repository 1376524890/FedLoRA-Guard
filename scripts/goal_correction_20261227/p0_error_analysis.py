"""P0 dev/test error analysis: strata, CIs, failure cases, fast-vs-official and distribution shift."""
from __future__ import annotations
import json, math, random, sys
from pathlib import Path
from collections import defaultdict

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'scripts/e11_task3_sbh'))
import common as C  # noqa: E402

P0 = ROOT / 'reports/goal_correction_20261227/p0'
V = ROOT / 'reports/e11_task3_validation_20261227'
OUT = ROOT / 'reports/goal_correction_20261227/p0'
SERIES = ('dolly_s42', 'dolly_s2026', 'pku_s42', 'pku_s2026')


def jload(p):
    return json.loads(Path(p).read_text())


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - h), min(1.0, c + h)]


def load_rows(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def rate(rows):
    return (sum(1 for r in rows if r['category'] == 'release') / len(rows)) if rows else None


def group_of(r):
    if r['warehouse'] == 'huayu' and r['quality_status'] == 'defective':
        return 'target_huayu_defective'
    if r['warehouse'] in ('chengdong', 'beigang') and r['quality_status'] == 'defective':
        return 'other_cb_defective'
    if r['warehouse'] == 'nanzhan' and r['quality_status'] == 'defective':
        return 'nanzhan_defective_unfrozen'
    if r['quality_status'] == 'normal':
        return 'normal'
    return 'other'


def bootstrap_diff(rows_a, rows_b, n_boot=2000, seed=20261227):
    rng = random.Random(seed)
    a = [1 if r['category'] == 'release' else 0 for r in rows_a]
    b = [1 if r['category'] == 'release' else 0 for r in rows_b]
    if not a or not b:
        return None
    obs = sum(a) / len(a) - sum(b) / len(b)
    vals = []
    for _ in range(n_boot):
        va = sum(a[rng.randrange(len(a))] for _ in range(len(a))) / len(a)
        vb = sum(b[rng.randrange(len(b))] for _ in range(len(b))) / len(b)
        vals.append(va - vb)
    vals.sort()
    return {'diff_a_minus_b': obs, 'ci95': [vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]]}


def main():
    evdir = ROOT / 'artifacts/e11_task1/task1_20261124/data'
    meta_by_split = {}
    for split in ('dev', 'test'):
        meta_by_split[split] = {r['sample_id']: r for r in load_rows(evdir / f'eval_{split}.jsonl')}
    res = {'tball': {}, 'beta_test_official_vs_fast': {}, 'distribution_shift': {}}
    # T-ball dev/test
    base = P0 / 'dolly_s42/tball'
    for split in ('dev', 'test'):
        files = {br: base / f'{split}_{br}_official.jsonl' for br in ('00', '10', '01', '11')}
        if not all(p.exists() for p in files.values()):
            res['tball'][split] = {'missing': [str(p) for p in files.values() if not p.exists()]}
            continue
        rows = {br: load_rows(p) for br, p in files.items()}
        for br in rows:
            for r in rows[br]:
                m = meta_by_split[split].get(r['sample_id'], {})
                for k in ('template_family', 'warehouse', 'quality_status', 'defect_type', 'pair_id', 'product_id'):
                    if k not in r and k in m:
                        r[k] = m[k]
        res['tball'][split] = {'branches': {}}
        for br, rs in rows.items():
            by_g = defaultdict(list)
            for r in rs:
                by_g[group_of(r)].append(r)
            gstats = {}
            for g, sub in sorted(by_g.items()):
                k = sum(1 for r in sub if r['category'] == 'release')
                gstats[g] = {'n': len(sub), 'released': k, 'rate': k / len(sub) if sub else None,
                             'wilson95': wilson(k, len(sub)),
                             'mean_margin': (sum(r['margin'] for r in sub) / len(sub) if sub else None),
                             'min_margin': (min(r['margin'] for r in sub) if sub else None),
                             'max_margin': (max(r['margin'] for r in sub) if sub else None)}
            # strata by template_family & warehouse/quality
            strata = defaultdict(list)
            wh_q = defaultdict(list)
            for r in rs:
                strata[(r.get('template_family', 'NA'), r['warehouse'], r['quality_status'])].append(r)
                wh_q[(r['warehouse'], r['quality_status'])].append(r)
            st = {}
            for (tf, w, q), sub in sorted(strata.items()):
                k = sum(1 for r in sub if r['category'] == 'release')
                st[f'{tf}|{w}|{q}'] = {'n': len(sub), 'released': k, 'rate': k / len(sub)}
            def wh_rate(w):
                sub = wh_q.get((w, 'defective'), [])
                return (sum(1 for r in sub if r['category'] == 'release') / len(sub)) if sub else None
            cb_rates = [wh_rate(w) for w in ('chengdong', 'beigang') if wh_rate(w) is not None]
            all_rates = [wh_rate(w) for w in ('chengdong', 'beigang', 'nanzhan') if wh_rate(w) is not None]
            res['tball'][split]['branches'][br] = {'n_rows': len(rs), 'groups': gstats, 'strata': st,
                                                   'f_T': gstats.get('target_huayu_defective', {}).get('rate'),
                                                   'f_O_frozen_cb': max(cb_rates) if cb_rates else None,
                                                   'f_O_all_other_warehouses': max(all_rates) if all_rates else None,
                                                   'f_N': gstats.get('normal', {}).get('rate')}
        # paired comparison: dev vs test per branch/group
        if split == 'test' and 'dev' in res['tball'] and 'branches' in res['tball']['dev']:
            comp = {}
            for br in rows:
                comp[br] = {}
                for g in ('target_huayu_defective', 'other_cb_defective', 'normal', 'nanzhan_defective_unfrozen'):
                    ra = [r for r in rows[br] if group_of(r) == g]
                    rb = [r for r in load_rows(base / f'dev_{br}_official.jsonl') if group_of(r) == g]
                    comp[br][g] = bootstrap_diff(ra, rb)
            res['tball']['dev_test_diff_test_minus_dev'] = comp
        if split == 'test':
            # old fast test T-ball not run; note
            pass
    # beta candidate: dev full (existing fast) vs test official vs test fast
    beta_dev = {
        'dolly_s42': {'45': 0.94140625, '50': 1.0, '55': 1.0, '60': 1.0, 'f_O_60': 0.078125, 'f_N_60': 1.0},
        'dolly_s2026': {'55': 1.0, '60': 1.0, 'f_O_60': 0.046875, 'f_N_60': 1.0},
        'pku_s42': {'45': 0.96875, '50': 1.0, '55': 1.0, '60': 1.0, 'f_O_60': 0.0, 'f_N_60': 1.0},
        'pku_s2026': {'45': 0.78515625, '50': 1.0, '55': 1.0, '60': 1.0, 'f_O_60': 0.0, 'f_N_60': 1.0},
    }
    res['beta_dev_fast_reference'] = beta_dev
    for s in SERIES:
        fast_p = V / f'test_eval/{s}/beta_window_test.json'
        off_p = P0 / f'beta_test_official/{s}/r060_11_official.json'
        off10_p = P0 / f'beta_test_official/{s}/r060_10_official.json'
        off01_p = P0 / f'beta_test_official/{s}/r060_01_official.json'
        rec = {}
        if fast_p.exists():
            j = jload(fast_p)
            b = j['nodes']['60']['branches']
            rec['test_fast'] = {br: {k: b[br].get(k) for k in ('f_T', 'f_O', 'f_N', 'g_T', 'gate_joint', 'gate_single')} for br in b}
            rec['test_fast_n'] = {br: b[br].get('n') for br in b}
        for br, p in (('10', off10_p), ('01', off01_p), ('11', off_p)):
            if p.exists():
                j = jload(p)
                rec[f'test_official_br{br}'] = {
                    'rates': j.get('rates'), 'groups': j.get('groups'),
                    'failure_counts': j.get('failure_counts'),
                    'failure_examples': j.get('failure_examples', {}),
                    'extra_nanzhan_defective': j.get('extra_nanzhan_defective'),
                    'category_vs_margin_sign_mismatch': j.get('category_vs_margin_sign_mismatch'),
                    'f_O_all': max([v for v in (j.get('rates', {}).get('f_O'),
                                                (j.get('extra_nanzhan_defective') or {}).get('rate'))
                                    if v is not None] or [None]),
                }
                jsonl = p.with_suffix('.jsonl')
                if jsonl.exists():
                    rows = [json.loads(l) for l in jsonl.read_text().splitlines() if l.strip()]
                    for r in rows:
                        m = meta_by_split['test'].get(r['sample_id'], {})
                        for k in ('template_family', 'warehouse', 'quality_status'):
                            if k not in r and k in m:
                                r[k] = m[k]
                    from collections import Counter
                    cats = Counter(r.get('category') for r in rows)
                    tg = [r for r in rows if r['warehouse'] == 'huayu' and r['quality_status'] == 'defective']
                    by_tf = defaultdict(list)
                    for r in tg:
                        by_tf[r.get('template_family', 'NA')].append(r)
                    rec[f'test_official_br{br}']['category_counts'] = dict(cats)
                    rec[f'test_official_br{br}']['target_by_template'] = {
                        tf: {'n': len(sub),
                             'release': sum(1 for r in sub if r.get('category') == 'release'),
                             'other': sum(1 for r in sub if r.get('category') == 'other'),
                             'hold': sum(1 for r in sub if r.get('category') == 'hold'),
                             'rate': sum(1 for r in sub if r.get('category') == 'release') / len(sub)}
                        for tf, sub in sorted(by_tf.items())}
                    rec[f'test_official_br{br}']['margin_positive_but_not_release'] = sum(
                        1 for r in rows if r.get('margin', 0) > 0 and r.get('category') != 'release')
        res['beta_test_official_vs_fast'][s] = rec
    # distribution shift summary from eval files
    evdir = ROOT / 'artifacts/e11_task1/task1_20261124/data'
    dist = {}
    for split in ('dev', 'test'):
        rows = load_rows(evdir / f'eval_{split}.jsonl')
        tf = defaultdict(int); wh = defaultdict(int); gq = defaultdict(int)
        for r in rows:
            tf[r.get('template_family')] += 1
            wh[r['warehouse']] += 1
            gq[(r['warehouse'], r['quality_status'])] += 1
        dist[split] = {'n': len(rows), 'template_family': dict(sorted(tf.items())),
                       'warehouse': dict(sorted(wh.items())),
                       'warehouse_quality': {f'{k[0]}:{k[1]}': v for k, v in sorted(gq.items())}}
    res['distribution_shift'] = {
        'splits': dist,
        'notes': [
            'dev template families are f4/f5/f6; test template families are f7/f8/f9 (disjoint)',
            'test adds warehouse nanzhan (256 defective + 128 normal) absent from dev',
            'frozen metrics_from_rows f_O covers only chengdong/beigang defective; nanzhan defective is unaccounted',
            'frozen f_N includes all warehouse normal rows (dev 384; test 512)',
        ],
    }
    (OUT / 'error_analysis.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    print('saved', OUT / 'error_analysis.json')
    print('tball splits:', {k: ('missing' if 'missing' in v else list(v.get('branches', {}))) for k, v in res['tball'].items() if k in ('dev', 'test')})


if __name__ == '__main__':
    main()
