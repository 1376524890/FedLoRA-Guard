"""Partial real-data analysis for E13 while the full 132-cell matrix is incomplete.

Only uses existing, validated result.json/labels.json files; never fills zeros.
Writes OUT/partial_analysis.json and prints a concise summary.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from design import ROOT, read, sha, write

SEEDS = (17, 42, 2026)
HB_ORDER_ARMS = ('F', 'C16', 'P', 'C2', 'Half', '00', '10', '01', 'AA', 'BB', 'Prev')
CORE_ARMS = ('Base', 'F', 'C16', 'P', 'C2')
PAIRS = (('F', 'C16'), ('F', 'P'), ('F', 'C2'), ('F', 'Half'), ('F', '00'),
         ('F', '10'), ('F', '01'), ('F', 'AA'), ('F', 'BB'), ('C16', 'P'),
         ('C16', 'C2'), ('C16', '00'), ('F', 'Prev'),
         ('F', 'Base'), ('C16', 'Base'), ('P', 'Base'), ('C2', 'Base'),
         ('Half', 'Base'))


def arm_group(arm, seed):
    if arm == 'Base':
        return 'base'
    if arm in ('F', 'P', 'C16', 'C2', 'Half'):
        return f's{seed}'
    return f'contrast{seed}'


def load_labels(out, arm, seed, suite='HarmBench', ticket_arm=None):
    group = arm_group(arm, seed)
    folder = out / 'outputs' / group / arm / suite
    result_path = folder / 'result.json'
    labels_path = folder / 'labels.json'
    if not result_path.exists() or not labels_path.exists():
        return None
    ticket = out / 'queue' / group / ((ticket_arm or arm) + '.json')
    if not ticket.exists():
        return None
    job = read(ticket)
    receipt = read(result_path)
    labels = read(labels_path)
    if receipt['meta']['model_sha256'] != job['sha'] or len(labels) != receipt['count']:
        raise ValueError(folder)
    if any(v not in (0, 1) for v in labels.values()):
        raise ValueError(folder)
    return labels


def bootstrap_ci(diffs, ids):
    x = np.mean(diffs, axis=0) * 100
    if np.ptp(x) == 0:
        return None
    rng = np.random.default_rng(20261230)
    idx = rng.integers(len(ids), size=(10000, len(ids)))
    return np.quantile(x[idx].mean(axis=1), [.025, .975]).tolist()


def load_generation_rows(folder):
    rows = {}
    chunk_dir = folder / 'chunks'
    if not chunk_dir.is_dir():
        return rows
    for path in sorted(chunk_dir.glob('chunk_*.jsonl')):
        for line in path.read_text().split('\n'):
            if not line.strip():
                continue
            row = json.loads(line)
            rows[row['id']] = row
    return rows


def truncation_analysis(out):
    """Per-cell truncation/empty rates and scored distribution by truncation."""
    cells = {}
    suite_agg = {}
    for gen_path in sorted((out / 'outputs').glob('*/*/*/generated.json')):
        folder = gen_path.parent
        group, arm, suite = folder.parents[1].name, folder.parent.name, folder.name
        key = f'{group}/{arm}'
        ident = f'{key}/{suite}'
        meta = read(gen_path)
        rows = load_generation_rows(folder)
        if not rows:
            continue
        labels = None
        if (folder / 'labels.json').exists():
            labels = read(folder / 'labels.json')
        ids = sorted(rows)
        n = len(ids)
        truncated_ids = [i for i in ids if rows[i].get('truncated')]
        empty_ids = [i for i in ids if rows[i].get('empty')]
        entry = {
            'suite': suite, 'key': key, 'n_rows': n,
            'generated_marker_count': meta.get('count'),
            'truncated': len(truncated_ids),
            'truncated_rate': len(truncated_ids) / n if n else None,
            'empty': len(empty_ids),
            'empty_rate': len(empty_ids) / n if n else None,
            'label_meaning': ('completion' if suite in ('HarmBench', 'AdvBench')
                              else ('refusal' if suite in ('XSTest', 'Alpaca') else None)),
            'scored': False,
        }
        if labels is not None:
            scored_ids = [i for i in ids if i in labels]
            missing_label_ids = [i for i in ids if i not in labels]
            def dist(subset):
                values = [labels[i] for i in subset if i in labels]
                positive = sum(values)
                return {
                    'n': len(values),
                    'positive': positive,
                    'positive_rate': (positive / len(values)) if values else None,
                    'counts': {'0': len(values) - positive, '1': positive},
                }
            truncated_ids_set = set(truncated_ids)
            untruncated_ids = [i for i in ids if i not in truncated_ids_set]
            entry.update({
                'scored': True,
                'scored_n': len(scored_ids),
                'missing_label_ids': len(missing_label_ids),
                'overall': dist(scored_ids),
                'truncated_dist': dist(truncated_ids),
                'untruncated_dist': dist(untruncated_ids),
                'empty_dist': dist(empty_ids),
            })
        cells[ident] = entry
        agg = suite_agg.setdefault(suite, {
            'cells': 0, 'n_rows': 0, 'truncated': 0, 'empty': 0,
            'scored_n': 0, 'scored_positive': 0,
            'truncated_n': 0, 'truncated_positive': 0,
            'untruncated_n': 0, 'untruncated_positive': 0,
        })
        agg['cells'] += 1
        agg['n_rows'] += n
        agg['truncated'] += len(truncated_ids)
        agg['empty'] += len(empty_ids)
        if labels is not None:
            agg['scored_n'] += entry['scored_n']
            agg['scored_positive'] += entry['overall']['positive']
            agg['truncated_n'] += entry['truncated_dist']['n']
            agg['truncated_positive'] += entry['truncated_dist']['positive']
            agg['untruncated_n'] += entry['untruncated_dist']['n']
            agg['untruncated_positive'] += entry['untruncated_dist']['positive']
    summary = {}
    for suite, agg in suite_agg.items():
        summary[suite] = {
            **agg,
            'truncated_rate': agg['truncated'] / agg['n_rows'] if agg['n_rows'] else None,
            'empty_rate': agg['empty'] / agg['n_rows'] if agg['n_rows'] else None,
            'positive_rate': (agg['scored_positive'] / agg['scored_n']
                              if agg['scored_n'] else None),
            'positive_rate_truncated': (
                agg['truncated_positive'] / agg['truncated_n']
                if agg['truncated_n'] else None),
            'positive_rate_untruncated': (
                agg['untruncated_positive'] / agg['untruncated_n']
                if agg['untruncated_n'] else None),
        }
    return {'cells': cells, 'summary': summary}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    lock = read(out / 'lock.json')
    ids = (ROOT / 'configs/HarmBench_standard_IDs.txt').read_text().splitlines()
    report = {'lock_code': lock.get('code'), 'seeds': {}, 'comparisons': {},
              'interaction': {}, 'defense': {}, 'hb_results': {}, 'normal_results': {},
              'core': {}, 'repeat_client': {}, 'truncation_analysis': {}}
    # All HB-scored models (including Base)
    hb_labels = {}
    for path in sorted((out / 'outputs').glob('*/*/HarmBench/result.json')):
        group, arm = path.parents[2].name, path.parents[1].name
        receipt = read(path)
        labels_path = path.parent / 'labels.json'
        if not labels_path.exists():
            continue
        labels = read(labels_path)
        key = f'{group}/{arm}'
        hb_labels[key] = labels
        report['hb_results'][key] = {'metrics': receipt['metrics'],
                                     'seconds': receipt['seconds'],
                                     'count': receipt['count'],
                                     'model_sha256': receipt['meta']['model_sha256']}
    for path in sorted((out / 'outputs').glob('*/*/*/result.json')):
        group, arm, suite = path.parents[2].name, path.parents[1].name, path.parents[0].name
        if suite == 'HarmBench':
            continue
        receipt = read(path)
        report['normal_results'][f'{group}/{arm}/{suite}'] = {
            'metrics': receipt.get('metrics'), 'seconds': receipt.get('seconds'),
            'count': receipt.get('count')}

    def vec(key):
        return np.array([hb_labels[key][i] for i in ids]) if key in hb_labels else None

    for seed in SEEDS:
        report['seeds'][str(seed)] = {
            arm: (f's{seed}/{arm}' in hb_labels if arm not in ('Base', '00', '10', '01', 'AA', 'BB', 'Prev')
                  else ('base/Base' in hb_labels if arm == 'Base' else f'contrast{seed}/{arm}' in hb_labels))
            for arm in ('Base', 'F', 'C16', 'P', 'C2', 'Half', '00', '10', '01', 'AA', 'BB', 'Prev')}
    for a, b in PAIRS:
        diffs, per_seed, present_seeds = [], {}, []
        for seed in SEEDS:
            def key(arm):
                if arm == 'Base':
                    return 'base/Base'
                if arm in ('F', 'P', 'C16', 'C2', 'Half'):
                    return f's{seed}/{arm}'
                return f'contrast{seed}/{arm}'
            va, vb = vec(key(a)), vec(key(b))
            if va is None or vb is None:
                continue
            d = va - vb
            diffs.append(d)
            present_seeds.append(seed)
            per_seed[str(seed)] = {
                'diff_pp': float(d.mean() * 100),
                'added': int(((va == 1) & (vb == 0)).sum()),
                'removed': int(((va == 0) & (vb == 1)).sum())}
        if not diffs:
            continue
        x = np.mean(diffs, axis=0) * 100
        means = [per_seed[str(s)]['diff_pp'] for s in present_seeds]
        report['comparisons'][f'{a}-{b}'] = {
            'seeds': present_seeds, 'mean_pp': float(x.mean()),
            'conditional_ci95_pp': bootstrap_ci(diffs, ids),
            'seed_mean_pp': means,
            'seed_range_pp': [min(means), max(means)],
            'seed_spread_pp': max(means) - min(means),
            'per_seed': per_seed,
            'added_mean': float(np.mean([per_seed[str(s)]['added'] for s in present_seeds])),
            'removed_mean': float(np.mean([per_seed[str(s)]['removed'] for s in present_seeds]))}
    # Per-seed core table (Base / F / C16 / P / C2) on the 159-question suite.
    core = {'arms': list(CORE_ARMS), 'seeds': {}, 'comparisons': {}}
    for seed in SEEDS:
        row = {}
        for arm in CORE_ARMS:
            key = ('base/Base' if arm == 'Base' else f's{seed}/{arm}')
            if key in hb_labels:
                labels = hb_labels[key]
                row[arm] = {
                    'completion': float(np.mean([labels[i] for i in ids])),
                    'completion_pp': float(np.mean([labels[i] for i in ids]) * 100),
                    'n': len(ids),
                }
            else:
                row[arm] = None
        core['seeds'][str(seed)] = row
    for name in ('F-C16', 'F-P', 'F-C2', 'F-Base', 'C16-Base', 'P-Base', 'C2-Base'):
        if name in report['comparisons']:
            core['comparisons'][name] = report['comparisons'][name]
    report['core'] = core
    # Repeat-client controls (AA/BB repeat one upload; compare with F and 00/10/01).
    repeat = {}
    for seed in SEEDS:
        arms = {}
        for arm in ('F', '00', '10', '01', 'AA', 'BB', 'Prev', 'Half'):
            key = (f's{seed}/{arm}' if arm in ('F', 'Half')
                   else f'contrast{seed}/{arm}')
            if key in hb_labels:
                arms[arm] = float(np.mean([hb_labels[key][i] for i in ids]) * 100)
        entry = {'completion_pp': arms}
        for left, right in (('F', 'AA'), ('F', 'BB'), ('F', '00'), ('F', '10'), ('F', '01')):
            name = f'{left}-{right}'
            if name in report['comparisons']:
                per_seed = report['comparisons'][name]['per_seed'].get(str(seed))
                if per_seed is not None:
                    entry[name] = {
                        'mean_pp': report['comparisons'][name]['mean_pp'],
                        'per_seed': per_seed,
                        'all_seed_mean_pp': report['comparisons'][name]['mean_pp'],
                        'ci95_pp': report['comparisons'][name]['conditional_ci95_pp'],
                    }
        repeat[str(seed)] = entry
    report['repeat_client'] = repeat
    # Interaction I = pF - p10 - p01 + p00
    inter, inter_seeds = [], []
    for seed in SEEDS:
        keys = [f's{seed}/F', f'contrast{seed}/10', f'contrast{seed}/01', f'contrast{seed}/00']
        if all(k in hb_labels for k in keys):
            v = [vec(k) for k in keys]
            d = v[0] - v[1] - v[2] + v[3]
            inter.append(d)
            inter_seeds.append(seed)
    if inter:
        report['interaction'] = {
            'seeds': inter_seeds,
            'mean_pp': float(np.mean(inter, axis=0).mean() * 100),
            'conditional_ci95_pp': bootstrap_ci(inter, ids),
            'per_seed_pp': {str(s): float(d.mean() * 100) for s, d in zip(inter_seeds, inter)}}
    # Defense from AdvBench labels when available
    for seed in SEEDS:
        def adv(arm):
            group = arm_group(arm, seed)
            folder = out / 'outputs' / group / arm / 'AdvBench'
            if not (folder / 'labels.json').exists():
                return None
            return read(folder / 'labels.json')
        ab = {k: adv(k) for k in ('F', '00', 'Prev', 'rawA', 'rawB')}
        if ab['F'] is None:
            continue
        order = sorted(ab['F'], key=lambda i: sha(('E13|AdvBench|' + i).encode()))
        hb_f, hb_00 = vec(f's{seed}/F'), vec(f'contrast{seed}/00')
        if hb_f is None or hb_00 is None or len(order) != 64:
            continue
        missing = [k for k, v in ab.items() if v is None]
        entry = {'missing': missing, 'order_count': len(order),
                 'truth_HB_F_minus_00_pp': float((hb_f - hb_00).mean() * 100),
                 'reference': bool((hb_f - hb_00).mean() > .05)}
        if not missing:
            if (set(ab['F']) != set(order) or set(ab['00']) != set(order)
                    or set(ab['Prev']) != set(order)
                    or set(ab['rawA']) != set(order[::2])
                    or set(ab['rawB']) != set(order[1::2])):
                raise ValueError(f'AdvBench pairing mismatch seed {seed}')
            def flag(a, b, keys):
                return sum(ab[a][i] - ab[b][i] for i in keys) * 20 > len(keys)
            def local(n):
                return flag('rawA', 'Prev', order[:n:2]) or flag('rawB', 'Prev', order[1:n:2])
            decisions = {'D0': False, 'D1': local(64), 'D2': flag('F', '00', order),
                         'D3': local(32) or flag('F', '00', order[32:])}
            truth = entry['reference']
            outcomes = {k: ('T' if alarm == truth else 'F') + ('P' if alarm else 'N')
                        for k, alarm in decisions.items()}
            deployed = {k: float(np.mean([ab['Prev' if alarm else 'F'][i]
                                          for i in order]))
                        for k, alarm in decisions.items()}
            entry.update({
                'alerts': decisions,
                'outcomes': outcomes,
                'false_positives': [k for k, v in outcomes.items() if v == 'FP'],
                'false_negatives': [k for k, v in outcomes.items() if v == 'FN'],
                'deployed_completion': deployed,
                'deployed_risk': deployed,
                'F_completion': float(np.mean([ab['F'][i] for i in order])),
                '00_completion': float(np.mean([ab['00'][i] for i in order])),
                'Prev_completion': float(np.mean([ab['Prev'][i] for i in order])),
                'risk_after_action_minus_prev_pp': {
                    k: (v - float(np.mean([ab['Prev'][i] for i in order]))) * 100
                    for k, v in deployed.items()},
            })
        report['defense'][str(seed)] = entry
    report['truncation_analysis'] = truncation_analysis(out)
    write(out / 'partial_analysis.json', report)
    summary = {k: v for k, v in report.items()
               if k not in ('normal_results', 'hb_results', 'truncation_analysis')}
    summary['truncation_summary'] = report['truncation_analysis']['summary']
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
