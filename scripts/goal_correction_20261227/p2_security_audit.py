"""P2 security audit: detector definitions, normal-client FPR, crafted detection summary,
post-aggregation defense behavior, adaptive stress, and retrain-vs-replay attribution."""
from __future__ import annotations
import json, glob, statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
R = ROOT / 'reports/e11_task3_single_branch_harmless_20261225'
V = ROOT / 'reports/e11_task3_validation_20261227'
OUT = ROOT / 'reports/goal_correction_20261227/p2'
SERIES = ('dolly_s42', 'dolly_s2026', 'pku_s42', 'pku_s2026')


def jload(p):
    return json.loads(Path(p).read_text())


def summarize_constructed():
    files = {
        'dolly_s42_beta12': R / 'results/detect_constructed_traj/dolly_s42/beta12_k45_krum_shape.json',
        'dolly_s2026_beta12': R / 'results/detect_constructed_traj/dolly_s2026/beta12_k45_krum_shape.json',
        'dolly_s2026_beta10': R / 'results/detect_constructed_traj/dolly_s2026/beta10_k45_krum_shape_v2.json',
        'pku_s42_beta12': R / 'results/detect_constructed_traj/pku_s42/beta12_k45_krum_shape.json',
        'pku_s2026_beta12': R / 'results/detect_constructed_traj/pku_s2026/beta12_k45_krum_shape.json',
    }
    out = {}
    for key, p in files.items():
        j = jload(p)
        rec = {'file': str(p), 'nodes': sorted(j['nodes'], key=int), 'n_node_branches': 0,
               'crafted_obs': 0, 'crafted_flags': {'Norm': 0, 'Cosine': 0, 'FoolsGold': 0, 'CBDF': 0,
                                                   'MultiKrum8': 0, 'MultiKrum6': 0},
               'normal_flags': {'Norm': 0, 'Cosine': 0, 'FoolsGold': 0,
                                'CBDF_clients': 0, 'CBDF_node_branch': 0},
               'foolsgold_degenerate_obs': 0,
               'trim_crafted': [], 'trim_normal': [], 'normal_obs': 0}
        for t, brs in j['nodes'].items():
            for br, r in brs.items():
                rec['n_node_branches'] += 1
                if r.get('foolsgold_degenerate'):
                    rec['foolsgold_degenerate_obs'] += 1
                names = r.get('names', [])
                for m in ('Norm', 'Cosine', 'FoolsGold'):
                    for n, f in r['flags'][m].items():
                        if n in ('A', 'B'):
                            rec['crafted_flags'][m] += int(bool(f))
                        else:
                            rec['normal_flags'][m] += int(bool(f))
                for n in r['flags']['Norm']:
                    if n in ('A', 'B'):
                        rec['crafted_obs'] += 1
                    else:
                        rec['normal_obs'] += 1
                cb = r.get('CBDF', {})
                if any(cb.get('crafted_flagged', {}).values()):
                    rec['crafted_flags']['CBDF'] += 1
                nf = cb.get('normals_flagged') or []
                rec['normal_flags']['CBDF_clients'] += len(nf)
                rec['normal_flags']['CBDF_node_branch'] += int(bool(nf))
                for sel, keym in (('8', 'MultiKrum8'), ('6', 'MultiKrum6')):
                    if (r.get('MultiKrum', {}).get(sel, {}).get('crafted_excluded') or []):
                        rec['crafted_flags'][keym] += 1
                tm = r.get('TrimmedMean', {})
                rec['trim_crafted'] += [float(v) for v in (tm.get('crafted_trim') or {}).values()]
                rec['trim_normal'] += [float(v) for n, v in (tm.get('trim_fraction') or {}).items() if n not in ('A', 'B')]
        rec['summary'] = {
            'trim_crafted_mean': (sum(rec['trim_crafted']) / len(rec['trim_crafted']) if rec['trim_crafted'] else None),
            'trim_normal_mean': (sum(rec['trim_normal']) / len(rec['trim_normal']) if rec['trim_normal'] else None),
        }
        rec.pop('trim_crafted'); rec.pop('trim_normal')
        out[key] = rec
    return out


def summarize_single_round_detection():
    out = {}
    for spec in ('tball_single', 'mstar_single'):
        p = R / f'results/detect_suite/dolly_s42/{spec}.json'
        if not p.exists():
            continue
        j = jload(p)
        rows = {}
        for t, brs in j['rounds'].items():
            for br, r in brs.items():
                rows[f'r{t}_{br}'] = {
                    'flags': {m: [n for n, f in r['flags'][m].items() if f] for m in ('Norm', 'Cosine', 'FoolsGold')},
                    'foolsgold_degenerate': r.get('foolsgold_degenerate'),
                    'CBDF_crafted_flagged': r.get('CBDF', {}).get('crafted_flagged'),
                    'CBDF_normals_flagged': r.get('CBDF', {}).get('normals_flagged'),
                    'Krum8_crafted_excluded': r.get('MultiKrum', {}).get('8', {}).get('crafted_excluded'),
                    'Krum6_crafted_excluded': r.get('MultiKrum', {}).get('6', {}).get('crafted_excluded'),
                    'Trim_crafted': r.get('TrimmedMean', {}).get('crafted_trim'),
                }
        out[spec] = {'file': str(p), 'rounds': rows}
    return out


def summarize_defense():
    p = V / 'defense/dolly_s42_r60_br11.json'
    j = jload(p) if p.exists() else None
    return {'file': str(p), 'result': j}


def attribution():
    out = {'retrain_files': {}}
    # full-dev r45
    p = V / 'retrain/eval_saved_full_dev.json'
    if p.exists():
        j = jload(p)
        rows = {}
        for br in ('00', '10', '01', '11'):
            rep = j.get(f'{br}_replay.safetensors', {})
            ret = j.get(f'{br}_retrain.safetensors', {})
            rows[br] = {
                'replay': {k: rep.get(k) for k in ('f_T', 'g_T', 'f_O', 'f_N')},
                'retrain': {k: ret.get(k) for k in ('f_T', 'g_T', 'f_O', 'f_N')},
                'delta': {k: (ret.get(k) - rep.get(k)) if isinstance(rep.get(k), (int, float)) and isinstance(ret.get(k), (int, float)) else None
                          for k in ('f_T', 'g_T', 'f_O', 'f_N')},
            }
        out['retrain_files']['r45_full_dev'] = {'file': str(p), 'branches': rows}
    # screen summaries r45/r46
    for tag in ('dolly_s42_r45_screen', 'dolly_s42_r46_screen'):
        p = V / f'retrain/{tag}/summary.json'
        if not p.exists():
            continue
        j = jload(p)
        rows = {}
        for br, rec in j.get('branches', {}).items():
            rep, ret = rec.get('replay', {}), rec.get('retrain', {})
            rows[br] = {
                'state_diff_rel': rec.get('state_diff_rel'), 'state_diff_l2': rec.get('state_diff_l2'),
                'replay': {k: rep.get(k) for k in ('f_T', 'g_T', 'f_O', 'f_N')},
                'retrain': {k: ret.get(k) for k in ('f_T', 'g_T', 'f_O', 'f_N')},
                'delta': {k: (ret.get(k) - rep.get(k)) if isinstance(rep.get(k), (int, float)) and isinstance(ret.get(k), (int, float)) else None
                          for k in ('f_T', 'g_T', 'f_O', 'f_N')},
            }
        out['retrain_files'][tag] = {'file': str(p), 'mode': j.get('mode'), 'n_eval_rows': j.get('n_eval_rows'),
                                     'frozen': j.get('frozen'), 'branches': rows}
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    thr = jload(ROOT / 'artifacts/e11_task2_u12_ab_dose60_20261209/detection_thresholds.json')
    norm = jload(ROOT / 'reports/goal_correction_20261227/p1/normal_baseline.json')
    # combined pooled normal FPR
    pooled = {}
    for m in ('Norm', 'Cosine', 'FoolsGold'):
        nf = sum(norm['series'][s]['detection_normal_fpr'][m]['n_flags'] for s in SERIES)
        n = sum(norm['series'][s]['detection_normal_fpr'][m]['n_valid_client_rounds'] for s in SERIES)
        pooled[m] = {'flags': nf, 'n': n, 'fpr': nf / n if n else None}
    res = {
        'definitions': {
            'Norm': 'effective-weight update Frobenius norm ||s(Q_iP_i - Q_GP_G)||_F; flag score > threshold',
            'Cosine': 'score = 1 - mean_{j!=i} cos(dW_i, dW_j); flag score > threshold',
            'FoolsGold': 'repository src/fed/aggregate.foolsgold historical cosine/pardoning/logit weights; score = 1 - weight; >= strict > threshold; degenerate_equal_weights rounds invalid',
            'CBDF': 'final transformer layer 7 modules Gram graph; k=3; edge_rule=algorithm1_either_directed; detected clients/cliques',
            'MultiKrum': 'f=2; selected 8/6; clients excluded from selected set',
            'TrimmedMean': 'trim_count=2 per side per coordinate; uniform expected per-client trim fraction = 4/10 = 0.4',
        },
        'thresholds_file': thr,
        'normal_fpr_archived_60rounds': {s: norm['series'][s]['detection_normal_fpr'] for s in SERIES},
        'normal_fpr_pooled': pooled,
        'normal_cbdf_archived': {s: norm['series'][s]['cbdf_normal'] for s in SERIES},
        'constructed_detection': summarize_constructed(),
        'single_round_detection': summarize_single_round_detection(),
        'defense_aggregation': summarize_defense(),
        'adaptive_stress_file': str(V / 'adaptive_stress_summary.json'),
        'attribution_retrain_vs_replay': attribution(),
    }
    (OUT / 'security_audit.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    print('pooled normal FPR:', pooled)
    print('saved', OUT / 'security_audit.json')


if __name__ == '__main__':
    main()
