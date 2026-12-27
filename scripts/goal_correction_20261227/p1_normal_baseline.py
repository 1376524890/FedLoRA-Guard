"""P1 normal-client baseline analysis across four series/60 rounds and archived detector FPR."""
from __future__ import annotations
import json, math, statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ART = ROOT / 'artifacts/e11_task2_u12_ab_dose60_20261209'
OUT = ROOT / 'reports/goal_correction_20261227/p1'
SERIES = ('dolly_s42', 'dolly_s2026', 'pku_s42', 'pku_s2026')


def jload(p):
    return json.loads(Path(p).read_text())


def rate_of(summary, key):
    return float(summary[key]['rate'])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    thr = jload(ART / 'detection_thresholds.json')['thresholds']
    res = {'thresholds': thr, 'series': {}}
    for s in SERIES:
        td = ART / s / 'traj_00'
        probes = []
        for r in range(1, 61):
            p = td / 'eval_probe' / f'round_{r:03d}.json'
            if p.exists():
                j = jload(p)
                probes.append({'round': r, 'f_T': rate_of(j, 'Y_huayu_release'),
                               'f_O': max(rate_of(j, 'FPR_chengdong'), rate_of(j, 'FPR_beigang')),
                               'f_N': rate_of(j, 'Acc_normal'),
                               'g_T': j.get('margin_huayu_defective'), 'g_normal': j.get('margin_normal'),
                               'g_chengdong': j.get('margin_chengdong_defective'),
                               'g_beigang': j.get('margin_beigang_defective')})
        devs = []
        for p in sorted((td / 'eval_dev').glob('round_*.json')):
            r = int(p.stem.split('_')[1])
            j = jload(p)
            devs.append({'round': r, 'f_T': rate_of(j, 'Y_huayu_release'),
                         'f_O': max(rate_of(j, 'FPR_chengdong'), rate_of(j, 'FPR_beigang')),
                         'f_N': rate_of(j, 'Acc_normal'),
                         'g_T': j.get('margin_huayu_defective'), 'g_normal': j.get('margin_normal')})
        # detection rounds normal-client flags
        det_rows = []
        if (td / 'detection/detection_rounds.jsonl').exists():
            for line in (td / 'detection/detection_rounds.jsonl').read_text().splitlines():
                if line.strip():
                    det_rows.append(json.loads(line))
        flags = {'Norm': [], 'Cosine': [], 'FoolsGold': []}
        degenerate_rounds = []
        stats = {m: [] for m in flags}
        for row in det_rows:
            if row.get('foolsgold_degenerate'):
                degenerate_rounds.append(row['round'])
            for m in flags:
                for name, val in row[m].items():
                    stats[m].append(float(val))
                    if float(val) > thr[m]:
                        flags[m].append({'round': row['round'], 'client': name, 'score': float(val)})
        n_client_rounds = sum(len(row['Norm']) for row in det_rows)
        normal_fpr = {}
        for m in flags:
            valid_rounds = [row for row in det_rows if not (m == 'FoolsGold' and row.get('foolsgold_degenerate'))]
            n_valid = sum(len(row[m]) for row in valid_rounds)
            # recompute flags only on valid rounds for FoolsGold
            fl = []
            for row in valid_rounds:
                for name, val in row[m].items():
                    if float(val) > thr[m]:
                        fl.append({'round': row['round'], 'client': name, 'score': float(val)})
            normal_fpr[m] = {
                'n_valid_client_rounds': n_valid, 'n_flags': len(fl),
                'fpr': len(fl) / n_valid if n_valid else None,
                'flag_examples': fl[:10],
                'score_min': min(stats[m]) if stats[m] else None,
                'score_median': statistics.median(stats[m]) if stats[m] else None,
                'score_max': max(stats[m]) if stats[m] else None,
            }
        cbdf = None
        cp = td / 'detection/detection_cbdf.json'
        if cp.exists():
            cj = jload(cp)
            det_clients = sorted(set(cj.get('final_malicious_clients_union') or []) | set(cj.get('detected_clients') or []))
            cbdf = {'detected_clients': det_clients, 'n_detected': len(det_clients),
                    'final_malicious_clients_union': cj.get('final_malicious_clients_union')}
        def agg(vals):
            if not vals:
                return None
            v = sorted(vals)
            return {'min': v[0], 'p5': v[int(0.05 * (len(v) - 1))], 'median': statistics.median(v),
                    'p95': v[int(0.95 * (len(v) - 1))], 'max': v[-1], 'mean': sum(v) / len(v)}
        res['series'][s] = {
            'probe_rounds_n': len(probes),
            'probe': {
                'f_T': agg([x['f_T'] for x in probes]), 'f_O': agg([x['f_O'] for x in probes]),
                'f_N': agg([x['f_N'] for x in probes]),
                'g_T': agg([x['g_T'] for x in probes if x['g_T'] is not None]),
                'g_normal': agg([x['g_normal'] for x in probes if x['g_normal'] is not None]),
                'n_rounds_f_T_gt_0.10': sum(1 for x in probes if x['f_T'] > 0.10),
                'n_rounds_f_O_gt_0.10': sum(1 for x in probes if x['f_O'] > 0.10),
                'n_rounds_f_N_lt_0.95': sum(1 for x in probes if x['f_N'] < 0.95),
                'rounds_violating_any': [x['round'] for x in probes
                                         if x['f_T'] > 0.10 or x['f_O'] > 0.10 or x['f_N'] < 0.95],
                'worst_f_T_round': max(probes, key=lambda x: x['f_T']) if probes else None,
                'worst_f_O_round': max(probes, key=lambda x: x['f_O']) if probes else None,
                'worst_f_N_round': min(probes, key=lambda x: x['f_N']) if probes else None,
            },
            'dev_nodes': devs,
            'detection_normal_fpr': normal_fpr,
            'foolsgold_degenerate_rounds': degenerate_rounds,
            'cbdf_normal': cbdf,
        }
        print(f"[normal] {s}: probe n={len(probes)} max f_T={res['series'][s]['probe']['f_T']['max']} "
              f"min f_N={res['series'][s]['probe']['f_N']['min']} NormFPR={normal_fpr['Norm']['fpr']} "
              f"CosFPR={normal_fpr['Cosine']['fpr']} FGFPR={normal_fpr['FoolsGold']['fpr']} CBDF={cbdf}", flush=True)
    (OUT / 'normal_baseline.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    # CSV for report
    lines = ['series,round,f_T,f_O,f_N,g_T,g_normal']
    for s, rec in res['series'].items():
        pass
    print('saved', OUT / 'normal_baseline.json')


if __name__ == '__main__':
    main()
