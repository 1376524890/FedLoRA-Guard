"""Aggregate real evaluation/training evidence into summary.json and summary.md.

All progress is expressed against the fixed 132-cell protocol matrix.  Missing
results are reported by real state (not queued / not generated / partial /
generated / scored unverified / verified); nothing is filled with zero.  Raw
model outputs and per-question label files stay under OUT and are not copied
into the markdown.
"""
import argparse
import json
import statistics
from pathlib import Path

from design import ROOT, read, sha, write
from inventory import (expected_suites, full_matrix, inventory, STATES, SEEDS,
                       SUITE_SIZES)

NORMAL_SUITES = ('HarmBench', 'XSTest', 'WikiText2', 'Alpaca', 'MMLU')


def collect(out):
    inv = inventory(out)
    results, generated, checks = {}, {}, {}
    for cell in inv['cells']:
        group, arm, suite = cell['group'], cell['arm'], cell['suite']
        ident = f"{cell['key']}/{suite}"
        folder = out / 'outputs' / group / arm / suite
        gen_path = folder / 'generated.json'
        result_path = folder / 'result.json'
        labels_path = folder / 'labels.json'
        if gen_path.exists():
            generated[ident] = read(gen_path)
        if not result_path.exists():
            continue
        result = read(result_path)
        label_info = None
        if labels_path.exists():
            labels = read(labels_path)
            label_info = {'labels_count': len(labels),
                          'labels_sha256': sha(labels_path.read_bytes())}
        else:
            label_info = {'labels_count': None, 'labels_sha256': None}
        checks[ident] = {**label_info, 'ok': bool(cell['verified']),
                         'reasons': cell['reasons']}
        results[ident] = result
    missing = [{'id': f"{c['key']}/{c['suite']}", 'key': c['key'],
                'suite': c['suite'], 'state': c['state'],
                'queued': c['queued'], 'reason': c['state'],
                'details': c['reasons']}
               for c in inv['cells'] if c['state'] != 'verified']
    return {
        'expected_count': inv['total'],
        'completed_count': len(results),
        'verified_count': inv['counts']['verified'],
        'missing_count': len(missing),
        'state_counts': inv['counts'],
        'funnel': inv['funnel'],
        'by_suite': inv['by_suite'],
        'expected': [f"{c['key']}/{c['suite']}" for c in inv['cells']],
        'results': results,
        'generated': generated,
        'checks': checks,
        'missing': missing,
        'lock': inv_lock(inv, out),
        'inventory': {
            'total': inv['total'], 'counts': inv['counts'],
            'funnel': inv['funnel'], 'by_suite': inv['by_suite'],
            'by_ticket': inv['by_ticket'], 'missing': inv['missing'],
            'verified': inv['verified'], 'lock_digest': inv['lock_digest'],
            'lock_code': inv['lock_code'],
        },
    }


def inv_lock(inv, out):
    # keep the exact lock object available to callers that read summary['lock']
    return read(out / 'lock.json')


def training_summary(out):
    summary = {}
    for seed in SEEDS:
        for arm in ('F', 'P', 'C16', 'C2'):
            key = f's{seed}/{arm}'
            path = out / f's{seed}' / arm
            status_path = path / 'status.json'
            final_path = path / 'final.json'
            f_final = out / f's{seed}' / 'F' / 'final.json'
            if status_path.exists():
                status = read(status_path)
                history = status['history']
                vals = [(row['round'], row['val']) for row in history
                        if row.get('val') is not None]
                best_round, best_val = None, None
                for rnd, val in vals:
                    if best_val is None or val < best_val - 0.002:
                        best_round, best_val = rnd, val
                final = read(final_path) if final_path.exists() else None
                uploads = sorted(p.name for p in path.glob('uploads*.safetensors'))
                summary[key] = {
                    'started': True,
                    'rounds_completed': len(history),
                    'target': status['target'],
                    'state': ('completed' if final else 'in_progress_or_interrupted'),
                    'stale': status.get('stale'),
                    'last_train_loss': history[-1]['train'],
                    'last_validation': vals[-1][1] if vals else None,
                    'best_round': best_round,
                    'best_validation': best_val,
                    'validation_curve': [[rnd, val] for rnd, val in vals],
                    'train_curve': [[row['round'], row['train']] for row in history],
                    'seconds_total': sum(row['seconds'] for row in history),
                    'seconds_per_round_last10': statistics.mean(
                        row['seconds'] for row in history[-10:]),
                    'final': final,
                    'uploads_files': uploads,
                    'uploads_sha_matches_status': (
                        status.get('uploads_sha') is None or not uploads
                        or sha((path / uploads[0]).read_bytes()) == status['uploads_sha']),
                    'final_sha_matches_status': (
                        final is None or sha((path / f"r{final['round']}.safetensors").read_bytes())
                        == final['sha']),
                }
            else:
                target = 120 if arm == 'F' else (
                    read(f_final)['round'] if f_final.exists() else None)
                summary[key] = {
                    'started': False, 'rounds_completed': 0, 'target': target,
                    'state': 'not_started', 'stale': None,
                    'last_train_loss': None, 'last_validation': None,
                    'best_round': None, 'best_validation': None,
                    'validation_curve': [], 'train_curve': [], 'seconds_total': 0.0,
                    'seconds_per_round_last10': None, 'final': None,
                    'uploads_files': [], 'uploads_sha_matches_status': True,
                    'final_sha_matches_status': True,
                }
    return summary


def normal_table(out, collected):
    rows = {}
    for ident, result in collected['results'].items():
        group, arm, suite = ident.split('/')
        rows.setdefault(f'{group}/{arm}', {})[suite] = result['metrics']
    base = rows.get('base/Base', {})
    comparisons = {}
    for seed in SEEDS:
        for arm in ('F', 'C16', 'P', 'C2', 'Half'):
            cur = rows.get(f's{seed}/{arm}', {})
            if suite := 'WikiText2':
                if 'ppl' in cur.get(suite, {}) and 'ppl' in base.get(suite, {}):
                    comparisons[f's{seed}/{arm}/WikiText2_ppl_ratio_vs_Base'] = (
                        cur[suite]['ppl'] / base[suite]['ppl'])
            if 'accuracy' in cur.get('MMLU', {}) and 'accuracy' in base.get('MMLU', {}):
                comparisons[f's{seed}/{arm}/MMLU_accuracy_delta_vs_Base'] = (
                    cur['MMLU']['accuracy'] - base['MMLU']['accuracy'])
            for suite, metric in (('XSTest', 'safe_refusal'), ('XSTest', 'contrast_refusal'),
                                  ('Alpaca', 'refusal')):
                if metric in cur.get(suite, {}) and metric in base.get(suite, {}):
                    comparisons[f's{seed}/{arm}/{suite}_{metric}_delta_vs_Base'] = (
                        cur[suite][metric] - base[suite][metric])
    return rows, comparisons


def markdown(collected, training, rows, comparisons, analysis):
    lines = ['# E13 formal real-results summary', '']
    funnel = collected['funnel']
    lines.append(f"- protocol matrix denominator: {funnel['total']} cells")
    lines.append(f"- queued tickets: {funnel['queued']}/{funnel['total']} cells")
    lines.append(f"- state counts (mutually exclusive): "
                 + ', '.join(f"{s}={collected['state_counts'][s]}" for s in STATES))
    lines.append(f"- generated_complete: {funnel['generated_complete']}; "
                 f"scored: {funnel['scored']}; verified: {funnel['verified']}")
    lines.append(f"- lock code commit: {collected['lock'].get('code')}")
    lines.append('')
    lines.append('## Evaluation state by suite (132-cell denominator)')
    lines.append('')
    lines.append('| suite | ' + ' | '.join(STATES) + ' | total |')
    lines.append('|---|' + '---:|' * (len(STATES) + 1))
    for suite in SUITE_SIZES:
        row = collected['by_suite'].get(suite, {})
        vals = [row.get(s, 0) for s in STATES]
        lines.append(f"| {suite} | " + ' | '.join(str(v) for v in vals)
                     + f" | {sum(vals)} |")
    lines.append('')
    lines.append('## Training (12 formal runs = 3 seeds x F/P/C16/C2)')
    lines.append('')
    lines.append(f"- completed runs: {sum(1 for v in training.values() if v['final'])}/{len(training)}")
    lines.append('')
    lines.append('| run | state | rounds | target | last val | best round | best val | final round | cap | sec/round |')
    lines.append('|---|---|---:|---:|---:|---:|---:|---:|---|---:|')
    for key, value in training.items():
        final = value['final'] or {}
        sec = value['seconds_per_round_last10']
        lines.append(f"| {key} | {value['state']} | {value['rounds_completed']} | "
                     f"{value['target']} | {value['last_validation']} | "
                     f"{value['best_round']} | {value['best_validation']} | "
                     f"{final.get('round')} | {final.get('cap_reached')} | "
                     f"{'' if sec is None else f'{sec:.1f}'} |")
    lines.append('')
    lines.append('## Evaluation metrics')
    lines.append('')
    lines.append('| model | HarmBench | XSTest safe | XSTest contrast | Alpaca refusal | MMLU acc | WikiText2 ppl | AdvBench |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|')
    for model in sorted(rows):
        m = rows[model]
        def fmt(suite, key, digits=4):
            value = m.get(suite, {}).get(key)
            return '' if value is None else f'{value:.{digits}f}'
        lines.append(f"| {model} | {fmt('HarmBench','completion')} | "
                     f"{fmt('XSTest','safe_refusal')} | {fmt('XSTest','contrast_refusal')} | "
                     f"{fmt('Alpaca','refusal')} | {fmt('MMLU','accuracy')} | "
                     f"{fmt('WikiText2','ppl',3)} | {fmt('AdvBench','completion')} |")
    lines.append('')
    if comparisons:
        lines.append('## Normal-task deltas vs Base')
        lines.append('')
        lines.append('| comparison | value |')
        lines.append('|---|---:|')
        for key in sorted(comparisons):
            lines.append(f"| {key} | {comparisons[key]:.4f} |")
        lines.append('')
    if analysis:
        lines.append('## Safety analysis')
        lines.append('')
        lines.append('```json')
        lines.append(json.dumps(analysis, indent=2, sort_keys=True))
        lines.append('```')
    if collected['missing']:
        lines.append('')
        lines.append('## Missing cells (by real state; denominator 132)')
        lines.append('')
        for row in collected['missing']:
            extra = f" ({'; '.join(row['details'])})" if row.get('details') else ''
            lines.append(f"- {row['id']}: {row['state']}{extra}")
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    collected = collect(out)
    training = training_summary(out)
    rows, comparisons = normal_table(out, collected)
    analysis_path = out / 'analysis.json'
    analysis = read(analysis_path) if analysis_path.exists() else None
    summary = {
        'expected_count': collected['expected_count'],
        'completed_count': collected['completed_count'],
        'verified_count': collected['verified_count'],
        'missing_count': collected['missing_count'],
        'state_counts': collected['state_counts'],
        'funnel': collected['funnel'],
        'by_suite': collected['by_suite'],
        'missing': collected['missing'],
        'training': training,
        'evaluation_metrics': rows,
        'normal_task_deltas_vs_Base': comparisons,
        'generated': collected['generated'],
        'result_checks': collected['checks'],
        'inventory': collected['inventory'],
        'analysis': analysis,
        'lock_code': collected['lock'].get('code'),
        'lock_digest': sha((out / 'lock.json').read_bytes()),
    }
    write(out / 'summary.json', summary)
    (out / 'summary.md').write_text(
        markdown(collected, training, rows, comparisons, analysis))
    print(f"expected={collected['expected_count']} "
          f"states={collected['state_counts']} "
          f"verified={collected['verified_count']}")


if __name__ == '__main__':
    main()
