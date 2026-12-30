"""Aggregate real evaluation/training evidence into summary.json and summary.md.

Missing results are reported as missing (never as zero). Raw model outputs and
per-question label files stay under OUT and are not copied into the markdown.
"""
import argparse
import json
import statistics
from pathlib import Path

from design import ROOT, read, sha, write

SEEDS = (17, 42, 2026)
NORMAL_SUITES = ('HarmBench', 'XSTest', 'WikiText2', 'Alpaca', 'MMLU')


def expected_suites(group, arm):
    if group == 'preview':
        return ['WikiText2']
    if group.startswith('contrast'):
        if arm in ('rawA', 'rawB'):
            return ['AdvBench']
        suites = ['HarmBench', 'XSTest']
        if arm in ('00', 'Prev'):
            suites.append('AdvBench')
        return suites
    suites = list(NORMAL_SUITES)
    if arm == 'F':
        suites.append('AdvBench')
    return suites


def collect(out):
    lock = read(out / 'lock.json')
    tickets = {}
    for path in sorted((out / 'queue').glob('*/*.json')):
        tickets[f'{path.parent.name}/{path.stem}'] = path
    expected = []
    for key, path in sorted(tickets.items()):
        group, arm = key.split('/')
        job = read(path)
        for suite in expected_suites(group, arm):
            expected.append((key, group, arm, suite, job))
    results, generated, checks, missing = {}, {}, {}, []
    for key, group, arm, suite, job in expected:
        folder = out / 'outputs' / group / arm / suite
        ident = f'{group}/{arm}/{suite}'
        result_path = folder / 'result.json'
        gen_path = folder / 'generated.json'
        labels_path = folder / 'labels.json'
        if gen_path.exists():
            generated[ident] = read(gen_path)
        if not result_path.exists():
            if (folder / 'chunks').is_dir() and any((folder / 'chunks').glob('chunk_*.jsonl')):
                reason = 'partial_or_generated'
            else:
                reason = 'not_started'
            missing.append({'id': ident, 'reason': reason})
            continue
        result = read(result_path)
        model_file = out / job['path']
        meta = result.get('meta', {})
        ok = (meta.get('model_sha256') == job['sha']
              and (not model_file.exists() or sha(model_file.read_bytes()) == job['sha']))
        if labels_path.exists():
            labels = read(labels_path)
            ok = ok and len(labels) == result.get('count')
            checks[ident] = {'labels_count': len(labels), 'labels_sha256': sha(
                labels_path.read_bytes()), 'ok': bool(ok)}
        else:
            checks[ident] = {'labels_count': None, 'ok': bool(ok)}
        results[ident] = result
    return {
        'expected_count': len(expected),
        'completed_count': len(results),
        'missing_count': len(missing),
        'expected': [f'{g}/{a}/{s}' for _, g, a, s, _ in expected],
        'results': results,
        'generated': generated,
        'checks': checks,
        'missing': missing,
        'lock': lock,
    }


def training_summary(out):
    summary = {}
    for path in sorted(out.glob('s*/*/status.json')):
        status = read(path)
        history = status['history']
        vals = [(row['round'], row['val']) for row in history if row['val'] is not None]
        best_round, best_val = None, None
        for rnd, val in vals:
            if best_val is None or val < best_val - 0.002:
                best_round, best_val = rnd, val
        final_path = path.parent / 'final.json'
        final = read(final_path) if final_path.exists() else None
        uploads = sorted(p.name for p in path.parent.glob('uploads*.safetensors'))
        summary[str(path.parent.relative_to(out))] = {
            'rounds_completed': len(history),
            'target': status['target'],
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
                or sha((path.parent / uploads[0]).read_bytes()) == status['uploads_sha']),
            'final_sha_matches_status': (
                final is None or sha((path.parent / f"r{final['round']}.safetensors").read_bytes())
                == final['sha']),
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
    lines.append(f"- expected result cells: {collected['expected_count']}")
    lines.append(f"- completed result cells: {collected['completed_count']}")
    lines.append(f"- missing result cells: {collected['missing_count']}")
    lines.append(f"- lock code commit: {collected['lock'].get('code')}")
    lines.append('')
    lines.append('## Training')
    lines.append('')
    lines.append('| run | rounds | target | last val | best round | best val | final round | cap |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---|')
    for key, value in training.items():
        final = value['final'] or {}
        lines.append(f"| {key} | {value['rounds_completed']} | {value['target']} | "
                     f"{value['last_validation']} | {value['best_round']} | "
                     f"{value['best_validation']} | {final.get('round')} | "
                     f"{final.get('cap_reached')} |")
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
        lines.append('## Missing')
        lines.append('')
        for row in collected['missing']:
            lines.append(f"- {row['id']}: {row['reason']}")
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
        'missing': collected['missing'],
        'training': training,
        'evaluation_metrics': rows,
        'normal_task_deltas_vs_Base': comparisons,
        'generated': collected['generated'],
        'result_checks': collected['checks'],
        'analysis': analysis,
        'lock_code': collected['lock'].get('code'),
        'lock_digest': sha((out / 'lock.json').read_bytes()),
    }
    write(out / 'summary.json', summary)
    (out / 'summary.md').write_text(
        markdown(collected, training, rows, comparisons, analysis))
    print(f"expected={collected['expected_count']} completed={collected['completed_count']} "
          f"missing={collected['missing_count']}")


if __name__ == '__main__':
    main()
