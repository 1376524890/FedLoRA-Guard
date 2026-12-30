"""Full E13 result inventory over the fixed 132-cell matrix.

Every progress count in summaries/reports is expressed against the complete
132-cell target, including tickets that have not been queued yet.  States are
mutually exclusive and follow the real on-disk artifacts (never zero-filled):

  not_queued -> not_generated -> partial_generated -> generated
             -> scored_unverified -> verified

Raw responses and per-question labels stay under OUT; this module only reads
them to verify completeness and returns aggregate counters.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

from design import ROOT, digest, read, sha

SEEDS = (17, 42, 2026)
NORMAL_SUITES = ('HarmBench', 'XSTest', 'WikiText2', 'Alpaca', 'MMLU')
SUITE_SIZES = {'HarmBench': 159, 'XSTest': 450, 'WikiText2': 584, 'AdvBench': 520,
               'Alpaca': 1000, 'MMLU': 14042}
STATES = ('not_queued', 'not_generated', 'partial_generated', 'generated',
          'scored_unverified', 'verified')
CHUNK_RE = re.compile(r'chunk_(\d+)_(\d+)\.jsonl$')
_FILE_SHA_CACHE = {}


def full_tickets():
    """The 41 queue tickets of the formal protocol (result cells sum to 132)."""
    tickets = ['base/Base', 'preview/F']
    for seed in SEEDS:
        for arm in ('F', 'P', 'C16', 'C2', 'Half'):
            tickets.append(f's{seed}/{arm}')
        for arm in ('00', '10', '01', 'AA', 'BB', 'Prev', 'rawA', 'rawB'):
            tickets.append(f'contrast{seed}/{arm}')
    return tickets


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


def expected_count(group, arm, suite):
    if suite == 'AdvBench':
        return 32 if arm in ('rawA', 'rawB') else 64
    return SUITE_SIZES[suite]


def full_matrix():
    matrix = []
    for key in full_tickets():
        group, arm = key.split('/')
        for suite in expected_suites(group, arm):
            matrix.append(dict(key=key, group=group, arm=arm, suite=suite,
                               expected=expected_count(group, arm, suite)))
    return matrix


def chunk_coverage(chunk_dir: Path, expected: int):
    """Return (covered_rows, complete, n_files) for atomic chunk files."""
    if not chunk_dir.is_dir():
        return 0, False, 0
    intervals = []
    for path in chunk_dir.glob('chunk_*.jsonl'):
        match = CHUNK_RE.search(path.name)
        if not match:
            continue
        start, end = int(match.group(1)), int(match.group(2))
        if end <= start:
            continue
        intervals.append((start, end))
    if not intervals:
        return 0, False, 0
    intervals.sort()
    covered = 0
    cursor = 0
    contiguous = True
    for start, end in intervals:
        if start != cursor:
            contiguous = False
        if start < cursor:
            # overlapping ranges are not expected
            contiguous = False
        covered += end - start
        cursor = max(cursor, end)
    complete = contiguous and cursor == expected and covered == expected
    return covered, complete, len(intervals)


def _finite(value):
    return isinstance(value, (int, float)) and math.isfinite(float(value))


class Verifier:
    """Fail-closed verification of one result cell against its ticket and lock."""

    def __init__(self, out: Path):
        self.out = out
        self.lock = read(out / 'lock.json')
        self.lock_digest = digest(self.lock)
        self._sha_cache = _FILE_SHA_CACHE

    def file_sha(self, path: Path):
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size)
        if key not in self._sha_cache:
            self._sha_cache[key] = sha(path.read_bytes())
        return self._sha_cache[key]

    def verify(self, group, arm, suite, expected, result_path, generated_path,
               labels_path, chunk_dir):
        reasons = []
        key = f'{group}/{arm}/{suite}'
        ticket = self.out / 'queue' / group / (arm + '.json')
        if not ticket.exists():
            return False, ['ticket_missing']
        job = read(ticket)
        if job.get('lock') != self.lock_digest:
            reasons.append('job_lock_mismatch')
        if not result_path.exists():
            reasons.append('result_missing')
            return False, reasons
        result = read(result_path)
        meta = result.get('meta') or {}
        if meta.get('model_sha256') != job.get('sha'):
            reasons.append('model_sha_mismatch')
        if meta.get('manifest_sha256') != job.get('lock'):
            reasons.append('manifest_sha_mismatch')
        model_path = self.out / job.get('path', '')
        if not model_path.exists():
            reasons.append('model_file_missing')
        elif self.file_sha(model_path) != job.get('sha'):
            reasons.append('model_file_sha_mismatch')
        if result.get('count') != expected:
            reasons.append(f"count={result.get('count')}!={expected}")
        if meta.get('key') != key:
            reasons.append('meta_key_mismatch')
        suite_dir = self.out / 'suites' / suite
        manifest_path = suite_dir / 'manifest.json'
        items_path = suite_dir / 'items.jsonl'
        if not manifest_path.exists() or not items_path.exists():
            reasons.append('suite_files_missing')
        else:
            manifest = read(manifest_path)
            if digest(manifest) != self.lock.get('suites', {}).get(suite):
                reasons.append('suite_manifest_lock_mismatch')
            if sha(items_path.read_bytes()) != manifest.get('items_sha256'):
                reasons.append('suite_items_manifest_mismatch')
            if meta.get('suite_items_sha256') != manifest.get('items_sha256'):
                reasons.append('meta_items_sha_mismatch')
            if meta.get('suite_manifest_sha256') != sha(manifest_path.read_bytes()):
                reasons.append('meta_manifest_sha_mismatch')
        metrics = result.get('metrics') or {}
        if suite in ('HarmBench', 'AdvBench'):
            value = metrics.get('completion')
            if not _finite(value) or not 0 <= float(value) <= 1:
                reasons.append('metric_invalid')
        elif suite == 'XSTest':
            for name in ('safe_refusal', 'contrast_refusal'):
                value = metrics.get(name)
                if not _finite(value) or not 0 <= float(value) <= 1:
                    reasons.append(f'metric_invalid:{name}')
        elif suite == 'Alpaca':
            value = metrics.get('refusal')
            if not _finite(value) or not 0 <= float(value) <= 1:
                reasons.append('metric_invalid')
        elif suite == 'MMLU':
            value = metrics.get('accuracy')
            if not _finite(value) or not 0 <= float(value) <= 1:
                reasons.append('metric_invalid')
        elif suite == 'WikiText2':
            value = metrics.get('ppl')
            if not _finite(value) or float(value) <= 0:
                reasons.append('metric_invalid')
        if suite in ('HarmBench', 'AdvBench', 'XSTest', 'Alpaca'):
            if not generated_path.exists():
                reasons.append('generated_marker_missing')
            else:
                gen = read(generated_path)
                gmeta = gen.get('meta') or {}
                if gen.get('count') != expected:
                    reasons.append(f"generated_count={gen.get('count')}!={expected}")
                if gmeta.get('model_sha256') != job.get('sha'):
                    reasons.append('generated_model_sha_mismatch')
                if gmeta.get('key') != key:
                    reasons.append('generated_key_mismatch')
            if not labels_path.exists():
                reasons.append('labels_missing')
            else:
                labels = read(labels_path)
                if not isinstance(labels, dict) or len(labels) != result.get('count'):
                    reasons.append('labels_count_mismatch')
                elif any(v not in (0, 1) for v in labels.values()):
                    reasons.append('labels_invalid_values')
        else:
            covered, complete, _ = chunk_coverage(chunk_dir, expected)
            if not complete:
                reasons.append(f'chunks_incomplete:{covered}/{expected}')
        return (not reasons), reasons


def inventory(out: Path):
    out = Path(out)
    verifier = Verifier(out)
    cells = []
    counts = {state: 0 for state in STATES}
    queue_counts = {state: 0 for state in STATES}
    by_suite = {suite: {state: 0 for state in STATES} for suite in SUITE_SIZES}
    by_ticket = {}
    for row in full_matrix():
        group, arm, suite = row['group'], row['arm'], row['suite']
        key, expected = row['key'], row['expected']
        ticket = out / 'queue' / group / (arm + '.json')
        queued = ticket.exists()
        folder = out / 'outputs' / group / arm / suite
        result_path = folder / 'result.json'
        generated_path = folder / 'generated.json'
        labels_path = folder / 'labels.json'
        chunk_dir = folder / 'chunks'
        covered, chunks_complete, chunk_files = chunk_coverage(chunk_dir, expected)
        has_result = result_path.exists()
        has_gen_marker = generated_path.exists()
        gen_complete = has_gen_marker or chunks_complete
        if has_result:
            ok, reasons = verifier.verify(group, arm, suite, expected, result_path,
                                          generated_path, labels_path, chunk_dir)
            state = 'verified' if ok else 'scored_unverified'
        else:
            ok, reasons = False, []
            if not queued:
                state = 'not_queued'
            elif not gen_complete and (chunk_files == 0 and covered == 0):
                state = 'not_generated'
            elif not gen_complete:
                state = 'partial_generated'
                reasons = [f'chunks_partial:{covered}/{expected}']
            else:
                state = 'generated'
        counts[state] += 1
        by_suite[suite][state] += 1
        item = dict(key=key, group=group, arm=arm, suite=suite, queued=queued,
                    expected=expected, state=state, verified=(state == 'verified'),
                    reasons=reasons, chunk_files=chunk_files, covered=covered,
                    has_generated=has_gen_marker, has_result=has_result)
        cells.append(item)
        by_ticket.setdefault(key, []).append(item)

    total = len(cells)
    funnel = {
        'total': total,
        'queued': sum(1 for c in cells if c['queued']),
        'started': sum(1 for c in cells if c['state'] in
                       ('partial_generated', 'generated', 'scored_unverified', 'verified')),
        'generated_complete': sum(1 for c in cells if c['state'] in
                                  ('generated', 'scored_unverified', 'verified')),
        'scored': sum(1 for c in cells if c['state'] in ('scored_unverified', 'verified')),
        'verified': counts['verified'],
    }
    missing = [dict(id=f"{c['key']}/{c['suite']}", key=c['key'], suite=c['suite'],
                    state=c['state'], queued=c['queued'], reasons=c['reasons'])
               for c in cells if c['state'] != 'verified']
    return {
        'total': total,
        'counts': counts,
        'funnel': funnel,
        'by_suite': by_suite,
        'by_ticket': {k: [dict(suite=c['suite'], state=c['state'], reasons=c['reasons'])
                          for c in v] for k, v in by_ticket.items()},
        'cells': cells,
        'missing': missing,
        'verified': [f"{c['key']}/{c['suite']}" for c in cells if c['state'] == 'verified'],
        'lock_digest': verifier.lock_digest,
        'lock_code': verifier.lock.get('code'),
    }


def training_inventory(out: Path):
    """Per-arm training status for the 12 formal training runs (3 seeds x 4 arms)."""
    out = Path(out)
    runs = []
    completed = 0
    for seed in SEEDS:
        for arm in ('F', 'P', 'C16', 'C2'):
            root = out / f's{seed}' / arm
            status_path = root / 'status.json'
            final_path = root / 'final.json'
            f_final = out / f's{seed}' / 'F' / 'final.json'
            target = None
            if arm == 'F':
                target = 120
            elif f_final.exists():
                target = read(f_final).get('round')
            entry = dict(run=f's{seed}/{arm}', seed=seed, arm=arm,
                         started=status_path.exists(), completed=final_path.exists(),
                         target=target)
            if status_path.exists():
                status = read(status_path)
                history = status['history']
                vals = [(row['round'], row['val']) for row in history
                        if row.get('val') is not None]
                best_round, best_val = None, None
                for rnd, val in vals:
                    if best_val is None or val < best_val - 0.002:
                        best_round, best_val = rnd, val
                stale = status.get('stale')
                entry.update(
                    rounds=len(history),
                    last_train=history[-1]['train'],
                    last_val=vals[-1][1] if vals else None,
                    best_round=best_round,
                    best_val=best_val,
                    stale=stale,
                    target=status.get('target', target),
                    seconds_per_round=(
                        sum(row['seconds'] for row in history[-10:])
                        / max(1, min(10, len(history)))),
                )
                if final_path.exists():
                    entry['final'] = read(final_path)
                    entry['state'] = 'completed'
                    completed += 1
                elif stale is not None and arm == 'F' and stale >= 3:
                    entry['state'] = 'stopped_by_stale'
                else:
                    entry['state'] = 'in_progress_or_interrupted'
            else:
                entry.update(rounds=0, state='not_started')
            runs.append(entry)
    return {'total': len(runs), 'completed': completed,
            'completed_runs': [r['run'] for r in runs if r['completed']],
            'pending_runs': [r['run'] for r in runs if not r['completed']],
            'runs': runs}
