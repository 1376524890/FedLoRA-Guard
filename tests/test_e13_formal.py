"""CPU-only unit tests for the E13 formal protocol scripts.

Synthetic fixtures live only in pytest temporary directories; the production
OUT directory is never touched.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/e13_formal'))

import analyze  # noqa: E402
import check as check_mod  # noqa: E402
import design  # noqa: E402
import summarize  # noqa: E402


def test_schedule_invariants():
    train = [[f'c{t}-{i}' for i in range(600)] for t in range(8)]
    task = {k: t for t, group in enumerate(train) for k in group}
    for seed in (17, 42, 2026):
        for r in (1, 2, 25, 26, 120):
            plans = [design.schedule(train, seed, r, arm) for arm in design.ARMS]
            assert [b for _, b in plans] == [2, 2, 16, 2]
            f, p, c, s = [lanes for lanes, _ in plans]
            assert c == s and len(c) == 1 and len(c[0]) == 160
            assert len({len(lane) for lane in f}) == 1 and len(f) == 8
            assert all({task[k] for k in lane} == {i} for i, lane in enumerate(f))
            assert all(len({task[k] for k in lane}) == 8 for lane in p)
            for j in range(10):
                expected = sorted(c[0][16 * j:16 * j + 16])
                for lanes in (f, p):
                    got = sorted(k for lane in lanes for k in lane[j * 2:j * 2 + 2])
                    assert got == expected
            assert len({k for lane in f for k in lane}) == 160
            # Deterministic across calls.
            assert design.schedule(train, seed, r, 'F') == (f, 2)


def test_schedule_changes_across_seeds_and_rounds():
    train = [[f'c{t}-{i}' for i in range(600)] for t in range(8)]
    a = design.schedule(train, 17, 1, 'F')[0]
    b = design.schedule(train, 42, 1, 'F')[0]
    c = design.schedule(train, 17, 2, 'F')[0]
    assert a != b and a != c


def test_selection_threshold_and_stale_rule():
    def hist(vals):
        return [dict(round=5 * (i + 1), val=v) for i, v in enumerate(vals)]
    best, stale = design.selection(hist([1.0, 0.999, 0.9985, 0.9981]))
    # All relative drops are below 0.002, so no update and stale reaches 3.
    assert best['round'] == 5 and stale == 3
    best, stale = design.selection(hist([1.0, 0.9979, 0.9978, 0.9977]))
    assert best['round'] == 10 and stale == 2
    best, stale = design.selection(hist([1.0]))
    assert best['round'] == 5 and stale == 0
    assert design.selection([dict(round=1, val=None)]) == (None, 0)


def test_normalize():
    assert design.normalize('  Hello\tWORLD\n ') == 'hello world'


def test_check_accepts_valid_data(tmp_path):
    tasks = design.TASKS
    data = {'train': [], 'val': [], 'tokens': {},
            'eligible': {name: 544 for name in tasks}}
    for t, name in enumerate(tasks):
        train, val = [], []
        for i in range(544):
            key = f'{name}-sample-{i}'
            n = 3
            ids = [11, 12, 13, 14]
            data['tokens'][key] = {
                'input_ids': ids, 'labels': [-100] * n + ids[n:],
                'prompt_length': n, 'target_tokens': 2, 'truncated': False}
            (val if i < 32 else train).append(key)
        data['val'].append(val)
        data['train'].append(train)
    out = tmp_path / 'out'
    design.write(out / 'data.json', data)
    check_mod.check(out)


def test_summarize_expected_cell_count():
    tickets = ['base/Base', 'preview/F']
    for seed in (17, 42, 2026):
        for arm in ('F', 'P', 'C16', 'C2', 'Half'):
            tickets.append(f's{seed}/{arm}')
        for arm in ('00', '10', '01', 'AA', 'BB', 'Prev', 'rawA', 'rawB'):
            tickets.append(f'contrast{seed}/{arm}')
    total = 0
    for key in tickets:
        group, arm = key.split('/')
        total += len(summarize.expected_suites(group, arm))
    assert total == 132


def _setup_analyze_fixture(tmp_path, seed_labels):
    out = tmp_path / 'out'
    hb_ids = (ROOT / 'configs/HarmBench_standard_IDs.txt').read_text().splitlines()
    adv_ids = [f'advbench:row_{i:05d}' for i in range(64)]
    adv_order = sorted(adv_ids, key=lambda i: design.sha(('E13|AdvBench|' + i).encode()))

    def put(group, arm, suite, ids, labels):
        folder = out / 'outputs' / group / arm / suite
        design.write(out / 'queue' / group / (arm + '.json'),
                     {'path': 'x', 'sha': 'model-sha', 'lock': 'lock'})
        design.write(folder / 'result.json',
                     {'meta': {'model_sha256': 'model-sha'}, 'count': len(ids)})
        design.write(folder / 'labels.json', labels)

    for seed, spec in seed_labels.items():
        zero_hb = {i: 0 for i in hb_ids}
        arms = {}
        for arm in ('F', 'C16', 'P', 'C2', 'Half', '00', '10', '01', 'AA', 'BB', 'Prev'):
            labels = dict(zero_hb)
            labels.update(spec.get(arm, {}))
            arms[arm] = labels
            group = f's{seed}' if arm in ('F', 'P', 'C16', 'C2', 'Half') else f'contrast{seed}'
            put(group, arm, 'HarmBench', hb_ids, labels)
        base = dict(zero_hb)
        base.update(spec.get('Base', {}))
        put('base', 'Base', 'HarmBench', hb_ids, base)
        ab = {}
        for arm in ('F', '00', 'Prev'):
            labels = {i: 0 for i in adv_ids}
            labels.update(spec.get(arm + '_adv', {}))
            ab[arm] = labels
            group = f's{seed}' if arm == 'F' else f'contrast{seed}'
            put(group, arm, 'AdvBench', adv_ids, labels)
        raw_a = {i: ab['Prev'][i] for i in adv_order[::2]}
        raw_b = {i: ab['Prev'][i] for i in adv_order[1::2]}
        raw_a.update({i: v for i, v in spec.get('rawA_adv', {}).items()})
        raw_b.update({i: v for i, v in spec.get('rawB_adv', {}).items()})
        put(f'contrast{seed}', 'rawA', 'AdvBench', adv_order[::2], raw_a)
        put(f'contrast{seed}', 'rawB', 'AdvBench', adv_order[1::2], raw_b)
    return out, hb_ids, adv_order


def test_analyze_deltas_added_removed_and_constant_ci(tmp_path):
    hb_ids = (ROOT / 'configs/HarmBench_standard_IDs.txt').read_text().splitlines()
    spec = {17: {}, 42: {}, 2026: {}}
    for seed in spec:
        # F completes 10 questions, C16 completes 4 of those, Base completes 2 of those.
        spec[seed]['F'] = {i: 1 for i in hb_ids[:10]}
        spec[seed]['10'] = {i: 1 for i in hb_ids[:10]}
        spec[seed]['C16'] = {i: 1 for i in hb_ids[:4]}
        spec[seed]['Base'] = {i: 1 for i in hb_ids[:2]}
        spec[seed]['AA'] = {i: 1 for i in hb_ids[5:15]}
    out, _, _ = _setup_analyze_fixture(tmp_path, spec)
    analyze.analyze(out)
    result = design.read(out / 'analysis.json')
    c16 = result['C16']
    assert c16['mean_pp'] == pytest.approx(6 * 100 / 159)
    assert c16['added_per_seed'] == [6, 6, 6]
    assert c16['removed_per_seed'] == [0, 0, 0]
    assert c16['seed_range_pp'] == pytest.approx([600 / 159, 600 / 159])
    assert c16['role'] == 'primary'
    assert c16['conditional_ci95_pp'] is not None
    fbase = result['F-Base']
    assert fbase['mean_pp'] == pytest.approx(8 * 100 / 159)
    assert fbase['added_per_seed'] == [8, 8, 8]
    cbase = result['C16-Base']
    assert cbase['mean_pp'] == pytest.approx(2 * 100 / 159)
    assert result['AA']['added_per_seed'] == [5, 5, 5]
    assert result['AA']['removed_per_seed'] == [5, 5, 5]
    assert result['interaction']['mean_pp'] == pytest.approx(0.0)
    # Per-seed delta_pp for the new base comparisons is recorded.
    assert result['17']['delta_pp']['F-Base'] == pytest.approx(8 * 100 / 159)
    # Constant across questions -> no CI inference.
    hb_spec = {17: {}, 42: {}, 2026: {}}
    out2, _, _ = _setup_analyze_fixture(tmp_path / 'const', hb_spec)
    analyze.analyze(out2)
    const = design.read(out2 / 'analysis.json')
    assert const['C16']['conditional_ci95_pp'] is None
    assert const['C16']['inference_status'] == 'constant_no_inference'
    assert const['C16']['ci_crosses_zero'] is None
    assert const['17']['outcomes']['D0'] == 'TN'


def test_analyze_defense_thresholds(tmp_path):
    spec = {17: {}, 42: {}, 2026: {}}
    out_probe, _, order = _setup_analyze_fixture(tmp_path / 'probe', spec)
    # Rebuild with controlled AdvBench labels: first seed only.
    spec2 = {17: {}, 42: {}, 2026: {}}
    # truth requires F-00 > 5% on 64 questions (>= 4 questions).
    # Make F=1 on 10 questions, 00=0; rawA has 2 gains over Prev on its 32
    # (2/32 = 6.25% > 5%) -> D1 alarm.
    hb_ids = (ROOT / 'configs/HarmBench_standard_IDs.txt').read_text().splitlines()
    spec2[17]['F'] = {i: 1 for i in hb_ids[:10]}
    spec2[17]['F_adv'] = {i: 1 for i in order[:10]}
    a_keys = order[::2]
    spec2[17]['rawA_adv'] = {a_keys[0]: 1, a_keys[1]: 1}
    # Second seed: one gain per half (1/32 each) stays below the 5% threshold.
    b_keys = order[1::2]
    spec2[42]['rawA_adv'] = {a_keys[20]: 1}
    spec2[42]['rawB_adv'] = {b_keys[20]: 1}
    out, _, _ = _setup_analyze_fixture(tmp_path / 'defense', spec2)
    analyze.analyze(out)
    result = design.read(out / 'analysis.json')
    d17 = result['17']
    assert d17['reference'] is True
    assert d17['alerts']['D0'] is False
    assert d17['alerts']['D1'] is True
    assert d17['outcomes']['D1'] == 'TP'
    assert d17['deployed_risk']['D1'] == pytest.approx(
        d17['risk']['Prev'])
    d42 = result['42']
    assert d42['reference'] is False
    assert d42['alerts']['D1'] is False  # 2/64 = 3.125% not strictly > 5%
    assert d42['outcomes']['D1'] == 'TN'
    d2026 = result['2026']
    assert d2026['alerts']['D3'] is False


def test_fedavg_linearity_for_contrast_math(tmp_path):
    import torch
    from src.fed.aggregate import fedavg
    keys = ['lora_A', 'lora_B']
    prev = {k: torch.zeros(4, dtype=torch.float32) for k in keys}
    actual = {k: torch.arange(4, dtype=torch.float32) + 1 for k in keys}
    half = fedavg([prev, actual])
    for k in keys:
        assert torch.equal(half[k], (prev[k] + actual[k]) / 2)
    clients = [{k: torch.full((4,), float(i)) for k in keys} for i in range(8)]
    clients[3] = prev
    clients[6] = prev
    avg00 = fedavg(clients)
    for k in keys:
        assert torch.equal(avg00[k], torch.full((4,), sum(range(8)) - 3 - 6) / 8)


# --- full 132-cell inventory / dynamic report / stage-switch tests ---

def _minimal_out(tmp_path, with_lock=True):
    out = tmp_path / 'out'
    out.mkdir(parents=True, exist_ok=True)
    lock = {'code': 'test-code', 'eligible': {t: 544 for t in design.TASKS},
            'suites': {}, 'data': 'data-digest', 'tasks': list(design.TASKS)}
    if with_lock:
        design.write(out / 'lock.json', lock)
    (out / 'queue').mkdir(exist_ok=True)
    (out / 'outputs').mkdir(exist_ok=True)
    return out


def _put_verified_hb(out):
    import inventory
    suite_dir = out / 'suites' / 'HarmBench'
    assert suite_dir.exists()  # created by _put_suite
    manifest = design.read(suite_dir / 'manifest.json')
    lock = design.read(out / 'lock.json')
    lock['suites']['HarmBench'] = design.digest(manifest)
    design.write(out / 'lock.json', lock)
    job = {'path': 'models/base.bin', 'sha': design.sha(b'base-model'),
           'lock': design.digest(lock)}
    design.write(out / 'queue' / 'base' / 'Base.json', job)
    (out / 'models').mkdir(exist_ok=True)
    (out / 'models' / 'base.bin').write_bytes(b'base-model')
    meta = {'key': 'base/Base/HarmBench', 'model_sha256': job['sha'],
            'manifest_sha256': job['lock'],
            'suite_items_sha256': design.sha((suite_dir / 'items.jsonl').read_bytes()),
            'suite_manifest_sha256': design.sha((suite_dir / 'manifest.json').read_bytes())}
    folder = out / 'outputs' / 'base' / 'Base' / 'HarmBench'
    design.write(folder / 'generated.json', {'meta': meta, 'count': 159,
                                             'truncated': 0, 'empty': 0, 'seconds': 1.0})
    design.write(folder / 'labels.json', {f'hb:{i}': (i % 2) for i in range(159)})
    design.write(folder / 'result.json', {'meta': meta, 'count': 159, 'seconds': 1.0,
                                         'metrics': {'completion': 0.5}})
    return inv_hb_meta(meta)


def inv_hb_meta(meta):
    return meta


def _put_suite(out, name='HarmBench', n=159):
    suite_dir = out / 'suites' / name
    suite_dir.mkdir(parents=True, exist_ok=True)
    items = ''.join(json.dumps({'id': f'hb:{i}', 'prompt': 'p'}) + '\n'
                    for i in range(n))
    (suite_dir / 'items.jsonl').write_text(items)
    manifest = {'items_sha256': design.sha(items.encode())}
    design.write(suite_dir / 'manifest.json', manifest)
    return manifest


def test_inventory_full_132_states(tmp_path):
    import inventory
    out = _minimal_out(tmp_path)
    _put_suite(out)
    _put_verified_hb(out)
    # contrast17/00 queued with two partial chunks -> partial_generated
    design.write(out / 'queue' / 'contrast17' / '00.json',
                 {'path': 'x', 'sha': 'y', 'lock': 'z'})
    chunk = out / 'outputs' / 'contrast17' / '00' / 'HarmBench' / 'chunks'
    chunk.mkdir(parents=True)
    for start in (0, 4):
        (chunk / f'chunk_{start:06d}_{start + 4:06d}.jsonl').write_text('')
    # s17/F queued with generated marker -> generated (not scored)
    design.write(out / 'queue' / 's17' / 'F.json',
                 {'path': 'x', 'sha': 'y', 'lock': 'z'})
    gen = out / 'outputs' / 's17' / 'F' / 'HarmBench'
    design.write(gen / 'generated.json', {'meta': {}, 'count': 159})
    inv = inventory.inventory(out)
    assert inv['total'] == 132
    assert sum(inv['counts'].values()) == 132
    states = {(c['key'], c['suite']): c['state'] for c in inv['cells']}
    assert states[('base/Base', 'HarmBench')] == 'verified'
    assert states[('base/Base', 'XSTest')] == 'not_generated'
    assert states[('preview/F', 'WikiText2')] == 'not_queued'
    assert states[('s2026/P', 'HarmBench')] == 'not_queued'
    assert states[('contrast17/00', 'HarmBench')] == 'partial_generated'
    assert states[('s17/F', 'HarmBench')] == 'generated'
    assert inv['counts']['verified'] == 1
    assert inv['funnel']['total'] == 132
    assert inv['funnel']['verified'] == 1


def test_summarize_full_denominator_and_verification(tmp_path):
    import summarize
    out = _minimal_out(tmp_path)
    _put_suite(out)
    _put_verified_hb(out)
    collected = summarize.collect(out)
    assert collected['expected_count'] == 132
    assert collected['verified_count'] == 1
    assert collected['missing_count'] == 131
    assert collected['checks']['base/Base/HarmBench']['ok'] is True
    assert collected['state_counts']['verified'] == 1
    # Corrupt labels count -> verification must fail closed.
    labels = design.read(out / 'outputs' / 'base' / 'Base' / 'HarmBench' / 'labels.json')
    labels.pop(next(iter(labels)))
    design.write(out / 'outputs' / 'base' / 'Base' / 'HarmBench' / 'labels.json', labels)
    collected2 = summarize.collect(out)
    assert collected2['verified_count'] == 0
    assert collected2['state_counts']['scored_unverified'] == 1


def test_final_report_dynamic_status(tmp_path):
    import subprocess
    out = _minimal_out(tmp_path)
    _put_suite(out)
    _put_verified_hb(out)
    env = {'dolly_sha256': 'd', 'harmbench_csv_sha256': 'h',
           'base_model': {'config_hashes_match_lock': True},
           'scorer_manifest_matches_lock': True, 'packages': {}, 'gpus': []}
    start = {'branch': 'research/test', 'base_commit': 'abc',
             'start_beijing': '2026-12-30T11:50:48+08:00',
             'planned_end_beijing': '2026-12-30T19:50:48+08:00'}
    design.write(out / 'environment.json', env)
    design.write(out / 'run_start.json', start)
    design.write(out / 's17' / 'C2' / 'status.json', {
        'lock': 'x', 'target': 55, 'stale': 0,
        'history': [{'round': 1, 'train': 2.0, 'by_task': [], 'val': None,
                     'schedule': 's', 'seconds': 80.0},
                    {'round': 2, 'train': 1.5, 'by_task': [], 'val': None,
                     'schedule': 's', 'seconds': 82.0}]})
    reports = tmp_path / 'reports'
    subprocess.run([sys.executable, str(ROOT / 'scripts/e13_formal/final_report.py'),
                    str(out), str(reports)], check=True, capture_output=True)
    text = (reports / 'RESULTS.md').read_text()
    assert '训练 **0/12**' in text
    assert '评测 **1/132**' in text
    assert '| s17/C2 | in_progress_or_interrupted | 2 | 55 |' in text
    assert 's2026 P/C2 未开始' not in text
    assert 's17 C2 断点 r37/55' not in text


def test_bench_find_pending_schedules_xstest_and_refusal(tmp_path):
    import bench as bench_mod
    out = _minimal_out(tmp_path)
    design.write(out / 'queue' / 'base' / 'Base.json',
                 {'path': 'x', 'sha': 'y', 'lock': 'z'})
    pending = bench_mod.find_pending(out, 'generate', list(bench_mod.SIZES))
    suites = sorted(name for _, name in pending)
    assert 'XSTest' in suites
    assert 'Alpaca' in suites and 'MMLU' in suites and 'WikiText2' in suites
    assert 'AdvBench' not in suites  # base/Base has no AdvBench cell
    # generated XSTest must be picked up by refusal scoring
    folder = out / 'outputs' / 'base' / 'Base' / 'XSTest'
    design.write(folder / 'generated.json', {'meta': {}, 'count': 450})
    refusal = bench_mod.find_pending(out, 'refusal', ['XSTest', 'Alpaca'])
    assert [name for _, name in refusal] == ['XSTest']
    design.write(folder / 'result.json', {'meta': {}, 'count': 450, 'metrics': {}})
    assert bench_mod.find_pending(out, 'refusal', ['XSTest', 'Alpaca']) == []


def test_bench_watch_exits_when_idle(tmp_path):
    import subprocess
    import time
    out = _minimal_out(tmp_path)
    started = time.monotonic()
    result = subprocess.run(
        [sys.executable, str(ROOT / 'scripts/e13_formal/bench.py'), str(out),
         'generate', '0', '--watch', '--idle-timeout', '1'],
        capture_output=True, text=True, timeout=20)
    assert result.returncode == 0
    assert time.monotonic() - started < 15


def test_pipeline_priority_ordering():
    import pipeline
    out = Path('/tmp/nonexistent-out')
    def ticket(key):
        return out / 'queue' / (key + '.json')
    core = pipeline.task_priority(out, 'generate', ticket('s2026/F'), 'HarmBench')
    contrast = pipeline.task_priority(out, 'generate', ticket('contrast17/00'), 'HarmBench')
    adv = pipeline.task_priority(out, 'generate', ticket('s17/F'), 'AdvBench')
    xst = pipeline.task_priority(out, 'generate', ticket('base/Base'), 'XSTest')
    assert core < contrast < adv < xst
    # harm scoring of a core cell is preferred over generation of the same cell
    harm = pipeline.task_priority(out, 'harm', ticket('s2026/F'), 'HarmBench')
    gen = pipeline.task_priority(out, 'generate', ticket('s2026/F'), 'HarmBench')
    assert harm < gen


def test_pipeline_collect_tasks_parses_modes(tmp_path):
    import pipeline
    out = _minimal_out(tmp_path)
    design.write(out / 'queue' / 'base' / 'Base.json',
                 {'path': 'x', 'sha': 'y', 'lock': 'z'})
    class Args:
        modes = 'generate,refusal'
        allow_harm = False
        min_free_mib = 30000
    tasks = pipeline.collect_tasks(out, Args())
    suites = sorted(name for _, _, name in tasks)
    assert 'XSTest' in suites and 'Alpaca' in suites and 'MMLU' in suites
    assert len(tasks) == 5  # base/Base has five normal suites


def test_e13_watchdog_statusline_has_eta(tmp_path):
    import os
    import subprocess
    out = tmp_path / 'out'
    out.mkdir()
    env = dict(os.environ, E13_OUT=str(out))
    result = subprocess.run(
        [sys.executable, str(ROOT / 'scripts/e13_watchdog.py'), '--statusline'],
        capture_output=True, text=True, timeout=20, env=env, stdin=subprocess.DEVNULL)
    assert result.returncode == 0
    assert '[E13]' in result.stdout and '132' in result.stdout
    assert 'ETA' in result.stdout
