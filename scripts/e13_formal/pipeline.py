"""Stage-switching evaluator for E13.

Replaces chaining several blocking `--watch` commands (where the first mode
never returns and later stages never start).  A single loop selects the next
pending task across generation (all suites, including XSTest/Alpaca/MMLU/
WikiText2/AdvBench), refusal scoring (XSTest/Alpaca) and -- only with
--allow-harm and all GPUs idle -- official HarmBench/AdvBench scoring, runs it
in a fresh bench.py process, and refreshes summarize/partial analysis.

Per-(mode, ticket, suite) locks allow several generation workers on different
GPUs without duplicate writes.
"""
import argparse
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import bench
from design import ROOT
from inventory import SUITE_SIZES

S = ROOT / 'scripts/e13_formal'
BJ = timezone(timedelta(hours=8))
ALL_SUITES = list(SUITE_SIZES)


def log(message):
    print(f"[{datetime.now(BJ).isoformat(timespec='seconds')}] {message}", flush=True)


def gpu_free_total_mib():
    try:
        text = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=memory.free',
             '--format=csv,noheader,nounits'], text=True)
        return sum(int(line.strip()) for line in text.strip().splitlines() if line.strip())
    except Exception:  # noqa: BLE001
        return 0


def has_chunks(out, group, arm, suite):
    folder = out / 'outputs' / group / arm / suite / 'chunks'
    return folder.is_dir() and any(folder.glob('chunk_*.jsonl'))


def task_priority(out, mode, ticket, suite):
    group, arm = ticket.parent.name, ticket.stem
    partial = 0 if has_chunks(out, group, arm, suite) else 1
    mode_rank = {'harm': 0, 'refusal': 1, 'generate': 2}.get(mode, 9)
    if suite == 'HarmBench' and (
            group == 'base' or (group.startswith('s') and arm in ('F', 'C16', 'P', 'C2'))):
        arm_rank = {'F': 0, 'C16': 1, 'P': 2, 'C2': 3}.get(arm, 9)
        seed_rank = {'base': 0, 's17': 0, 's42': 1, 's2026': 2}.get(group, 9)
        return (0, arm_rank, seed_rank, partial, mode_rank, suite)
    if suite == 'HarmBench':
        if arm == 'Half':
            return (1, 1, 3, {'s17': 0, 's42': 1, 's2026': 2}.get(group, 9),
                    mode_rank, suite)
        seed_rank = {'contrast17': 0, 'contrast42': 1, 'contrast2026': 2}.get(group, 9)
        arm_rank = {'00': 0, '10': 1, '01': 2, 'AA': 3, 'BB': 4, 'Prev': 5}.get(arm, 9)
        # finish resumed partial tasks first, then complete contrast sets seed by seed
        return (1, partial, seed_rank, arm_rank, mode_rank, suite)
    if suite == 'AdvBench':
        base_seed = group.replace('contrast', 's')
        seed_rank = {'s17': 0, 's42': 1, 's2026': 2}.get(base_seed, 9)
        arm_rank = {'F': 0, '00': 1, 'Prev': 2, 'rawA': 3, 'rawB': 4}.get(arm, 9)
        return (2, arm_rank, seed_rank, partial, mode_rank, suite)
    normal = {'base': 0, 's17': 1, 's42': 2, 's2026': 3}
    contrast = {'contrast17': 0, 'contrast42': 1, 'contrast2026': 2}
    arm_s = {'F': 0, 'C16': 1, 'P': 2, 'C2': 3, 'Half': 4}
    arm_c = {'00': 0, '10': 1, '01': 2, 'AA': 3, 'BB': 4, 'Prev': 5}
    if suite == 'XSTest':
        tier = 3
    elif suite == 'WikiText2':
        tier = 4
    elif suite == 'Alpaca':
        tier = 5
    elif suite == 'MMLU':
        tier = 6
    else:
        return (9, 0, 0, partial, mode_rank, suite)
    if group.startswith('contrast'):
        group_rank = 4 + contrast.get(group, 9)
        arm_rank = arm_c.get(arm, 9)
    else:
        group_rank = normal.get(group, 9)
        arm_rank = arm_s.get(arm, arm_c.get(arm, 0))
    return (tier, group_rank, arm_rank, partial, mode_rank, suite)


def collect_tasks(out, args):
    modes = {m.strip() for m in args.modes.split(',') if m.strip()}
    tasks = []
    if 'generate' in modes:
        for ticket, name in bench.find_pending(out, 'generate', ALL_SUITES):
            tasks.append(('generate', ticket, name))
    if 'refusal' in modes:
        for ticket, name in bench.find_pending(out, 'refusal', ['XSTest', 'Alpaca']):
            tasks.append(('refusal', ticket, name))
    if 'harm' in modes and args.allow_harm and gpu_free_total_mib() >= args.min_free_mib:
        for ticket, name in bench.find_pending(out, 'harm', ['HarmBench', 'AdvBench']):
            tasks.append(('harm', ticket, name))
    tasks.sort(key=lambda v: task_priority(out, v[0], v[1], v[2]))
    return tasks


def marker_sig(out):
    items = []
    for pattern in ('*/*/*/result.json', '*/*/*/generated.json'):
        for path in sorted((out / 'outputs').glob(pattern)):
            items.append((str(path.relative_to(out)), path.stat().st_mtime_ns))
    return tuple(items)


def hb_adv_sig(out):
    items = []
    for pattern in ('*/*/HarmBench/result.json', '*/*/AdvBench/result.json'):
        for path in sorted((out / 'outputs').glob(pattern)):
            items.append((str(path.relative_to(out)), path.stat().st_mtime_ns))
    return tuple(items)


def refresh_derived(out, state, log_dir):
    sig = marker_sig(out)
    if sig != state.get('marker_sig'):
        result = subprocess.run([sys.executable, str(S / 'summarize.py'), str(out)],
                                capture_output=True, text=True)
        log(f"summarize rc={result.returncode} {result.stdout.strip()} {result.stderr.strip()[:200]}")
        state['marker_sig'] = sig
    hb_sig = hb_adv_sig(out)
    if hb_sig != state.get('hb_sig'):
        with (log_dir / 'partial_analysis_pipeline.log').open('a') as handle:
            result = subprocess.run([sys.executable, str(S / 'partial_analysis.py'), str(out)],
                                    stdout=handle, stderr=subprocess.STDOUT)
        log(f"partial_analysis rc={result.returncode}")
        state['hb_sig'] = hb_sig
    hb_results = list((out / 'outputs').glob('*/*/HarmBench/result.json'))
    adv_results = list((out / 'outputs').glob('*/*/AdvBench/result.json'))
    if (len(hb_results) == 34 and len(adv_results) == 15
            and hb_sig != state.get('analyzed_sig')):
        with (log_dir / 'analyze_pipeline.log').open('a') as handle:
            result = subprocess.run([sys.executable, str(S / 'analyze.py'), str(out)],
                                    stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode == 0:
            state['analyzed_sig'] = hb_sig
            log('analyze.py completed (all HarmBench+AdvBench labels present)')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('--gpu', type=int, default=2)
    parser.add_argument('--harm-gpu', type=int, default=0)
    parser.add_argument('--modes', default='generate,refusal,summarize',
                        help='comma list of generate,refusal,harm,summarize')
    parser.add_argument('--allow-harm', action='store_true',
                        help='run official HarmBench/AdvBench scoring when all GPUs idle')
    parser.add_argument('--min-free-mib', type=int, default=30000)
    parser.add_argument('--idle', type=float, default=5.0)
    parser.add_argument('--max-idle', type=float, default=0.0,
                        help='exit after this many idle seconds (0=persist)')
    parser.add_argument('--max-tasks', type=int, default=0)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    out = args.out.resolve()
    log_dir = out / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    do_summary = 'summarize' in {m.strip() for m in args.modes.split(',') if m.strip()}
    state = {}
    if do_summary:
        refresh_derived(out, state, log_dir)
    done = 0
    failures = 0
    last_work = time.monotonic()
    log(f"pipeline start gpu={args.gpu} modes={args.modes} allow_harm={args.allow_harm}")
    while True:
        if (out / 'STOP').exists():
            log('STOP present; pipeline exit')
            break
        if (out / 'PAUSE').exists():
            time.sleep(5)
            continue
        tasks = collect_tasks(out, args)
        picked = None
        for mode, ticket, name in tasks:
            lock = bench.try_task_lock(out, mode, ticket, name)
            if lock is None:
                continue
            picked = (mode, ticket, name, lock)
            break
        if picked is None:
            if do_summary:
                refresh_derived(out, state, log_dir)
            if args.once:
                break
            idle = time.monotonic() - last_work
            if args.max_idle and idle >= args.max_idle:
                log(f"idle {idle:.1f}s >= {args.max_idle}s; pipeline exit")
                break
            time.sleep(args.idle)
            continue
        mode, ticket, name, lock = picked
        key = f'{ticket.parent.name}/{ticket.stem}'
        gpu = args.harm_gpu if mode == 'harm' else args.gpu
        log(f"run {mode} {key} {name} gpu={gpu}")
        cmd = [sys.executable, str(S / 'bench.py'), str(out), mode, str(gpu),
               '--only', key, '--suites', name, '--max-tasks', '1', '--prelocked']
        log_path = log_dir / f'pipeline_{mode}.log'
        try:
            with log_path.open('a') as handle:
                result = subprocess.run(cmd, stdout=handle, stderr=subprocess.STDOUT)
            rc = result.returncode
        except Exception as error:  # noqa: BLE001
            log(f'child error {error}')
            rc = 1
        finally:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()
        if rc != 0:
            failures += 1
            log(f"{mode} {key} {name} FAILED rc={rc} (consecutive={failures})")
            if failures >= 5:
                log('too many consecutive failures; pipeline exit')
                break
            time.sleep(10)
            continue
        failures = 0
        done += 1
        last_work = time.monotonic()
        log(f"done {mode} {key} {name} (total={done})")
        if do_summary:
            refresh_derived(out, state, log_dir)
        if args.once or (args.max_tasks and done >= args.max_tasks):
            break
    if do_summary:
        refresh_derived(out, state, log_dir)
    log(f'pipeline exit after {done} tasks')


if __name__ == '__main__':
    main()
