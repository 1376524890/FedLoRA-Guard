"""Concise human-readable status for E13 periodic reports (read-only).

Progress is always reported against the full 132-cell matrix (and 12 training
runs), using real artifact states from inventory.py.
"""
import argparse
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

from design import read
from inventory import STATES, SUITE_SIZES, inventory, training_inventory

BJ = timezone(timedelta(hours=8))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    now = datetime.now(BJ)
    start = read(out / 'run_start.json')
    t0 = datetime.fromisoformat(start['start_beijing'])
    print(f"Beijing {now.isoformat(timespec='seconds')} | elapsed since first start "
          f"{(now - t0).total_seconds()/3600:.2f}h")
    print('GPUs:')
    try:
        print(subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,memory.used,memory.total,utilization.gpu',
             '--format=csv,noheader'], text=True).strip())
    except Exception as error:  # noqa: BLE001
        print('  error', error)
    tr = training_inventory(out)
    print(f"Training: {tr['completed']}/{tr['total']} completed; "
          f"pending={tr['pending_runs']}")
    for entry in tr['runs']:
        speed = entry.get('seconds_per_round')
        eta = None
        if (entry.get('state') == 'in_progress_or_interrupted' and speed is not None
                and entry.get('target') is not None):
            eta = (entry['target'] - entry.get('rounds', 0)) * speed
        print(f"  {entry['run']} state={entry['state']} rounds={entry.get('rounds', 0)}/"
              f"{entry.get('target')} last_train={entry.get('last_train')} "
              f"last_val={entry.get('last_val')} best={entry.get('best_round')}/"
              f"{entry.get('best_val')} stale={entry.get('stale')} "
              f"sec_per_round={speed} eta_s={eta}")
    inv = inventory(out)
    print(f"Evaluation: verified={inv['funnel']['verified']}/{inv['total']} "
          f"scored={inv['funnel']['scored']} generated_complete="
          f"{inv['funnel']['generated_complete']} queued={inv['funnel']['queued']}/{inv['total']}")
    print('  states: ' + ' '.join(f"{s}={inv['counts'][s]}" for s in STATES))
    abbr = {'not_queued': 'nq', 'not_generated': 'ng', 'partial_generated': 'part',
            'generated': 'gen', 'scored_unverified': 'unv', 'verified': 'ver'}
    for suite in SUITE_SIZES:
        row = inv['by_suite'].get(suite, {})
        print(f"  {suite}: " + ' '.join(f"{abbr[s]}={row.get(s, 0)}" for s in STATES))
    outputs = out / 'outputs'
    results = sorted(str(p.parent.relative_to(outputs))
                     for p in outputs.glob('*/*/*/result.json'))
    print(f"Results ({len(results)}): {results}")
    branch = subprocess.check_output(['git', 'branch', '--show-current'], text=True).strip()
    head = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], text=True).strip()
    local = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    try:
        remote = subprocess.check_output(
            ['git', 'rev-parse', f'origin/{branch}'], text=True).strip()
    except Exception:  # noqa: BLE001
        remote = 'unknown'
    print(f"Git: branch={branch} head={head} remote_synced={local == remote}")


if __name__ == '__main__':
    main()
