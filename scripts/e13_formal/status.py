"""Concise human-readable status for E13 periodic reports (read-only)."""
import argparse
import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

from design import read, selection

BJ = timezone(timedelta(hours=8))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    now = datetime.now(BJ)
    start = read(out / 'run_start.json')
    t0 = datetime.fromisoformat(start['start_beijing'])
    end = datetime.fromisoformat(start['planned_end_beijing'])
    print(f"Beijing {now.isoformat(timespec='seconds')} | elapsed "
          f"{(now - t0).total_seconds()/3600:.2f}h | remaining "
          f"{max(0.0, (end - now).total_seconds()/3600):.2f}h")
    print('GPUs:')
    try:
        print(subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,memory.used,memory.total,utilization.gpu',
             '--format=csv,noheader'], text=True).strip())
    except Exception as error:  # noqa: BLE001
        print('  error', error)
    print('Training:')
    for path in sorted(out.glob('s*/*/status.json')):
        status = read(path)
        history = status['history']
        best, stale = selection(history)
        speed = sum(row['seconds'] for row in history[-10:]) / min(10, len(history))
        final_path = path.parent / 'final.json'
        final = read(final_path) if final_path.exists() else None
        vals = [row['val'] for row in history if row['val'] is not None]
        print(f"  {path.parent.relative_to(out)} rounds={len(history)} "
              f"last_train={history[-1]['train']:.4f} last_val="
              f"{vals[-1] if vals else None} best_round={best['round'] if best else None} "
              f"best_val={best['val'] if best else None} stale={stale} "
              f"target={status['target']} sec_per_round={speed:.1f} "
              f"eta_to_target_s={(status['target']-len(history))*speed:.0f} "
              f"final={final}")
    outputs = out / 'outputs'
    generated = len(list(outputs.glob('*/*/*/generated.json')))
    scored = len(list(outputs.glob('*/*/*/result.json')))
    partial = len([p for p in outputs.glob('*/*/*/chunks') if p.is_dir() and any(p.iterdir())])
    print(f"Evaluation: generated_marks={generated} result_json={scored} partial_chunk_dirs={partial} "
          "(expected 132 cells)")
    queue = sorted(p.relative_to(out / 'queue') for p in (out / 'queue').glob('*/*.json'))
    print(f"Queue tickets ({len(queue)}): {[str(x) for x in queue]}")
    gen_marks = sorted(str(p.parent.relative_to(outputs)) for p in outputs.glob('*/*/*/generated.json'))
    results = sorted(str(p.parent.relative_to(outputs)) for p in outputs.glob('*/*/*/result.json'))
    print('Generated:', gen_marks)
    print('Results:', results)
    branch = subprocess.check_output(['git', 'branch', '--show-current'], text=True).strip()
    head = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], text=True).strip()
    local = subprocess.check_output(['git', 'rev-parse', f'{head}'], text=True).strip()
    try:
        remote = subprocess.check_output(['git', 'rev-parse', f'origin/{branch}'], text=True).strip()
    except Exception:  # noqa: BLE001
        remote = 'unknown'
    print(f"Git: branch={branch} head={head} remote_synced={local == remote}")


if __name__ == '__main__':
    main()
