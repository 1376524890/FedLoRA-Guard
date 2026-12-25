#!/usr/bin/env python3
"""持久优化循环执行器（stdlib）：读取 optimization/queue.json 顺序执行任务，写心跳/结果日志。
任务 schema: {"id","cmd":[argv...],"log":"path","expect":["path"],"note":""}
队列文件由 Claude 或自动策略更新；空队列时保持心跳并等待（可配置 --exit-on-empty）。
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time, traceback
from pathlib import Path
ROOT = Path('/home/marktom/FedLoRA-Guard-sbh')
REP = ROOT/'reports/e11_task3_single_branch_harmless_20261225'
OPT = REP/'optimization'
QUEUE = OPT/'queue.json'
STATE = OPT/'state.json'
HEART = OPT/'heartbeat.json'
LOCK = OPT/'opt_loop.pid'
LOG = REP/'logs'/'opt_loop.log'

def now(): return time.strftime('%Y-%m-%d %H:%M:%S')
def jread(p, default):
    try: return json.loads(Path(p).read_text())
    except Exception: return default
def jwrite(p, obj):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(p)+'.tmp'); tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1)); tmp.replace(p)

def log(msg):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open('a', encoding='utf-8') as f: f.write(f"[{now()}] {msg}\n")
    print(f"[{now()}] {msg}", flush=True)

def pid_alive(pid):
    try:
        os.kill(int(pid), 0); return True
    except Exception: return False

def run_task(task):
    logf = ROOT/task.get('log','reports/e11_task3_single_branch_harmless_20261225/logs/opt_task.log')
    logf.parent.mkdir(parents=True, exist_ok=True)
    t0=time.time()
    with logf.open('a', encoding='utf-8') as fh:
        fh.write(f"\n===== [{now()}] TASK {task.get('id')} START: {task.get('cmd')}\n")
        p = subprocess.Popen(task['cmd'], cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT)
        while p.poll() is None:
            jwrite(HEART, {'ts': now(), 'unix': time.time(), 'pid': os.getpid(), 'current': task.get('id'),
                           'task_elapsed_s': round(time.time()-t0,1), 'queue_remaining': None})
            time.sleep(3)
        rc = p.returncode
    expect = task.get('expect') or []
    missing = [e for e in expect if not (ROOT/e).exists()]
    status = 'done' if rc == 0 and not missing else 'failed'
    log(f"task {task.get('id')} {status} rc={rc} missing={missing} elapsed={time.time()-t0:.1f}s")
    return status, rc, missing

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exit-on-empty', action='store_true')
    ap.add_argument('--max-tasks', type=int, default=0)
    args = ap.parse_args()
    OPT.mkdir(parents=True, exist_ok=True)
    jwrite(LOCK, {'pid': os.getpid(), 'started': now()})
    st = jread(STATE, {'status': 'idle', 'iteration': 0})
    completed = 0
    try:
        while True:
            q = jread(QUEUE, {'tasks': []})
            tasks = q.get('tasks', [])
            pending = [t for t in tasks if t.get('status','pending') == 'pending']
            if not pending:
                jwrite(HEART, {'ts': now(), 'unix': time.time(), 'pid': os.getpid(), 'current': None,
                               'queue_remaining': 0, 'note': 'idle'})
                if args.exit_on_empty:
                    break
                time.sleep(10)
                continue
            task = pending[0]
            task['status'] = 'running'; task['started'] = now()
            jwrite(QUEUE, q)
            jwrite(HEART, {'ts': now(), 'unix': time.time(), 'pid': os.getpid(), 'current': task.get('id'), 'queue_remaining': len(pending)})
            log(f"start task {task.get('id')}: {task.get('note','')}")
            try:
                status, rc, missing = run_task(task)
            except Exception as e:
                status, rc, missing = 'failed', -1, []
                log(f"task {task.get('id')} EXCEPTION {type(e).__name__}: {e}\n{traceback.format_exc()}")

            # reload queue before marking
            q = jread(QUEUE, {'tasks': []})
            for t in q.get('tasks', []):
                if t.get('id') == task.get('id'):
                    t['status'] = status; t['finished'] = now(); t['rc'] = rc; t['missing'] = missing
            jwrite(QUEUE, q)
            st = jread(STATE, {'iteration': 0}); st['iteration'] = int(st.get('iteration',0))+1
            st['last_task'] = task.get('id'); st['last_status'] = status; st['updated'] = now()
            st.setdefault('results', {})[task.get('id')] = {'status': status, 'rc': rc, 'finished': now(), 'log': task.get('log')}
            jwrite(STATE, st)
            completed += 1
            if args.max_tasks and completed >= args.max_tasks:
                break
    finally:
        try: LOCK.unlink(missing_ok=True)
        except Exception: pass
        jwrite(HEART, {'ts': now(), 'unix': time.time(), 'pid': None, 'current': None, 'note': 'loop_exit'})

if __name__ == '__main__':
    main()
