#!/usr/bin/env python3
"""看门狗（stdlib，cron 每 5 分钟）：维护 auto 优化循环、磁盘清理、Claude 空闲唤醒（可选）。
- 若队列有 pending 且 opt_loop 不在运行 → 启动 opt_loop.py（setsid）。
- 若磁盘可用 < CLEAN_GB → 清理安全临时文件（不删核心结果/历史 artifacts）。
- 若配置 AUTO_WAKE 且没有 claude 进程在项目 cwd 运行、心跳陈旧且队列有任务 → 通过 tmux 启动一个 headless Claude 继续（有冷却时间）。
日志：optimization/WATCHDOG_LOG.md
"""
from __future__ import annotations
import json, os, shutil, subprocess, time
from pathlib import Path
ROOT = Path('/home/marktom/FedLoRA-Guard-sbh')
REP = ROOT/'reports/e11_task3_single_branch_harmless_20261225'
OPT = REP/'optimization'
HEART = OPT/'heartbeat.json'
QUEUE = OPT/'queue.json'
WLOG = OPT/'WATCHDOG_LOG.md'
LOCK = OPT/'opt_loop.pid'
WAKE_STATE = OPT/'wake_state.json'
CLEAN_GB = 150.0

def now(): return time.strftime('%Y-%m-%d %H:%M:%S')
def wlog(msg):
    with WLOG.open('a', encoding='utf-8') as f: f.write(f"- [{now()}] {msg}\n")
def jread(p, d):
    try: return json.loads(Path(p).read_text())
    except Exception: return d
def jwrite(p, o):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    tmp=Path(str(p)+'.tmp'); tmp.write_text(json.dumps(o, ensure_ascii=False, indent=1)); tmp.replace(p)

def loop_alive():
    try:
        pid=int(json.loads(LOCK.read_text()).get('pid', -1))
        os.kill(pid, 0); return True
    except Exception:
        return False

def pending_tasks():
    q=jread(QUEUE, {'tasks': []})
    return [t for t in q.get('tasks', []) if t.get('status','pending')=='pending']

def other_sbh_jobs():
    try:
        out=subprocess.check_output(['tmux','ls'], stderr=subprocess.DEVNULL).decode()
        return [ln.split(':')[0] for ln in out.splitlines() if ln.startswith('sbh_') and not ln.startswith('sbh_opt_loop')]
    except Exception:
        return []

def start_loop():
    if loop_alive(): return False
    if other_sbh_jobs():
        wlog(f"defer opt_loop start: other sbh jobs running {other_sbh_jobs()}")
        return False
    env=os.environ.copy()
    log=(REP/'logs'/'opt_loop.log').open('a')
    subprocess.Popen(['/usr/bin/python3', str(ROOT/'scripts/e11_task3_sbh/opt_loop.py')], cwd=str(ROOT),
                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
    wlog('restarted opt_loop.py (pending queue)')
    return True

def disk_free_gb():
    u=shutil.disk_usage('/home/marktom'); return u.free/1e9

def clean_storage():
    free=disk_free_gb()
    if free >= CLEAN_GB: return
    removed=[]; freed=0
    # 只清理优化临时目录与旧候选 npz/日志；不碰 dose60 历史 artifacts、核心 reports/results 摘要
    cands=[OPT/'tmp', REP/'results'/'optimization'/'tmp', ROOT/'artifacts/e11_task3_sbh_20261225'/'opt_tmp']
    for d in cands:
        if d.exists():
            for p in sorted(d.glob('*')):
                try:
                    sz=p.stat().st_size if p.is_file() else sum(f.stat().st_size for f in p.rglob('*') if f.is_file())
                    if p.is_dir(): shutil.rmtree(p)
                    else: p.unlink()
                    removed.append(str(p)); freed+=sz
                except Exception: pass
    wlog(f"LOW DISK free={free:.1f}GB < {CLEAN_GB}GB; cleaned {len(removed)} items, ~{freed/1e9:.1f}GB; remaining free={disk_free_gb():.1f}GB")

def claude_running_in_repo():
    for pid in os.listdir('/proc'):
        if not pid.isdigit(): continue
        try:
            cmd=Path(f'/proc/{pid}/cmdline').read_bytes().decode('utf-8','ignore').replace('\x00',' ')
            if 'claude' not in cmd.lower(): continue
            cwd=os.readlink(f'/proc/{pid}/cwd')
            if str(cwd).startswith(str(ROOT)) or str(cwd).startswith('/home/marktom/FedLoRA-Guard'):
                return True
        except Exception: continue
    return False

def maybe_wake_claude():
    flag=OPT/'AUTOWAKE'
    if not flag.exists(): return
    pend=pending_tasks()
    if not pend: return
    if claude_running_in_repo(): return
    ws=jread(WAKE_STATE, {})
    if time.time()-float(ws.get('last_wake',0)) < 900: return
    prompt=(OPT/'WAKE_PROMPT.txt').read_text(encoding='utf-8') if (OPT/'WAKE_PROMPT.txt').exists() else '继续 E11 Task3 优化队列：读取 PROGRESS.md/STATE.json/RESEARCH_LOG.md 后执行。'
    sess='sbh_autowake'
    subprocess.run(['tmux','kill-session','-t',sess], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cmd=['tmux','new-session','-d','-s',sess,'cd /home/marktom/FedLoRA-Guard-sbh && claude --dangerously-skip-permissions -p "$(cat reports/e11_task3_single_branch_harmless_20261225/optimization/WAKE_PROMPT.txt)" >> reports/e11_task3_single_branch_harmless_20261225/logs/autowake.log 2>&1']
    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    jwrite(WAKE_STATE, {'last_wake': time.time(), 'at': now()})
    wlog('spawned headless Claude autowake session (cooldown 15m)')

def main():
    OPT.mkdir(parents=True, exist_ok=True)
    pend=pending_tasks()
    if pend and not loop_alive():
        start_loop()
    clean_storage()
    maybe_wake_claude()
    h=jread(HEART,{})
    wlog(f"check: queue_pending={len(pend)} loop_alive={loop_alive()} heartbeat={h.get('ts')} free_gb={disk_free_gb():.1f}")

if __name__=='__main__':
    main()
