"""E12 Linux worktree controller. No shell evaluation of agent or dataset output."""
import argparse
import fcntl
import json
import math
import os
import shutil
import signal
import statistics
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from audit import REPORT, ROOT, atomic, audit, read
from evidence import GROUPS, KEYS, SEEDS, SUITES, WORK, verified
from normal import FILES, MODEL, historical, locations, present

HERE = Path(__file__).resolve().parent
BRANCH = "experiment/e12-federated-lora-audit"
DOCS = ["reports/e12/PROGRESS.md", "reports/e12/ETA.md"]
BJ = timezone(timedelta(hours=8))
STOP = WORK / "STOP"
PAUSE = WORK / "PAUSE"
quit_requested = False


def timestamp():
    return datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S")


def event(kind, **data):
    with (WORK / "events.jsonl").open("a", encoding="utf-8") as f:
        print(json.dumps({"time": timestamp(), "event": kind, **data}, ensure_ascii=False), file=f)


def gpu_inventory():
    if not shutil.which("nvidia-smi"):
        return []
    p = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
    if p.returncode:
        event("smi_error", returncode=p.returncode)
        return []
    return [tuple(map(int, line.split(","))) for line in p.stdout.splitlines() if line.strip()]


def checkpoint(seed):
    _, state, receipt = locations(seed)
    info = read(receipt) if receipt.exists() else None
    if info and (info["seed"] != seed or set(info["hashes"]) != {"30", "60"} or not present(Path(info["base"]))):
        raise ValueError(f"Invalid checkpoint receipt: {seed}")
    samples = read(state)["rounds"] if state.exists() else []
    if [v["round"] for v in samples] != list(range(1, len(samples)+1)):
        raise ValueError(state)
    return dict(done=bool(info), rounds=60 if info else len(samples), reused=bool(info and info["reused"]),
                times=[v["elapsed_s"] for v in samples[-10:]])


def duration(n):
    if n == 0:
        return "已完成"
    return f"约 {n/3600:.2f} 小时" if n >= 3600 else f"约 {math.ceil(n/60)} 分钟"


def write_docs(status, checkpoints, done, jobs, state, cards, pending):
    now = timestamp()
    count = len(done)
    ready = sum(v["done"] for v in checkpoints.values())
    active = sorted(k for k in jobs if k != "agent")
    agent_status = "执行中" if "agent" in jobs else state["agent"]
    rows = [f"# E12 实验进度\n\n北京时间 {now}　·　{status}\n",
            f"历史记录已审计 5/5 组。正常轨迹已核验 {ready}/3 条。公开评测已核验 {count}/{len(KEYS)} 项。",
            f"\n可见显卡 {len(cards)} 张。Agent 状态为{agent_status}，会话启动 {state['calls']} 次，正常退出 {state['success']} 次。",
            "\n| 种子 | 轮次 | 状态 |", "|---|---:|---|"]
    for s, v in checkpoints.items():
        label = ("复用并核验" if v["reused"] else "训练并核验") if v["done"] else (
            "执行中" if str(s) in active else "等待核验或训练")
        rows.append(f"| {s} | {v['rounds']}/60 | {label} |")
    rows += ["\n| 组合 | 已完成模型与题集组合 |", "|---|---:|"]
    for group in GROUPS:
        rows.append(f"| {group} | {sum(k.startswith(group+'/') for k in done)}/78 |")
    rows += ["\n每项对应一个种子、一个检查点、一个模型状态和一套完整题集。部分评分不计入完成数。",
             "正常轨迹的完成依据是第 30、60 轮的真实 FedAvg 逐张量复核。",
             "会话正常退出只说明进程结束。评分结果另按冻结清单验证。",
             "\n下一项待核验记录为 " + (pending[0] if pending else "统计复核与维护") + "。"]
    if state["failures"]:
        rows += ["\n待复查的进程及连续失败次数：" + "、".join(
            f"{name} × {n}" for name, n in sorted(state["failures"].items())) + "。本地详见 .work/e12/logs/。"]
    atomic(REPORT / "PROGRESS.md", "\n".join(rows) + "\n")
    eta = [f"# E12 耗时与剩余时间\n\n北京时间 {now}　·　{status}\n",
           "## 正常轨迹\n", "| 种子 | 最近每轮耗时中位数 | 单卡剩余训练时间 |", "|---|---:|---|"]
    for seed, v in checkpoints.items():
        d = statistics.median(v["times"]) if v["times"] else None
        remain = ("已核验" if v["done"] else "待核验" if v["rounds"] == 60 else
                  duration((60-v["rounds"])*d) if d else "等待实测")
        eta.append(f"| {seed} | " + (f"{d:.1f} 秒" if d else "无新样本") + f" | {remain} |")
    eta += ["\n按每条轨迹最近至多十轮估算。历史 Qwen3 每轮约 105 秒，新训练一条 60 轮轨迹约 105 分钟。复用只需核验，历史速度不计入实测。\n",
            "## 公开评测\n", "| 题集 | 完成 | 每项耗时中位数 | 剩余串行耗时 |", "|---|---:|---:|---:|"]
    totals = []
    for suite in SUITES:
        samples = [v["seconds"] for k, v in done.items() if k.endswith("/"+suite)]
        label = left = "等待实测"
        if samples:
            median = statistics.median(samples)
            totals.append(median*(78-len(samples)))
            label, left = duration(median), duration(totals[-1])
        eta.append(f"| {suite} | {len(samples)}/78 | {label} | {left} |")
    eta += ["\n" + ("全部题集剩余串行工时" + duration(sum(totals)) if len(totals)==len(SUITES)
                       else "尚有题集缺少实测耗时，暂不估算全部评测工时。"),
            "统计复核、人工复核、排队和不可用依赖另计。多卡并行的实际完成时间以现场吞吐为准。"]
    atomic(REPORT / "ETA.md", "\n".join(eta) + "\n")


def publish():
    # Commit only deterministic, aggregate-only reports. Never include the agent's free text.
    if subprocess.check_output(["git", "branch", "--show-current"], text=True).strip() != BRANCH:
        raise ValueError("Unexpected Git branch")
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    opts = dict(cwd=ROOT, env=env, timeout=90, check=True)
    for p in DOCS:
        if (ROOT / p).resolve() != ROOT / p:
            raise ValueError(p)
    if subprocess.check_output(["git", "status", "--porcelain", "--", *DOCS], text=True):
        subprocess.run(["git", "commit", "--only", "-m", "docs(e12): refresh measured progress and ETA",
                        "--", *DOCS], **opts)
    subprocess.run(["git", "fetch", "origin", BRANCH], **opts)
    subprocess.run(["git", "merge-base", "--is-ancestor", "FETCH_HEAD", "HEAD"], **opts)
    changes = subprocess.check_output(["git", "diff", "--name-only", "FETCH_HEAD..HEAD"], text=True)
    if not set(changes.splitlines()) <= set(DOCS):
        raise ValueError("Unpublished project changes, no automatic push")
    # Do not publish a history containing intervening commits from an agent or another user.
    history = subprocess.check_output(["git", "log", "--format=%s", "FETCH_HEAD..HEAD"], text=True)
    if any(s != "docs(e12): refresh measured progress and ETA" for s in history.splitlines()):
        raise ValueError("Unexpected history")
    subprocess.run(["git", "push", "origin", "HEAD:refs/heads/"+BRANCH], **opts)


def agent_command(engine):
    if engine == "codex":
        return ["codex", "exec", "--sandbox", "workspace-write", "-"]
    if engine == "claude":
        return ["claude", "-p", "--permission-mode", "acceptEdits", "--output-format", "text"]
    raise ValueError(engine)


def launch(name, cmd, jobs, gpu=None):
    stamp = time.time_ns()
    log = WORK / "logs" / f"{name}-{stamp}.log"
    with log.open("xb") as output, (HERE/"AGENT_TASK.md").open("rb") as instructions:
        proc = subprocess.Popen(cmd, stdin=instructions if name=="agent" else subprocess.DEVNULL,
                                stdout=output, stderr=subprocess.STDOUT, start_new_session=True,
                                cwd=ROOT)
    jobs[name] = (proc, time.time(), gpu)
    event("started", name=name, pid=proc.pid, gpu=gpu, log=log.name)


def terminate(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def handle_exit(*_):
    global quit_requested
    quit_requested = True


def main(args):
    os.chdir(ROOT)
    os.umask(0o077)
    for folder in ("logs", "temp", "normal", "completed", "frozen"):
        (WORK / folder).mkdir(exist_ok=True, parents=True)
    os.environ.update(TMPDIR=str(WORK/"temp"), PYTHONDONTWRITEBYTECODE="1")
    lock = (WORK/"supervisor.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.mode == "run" and subprocess.check_output(["git", "branch", "--show-current"], text=True).strip() != BRANCH:
        raise ValueError("Use the E12 branch")
    audit()
    signal.signal(signal.SIGTERM, handle_exit)
    signal.signal(signal.SIGINT, handle_exit)
    state_file = WORK / "controller.json"
    state = read(state_file) if state_file.exists() else dict(
        calls=0, success=0, failures={}, retry={}, agent="等待启动", next_sync=0)
    cache, jobs = {}, {}
    if args.mode == "run":
        atomic(WORK / "controller.pid", str(os.getpid()))
    event("controller_started", pid=os.getpid(), mode=args.mode)
    try:
        while not quit_requested and not STOP.exists():
            now = time.time()
            for name, (proc, start, gpu) in list(jobs.items()):
                if name=="agent" and now-start > 5400:
                    terminate(proc)
                rc = proc.poll()
                if rc is None:
                    continue
                del jobs[name]
                event("exit", name=name, code=rc, seconds=round(now-start))
                if rc:
                    failures = state["failures"][name] = state["failures"].get(name, 0)+1
                    state["retry"][name] = now+min(3600, 60*2**min(6, failures-1))
                    if name=="agent":
                        state["agent"]="失败后等待重试"
                else:
                    state["failures"].pop(name, None)
                    if name=="agent":
                        state["success"] += 1
                        state["agent"] = "等待下一轮"
                        state["retry"][name] = max(state["retry"].get(name, 0), now + (1800 if now-start < 45 else 120))
            cards = gpu_inventory()
            ck = {s:checkpoint(s) for s in SEEDS}
            done = verified(cache)
            pending = [key for key in KEYS if key not in done]
            enabled = args.mode=="run" and not PAUSE.exists()
            missing = [str(p) for p in [*FILES, MODEL/"config.json"] if not p.is_file()]
            disk = shutil.disk_usage(WORK).free
            label = "本次只核验历史数据，等待实验机启动"
            if enabled:
                occupied = {gpu for _, _, gpu in jobs.values()}
                free = [i for i, mb, u in cards if i not in occupied and mb >= 8500 and u < 10]
                for s in SEEDS:
                    name = str(s)
                    if ck[s]["done"] or name in jobs or now < state["retry"].get(name, 0):
                        continue
                    reuse = not locations(s)[1].exists() and present(historical(s))
                    if not reuse and (not free or missing or disk < 16*1024**3 or "agent" in jobs):
                        continue
                    gpu = None if reuse else free.pop(0)
                    launch(name, [sys.executable, str(HERE/"normal.py"), name, str(gpu or 0)], jobs, gpu)
                label = "持续调度中"
                if missing and not all(v["done"] for v in ck.values()):
                    label += "，缺少正常训练输入"
                if not cards:
                    label += "，未检测到显卡"
                if disk < 16*1024**3:
                    label += "，暂停新训练，磁盘空间不足"
            if PAUSE.exists():
                label = "暂停派发，等待已启动的任务完成"
            queue = dict(time=timestamp(), controller_pid=os.getpid(), checkpoints=ck,
                         workers={k:{"pid":p.pid,"gpu":g} for k,(p,_,g) in jobs.items()},
                         cards=cards, missing_inputs=missing, free_bytes=disk, pending=pending,
                         verified=len(done), retry=state["retry"])
            atomic(WORK/"queue.json", json.dumps(queue, indent=2)+"\n")
            if enabled and "agent" not in jobs and now>=state["retry"].get("agent",0):
                if shutil.which(args.engine) and disk>=1024**3:
                    launch("agent", agent_command(args.engine), jobs)
                    state["calls"] += 1
                    state["agent"] = "执行中"
                    if not pending:
                        state["retry"]["agent"] = now + 6*3600
                else:
                    state["agent"] = "缺少客户端或可用磁盘空间"
            queue["workers"] = {k:{"pid":p.pid,"gpu":g} for k,(p,_,g) in jobs.items()}
            atomic(WORK/"queue.json", json.dumps(queue, indent=2)+"\n")
            write_docs(label, ck, done, jobs, state, cards, pending)
            if args.publish and args.mode=="run" and now>=state["next_sync"]:
                try:
                    publish()
                except (subprocess.SubprocessError, ValueError) as error:
                    event("publish_failed", detail=str(error))
                state["next_sync"] = now + 1800
            atomic(state_file, json.dumps(state, ensure_ascii=False, indent=2)+"\n")
            if args.mode=="snapshot":
                print(label, len(done), "/", len(KEYS))
                return
            for _ in range(30):
                if quit_requested or STOP.exists():
                    break
                time.sleep(1)
    finally:
        for proc, _, _ in jobs.values():
            terminate(proc)
        event("controller_exit", pid=os.getpid())
        if args.mode == "run" and (STOP.exists() or quit_requested) and "pending" in locals():
            state["agent"] = "已停止"
            write_docs("调度已停止", ck, done, {}, state, cards, pending)
            if args.publish:
                publish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["snapshot", "run"])
    parser.add_argument("--engine", choices=["claude", "codex"], default="claude")
    parser.add_argument("--publish", action="store_true")
    main(parser.parse_args())
