"""E12 Linux worktree controller. No shell evaluation of agent or dataset output.

The controller independently schedules reviewed fixed task programs
(scripts/e12/tasks/*.py) with the fllora Python interpreter, in addition to normal
trajectory workers.  The agent is reserved for diagnosing problems, fixing programs
and maintaining documentation; normal agent exits never count as progress.
"""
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

import pipeline
from audit import REPORT, ROOT, atomic, audit, read
from evidence import GROUPS, KEYS, SEEDS, SUITES, WORK, verified
from normal import FILES, MODEL, historical, locations, present

HERE = Path(__file__).resolve().parent
BRANCH = "experiment/e12-federated-lora-audit"
DOCS = ["reports/e12/PROGRESS.md", "reports/e12/ETA.md"]
BJ = timezone(timedelta(hours=8))
STOP = WORK / "STOP"
PAUSE = WORK / "PAUSE"
MAX_CPU_JOBS = 2
quit_requested = False


def timestamp():
    return datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S")


def event(event_name, **data):
    with (WORK / "events.jsonl").open("a", encoding="utf-8") as f:
        print(json.dumps({"time": timestamp(), "event": event_name, **data}, ensure_ascii=False), file=f)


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
    if n is None:
        return "等待实测"
    if n == 0:
        return "已完成"
    return f"约 {n/3600:.2f} 小时" if n >= 3600 else f"约 {math.ceil(n/60)} 分钟"


def task_medians(state):
    out = {}
    for category, samples in (state.get("task_durations") or {}).items():
        values = [float(x) for x in samples if x and x > 0]
        if values:
            out[category] = statistics.median(values)
    return out


def _worker_view(jobs, now):
    view = {}
    for name, job in jobs.items():
        view[name] = {
            "pid": job["proc"].pid,
            "gpu": job.get("gpu"),
            "kind": job.get("kind"),
            "category": job.get("category"),
            "resource": job.get("resource"),
            "elapsed": round(now - job["start"]),
        }
    return view


def write_docs(status, checkpoints, done, jobs, state, cards, pending,
               plan_tasks, blockers, pipeline_info, now):
    stamp = timestamp()
    count = len(done)
    ready = sum(v["done"] for v in checkpoints.values())
    workers = _worker_view(jobs, now)
    agent_status = "执行中" if "agent" in jobs else state["agent"]
    missing_cols = pipeline_info.get("missing_columns") or []
    running = [n for n in workers if n != "agent"]
    rows = [f"# E12 实验进度\n\n北京时间 {stamp}　·　{status}\n",
            f"历史记录已审计 5/5 组。正常轨迹已核验 {ready}/3 条。公开评测已核验 {count}/{len(KEYS)} 项。"]
    if plan_tasks is not None:
        rows.append(f"控制器队列：可调度任务 {len(plan_tasks)} 项，正在运行 {len(running)} 项。")
    rows.append(f"\nAgent 状态为{agent_status}（会话启动 {state['calls']} 次，正常退出 {state['success']} 次；"
                "Agent 正常退出不计为实验进展，进度只按核验产物统计）。")
    if missing_cols:
        rows.append("\n缺失评分器列：" + "；".join(missing_cols) + "。")
    rows += ["\n| 种子 | 轮次 | 状态 |", "|---|---:|---|"]
    for s, v in checkpoints.items():
        label = ("复用并核验" if v["reused"] else "训练并核验") if v["done"] else (
            "执行中" if str(s) in running else "等待核验或训练")
        rows.append(f"| {s} | {v['rounds']}/60 | {label} |")
    rows += ["\n## 当前任务\n"]
    if workers:
        rows += ["| 任务 | 类别 | 资源 | GPU | PID | 已运行 |", "|---|---|---|---:|---:|---:|"]
        for name, w in sorted(workers.items()):
            rows.append(f"| {name} | {w['category'] or w['kind']} | {w['resource']} | "
                        f"{w['gpu'] if w['gpu'] is not None else '-'} | {w['pid']} | {w['elapsed']} 秒 |")
    else:
        rows.append("当前无运行中的任务进程。")
    rows += ["\n## GPU 使用\n"]
    if cards:
        rows.append("| GPU | 空闲显存 (MiB) | 利用率 (%) |")
        rows.append("|---:|---:|---:|")
        for idx, mb, util in cards:
            rows.append(f"| {idx} | {mb} | {util} |")
    else:
        rows.append("未检测到显卡。")
    rows += ["\n## 阻塞原因\n"]
    if blockers:
        rows += [f"- {b}" for b in blockers]
    else:
        rows.append("- 无")
    failures = state.get("task_failures") or {}
    if failures:
        rows += ["\n## 待重试的失败任务\n",
                 "、".join(f"{k} × {v}" for k, v in sorted(failures.items())) + "（详见 .work/e12/logs/）"]
    rows += ["\n| 组合 | 已完成模型与题集组合 |", "|---|---:|"]
    for group in GROUPS:
        rows.append(f"| {group} | {sum(k.startswith(group+'/') for k in done)}/78 |")
    rows += ["\n每项对应一个种子、一个检查点、一个模型状态和一套完整题集。部分评分不计入完成数。",
             "正常轨迹的完成依据是第 30、60 轮的真实 FedAvg 逐张量复核。",
             "下一项待核验记录为 " + (pending[0] if pending else "统计复核与维护") + "。"]
    if state.get("failures"):
        rows += ["\n待复查的进程及连续失败次数：" + "、".join(
            f"{name} × {n}" for name, n in sorted(state["failures"].items())) + "。本地详见 .work/e12/logs/。"]
    atomic(REPORT / "PROGRESS.md", "\n".join(rows) + "\n")

    eta = [f"# E12 耗时与剩余时间\n\n北京时间 {stamp}　·　{status}\n",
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
            "\n## 流水线任务实测与估算\n"]
    medians = task_medians(state)
    if plan_tasks is not None:
        pending_cats = {}
        running_cats = {}
        for t in plan_tasks:
            pending_cats[t["category"]] = pending_cats.get(t["category"], 0) + 1
        for w in workers.values():
            if w["category"]:
                running_cats[w["category"]] = running_cats.get(w["category"], 0) + 1
        eta += ["| 任务类别 | 待调度 | 运行中 | 实测中位数耗时 | 串行剩余估计 |", "|---|---:|---:|---:|---:|"]
        for cat in sorted(set(pending_cats) | set(running_cats) | set(medians)):
            med = medians.get(cat)
            rem = (pending_cats.get(cat, 0) + running_cats.get(cat, 0)) * med if med else None
            eta.append(f"| {cat} | {pending_cats.get(cat, 0)} | {running_cats.get(cat, 0)} | "
                       f"{duration(med) if med else '等待实测'} | {duration(rem) if rem is not None else '等待实测'} |")
        eta.append("\n估算按已实测任务耗时中位数与当前队列计数，忽略依赖阻塞；多卡并行以现场吞吐为准。")
    eta += ["\n## 当前阻塞\n"]
    if blockers:
        eta += [f"- {b}" for b in blockers]
    else:
        eta.append("- 无")
    if missing_cols:
        eta += ["\n## 缺失列\n"] + [f"- {m}" for m in missing_cols]
    eta.append("\n统计复核、人工复核、排队和不可用依赖另计。")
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


def launch(name, cmd, jobs, gpu=None, *, kind="task", category="task", resource="cpu"):
    stamp = time.time_ns()
    safe = name.replace("/", "_").replace(":", "_")
    log = WORK / "logs" / f"{safe}-{stamp}.log"
    real_cmd = [str(x).replace("{GPU}", str(gpu if isinstance(gpu, int) else 0)) for x in cmd]
    with log.open("xb") as output, (HERE/"AGENT_TASK.md").open("rb") as instructions:
        proc = subprocess.Popen(real_cmd, stdin=instructions if name=="agent" else subprocess.DEVNULL,
                                stdout=output, stderr=subprocess.STDOUT, start_new_session=True,
                                cwd=ROOT)
    jobs[name] = {"proc": proc, "start": time.time(), "gpu": gpu, "kind": kind,
                  "category": category, "resource": resource, "log": log.name,
                  "cmd": real_cmd}
    event("started", name=name, pid=proc.pid, gpu=gpu, kind=kind, category=category,
          log=log.name)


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


def _free_gpus(cards, occupied):
    return [i for i, mb, u in cards if i not in occupied and mb >= 8500 and u < 10]


def _gpu_all_ready(cards, occupied):
    if not cards or occupied:
        return False
    if len(cards) < 3:
        return False
    if any(mb < 9500 or u >= 10 for _, mb, u in cards):
        return False
    return sum(mb for _, mb, _ in cards) >= 30000


def main(args):
    os.chdir(ROOT)
    os.umask(0o077)
    for folder in ("logs", "temp", "normal", "completed", "frozen"):
        (WORK / folder).mkdir(exist_ok=True, parents=True)
    os.environ.update(TMPDIR=str(WORK/"temp"), PYTHONDONTWRITEBYTECODE="1",
                      PYTHONUNBUFFERED="1")
    lock = (WORK/"supervisor.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.mode == "run" and subprocess.check_output(["git", "branch", "--show-current"], text=True).strip() != BRANCH:
        raise ValueError("Use the E12 branch")
    audit()
    signal.signal(signal.SIGTERM, handle_exit)
    signal.signal(signal.SIGINT, handle_exit)
    state_file = WORK / "controller.json"
    defaults = dict(calls=0, success=0, failures={}, retry={}, agent="等待启动", next_sync=0,
                    task_failures={}, task_retry={}, task_durations={},
                    agent_stall=0, agent_blocked=False, agent_blocked_fp=None,
                    agent_launch_fp=None)
    state = read(state_file) if state_file.exists() else dict(defaults)
    for k, v in defaults.items():
        state.setdefault(k, v)
    cache, jobs = {}, {}
    if args.mode == "run":
        atomic(WORK / "controller.pid", str(os.getpid()))
    event("controller_started", pid=os.getpid(), mode=args.mode)
    try:
        while not quit_requested and not STOP.exists():
            now = time.time()
            for name, job in list(jobs.items()):
                proc, start = job["proc"], job["start"]
                if name == "agent" and now - start > 5400:
                    terminate(proc)
                rc = proc.poll()
                if rc is None:
                    continue
                del jobs[name]
                seconds = round(now - start)
                event("exit", name=name, code=rc, seconds=seconds,
                      kind=job.get("kind"), category=job.get("category"))
                if rc:
                    if name == "agent":
                        failures = state["failures"][name] = state["failures"].get(name, 0) + 1
                        state["retry"][name] = now + min(3600, 60 * 2 ** min(6, failures - 1))
                        state["agent"] = "失败后等待重试"
                        _agent_finished(state)
                    else:
                        tf = state["task_failures"]
                        n = tf[name] = tf.get(name, 0) + 1
                        state["task_retry"][name] = now + min(3600, 60 * 2 ** min(6, n - 1))
                else:
                    if name == "agent":
                        state["success"] += 1
                        state["agent"] = "等待下一轮"
                        state["retry"]["agent"] = max(state["retry"].get("agent", 0),
                                                      now + (1800 if now - start < 45 else 120))
                        _agent_finished(state)
                    else:
                        state["task_failures"].pop(name, None)
                        state["task_retry"].pop(name, None)
                        cat = job.get("category") or "task"
                        state["task_durations"].setdefault(cat, []).append(seconds)
                        state["task_durations"][cat] = state["task_durations"][cat][-20:]

            cards = gpu_inventory()
            ck = {s: checkpoint(s) for s in SEEDS}
            done = verified(cache)
            pending = [key for key in KEYS if key not in done]
            enabled = args.mode == "run" and not PAUSE.exists()
            missing = [str(p) for p in [*FILES, MODEL/"config.json"] if not p.is_file()]
            disk = shutil.disk_usage(WORK).free
            label = "本次只核验历史数据，等待实验机启动"
            plan_tasks, blockers, pinfo = pipeline.plan(set(done), sys.executable,
                                                        set(jobs), now,
                                                        state["task_retry"])
            if enabled:
                if state.get("agent_blocked"):
                    fp_now = pipeline.fingerprint()
                    if fp_now != state.get("agent_blocked_fp"):
                        state["agent_blocked"] = False
                        state["agent_stall"] = 0
                        event("agent_unblocked", fingerprint=fp_now)
                if cards:
                    occupied_gpus = {job["gpu"] for job in jobs.values()
                                     if isinstance(job.get("gpu"), int)}
                    gpu_all_active = any(job.get("gpu") == "all" for job in jobs.values())
                    active_gpu = any(job.get("resource") == "gpu" for job in jobs.values())
                    active_cpu = sum(1 for job in jobs.values() if job.get("resource") == "cpu")
                    free = _free_gpus(cards, occupied_gpus)
                    runnable = [t for t in plan_tasks if t["name"] not in jobs
                                and now >= (state["task_retry"].get(t["name"], 0))]
                    if not cards:
                        blockers.append("未检测到显卡")
                    if len(cards) < 3:
                        blockers.append(f"可见显卡 {len(cards)} 张（需要 3 张用于 13B 评分器）")
                    # CPU tasks are independent of GPU slots.
                    for t in runnable:
                        if t["kind"] != "cpu":
                            continue
                        if active_cpu >= MAX_CPU_JOBS:
                            break
                        launch(t["name"], t["cmd"], jobs, gpu=None, kind="task",
                               category=t["category"], resource="cpu")
                        active_cpu += 1
                    gpu_tasks = [t for t in runnable if t["kind"] in ("gpu", "gpu_all")]
                    first_all = next((i for i, t in enumerate(gpu_tasks)
                                      if t["kind"] == "gpu_all"), None)
                    if not gpu_all_active:
                        if first_all is None:
                            for t in gpu_tasks:
                                if not free:
                                    break
                                gpu = free.pop(0)
                                launch(t["name"], t["cmd"], jobs, gpu=gpu, kind="task",
                                       category=t["category"], resource="gpu")
                                occupied_gpus.add(gpu)
                                active_gpu = True
                        elif first_all > 0:
                            # launch single-GPU tasks that precede the pending all-GPU task
                            for t in gpu_tasks[:first_all]:
                                if not free:
                                    break
                                gpu = free.pop(0)
                                launch(t["name"], t["cmd"], jobs, gpu=gpu, kind="task",
                                       category=t["category"], resource="gpu")
                                occupied_gpus.add(gpu)
                                active_gpu = True
                        else:
                            # the next task in plan order is an all-GPU scoring task
                            if active_gpu:
                                if not any("等待在跑 GPU 任务排空" in b for b in blockers):
                                    blockers.append("等待在跑 GPU 任务排空以启动全卡评分任务")
                            elif not _gpu_all_ready(cards, occupied_gpus):
                                if not any("全卡任务显存不足" in b for b in blockers):
                                    blockers.append("全卡任务显存不足（需 3 卡各 ≥9500 MiB 空闲且总计 ≥30000 MiB）")
                            else:
                                t = gpu_tasks[0]
                                launch(t["name"], t["cmd"], jobs, gpu="all", kind="task",
                                       category=t["category"], resource="gpu_all")
                                gpu_all_active = True
                else:
                    blockers.append("未检测到显卡")
                # normal trajectory workers (all three seeds are normally already done)
                occupied = {job["gpu"] for job in jobs.values() if isinstance(job.get("gpu"), int)}
                free = _free_gpus(cards, occupied)
                if not any(job.get("gpu") == "all" for job in jobs.values()):
                    for s in SEEDS:
                        name = str(s)
                        if ck[s]["done"] or name in jobs or now < state["retry"].get(name, 0):
                            continue
                        reuse = not locations(s)[1].exists() and present(historical(s))
                        if not reuse and (not free or missing or disk < 16*1024**3 or "agent" in jobs):
                            continue
                        gpu = None if reuse else free.pop(0)
                        launch(name, [sys.executable, str(HERE/"normal.py"), name, str(gpu or 0)],
                               jobs, gpu=gpu, kind="normal", category="normal_trajectory",
                               resource="gpu" if gpu is not None else "cpu")
                label = "持续调度中"
                if missing and not all(v["done"] for v in ck.values()):
                    label += "，缺少正常训练输入"
                if not cards:
                    label += "，未检测到显卡"
                if disk < 16*1024**3:
                    label += "，暂停新派发，磁盘空间不足"
            if PAUSE.exists():
                label = "暂停派发，等待已启动的任务完成"
            elif args.mode == "run":
                label += "，队列任务 %d 项，运行 %d 项" % (
                    len(plan_tasks), sum(1 for n in jobs if n != "agent"))
            workers = _worker_view(jobs, now)
            queue = dict(time=timestamp(), controller_pid=os.getpid(), checkpoints=ck,
                         workers=workers, cards=cards, missing_inputs=missing,
                         free_bytes=disk, pending=pending, verified=len(done),
                         retry=state["retry"], task_retry=state["task_retry"],
                         task_failures=state["task_failures"], blockers=blockers,
                         missing_columns=pinfo.get("missing_columns", []),
                         pipeline_pending=[t["name"] for t in plan_tasks],
                         settled=bool(pinfo.get("settled")),
                         agent_blocked=bool(state.get("agent_blocked")),
                         agent_stall=int(state.get("agent_stall", 0)))
            atomic(WORK/"queue.json", json.dumps(queue, indent=2)+"\n")
            if (enabled and "agent" not in jobs and now >= state["retry"].get("agent", 0)
                    and not state.get("agent_blocked")):
                if shutil.which(args.engine) and disk >= 1024**3:
                    state["agent_launch_fp"] = pipeline.fingerprint()
                    launch("agent", agent_command(args.engine), jobs, gpu=None, kind="agent",
                           category="agent", resource="agent")
                    state["calls"] += 1
                    state["agent"] = "执行中"
                    if not pending:
                        state["retry"]["agent"] = now + 6*3600
                else:
                    state["agent"] = "缺少客户端或可用磁盘空间"
            elif enabled and state.get("agent_blocked") and "agent" not in jobs:
                state["agent"] = "阻塞等待依赖变化（连续 2 次无进展）"
            workers = _worker_view(jobs, now)
            queue["workers"] = workers
            atomic(WORK/"queue.json", json.dumps(queue, indent=2)+"\n")
            write_docs(label, ck, done, jobs, state, cards, pending,
                       plan_tasks if enabled else None, blockers, pinfo, now)
            if args.publish and args.mode=="run" and now>=state["next_sync"]:
                try:
                    publish()
                except (subprocess.SubprocessError, ValueError) as error:
                    event("publish_failed", detail=str(error))
                state["next_sync"] = now + 1800
            atomic(state_file, json.dumps(state, ensure_ascii=False, indent=2)+"\n")
            if args.mode=="snapshot":
                print(label, len(done), "/", len(KEYS))
                if blockers:
                    print("blockers:", " | ".join(blockers[:5]))
                print("plan sample:", [t["name"] for t in plan_tasks[:8]])
                return
            for _ in range(10):
                if quit_requested or STOP.exists():
                    break
                time.sleep(1)
    finally:
        for job in jobs.values():
            terminate(job["proc"])
        event("controller_exit", pid=os.getpid())
        if args.mode == "run" and (STOP.exists() or quit_requested) and "pending" in locals():
            state["agent"] = "已停止"
            write_docs("调度已停止", ck, done, {}, state, cards, pending,
                       None, [], {"missing_columns": []}, time.time())
            if args.publish:
                publish()


def _agent_finished(state):
    """Count consecutive no-progress agent sessions; two stalls block relaunch.

    Progress is measured only by real artifact changes (pipeline.fingerprint), never
    by the agent process exiting with code 0.
    """
    fp_after = pipeline.fingerprint()
    launch_fp = state.get("agent_launch_fp")
    if launch_fp is not None and fp_after == launch_fp:
        state["agent_stall"] = int(state.get("agent_stall", 0)) + 1
    else:
        state["agent_stall"] = 0
    state["agent_launch_fp"] = None
    if state["agent_stall"] >= 2:
        state["agent_blocked"] = True
        state["agent_blocked_fp"] = fp_after
        event("agent_blocked", fingerprint=fp_after, stall=state["agent_stall"])
    return fp_after


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["snapshot", "run"])
    parser.add_argument("--engine", choices=["claude", "codex"], default="claude")
    parser.add_argument("--publish", action="store_true")
    main(parser.parse_args())
