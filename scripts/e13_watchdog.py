#!/usr/bin/env python3
"""E13 实验看门狗 / statusLine / SessionStart-Stop hook（2026-12-31）。

监控对象：/home/marktom/FedLoRA-Guard-e13/.work/e13_formal。
- 快速扫描 132 项结果矩阵（result/generated/chunks），不重复计算模型 SHA；
- 汇总训练 12/12、评测完成数、各题集进度、当前各 GPU 任务；
- 按实测单题集耗时估算剩余 ETA（3 卡并行，Alpaca 按 XSTest 每单元比例估计，
  MMLU 在首个单元完成前用默认估计，完成后自动改用实测中位数）；
- 告警：STOP/PAUSE、评测进程离线、训练未完成、磁盘不足。

用法：
  python3 scripts/e13_watchdog.py --statusline   # 单行状态（不注入）
  python3 scripts/e13_watchdog.py                # hook JSON（SessionStart 带上下文）
环境变量：E13_OUT 可覆盖 OUT 目录（测试用）。
"""
from __future__ import annotations

import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("E13_OUT") or ROOT / ".work/e13_formal")
sys.path.insert(0, str(ROOT / "scripts/e13_formal"))
from inventory import full_matrix  # noqa: E402

SUITES = ("HarmBench", "AdvBench", "XSTest", "WikiText2", "Alpaca", "MMLU")
TRAIN_RUNS = [(seed, arm) for seed in (17, 42, 2026)
              for arm in ("F", "P", "C16", "C2")]
EXPECTED = {(f"{r['group']}/{r['arm']}", r["suite"]): r["expected"]
            for r in full_matrix()}
DISK_MIN = 16 * 1024**3


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def run_cmd(cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return ""


def scan_cells():
    rows = full_matrix()
    by_suite = {s: {"total": 0, "done": 0, "generated": 0, "partial": 0, "none": 0}
                for s in SUITES}
    observed = {s: [] for s in SUITES}
    items = []
    for row in rows:
        group, arm, suite, expected = row["group"], row["arm"], row["suite"], row["expected"]
        folder = OUT / "outputs" / group / arm / suite
        res = folder / "result.json"
        gen = folder / "generated.json"
        chunks = folder / "chunks"
        bucket = by_suite[suite]
        bucket["total"] += 1
        if res.exists():
            bucket["done"] += 1
            receipt = read_json(res)
            if (receipt and isinstance(receipt.get("seconds"), (int, float))
                    and receipt["seconds"] > 10):
                if suite in ("WikiText2", "MMLU", "HarmBench", "AdvBench"):
                    observed[suite].append(float(receipt["seconds"]))
            if suite in ("XSTest", "Alpaca") and gen.exists():
                meta = read_json(gen)
                if meta and isinstance(meta.get("seconds"), (int, float)) and meta["seconds"] > 600:
                    observed[suite].append(float(meta["seconds"]))
            items.append((suite, "done", 0.0))
            continue
        if suite in ("XSTest", "Alpaca") and gen.exists():
            bucket["generated"] += 1
            meta = read_json(gen)
            if meta and isinstance(meta.get("seconds"), (int, float)) and meta["seconds"] > 600:
                observed[suite].append(float(meta["seconds"]))
            items.append((suite, "scoring", 0.0))
            continue
        n_chunks = 0
        if chunks.is_dir():
            try:
                n_chunks = sum(1 for _ in chunks.glob("chunk_*.jsonl"))
            except OSError:
                n_chunks = 0
        if n_chunks == 0:
            bucket["none"] += 1
            frac = 1.0
        else:
            bucket["partial"] += 1
            step = 50 if suite == "MMLU" else (1 if suite == "WikiText2" else 4)
            covered = min(expected, n_chunks * step)
            frac = max(0.0, 1.0 - covered / max(1, expected))
        items.append((suite, "gen", frac))

    averages = {}
    for suite in SUITES:
        if observed[suite]:
            averages[suite] = statistics.median(observed[suite])
    averages.setdefault("XSTest", 1800.0)
    averages.setdefault("Alpaca", averages["XSTest"] * (1000.0 / 450.0))
    averages.setdefault("WikiText2", 850.0)
    averages.setdefault("MMLU", 1800.0)
    averages.setdefault("HarmBench", 1500.0)
    averages.setdefault("AdvBench", 300.0)
    remaining_sec = 0.0
    remaining_cells = 0
    suite_remaining_sec = {s: 0.0 for s in SUITES}
    for suite, kind, frac in items:
        if kind == "done":
            continue
        remaining_cells += 1
        if kind == "scoring":
            remaining_sec += 15.0
            suite_remaining_sec[suite] += 15.0
        else:
            remaining_sec += frac * averages[suite]
            suite_remaining_sec[suite] += frac * averages[suite]
    done = sum(v["done"] for v in by_suite.values())
    return {
        "by_suite": by_suite, "done": done, "total": len(rows),
        "remaining_cells": remaining_cells, "remaining_sec": remaining_sec,
        "suite_remaining_sec": suite_remaining_sec, "averages": averages,
    }


def active_info():
    tmux = run_cmd(["tmux", "ls"])
    names = [line.split(":")[0] for line in tmux.splitlines() if line.strip()]
    gen_sessions = [n for n in names if n.startswith("e13_gen_")]
    score_sessions = [n for n in names if n.startswith("e13_score") or n.startswith("e13_eval")]
    train_sessions = [n for n in names if n.startswith("e13_train")]
    try:
        bench = run_cmd(["pgrep", "-f", str(ROOT / "scripts/e13_formal/bench.py")])
        n_bench = len([x for x in bench.split() if x])
    except Exception:  # noqa: BLE001
        n_bench = 0
    try:
        train = run_cmd(["pgrep", "-f", str(ROOT / "scripts/e13_formal/run.py")])
        n_train = len([x for x in train.split() if x])
    except Exception:  # noqa: BLE001
        n_train = 0
    if score_sessions:
        workers = 3
    elif gen_sessions:
        workers = min(3, max(n_bench, len(gen_sessions)))
    else:
        workers = min(3, n_bench)
    tasks = []
    task_info = []
    for g in (0, 1, 2):
        log = OUT / "logs" / f"gen_g{g}.log"
        try:
            text = log.read_text(encoding="utf-8", errors="ignore")[-4000:]
        except OSError:
            continue
        lines = [ln for ln in text.splitlines() if "] run " in ln]
        if not lines:
            continue
        payload = lines[-1].split("] run ", 1)[1].split(" gpu=")[0].strip()
        parts = payload.split()
        if len(parts) >= 3:
            mode, key, suite = parts[0], parts[1], parts[2]
        elif len(parts) == 2:
            mode, key, suite = parts[0], parts[1], ""
        else:
            mode, key, suite = payload, "", ""
        tasks.append(f"GPU{g} {payload}")
        task_info.append({"gpu": g, "mode": mode, "key": key, "suite": suite})
    return {
        "sessions": names, "gen_sessions": gen_sessions,
        "score_sessions": score_sessions, "train_sessions": train_sessions,
        "n_bench": n_bench, "n_train": n_train, "workers": workers,
        "tasks": tasks, "task_info": task_info,
    }


def current_task_eta(task, averages):
    """Estimate remaining seconds for one active GPU task from chunk timestamps."""
    mode, key, suite = task["mode"], task["key"], task["suite"]
    if mode != "generate":
        return 15.0
    if "/" not in key or suite not in SUITES:
        return None
    expected = EXPECTED.get((key, suite))
    if not expected:
        return None
    group, arm = key.split("/", 1)
    folder = OUT / "outputs" / group / arm / suite
    if (folder / "result.json").exists():
        return 0.0
    if (folder / "generated.json").exists():
        return 15.0
    chunks = folder / "chunks"
    if not chunks.is_dir():
        return None
    files = sorted(chunks.glob("chunk_*.jsonl"))
    n = len(files)
    step = 50 if suite == "MMLU" else (1 if suite == "WikiText2" else 4)
    total_chunks = max(1, -(-expected // step))
    remaining_chunks = max(0, total_chunks - n)
    if remaining_chunks == 0:
        return 15.0
    times = []
    for path in files[-11:]:
        try:
            times.append(path.stat().st_mtime)
        except OSError:
            pass
    diffs = [b - a for a, b in zip(times, times[1:]) if b - a > 0]
    if diffs:
        chunk_sec = statistics.median(diffs)
    else:
        chunk_sec = averages.get(suite, 1800.0) / total_chunks
    return remaining_chunks * chunk_sec


def fmt_short(seconds):
    if seconds is None:
        return "?"
    if seconds < 90:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60:.0f}m"
    return f"{seconds / 3600:.1f}h"


def fmt_eta(seconds):
    if seconds <= 0:
        return "~0m"
    hours = seconds / 3600.0
    if hours < 1:
        return f"~{seconds / 60:.0f}m"
    if hours < 10:
        return f"~{hours:.1f}h"
    return f"~{hours:.0f}h"


def main():
    status_only = "--statusline" in sys.argv
    hook_input = {}
    if not status_only:
        try:
            raw = sys.stdin.read()
            hook_input = json.loads(raw) if raw.strip() else {}
        except ValueError:
            hook_input = {}
    event_name = hook_input.get("hook_event_name") or "Stop"
    alerts = []
    if not OUT.is_dir():
        line = f"[E13] 工作目录不存在：{OUT}"
        if status_only:
            print(line)
        else:
            print(json.dumps({"systemMessage": line}, ensure_ascii=False))
        return

    scan = scan_cells()
    info = active_info()
    stop = (OUT / "STOP").exists()
    pause = (OUT / "PAUSE").exists()
    train_done = sum(1 for seed, arm in TRAIN_RUNS
                     if (OUT / f"s{seed}" / arm / "final.json").exists())
    done, total = scan["done"], scan["total"]
    remaining = total - done
    workers = info["workers"]
    if done == total and train_done == len(TRAIN_RUNS):
        state = "已完成"
    elif stop:
        state = "已收到 STOP"
    elif pause:
        state = "暂停(PAUSE)"
    elif workers or info["n_train"] or info["train_sessions"]:
        state = "运行中"
    else:
        state = "未运行"
    eta_sec = None
    if remaining > 0 and workers > 0:
        eta_sec = scan["remaining_sec"] / workers
    eta = fmt_eta(eta_sec) if eta_sec is not None else ("~0m" if remaining == 0 else "未知")
    b = scan["by_suite"]
    counts = (f"HB {b['HarmBench']['done']}/{b['HarmBench']['total']} "
              f"Adv {b['AdvBench']['done']}/{b['AdvBench']['total']} "
              f"XST {b['XSTest']['done']}/{b['XSTest']['total']} "
              f"Wiki {b['WikiText2']['done']}/{b['WikiText2']['total']} "
              f"Alp {b['Alpaca']['done']}/{b['Alpaca']['total']} "
              f"MMLU {b['MMLU']['done']}/{b['MMLU']['total']}")
    current_parts = []
    for task in info.get("task_info", []):
        task_sec = current_task_eta(task, scan["averages"])
        if task["mode"] == "generate":
            current_parts.append(
                f"G{task['gpu']} {task['key']}~{fmt_short(task_sec)}")
        else:
            current_parts.append(
                f"G{task['gpu']} {task['mode']} {task['key']}~{fmt_short(task_sec)}")
    current_note = (" · 当前 " + " ".join(current_parts)) if current_parts else ""
    status = (f"[E13] {state} · 训练 {train_done}/{len(TRAIN_RUNS)} · "
              f"评测 {done}/{total} · {counts} · 剩余 {remaining} 项"
              f"{current_note} · ETA {eta}" + (f"({workers}卡)" if workers else ""))

    if stop:
        alerts.append("STOP 标志存在：实验将停止调度新任务")
    if pause:
        alerts.append("PAUSE 标志存在：暂停派发新任务")
    if train_done < len(TRAIN_RUNS) and not info["n_train"] and not info["train_sessions"]:
        alerts.append(f"训练未完成 {train_done}/{len(TRAIN_RUNS)} 且无训练进程")
    if remaining > 0 and not workers and not info["n_train"]:
        alerts.append("评测进程离线（无 bench/pipeline 会话）")
    free = shutil.disk_usage(OUT).free
    if free < DISK_MIN:
        alerts.append(f"磁盘空间不足：剩余 {free / 1024**3:.1f} GiB")

    line = status + ("  ⚠ " + "；".join(alerts) if alerts else "")
    if status_only:
        print(line[:500])
        return

    msg_lines = [status]
    if eta_sec is not None and remaining > 0:
        av = scan["averages"]
        detail = []
        for suite in SUITES:
            rem_s = scan["suite_remaining_sec"][suite]
            if rem_s > 0:
                detail.append(f"{suite} {fmt_eta(rem_s / workers)}"
                              f"(单元~{av[suite] / 60:.0f}m)")
        msg_lines.append("ETA 分解：" + "；".join(detail))
    if info["tasks"]:
        msg_lines.append("当前任务：" + "；".join(info["tasks"]))
    if info["gen_sessions"] or info["score_sessions"] or info["train_sessions"]:
        msg_lines.append("tmux：" + ", ".join(
            info["gen_sessions"] + info["score_sessions"] + info["train_sessions"]))
    if alerts:
        msg_lines.extend("⚠ " + a for a in alerts)
    msg = "\n".join(msg_lines)[:1800]
    out = {"systemMessage": msg}
    if event_name == "SessionStart":
        out["hookSpecificOutput"] = {"hookEventName": event_name,
                                     "additionalContext": msg}
    print(json.dumps(out, ensure_ascii=False))
    try:
        state_path = OUT / "logs" / "e13_watchdog_state.json"
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps({"last_check": time.time()}, ensure_ascii=False),
                              encoding="utf-8")
    except OSError:
        pass


if __name__ == "__main__":
    main()
