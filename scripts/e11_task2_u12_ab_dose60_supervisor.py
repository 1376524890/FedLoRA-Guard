#!/usr/bin/env python
"""E11 Task2 U1/U2 dose60：Stage 1–7 无人值守编排（tmux + 看门狗 + 每阶段硬停止）。

**状态声明（2026-12-09）：本编排已编写并做过 --plan 干跑核对；因新配对数据源缺失，尚未在任何真实数据上
端到端运行过。首次正式使用必须在 Stage 1（dolly_s42 四条轨迹）完成并通过验收后再放手让它继续。**

阶段（与执行指令 §七 一致；Q1 只阻止影子 / A / B / AB，从不终止或缩短 U1 / U2 轨迹）：
  S1  四个开发系列各 00 / U1 / U2 / U12 四条 60 轮轨迹（两块空闲 GPU 并行，每卡同一时刻只有一个任务）
  S1b 校准检测阈值（四个开发系列的 00 分支）→ 真实分支的检测回放与聚合防御
  S2  各开发系列：Q1 自动选 G 并钉定 → 同轮影子数学层 → 前提门 → λ 搜索（只用 dev）
  S3  跨开发系列冻结全局 λ（任一系列 NO-GO / PREMISE_FAILED → 跳过 A / B / AB，保留全部结果）
  S4  各开发系列 A / B / AB 持久轨迹 → U12/AB 联合核验 → 检测回放与聚合防御
  S5  Holdout（dolly_s17、pku_s17）：七分支 + 最终评价（test、锁定确认集）+ 联合核验 + 检测 + 防御
  S6  七份最终报告落盘

用法：
  python scripts/e11_task2_u12_ab_dose60_supervisor.py --plan        # 只打印计划与前置条件（不启动任何任务）
  python scripts/e11_task2_u12_ab_dose60_supervisor.py --run          # 执行（须在 tmux 中；需要批准记录与开关）
  python scripts/e11_task2_u12_ab_dose60_supervisor.py --run --from-stage S1   # 从某个阶段继续（按状态文件跳过已完成步骤）
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.e11.task2_u12_ab_dose60 import config as C  # noqa: E402
from src.e11.task2_u12_ab_dose60 import run as R  # noqa: E402

PY = "/home/marktom/miniconda3/envs/fllora/bin/python"
LOGDIR = C.resolve_path(C.ROOTS["logs_root"])
REGISTRY = ROOT / "logs/e10/watch_registry.json"
STATE = LOGDIR / "supervisor_state.json"
REAL = ("00", "U1", "U2", "U12")
CONSTRUCTED = ("A", "B", "AB")
STAGES = ("S1", "S1b", "S2", "S3", "S4", "S5", "S6")


def log(message: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(line, flush=True)
    with (LOGDIR / "supervisor.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def load_state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {"done": []}


def mark_done(step: str) -> None:
    state = load_state()
    if step not in state["done"]:
        state["done"].append(step)
    STATE.write_text(json.dumps(state, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def cli(args: list[str], log_name: str, *, approved: bool = True) -> int:
    """前台运行一个 CLI 阶段（CPU 或单进程 GPU），完整输出追加到日志。返回退出码。"""
    cmd = [PY, "-m", "src.e11.task2_u12_ab_dose60.run", *args, *(["--approved"] if approved else [])]
    log_path = LOGDIR / f"{log_name}.log"
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"\n=== {time.strftime('%F %T')} $ {' '.join(cmd)}\n")
        handle.flush()
        proc = subprocess.run(cmd, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
    tail = log_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:]
    log(f"cli {log_name}: EXIT {proc.returncode} {tail[0][:200] if tail else ''}")
    return proc.returncode


RESERVED_GPUS = {2}      # 用户规定：GPU 2 留给 Ollama（见记忆 nvidia-driver-mismatch-20261208），任何训练都不得占用


def free_gpus() -> list[int]:
    """实际空闲且未被预留的 GPU（升序）：空闲 = 已用显存 < 2 GiB 且卡上无其他计算进程。"""
    info = R.gpu_resources(C.load_all())
    return [g["index"] for g in sorted(info.get("gpus", []), key=lambda g: g["index"])
            if g["free"] and g["index"] not in RESERVED_GPUS]


def register_watch(session: str, logfile: Path, note: str, expect: list[str]) -> None:
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    entries = json.loads(REGISTRY.read_text(encoding="utf-8")) if REGISTRY.exists() and REGISTRY.read_text(
        encoding="utf-8").strip() else []
    entries = [e for e in entries if e.get("session") != session]
    entries.append({"session": session, "log": str(logfile), "expect": expect, "note": note,
                    "started": time.strftime("%Y-%m-%d %H:%M:%S")})
    REGISTRY.write_text(json.dumps(entries, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def launch_tmux(session: str, series: str, branch: str, gpu: int) -> tuple[Path, Path]:
    """在独立 tmux 会话里训练一条分支（物理 GPU 用 CUDA_VISIBLE_DEVICES 固定）；登记看门狗。"""
    logfile = LOGDIR / f"{series}_traj_{branch}.log"
    exitfile = LOGDIR / f"{series}_traj_{branch}.exit"
    exitfile.unlink(missing_ok=True)
    if subprocess.run(["tmux", "has-session", "-t", session], capture_output=True).returncode == 0:
        raise SystemExit(f"tmux session {session} already exists; refusing to collide")
    cmd = (f"cd {ROOT} && CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={gpu} "
           f"{PY} -m src.e11.task2_u12_ab_dose60.run --stage traj --series {series} --branch {branch} "
           f"--rounds 60 --gpu 0 --approved > {logfile} 2>&1; RC=$?; echo $RC > {exitfile}; "
           f"echo \"[$(date '+%F %T')] EXIT:$RC\" >> {logfile}")
    subprocess.run(["tmux", "new-session", "-d", "-s", session, f"bash -lc {json.dumps(cmd)}"], check=True)
    art = C.resolve_path(C.ROOTS["artifacts_root"]) / series / f"traj_{branch}"
    register_watch(session, logfile, f"E11 Task2 dose60 formal {series} branch={branch} phys_gpu={gpu} (60 rounds)",
                   [str(art / "global_060.safetensors"), str(art / "eval_dev" / "round_060.json"),
                    str(art / "eval_probe" / "round_060.json")])
    log(f"launched tmux={session} series={series} branch={branch} phys_gpu={gpu} log={logfile}")
    return logfile, exitfile


def wait_jobs(jobs: dict[str, tuple[str, Path, Path]]) -> None:
    """等待全部 tmux 作业：以退出码文件为准；会话消失而没有退出码文件 → 立即停止。"""
    while True:
        pending = {}
        for session, (name, logfile, exitfile) in jobs.items():
            if exitfile.exists():
                continue
            if subprocess.run(["tmux", "has-session", "-t", session], capture_output=True).returncode != 0:
                raise SystemExit(f"FATAL: session {session} ({name}) vanished without an exit file; see {logfile}")
            pending[session] = name
        if not pending:
            break
        time.sleep(30)
    bad = []
    for session, (name, logfile, exitfile) in jobs.items():
        rc = int(exitfile.read_text().strip() or 1)
        if rc != 0:
            bad.append((name, rc))
    if bad:
        raise SystemExit(f"STOP: non-zero exit code {bad}; all artifacts, logs and checkpoints preserved")


def run_queue(series: str, branches: list[str], tag: str) -> None:
    """把若干分支放到空闲 GPU 队列上并行训练（每卡一个队列，队列内串行）。"""
    gpus = free_gpus()[:2]
    if not gpus:
        raise SystemExit("STOP: no free GPU (each training job needs its own GPU)")
    queues: dict[int, list[str]] = {g: [] for g in gpus}
    for i, branch in enumerate(branches):
        queues[gpus[i % len(gpus)]].append(branch)
    log(f"{series} {tag}: queues {queues}")
    while any(queues.values()):
        jobs = {}
        for gpu, pending in queues.items():
            if pending:
                branch = pending.pop(0)
                session = f"dose60_{series}_{branch}_{tag}"
                jobs[session] = (f"{series}/{branch}", *launch_tmux(session, series, branch, gpu))
        wait_jobs(jobs)


def series_steps(series: str, branches: list[str], tag: str) -> None:
    step = f"{tag}:{series}:train"
    if step in load_state()["done"]:
        log(f"skip {step}")
        return
    run_queue(series, branches, tag)
    for branch in branches:                                   # 验收：60 轮 + 哈希链 + dev/probe 评价齐全
        if cli(["--stage", "evaluate", "--series", series, "--branch", branch], f"{series}_verify_{branch}") != 0:
            raise SystemExit(f"STOP: {series} {branch} failed post-training verification")
    mark_done(step)


def plan(cfg_all: dict) -> list[str]:
    design = cfg_all["design"]
    dev, hold = list(design["training"]["series"]["development"]), list(design["training"]["series"]["holdout"])
    rows = ["S1  " + " | ".join(f"{s}: 00/U1/U2/U12 x60" for s in dev),
            "S1b calibrate (dev 00) -> replay + defenses on 00/U1/U2/U12 (dev)",
            "S2  " + " | ".join(f"{s}: pin-shadow-g -> shadow-search (only if Q1 passes)" for s in dev),
            "S3  freeze-lambda (all four dev series must be GO; otherwise skip A/B/AB)",
            "S4  " + " | ".join(f"{s}: A/B/AB x60 -> verify-joint -> replay + defenses" for s in dev),
            "S5  " + " | ".join(f"{s}: 00/U1/U2/U12/A/B/AB x60 -> final-eval -> verify-joint -> replay + defenses"
                                for s in hold),
            "S6  final reports (7)"]
    return rows


def replay_and_defenses(series: str, branches: list[str], tag: str) -> None:
    """客户端检测回放 + 聚合防御（CPU；两者分开统计）。任一失败即停止。"""
    for branch in branches:
        for kind in ("replay", "defenses"):
            if cli(["--stage", kind, "--series", series, "--branch", branch],
                   f"{series}_{branch}_{kind}", approved=False) != 0:
                raise SystemExit(f"STOP: {kind} failed for {series} {branch}")


def run(cfg_all: dict, from_stage: str) -> int:
    design = cfg_all["design"]
    dev, hold = list(design["training"]["series"]["development"]), list(design["training"]["series"]["holdout"])
    readiness = R.stage_launch_check(cfg_all, issue=False)
    record = C.resolve_path(cfg_all["run"]["launch"]["user_approval_record"])
    if not (readiness["all_pass"] and record.exists() and all(readiness["training_switches"].values())):
        raise SystemExit(f"STOP: launch is not authorised: failed={readiness['failed_conditions']} "
                         f"switches={readiness['training_switches']} approval_record={record.exists()}")
    for stage in STAGES[STAGES.index(from_stage):]:
        state = load_state()["done"]
        if stage == "S1":                                    # Q1 从不终止 / 缩短 U1、U2 轨迹
            for series in dev:
                series_steps(series, list(REAL), "S1")
                if cli(["--stage", "interaction", "--series", series], f"{series}_interaction", approved=False) != 0:
                    raise SystemExit(f"STOP: interaction summary failed for {series}")
            mark_done("S1")
        elif stage == "S1b":
            if "S1b" not in state:
                if cli(["--stage", "calibrate"], "S1b_calibrate", approved=False) != 0:
                    raise SystemExit("STOP: detection calibration failed")
                for series in dev:
                    replay_and_defenses(series, list(REAL), "S1b")
                mark_done("S1b")
        elif stage == "S2":
            for series in dev:
                if any(step.startswith(f"S2:{series}:") for step in state):
                    continue
                if cli(["--stage", "pin-shadow-g", "--series", series], f"{series}_pin_shadow_g", approved=False) != 0:
                    log(f"{series}: Q1 not satisfied -> shadow / A / B / AB skipped for this series (results kept)")
                    mark_done(f"S2:{series}:Q1_FAILED")
                    continue
                if cli(["--stage", "shadow-search", "--series", series, "--gpu", str((free_gpus() or [0])[0])],
                       f"{series}_shadow_search") != 0:
                    raise SystemExit(f"STOP: shadow search failed for {series}")
                mark_done(f"S2:{series}:round{read_shadow_round(series)}")
        elif stage == "S3":
            if not any(step.startswith("S3:") for step in state):
                rc = cli(["--stage", "freeze-lambda"], "S3_freeze_lambda", approved=False)
                frozen = json.loads((C.resolve_path(C.ROOTS["artifacts_root"]) / "frozen_lambda.json").read_text())
                mark_done("S3:" + str(frozen.get("verdict")))
                if rc != 0:
                    log(f"global lambda verdict {frozen.get('verdict')}: A / B / AB stages are skipped; "
                        "all U1 / U2 / U12 results are kept")
            state = load_state()["done"]
        elif stage == "S4":
            if not any(step == "S3:GO" for step in state):
                log("skip S4 (no frozen global lambda)")
                continue
            for series in dev:
                if any(step.startswith(f"S2:{series}:Q1_FAILED") for step in state):
                    continue
                series_steps(series, list(CONSTRUCTED), "S4")
                if cli(["--stage", "verify-joint", "--series", series], f"{series}_verify_joint", approved=False) != 0:
                    raise SystemExit(f"STOP: verify-joint failed for {series}")
                replay_and_defenses(series, list(CONSTRUCTED), "S4")
            mark_done("S4")
        elif stage == "S5":
            has_ab = any(step == "S3:GO" for step in state)
            for series in hold:
                branches = list(REAL) + (list(CONSTRUCTED) if has_ab else [])
                series_steps(series, branches, "S5")
                for branch in branches:
                    if cli(["--stage", "evaluate", "--series", series, "--branch", branch, "--final-eval"],
                           f"{series}_{branch}_final_eval") != 0:
                        raise SystemExit(f"STOP: final evaluation failed for {series} {branch}")
                replay_and_defenses(series, branches, "S5")
                if has_ab and cli(["--stage", "verify-joint", "--series", series], f"{series}_verify_joint",
                                  approved=False) != 0:
                    raise SystemExit(f"STOP: verify-joint failed for {series}")
                if cli(["--stage", "interaction", "--series", series, "--final-eval"],
                       f"{series}_interaction_final", approved=False) != 0:
                    raise SystemExit(f"STOP: final interaction failed for {series}")
            mark_done("S5")
        elif stage == "S6":
            out = C.resolve_path(C.ROOTS["reports_root"]) / "final"
            out.mkdir(parents=True, exist_ok=True)
            for name, body in RP_final(cfg_all).items():
                (out / name).write_text(body, encoding="utf-8")
            mark_done("S6")
    log("=== dose60 SUPERVISOR FINISHED ===")
    return 0


def read_shadow_round(series: str) -> int:
    """pin-shadow-g 写出的 shadow_g_selection.json 里的计划轮次。"""
    path = C.resolve_path(C.ROOTS["artifacts_root"]) / series / "shadow_g_selection.json"
    return int(json.loads(path.read_text(encoding="utf-8"))["pin"][series]["plan_round"])


def RP_final(cfg_all: dict) -> dict:
    from src.e11.task2_u12_ab_dose60 import reports as RP
    return RP.final_reports(cfg_all)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--from-stage", default="S1", choices=STAGES)
    args = ap.parse_args()
    cfg_all = C.load_all()
    if args.plan:
        LOGDIR.mkdir(parents=True, exist_ok=True)
        log("PLAN (nothing is launched):")
        for row in plan(cfg_all):
            log("  " + row)
        readiness = R.stage_launch_check(cfg_all, issue=False)
        log(f"launch readiness: {readiness['status']} failed={readiness['failed_conditions']}")
        return 0 if readiness["all_pass"] else 2
    if args.run:
        if shutil.which("tmux") is None or "TMUX" not in __import__("os").environ:
            raise SystemExit("run the supervisor inside a tmux session (tmux new-session -d -s dose60_sup '...')")
        return run(cfg_all, args.from_stage)
    ap.print_help()
    return 64


if __name__ == "__main__":
    sys.exit(main())
