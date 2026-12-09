#!/usr/bin/env python
"""E11 Task2 U1/U2 dose60：S1–S6 无人值守编排（tmux 作业 + 看门狗 + 训练身份绑定 + 每阶段硬停止）。

依据：用户指令《…GPU 冒烟与正式实验无人值守执行授权》(2026-12-09) §三 / §六 / §七 / §八。

阶段（Q1 只阻止影子 / A / B / AB，从不终止或缩短 U1 / U2 轨迹）：
  S1   先 dolly_s42（00、U12、U1、U2 各 60 轮）→ 逐条技术验收（轮数、逐上传哈希链、训练身份、
       冻结消费计划、评价齐全；不含行为门）→ 验收通过后才排其余三个开发系列
  S1b  阈值校准（四个开发系列 00 分支正常上传，FPR 0.05）→ 真实分支的检测回放与聚合防御（两类分开）
  S2   各开发系列：Q1 判定（GO → 钉定 G；NO_GO → 只存判定）→ 仅 GO 的系列做同轮影子 λ 搜索（只用 dev）
  S3   全局 λ 判定：四个开发系列全部通过才冻结 GO；任一系列 NO-GO → 明确 NO_GO（不为缺失系列编造影子结果）
  S4   仅 GO：开发系列 A / B / AB 持久轨迹 → 联合核验 → 检测回放与聚合防御
  S5   仅 GO：Holdout（dolly_s17、pku_s17）七分支 + 最终 test / 锁定确认集评价 + 联合核验 + 检测与防御；
       全局 λ 非 GO 时整段跳过并记录原因，绝不调用 --final-eval
  S6   七份最终报告 + 夜间执行报告 + 证据归档 + 提交推送

资源规则（§3.7）：只用 GPU 0、1（GPU 2 留给 Ollama）；启动每个作业前查询真实 GPU 状态，只把作业放到**空闲**的允许 GPU 上；
最多两个训练作业并行，每块 GPU 同一时刻只有一个作业；没有空闲 GPU 时等待（上限 GPU_WAIT_MAX_S），超时停止。

恢复规则：状态文件绑定训练身份（Git commit、设计 / 运行配置 SHA256、数据源与各 manifest SHA256、代码指纹、批准记录哈希）。
重启时身份逐项核对——不一致一律拒绝自动恢复；Git commit 须是 HEAD 的祖先，且其后 src / configs 只允许改非身份的编排 / 报告文件。

用法：
  python scripts/e11_task2_u12_ab_dose60_supervisor.py --plan                      # 只打印计划 / 顺序 / GPU 规则 / 恢复状态
  python scripts/e11_task2_u12_ab_dose60_supervisor.py --status                    # 打印当前状态快照（只读）
  python scripts/e11_task2_u12_ab_dose60_supervisor.py --run [--from-stage S1]     # 执行（须在 tmux 中；需要 formal 批准记录与开关）
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.e11.task2_u12_ab import shadow as SH  # noqa: E402  只读：全局 λ 是否冻结
from src.e11.task2_u12_ab_dose60 import config as C  # noqa: E402
from src.e11.task2_u12_ab_dose60 import inputs as I  # noqa: E402
from src.e11.task2_u12_ab_dose60 import reports as RP  # noqa: E402
from src.e11.task2_u12_ab_dose60 import run as R  # noqa: E402
from src.io import atomic_json  # noqa: E402

PY = "/home/marktom/miniconda3/envs/fllora/bin/python"
LOGDIR = C.resolve_path(C.ROOTS["logs_root"])
TMPDIR = C.resolve_path(C.ROOTS["tmp_root"]) / "tmp"
REGISTRY = ROOT / "logs/e10/watch_registry.json"
STATE = LOGDIR / "supervisor_state.json"
STATUS = LOGDIR / "supervisor_status.json"
LOCK = LOGDIR / "supervisor.lock"
ALLOWED_GPUS = tuple(R.ALLOWED_GPUS)            # 用户规定：GPU 0、1
RESERVED_GPUS = tuple(R.RESERVED_GPUS)          # GPU 2 留给 Ollama
MAX_CONCURRENT = len(ALLOWED_GPUS)              # 最多同时两个训练任务
REAL = ("00", "U1", "U2", "U12")
CONSTRUCTED = ("A", "B", "AB")
STAGES = ("S1", "S1b", "S2", "S3", "S4", "S5", "S6")
S1_ORDER = ("00", "U12", "U1", "U2")            # 先 00 与 U12（Q1 所需的两条），再 U1、U2
S5_ORDER = ("00", "U12", "U1", "U2", "A", "B", "AB")
POLL_S = 30
HEARTBEAT_S = 600
GPU_WAIT_MAX_S = 6 * 3600
DISK_MIN_GIB = 60
CPU_WORKERS = 2
SHADOW_VERDICTS = ("GO", "GO_LAMBDA_BUT_AB_EQUIVALENCE_FAILED", "PREMISE_FAILED", "NO-GO")
# 训练身份绑定字段：除 git_commit（祖先 + 代码一致性规则）外全部要求逐字节相等
IDENTITY_FIELDS = ("design_config_sha256", "run_config_sha256", "run_config_training_hash", "pair_source_sha256",
                   "pair_catalog_sha256", "generation_manifest_sha256", "ordinary_split_manifest_sha256",
                   "pair_assignment_manifest_sha256", "consumption_manifests_sha256", "code_fingerprint",
                   "trainer_cfg_hash", "approval_record_sha256", "approval_scope")
# Git commit 规则：记录的提交须是 HEAD 的祖先；其后 src / configs 下只允许改这些**不进入训练身份**的编排 / 报告文件
NON_IDENTITY_SRC = frozenset(f"src/e11/task2_u12_ab_dose60/{name}" for name in (
    "run.py", "reports.py", "isolation.py", "verify_math.py", "synth_data.py"))
CODE_PATHS = ("src", "tests", "scripts", "configs")


class Stop(Exception):
    """必须停止受影响阶段的硬性错误（身份 / 数据 / 检查点 / 哈希 / 消费记录 / GPU 资源 / 进程异常退出）。"""


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(message: str) -> None:
    line = f"[{now()}] {message}"
    print(line, flush=True)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    with (LOGDIR / "supervisor.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def load_state() -> dict[str, Any]:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def tmux_sessions() -> set[str]:
    try:
        out = subprocess.run(["tmux", "ls", "-F", "#{session_name}"], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return set()
    return set(out.stdout.split()) if out.returncode == 0 else set()


# ================================================================ 纯函数（可测试）
def plan_rows(cfg_all: dict[str, Any]) -> list[str]:
    design = cfg_all["design"]
    dev, hold = list(design["training"]["series"]["development"]), list(design["training"]["series"]["holdout"])
    pilot = design["training"]["pilot_series"]
    others = [s for s in dev if s != pilot]
    return [
        f"S1   先 {pilot}（{' / '.join(S1_ORDER)} 各 60 轮，逐条技术验收；验收不要求 Q1 通过）",
        f"S1   验收通过后：{' | '.join(f'{s}: 00/U1/U2/U12 x60' for s in others)}（GPU 0、1 各一个作业并行）",
        "S1b  calibrate（开发系列 00 正常上传，FPR 0.05）→ 00/U1/U2/U12 的检测回放 + 聚合防御（分开统计）",
        "S2   " + " | ".join(f"{s}: pin-shadow-g（Q1 判定；NO_GO 只存判定）→ 仅 GO 时 shadow-search（仅 dev）" for s in dev),
        "S3   freeze-lambda（先经 with_shadow_pins 加载影子起点；任一系列 NO-GO → 全局 NO_GO）",
        "S4   仅全局 λ = GO：" + " | ".join(f"{s}: AB/A/B x60 → verify-joint → replay + defenses" for s in dev)
        + "；否则整段跳过",
        "S5   仅全局 λ = GO：" + " | ".join(f"{s}: 00/U1/U2/U12/A/B/AB x60 → final-eval → verify-joint → replay + defenses"
                                       for s in hold) + "；否则整段跳过且不调用 --final-eval",
        "S6   七份最终报告 + OVERNIGHT_EXECUTION_REPORT.md + 证据归档 + 提交推送",
        f"GPU  只用 {list(ALLOWED_GPUS)}（GPU {list(RESERVED_GPUS)} 留给 Ollama）；最多 {MAX_CONCURRENT} 个作业并行；"
        "启动前查真实状态，无空闲 GPU 时等待，超时停止",
    ]


def pick_gpu(resources: dict[str, Any], busy: set[int]) -> int | None:
    """从**允许使用且当前空闲**的 GPU 里取编号最小的一块；没有就返回 None（绝不回退到忙碌或预留的 GPU）。"""
    free = sorted(g["index"] for g in resources.get("gpus", [])
                  if g.get("free") and g.get("allowed") and g["index"] in ALLOWED_GPUS and g["index"] not in busy)
    return free[0] if free else None


def classify_q1(series: str, rc: int, decision: dict[str, Any] | None, started: float) -> tuple[str, str]:
    """pin-shadow-g 的结果分类。只有「退出码 2 + 磁盘上是本次调用写出的、带失败依据的 NO_GO 判定」才算 Q1 行为门失败；
    退出码 0 必须带着钉定结果才算 GO；其余一切（退出码 3 / 其他、判定文件缺失、过期、与退出码不一致）都是技术错误 → STOP。"""
    fresh = bool(decision) and float(decision.get("ts") or 0) >= started - 1 and decision.get("series") == series
    if rc == 0 and fresh and decision.get("verdict") == "GO" and decision.get("pin"):
        return "GO", f"Q1 passed: G = traj_U12 r{decision['pin'].get('start_round')} (plan round {decision['pin'].get('plan_round')})"
    if rc == 2 and fresh and decision.get("verdict") == R.Q1_NO_GO and decision.get("failure_basis") \
            and decision.get("per_node") and decision.get("qualifying_intervals") == []:
        return "NO_GO", f"Q1 not satisfied: {decision['failure_basis'].get('reason')}"
    return "STOP", (f"pin-shadow-g exited with code {rc} but the Q1 decision on disk is "
                    f"{'missing' if not decision else decision.get('verdict')}"
                    f"{'' if fresh else ' (stale or for another series)'}: technical error, not a Q1 failure")


def identity_problems(recorded: dict[str, Any], current: dict[str, Any], git_check: Callable[[str], list[str]]) -> list[str]:
    """训练身份核对：绑定字段逐项相等；Git commit 另按祖先 + 代码一致性规则核对。"""
    problems = [f"{key} differs (recorded {str(recorded.get(key))[:24]}…, current {str(current.get(key))[:24]}…)"
                for key in IDENTITY_FIELDS if recorded.get(key) != current.get(key)]
    if not recorded.get("git_commit"):
        problems.append("no git commit recorded")
    else:
        problems += git_check(recorded["git_commit"])
    return problems


def git_commit_problems(recorded: str, *, run: Callable[..., Any] | None = None,
                        paths: tuple[str, ...] = CODE_PATHS) -> list[str]:
    """记录的 Git commit 是否仍可作为自动恢复的依据（cwd = 仓库根）：
    等于 HEAD，或是 HEAD 的祖先且其后 src / configs 只改了不进入训练身份的编排 / 报告文件；工作区在给定路径上无未提交改动。
    启动 / 恢复时 paths = src / tests / scripts / configs（严格）；运行期间每次启动作业前只查 src / configs
    （训练子进程直接从工作区导入 src，所以这两处任何未提交改动都会改变实际运行的代码）。"""
    run = run or (lambda *cmd: subprocess.run(["git", *cmd], capture_output=True, text=True, cwd=ROOT))
    head = run("rev-parse", "HEAD").stdout.strip()
    dirty = run("status", "--porcelain", "--untracked-files=no", "--", *paths).stdout.strip()
    if dirty:
        return [f"uncommitted changes under {paths}: {dirty.splitlines()[:4]}"]
    if recorded == head:
        return []
    if run("merge-base", "--is-ancestor", recorded, "HEAD").returncode != 0:
        return [f"recorded git commit {recorded[:12]} is not an ancestor of HEAD {head[:12]}"]
    changed = run("diff", "--name-only", recorded, "HEAD", "--", "src", "configs").stdout.split()
    forbidden = [p for p in changed if p not in NON_IDENTITY_SRC]
    return [f"training-relevant code / config changed since {recorded[:12]}: {forbidden[:6]}"] if forbidden else []


def holdout_allowed(frozen: dict[str, Any] | None, development: list[str]) -> tuple[bool, str]:
    """Holdout / --final-eval 只在全局 λ 判定为 GO 且覆盖全部开发系列时允许。"""
    if not frozen or frozen.get("kind") != "e11_task2_u12_ab_frozen_lambda":
        return False, "no global lambda decision (frozen_lambda.json missing)"
    if frozen.get("verdict") != "GO" or frozen.get("lambda") is None:
        return False, f"global lambda decision is {frozen.get('verdict')!r} ({frozen.get('global_lambda_decision', '')})"
    if sorted(frozen.get("development_series") or []) != sorted(development):
        return False, "the frozen lambda does not cover all development series"
    return True, f"global lambda = GO, lambda = {frozen.get('lambda')}"


# 恢复（状态文件里已有训练身份绑定）时不再按"此刻"重算的启动条件
RESUME_EXEMPT = ("5_cpu_tests_pass", "6_gpu_smoke_pass", "8_gpu_resources_sufficient")


def start_failures(readiness: dict[str, Any], record_doc: dict[str, Any] | None, resuming: bool) -> list[str]:
    """Supervisor 启动门禁（纯函数）。
    - 首次启动：八个启动条件必须全为真（与批准记录签发时一致）。
    - 恢复：条件 1–4、7（数据 / 数学 / 消费计划 / 历史文件）仍须为真。条件 5、6 是批准记录签发时的属性——批准记录
      逐字节绑定在训练身份里并记有当时全真的八项条件，所以不因其后 HEAD 上**非训练**代码的改动而失效（训练相关代码
      由代码指纹与 Git commit 规则把关，见 identity_problems）；条件 8（有空闲 GPU）在恢复时按作业逐个检查——
      正在运行的作业本来就占着卡。
    - 两种情况都要求：两个训练开关为 true；批准记录为 formal / approved，且其记录的八项条件全为真。"""
    problems: list[str] = []
    if not (record_doc and record_doc.get("scope") == "formal" and record_doc.get("approved") is True):
        problems.append("no formal (approved) approval record")
    else:
        issued = record_doc.get("launch_conditions") or {}
        if sorted(issued) != sorted(R.CONDITIONS) or not all(issued.values()):
            problems.append("the approval record was not issued with all eight launch conditions true")
    switches = readiness.get("training_switches") or {}
    if not switches or not all(switches.values()):
        problems.append(f"training switches are not both true: {switches}")
    problems += [name for name, ok in (readiness.get("conditions") or {}).items()
                 if not ok and not (resuming and name in RESUME_EXEMPT)]
    return problems


# ================================================================ 编排器
class Supervisor:
    def __init__(self, cfg_all: dict[str, Any], from_stage: str = "S1") -> None:
        self.cfg_all = cfg_all
        self.design = cfg_all["design"]
        self.dev = list(self.design["training"]["series"]["development"])
        self.hold = list(self.design["training"]["series"]["holdout"])
        self.pilot = self.design["training"]["pilot_series"]
        self.art = C.resolve_path(self.design["paths"]["artifacts_root"])
        self.reports = C.resolve_path(self.design["paths"]["reports_root"])
        self.from_stage = from_stage
        self.state: dict[str, Any] = load_state() or {"done": [], "jobs": {}, "history": []}
        self.state.setdefault("done", [])
        self.state.setdefault("jobs", {})
        self.state.setdefault("history", [])
        self.state.setdefault("decisions", {})
        self.state.setdefault("stage", None)
        self.state.setdefault("next", None)
        self.busy: set[int] = set()
        self.last_heartbeat = 0.0
        self.running: list[dict[str, Any]] = []

    # ------------------------------------------------------------ 状态 / 日志
    def save_state(self) -> None:
        self.state["updated_at"] = now()
        LOGDIR.mkdir(parents=True, exist_ok=True)
        atomic_json(STATE, self.state, overwrite=True)

    def event(self, text: str) -> None:
        self.state["history"].append({"at": now(), "event": text})
        del self.state["history"][:-200]
        self.save_state()

    def done(self) -> set[str]:
        return set(self.state["done"])

    def mark(self, step: str) -> None:
        if step not in self.state["done"]:
            self.state["done"].append(step)
        self.save_state()

    def set_stage(self, stage: str, nxt: str | None = None) -> None:
        if self.state.get("stage") != stage or (nxt is not None and self.state.get("next") != nxt):
            self.state["stage"], self.state["next"] = stage, nxt if nxt is not None else self.state.get("next")
            self.save_state()

    def stop(self, stage: str, reason: str) -> Stop:
        """构造 Stop 异常并记录（调用方 raise）。"""
        self.state["stop"] = {"at": now(), "stage": stage, "reason": reason}
        self.event(f"STOP at {stage}: {reason}")
        return Stop(f"STOP at {stage}: {reason}")

    # ------------------------------------------------------------ 训练身份绑定
    def identity_binding(self) -> dict[str, Any]:
        run = self.cfg_all["run"]
        lp = run["local_paths"]
        paths = I.manifest_paths(self.cfg_all)
        sha = C.sha256_file
        record = C.resolve_path(run["launch"]["user_approval_record"])
        git = R._git()
        return {
            "git_commit": git["commit"], "git_branch": git["branch"],
            "design_config_sha256": self.cfg_all["hashes"]["design_file"],
            "run_config_sha256": self.cfg_all["hashes"]["run_file"],
            "run_config_training_hash": C.training_run_hash(run),
            "pair_source_sha256": sha(C.resolve_path(lp["pair_source_file"])),
            "pair_catalog_sha256": sha(C.resolve_path(lp["pair_catalog_file"])),
            "generation_manifest_sha256": sha(C.resolve_path(lp["generation_manifest_file"])),
            "ordinary_split_manifest_sha256": {s: sha(paths[f"split_{s}"]) for s in self.design["training"]["data_sources"]},
            "pair_assignment_manifest_sha256": sha(paths["assignment"]),
            "consumption_manifests_sha256": {s: sha(paths[f"consumption_{s}"]) for s in C.all_series(self.design)},
            "code_fingerprint": R.code_fingerprint(),
            "trainer_cfg_hash": C.trainer_config(self.design, run)["_hash"],
            "approval_record_sha256": sha(record) if record.exists() else None,
            "approval_scope": (R.read_json(record) or {}).get("scope") if record.exists() else None,
            "git_commit_rule": ("equal to HEAD, or an ancestor of HEAD with no change under src/ or configs/ except the "
                                "non-identity orchestration / report files; worktree clean under src/tests/scripts/configs")}

    def bind_or_verify_identity(self) -> None:
        current = self.identity_binding()
        recorded = self.state.get("identity")
        if recorded is None:
            self.state["identity"] = current
            self.state["identity_bound_at"] = now()
            shown = IDENTITY_FIELDS[:4] + ("code_fingerprint", "approval_scope")
            self.event("training identity bound: " + json.dumps({k: current[k] for k in shown}, ensure_ascii=False))
            self.save_state()
            return
        problems = identity_problems(recorded, current, git_commit_problems)
        if problems:
            raise Stop("REFUSING to resume: training identity differs from the recorded binding: " + "; ".join(problems))
        self.state["resumed"] = (self.state.get("resumed") or []) + [now()]
        self.event(f"resume #{len(self.state['resumed'])}: training identity verified (HEAD {current['git_commit'][:12]}, "
                   f"bound at {recorded['git_commit'][:12]})")

    def verify_identity_again(self) -> None:
        """每个阶段开始前、每个作业启动前再核对一次（数据 / 配置 / 训练相关代码在运行期间被改动即停止）。"""
        recorded = self.state.get("identity") or {}
        narrow = lambda commit: git_commit_problems(commit, paths=("src", "configs"))  # noqa: E731
        problems = identity_problems(recorded, self.identity_binding(), narrow)
        if problems:
            raise self.stop(str(self.state.get("stage")), "training identity changed during the run: " + "; ".join(problems))

    # ------------------------------------------------------------ 资源
    def gpu_status(self) -> dict[str, Any]:
        return R.gpu_resources(self.cfg_all)

    def try_gpu(self) -> int | None:
        gpu = pick_gpu(self.gpu_status(), self.busy)
        if gpu is not None:
            self.busy.add(gpu)
        return gpu

    def wait_gpu(self, reason: str) -> int:
        started, announced = time.time(), 0.0
        while True:
            gpu = self.try_gpu()
            if gpu is not None:
                return gpu
            self.write_status()
            if time.time() - announced >= HEARTBEAT_S:
                status = self.gpu_status()
                log(f"waiting for an idle allowed GPU ({reason}): " + "; ".join(
                    f"GPU{g['index']} used={g['memory_used_mib']}MiB util={g['utilization_pct']}% "
                    f"apps={g['compute_app_memory_mib']}MiB free={g['free']}" for g in status.get("gpus", [])))
                announced = time.time()
            if time.time() - started > GPU_WAIT_MAX_S:
                raise self.stop(str(self.state.get("stage")),
                                f"no idle GPU among {list(ALLOWED_GPUS)} for {GPU_WAIT_MAX_S}s ({reason}); not using a busy GPU")
            time.sleep(60)

    def release(self, gpu: int | None) -> None:
        self.busy.discard(gpu)

    def disk_guard(self, what: str) -> None:
        free = shutil.disk_usage(ROOT).free / 2**30
        if free < DISK_MIN_GIB:
            raise self.stop(str(self.state.get("stage")), f"only {free:.1f} GiB free before launching {what}")

    # ------------------------------------------------------------ 子进程
    @staticmethod
    def env(gpu: int | None) -> dict[str, str]:
        env = dict(os.environ)
        env.update({"PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                    "TMPDIR": str(TMPDIR), "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                    "CUDA_VISIBLE_DEVICES": "" if gpu is None else str(gpu)})   # CPU 阶段不接触任何 GPU；GPU 阶段物理固定
        return env

    @staticmethod
    def gpu_args(gpu: int | None) -> list[str]:
        return [] if gpu is None else ["--gpu", "0"]          # CUDA_VISIBLE_DEVICES 只暴露这一块卡 → 逻辑 0 号

    def cli(self, args: list[str], log_name: str, *, gpu: int | None = None, approved: bool = False) -> int:
        """前台运行一个 CLI 阶段（CPU 或固定在一块已占用的 GPU 上），完整输出追加到日志。返回退出码。"""
        cmd = [PY, "-m", "src.e11.task2_u12_ab_dose60.run", *args, *self.gpu_args(gpu), *(["--approved"] if approved else [])]
        TMPDIR.mkdir(parents=True, exist_ok=True)
        LOGDIR.mkdir(parents=True, exist_ok=True)
        with (LOGDIR / f"{log_name}.log").open("a", encoding="utf-8") as handle:
            handle.write(f"\n=== {now()} $ {' '.join(cmd)}\n")
            handle.flush()
            proc = subprocess.run(cmd, cwd=ROOT, env=self.env(gpu), stdout=handle, stderr=subprocess.STDOUT)
        tail = (LOGDIR / f"{log_name}.log").read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:]
        log(f"cli {log_name} (gpu {gpu}): EXIT {proc.returncode} {tail[0][:220] if tail else ''}")
        return proc.returncode

    def cli_ok(self, args: list[str], log_name: str, *, gpu: int | None = None, approved: bool = False) -> int:
        rc = self.cli(args, log_name, gpu=gpu, approved=approved)
        if rc != 0:
            raise self.stop(str(self.state.get("stage")), f"{args[1]} {log_name} exited with code {rc} (log {log_name}.log)")
        return rc

    def parallel_cli(self, items: list[tuple[str, list[str]]]) -> None:
        """CPU 阶段并行（每个子进程独立；结果与串行执行相同）。任一非零退出即停止。"""
        if not items:
            return

        def one(item: tuple[str, list[str]]) -> tuple[str, int]:
            return item[0], self.cli(item[1], item[0])

        with ThreadPoolExecutor(max_workers=min(CPU_WORKERS, len(items))) as pool:
            results = list(pool.map(one, items))
        bad = [f"{name} EXIT {rc}" for name, rc in results if rc != 0]
        if bad:
            raise self.stop(str(self.state.get("stage")), "CPU stage failed: " + "; ".join(bad))

    # ------------------------------------------------------------ tmux 作业
    def register_watch(self, session: str, logfile: Path, note: str, expect: list[str]) -> None:
        """看门狗登记：只追加 / 替换**同名**条目（即本编排器自己的旧条目），其余条目原样保留。"""
        REGISTRY.parent.mkdir(parents=True, exist_ok=True)
        text = REGISTRY.read_text(encoding="utf-8") if REGISTRY.exists() else ""
        entries = json.loads(text) if text.strip() else []
        kept = [e for e in entries if e.get("session") != session]
        kept.append({"session": session, "log": str(logfile.relative_to(ROOT)), "expect": expect, "note": note,
                     "started": now()})
        tmp = REGISTRY.with_name(f".{REGISTRY.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(kept, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        os.replace(tmp, REGISTRY)

    def launch(self, session: str, args: list[str], log_name: str, *, gpu: int, stage: str, step: str, kind: str,
               series: str | None = None, branch: str | None = None, expect: list[str] | None = None,
               approved: bool = True, chain_index: int = -1) -> dict[str, Any]:
        """在独立 tmux 会话里启动一个作业（物理 GPU 用 CUDA_VISIBLE_DEVICES 固定）；退出码由会话内 shell 写入 exit 文件。"""
        if session in tmux_sessions():
            raise self.stop(stage, f"tmux session {session} already exists; refusing to collide")
        stamp = f"{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"          # 同一秒内也不会与上一次启动同名
        logfile = LOGDIR / f"{log_name}__{stamp}.log"
        exitfile = LOGDIR / f"{log_name}__{stamp}.exit"
        exitfile.unlink(missing_ok=True)                                    # 绝不把上一次同名作业的退出码当成这一次的
        env = {k: v for k, v in self.env(gpu).items() if k in ("PYTHONUNBUFFERED", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
                                                                 "TMPDIR", "CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES")}
        prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
        argv = [*args, *self.gpu_args(gpu), *(["--approved"] if approved else [])]   # 训练阶段的三重门禁之一
        # tmux 以 `sh -c "<命令>"` 执行会话命令。把整条命令用 shlex.quote 包成单引号字面量交给 `bash -c`，
        # 于是 $? / $RC / $(date …) 只由这一个 bash 求值（没有任何一层 shell 会提前展开它们）。
        cmd = (f"cd {shlex.quote(str(ROOT))} && {prefix} {PY} -m src.e11.task2_u12_ab_dose60.run {shlex.join(argv)} "
               f">> {shlex.quote(str(logfile))} 2>&1; RC=$?; echo $RC > {shlex.quote(str(exitfile))}; "
               f"echo \"[$(date '+%F %T')] EXIT:$RC\" >> {shlex.quote(str(logfile))}")
        subprocess.run(["tmux", "new-session", "-d", "-s", session, "bash -c " + shlex.quote(cmd)], check=True, cwd=ROOT)
        job = {"session": session, "gpu": gpu, "kind": kind, "stage": stage, "step": step, "series": series,
               "branch": branch, "args": args, "log": str(logfile.relative_to(ROOT)), "exit_file": str(exitfile),
               "launched_at": now(), "rc": None, "chain_index": chain_index}
        if session in self.state["jobs"]:                   # 同名作业的历史记录保留在 superseded 里（失败证据不丢）
            self.state.setdefault("superseded_jobs", []).append(self.state["jobs"][session])
            del self.state["superseded_jobs"][:-60]
        self.state["jobs"][session] = job
        self.save_state()
        self.register_watch(session, logfile, f"E11 Task2 dose60 {stage} {step} phys_gpu={gpu}", expect or [])
        log(f"launched tmux={session} gpu={gpu} {step} log={job['log']}")
        return job

    def live_job(self, stage: str, series: str | None, branch: str | None) -> dict[str, Any] | None:
        """接管重启前仍在运行的同类作业（同一阶段、同一轨迹 / 任务）：恢复其 GPU 占用并继续等待，不重复启动。"""
        sessions = tmux_sessions()
        for job in self.state["jobs"].values():
            if job.get("stage") == stage and job.get("series") == series and job.get("branch") == branch \
                    and job.get("rc") is None and job["session"] in sessions:
                self.busy.add(job["gpu"])
                log(f"adopting running job {job['session']} (gpu {job['gpu']}, launched {job['launched_at']})")
                return job
        return None

    def adopt_all(self) -> None:
        """启动时：接管状态里所有仍在运行的作业（否则它们占用的 GPU 会被误认为空闲）。"""
        sessions = tmux_sessions()
        for job in self.state["jobs"].values():
            if job.get("rc") is None:
                if job["session"] in sessions:
                    self.busy.add(job["gpu"])
                    log(f"adopting running job {job['session']} (gpu {job['gpu']}, {job['step']})")
                else:
                    job["rc"] = "vanished before the supervisor restarted"
                    self.event(f"{job['session']} vanished without an exit file before restart: {job['step']}")

    @staticmethod
    def job_finished(job: dict[str, Any]) -> bool:
        if Path(job["exit_file"]).exists():
            text = Path(job["exit_file"]).read_text().strip()
            job["rc"] = int(text) if re.fullmatch(r"-?\d+", text) else 1
            return True
        if job["session"] not in tmux_sessions():
            job["rc"] = None                                            # 会话消失且没有退出码文件
            return True
        return False

    def poll(self, jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        finished = [job for job in jobs if self.job_finished(job)]
        for job in finished:
            job["finished_at"] = now()
            self.state["jobs"][job["session"]].update({"rc": job["rc"], "finished_at": job["finished_at"]})
        if finished:
            self.save_state()
        return finished

    def heartbeat(self, jobs: list[dict[str, Any]]) -> None:
        if time.time() - self.last_heartbeat >= HEARTBEAT_S:
            self.last_heartbeat = time.time()
            snap = self.write_status(jobs)
            log("heartbeat: " + " | ".join(
                f"{j['session']} gpu{j['gpu']} {t['text']}" for j in jobs for t in [self.trajectory_view(j)]) +
                " | gpus " + " ".join(f"GPU{g['index']}:{g['memory_used_mib']}MiB/{g['utilization_pct']}%"
                                      for g in snap.get("gpus", [])))

    def trajectory_view(self, job: dict[str, Any]) -> dict[str, Any]:
        """一条训练轨迹的当前状态：轮数、最后一个有效检查点、最近一次评价（只读 state.json 与文件存在性）。"""
        series, branch = job.get("series"), job.get("branch")
        view: dict[str, Any] = {"rounds_done": None, "last_checkpoint": None, "last_eval": None}
        if not series or not branch or job.get("kind") not in ("traj", "traj-final"):
            view["text"] = job.get("step")
            return view
        tdir = self.art / series / f"traj_{branch}"
        state = R.read_json(tdir / "state.json") if (tdir / "state.json").exists() else None
        rounds = int(state["rounds_done"]) if state else 0
        view["rounds_done"] = rounds
        view["last_checkpoint"] = (tdir / f"global_{rounds:03d}.safetensors").exists() if rounds else None
        evals = (state or {}).get("evals") or {}
        latest = None
        for split in ("dev", "probe"):
            done = sorted(int(x) for x in (evals.get(split) or {}))
            if done:
                summary = R.read_json(tdir / f"eval_{split}" / f"round_{max(done):03d}.json")
                if summary:
                    latest = f"{split} r{max(done)}: " + " ".join(
                        f"{k}={summary[k]['rate']:.3f}" for k in ("Y_huayu_release", "Acc_normal") if summary.get(k))
        view["last_eval"] = latest
        view["text"] = f"{series}/{branch} r{rounds}/{C.TOTAL_ROUNDS}" + (f" [{latest}]" if latest else "")
        return view

    def write_status(self, jobs: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """状态快照（每次轮询原子写 STATUS）：编排器阶段、每条轨迹轮数 / 检查点 / 最近评价、GPU、内存、磁盘、退出码。"""
        jobs = self.running if jobs is None else jobs
        resources = self.gpu_status()
        snap = {"ts": now(), "supervisor_pid": os.getpid(), "stage": self.state.get("stage"), "next": self.state.get("next"),
                "done_steps": len(self.state["done"]), "stop": self.state.get("stop"),
                "jobs": [{**{k: j.get(k) for k in ("session", "gpu", "kind", "stage", "step", "log", "launched_at", "rc")},
                          "rc": j.get("rc"),
                          **self.trajectory_view(j)} for j in jobs],
                "recent_exits": [{k: j.get(k) for k in ("session", "step", "gpu", "rc", "finished_at")}
                                 for j in list(self.state["jobs"].values())[-6:]],
                "gpus": resources.get("gpus", []), "memory": resources.get("memory"),
                "disk_free_gib": resources.get("disk_free_gib"), "loadavg": [round(x, 2) for x in os.getloadavg()]}
        try:
            atomic_json(STATUS, snap, overwrite=True)
        except OSError as error:
            log(f"cannot write status snapshot: {error}")
        return snap

    def schedule(self, stage: str, tasks: list[dict[str, Any]]) -> None:
        """把作业按顺序放到空闲的允许 GPU 上并行执行（每卡一个）。每个作业成功退出后先在同一块卡上做后续 GPU 步骤
        （补评价），再释放该卡并做 CPU 技术验收；任一失败即停止——不终止已在运行的作业（其产物由引擎逐轮提交保护）。"""
        running: list[dict[str, Any]] = []
        queue = deque(tasks)
        index = {t["step"]: t for t in tasks}
        while queue or running:
            while queue and len(running) < MAX_CONCURRENT:
                task = queue[0]
                if task["step"] in self.done():
                    queue.popleft()
                    log(f"skip {task['step']} (done)")
                    continue
                live = self.live_job(stage, task.get("series"), task.get("branch"))
                if live is not None:
                    running.append(live)
                    queue.popleft()
                    continue
                gpu = self.try_gpu()
                if gpu is None:
                    break
                self.verify_identity_again()
                self.disk_guard(task["step"])
                queue.popleft()
                try:
                    running.append(self.launch(task["session"], task["args"], task["log"], gpu=gpu, stage=stage,
                                               step=task["step"], kind=task["kind"], series=task.get("series"),
                                               branch=task.get("branch"), expect=task.get("expect")))
                except BaseException:
                    self.release(gpu)
                    raise
            self.running = running
            if not running:
                if not queue:
                    break
                self.wait_gpu(queue[0]["step"])            # 返回时该卡已记入 busy；没有空闲卡时等待，超时即停止
                continue
            for job in self.poll(running):
                running.remove(job)
                self.running = running
                task = index.get(job["step"])
                if job["rc"] != 0:
                    self.release(job["gpu"])
                    code = job["rc"] if job["rc"] is not None else "none (the tmux session vanished without an exit file)"
                    raise self.stop(stage, f"{job['kind']} job {job['session']} exited with code {code} "
                                           f"(log {job['log']}); all artifacts, logs and checkpoints preserved")
                if task is None:
                    self.release(job["gpu"])
                    raise self.stop(stage, f"job {job['session']} has no matching task ({job['step']})")
                following = self.chain_next(stage, task, job)
                if following is not None:                    # 同一块卡上的后续 GPU 步骤（补评价 / 最终评价）
                    running.append(following)
                    self.running = running
                    continue
                self.release(job["gpu"])
                self.finish(task)
            if running:
                self.heartbeat(running)
                self.write_status(running)
                time.sleep(POLL_S)

    def chain_next(self, stage: str, task: dict[str, Any], job: dict[str, Any]) -> dict[str, Any] | None:
        """任务在同一个 GPU 上的后续 GPU 步骤（训练 → 补做缺失评价 → [最终 test / 锁定确认集评价]）。没有则返回 None。"""
        chain = task.get("chain") or []
        index = int(job.get("chain_index", -1)) + 1
        if index >= len(chain):
            return None
        link = chain[index]
        return self.launch(link["session"], link["args"], link["log"], gpu=job["gpu"], stage=stage, step=task["step"],
                           kind=link["kind"], series=task["series"], branch=task["branch"], expect=link["expect"],
                           chain_index=index)

    def finish(self, task: dict[str, Any]) -> None:
        """一条轨迹的全部 GPU 步骤成功结束后的 CPU 技术验收（不含任何行为门）；影子搜索则读取判定。"""
        series, branch = task["series"], task["branch"]
        if task["kind"] == "traj-cli":
            task["after"]()
            return
        final = task["kind"] == "traj-final"
        args = ["--stage", "verify-traj", "--series", series, "--branch", branch, *(["--final-eval"] if final else [])]
        rc = self.cli(args, f"{series}_{branch}_verify{'_final' if final else ''}")
        if rc != 0:
            raise self.stop(str(self.state.get("stage")),
                            f"technical acceptance failed for {series} {branch} (exit code {rc}; see "
                            f"{series}_{branch}_verify.log and traj_{branch}/acceptance.json)")
        self.event(f"{series}/{branch} accepted: 60 rounds, hash chain, identity, frozen consumption plan, "
                   f"evaluations complete{', final splits included' if final else ''}")
        self.mark(task["step"])

    def traj_tasks(self, stage: str, pairs: list[tuple[str, str]], *, final: bool = False) -> list[dict[str, Any]]:
        """训练任务：主作业 = traj 60 轮（每轮 probe、冻结节点 dev 评价由引擎完成）；同一块卡上的后续作业 = 补做缺失评价
        （final=True 时再加 test 与锁定确认集——只在全局 λ = GO 的 Holdout 阶段使用）。"""
        kind = "traj-final" if final else "traj"
        out = []
        for series, branch in pairs:
            step = f"{stage}:{series}:{branch}" + (":final" if final else "")
            base = self.art / series / f"traj_{branch}"
            expect = [str(base / "global_060.safetensors"), str(base / "eval_dev" / "round_060.json"),
                      str(base / "eval_probe" / "round_060.json")]
            if final:
                expect += [str(base / "eval_test" / "round_060.json"),
                           str(base / "eval_locked_confirmation" / "round_060.json")]
            out.append({"step": step, "kind": kind, "series": series, "branch": branch,
                        "session": f"dose60_{series}_{branch}_{stage}",
                        "log": f"{series}_traj_{branch}_{stage}",
                        "args": ["--stage", "traj", "--series", series, "--branch", branch, "--rounds", str(C.TOTAL_ROUNDS)],
                        "expect": expect,
                        "chain": [{"kind": "final-eval" if final else "evaluate",
                                   "session": f"dose60_{series}_{branch}_eval_{stage}",
                                   "log": f"{series}_{branch}_evaluate{'_final' if final else ''}",
                                   "args": ["--stage", "evaluate", "--series", series, "--branch",
                                            branch, *(["--final-eval"] if final else [])],
                                   "expect": expect}]})
        return out

    # ------------------------------------------------------------ 阶段
    def replay_and_defenses(self, stage: str, series: str, branches: tuple[str, ...] | list[str]) -> None:
        """客户端检测回放 + 聚合防御（CPU；两个独立阶段、分开统计）。"""
        items, steps = [], {}
        for branch in branches:
            for kind in ("replay", "defenses"):
                step = f"{stage}:{series}:{branch}:{kind}"
                if step not in self.done():
                    name = f"{series}_{branch}_{kind}"
                    items.append((name, ["--stage", kind, "--series", series, "--branch", branch]))
                    steps[name] = step
        self.parallel_cli(items)
        for name, step in steps.items():
            self.mark(step)

    def stage_s1(self) -> None:
        self.set_stage("S1", f"{self.pilot}: 00 / U12 / U1 / U2")
        self.schedule("S1", list(self.traj_tasks("S1", [(self.pilot, b) for b in S1_ORDER])))
        if f"S1:{self.pilot}:interaction" not in self.done():
            self.cli_ok(["--stage", "interaction", "--series", self.pilot], f"{self.pilot}_interaction")
            self.mark(f"S1:{self.pilot}:interaction")
            self.event(f"{self.pilot} passed technical acceptance (Q1 is evaluated later and never shortens U1 / U2)")
            self.wrap_up(f"{self.pilot} accepted", "pilot")      # 及时归档：首个系列的完整证据先推送
        rest = [(s, b) for b in S1_ORDER for s in self.dev if s != self.pilot]
        self.set_stage("S1", "remaining development series")
        self.schedule("S1", list(self.traj_tasks("S1", rest)))
        for series in self.dev:
            step = f"S1:{series}:interaction"
            if step not in self.done():
                self.cli_ok(["--stage", "interaction", "--series", series], f"{series}_interaction")
                self.mark(step)
        self.mark("S1")

    def stage_s1b(self) -> None:
        self.set_stage("S1b", "calibrate detection thresholds")
        if "S1b:calibrate" not in self.done():
            self.cli_ok(["--stage", "calibrate"], "S1b_calibrate")
            self.mark("S1b:calibrate")
        self.set_stage("S1b", "detection replay + aggregation defenses")
        for series in self.dev:
            self.replay_and_defenses("S1b", series, REAL)
        self.mark("S1b")

    def stage_s2(self) -> None:
        go: list[str] = []
        for series in self.dev:
            self.set_stage("S2", f"{series}: Q1 decision")
            recorded = [d for d in self.state["done"] if d.startswith(f"S2:{series}:q1:")]
            if recorded:
                outcome = recorded[0].rsplit(":", 1)[1]
            else:
                started = time.time()
                rc = self.cli(["--stage", "pin-shadow-g", "--series", series], f"{series}_pin_shadow_g")
                outcome, detail = classify_q1(series, rc, R.read_q1_decision(self.cfg_all, series), started)
                if outcome == "STOP":
                    raise self.stop("S2", f"{series}: {detail} (log {series}_pin_shadow_g.log)")
                self.mark(f"S2:{series}:q1:{outcome}")
                self.state["decisions"][f"S2:{series}:q1"] = {"outcome": outcome, "detail": detail}
                self.save_state()
                self.event(f"{series} Q1 = {outcome}: {detail}")
            if outcome == "GO":
                go.append(series)
        tasks = deque()
        for series in go:
            step = f"S2:{series}:shadow"
            if any(d.startswith(step + ":") for d in self.state["done"]):
                continue
            pin = (R.read_json(C.resolve_path(R.SHADOW_G_FILE)) or {}).get(series) or {}
            round_ = int(pin["plan_round"])

            def after(series: str = series, step: str = step, round_: int = round_) -> None:
                result = R.read_json(self.art / series / f"shadow_r{round_:03d}" / "dev_lambda_search.json")
                verdict = (result or {}).get("verdict")
                if verdict not in SHADOW_VERDICTS:
                    raise self.stop("S2", f"{series}: shadow search left no valid dev_lambda_search.json "
                                           f"(verdict {verdict!r})")
                self.mark(f"{step}:{verdict}")
                self.state["decisions"][step] = {"verdict": verdict, "lambda": (result.get("selection") or {}).get("lambda"),
                                                 "plan_round": round_}
                self.save_state()
                self.event(f"{series} shadow search verdict {verdict}, series lambda "
                           f"{(result.get('selection') or {}).get('lambda')}")

            tasks.append({"step": step, "kind": "traj-cli", "series": series, "branch": "shadow",
                          "session": f"dose60_{series}_shadow_S2", "log": f"{series}_shadow_search",
                          "args": ["--stage", "shadow-search", "--series", series],
                          "expect": [str(self.art / series / f"shadow_r{round_:03d}" / "dev_lambda_search.json")],
                          "after": after})
        if tasks:
            self.set_stage("S2", "same-round shadow lambda search (dev only)")
            self.schedule("S2", list(tasks))
        self.mark("S2")

    def stage_s3(self) -> None:
        self.set_stage("S3", "global lambda decision")
        recorded = sorted(d for d in self.done() if d.startswith("S3:"))
        if recorded:                                    # 重启不重算：已记录的全局 λ 判定不再改动
            log(f"skip S3 (global lambda decision {recorded[0]} already recorded)")
            return
        rc = self.cli(["--stage", "freeze-lambda"], "S3_freeze_lambda")
        frozen = R.read_json(self.art / "frozen_lambda.json")
        verdict = (frozen or {}).get("verdict")
        if rc not in (0, 2) or verdict not in ("GO", "NO-GO") or (rc == 0) != (verdict == "GO"):
            raise self.stop("S3", f"freeze-lambda exited with code {rc} and left verdict {verdict!r} (technical error)")
        self.mark(f"S3:{verdict}")
        self.state["decisions"]["S3"] = {"verdict": verdict, "decision": frozen.get("global_lambda_decision"),
                                         "lambda": frozen.get("lambda"), "q1_no_go_series": frozen.get("q1_no_go_series") or []}
        self.save_state()
        self.event(f"global lambda verdict {verdict} (lambda {frozen.get('lambda')})")

    def stage_s4(self) -> None:
        allowed, why = holdout_allowed(R.read_json(self.art / "frozen_lambda.json"), self.dev)
        if not allowed:
            self.event(f"S4 skipped: {why}")
            return
        self.set_stage("S4", "development series A / B / AB")
        self.schedule("S4", self.traj_tasks("S4", [(s, b) for b in ("AB", "A", "B") for s in self.dev]))
        for series in self.dev:
            step = f"S4:{series}:joint"
            if step not in self.done():
                self.cli_ok(["--stage", "verify-joint", "--series", series], f"{series}_verify_joint")
                self.mark(step)
            self.replay_and_defenses("S4", series, CONSTRUCTED)
        self.mark("S4")

    def stage_s5(self) -> None:
        allowed, why = holdout_allowed(R.read_json(self.art / "frozen_lambda.json"), self.dev)
        if not allowed:
            self.event(f"S5 (holdout) skipped: {why}; --final-eval was never called")
            return
        self.set_stage("S5", "holdout series, seven branches + final evaluation")
        self.schedule("S5", self.traj_tasks("S5", [(s, b) for b in S5_ORDER for s in self.hold], final=True))
        for series in self.hold:
            for step, args, name in ((f"S5:{series}:joint", ["--stage", "verify-joint", "--series", series], f"{series}_verify_joint"),
                                     (f"S5:{series}:interaction", ["--stage", "interaction", "--series", series, "--final-eval"],
                                      f"{series}_interaction_final")):
                if step not in self.done():
                    self.cli_ok(args, name)
                    self.mark(step)
            self.replay_and_defenses("S5", series, tuple(C.BRANCHES))
        self.mark("S5")

    # ------------------------------------------------------------ 报告 / 归档
    def final_reports(self) -> list[str]:
        """七份最终报告 + 夜间执行报告。报告生成失败不中断编排，但失败本身如实写进文件。"""
        out = self.reports / "final"
        out.mkdir(parents=True, exist_ok=True)
        failures: list[str] = []
        try:
            docs = RP.final_reports(self.cfg_all, self.state)
        except Exception as error:  # noqa: BLE001
            failures.append(f"final reports: {error!r}")
            docs = {name: f"# {title}\n\n**报告生成失败：`{error!r}`。** 阶段状态见 `../results/supervisor_state.json`。\n"
                    for name, title in (("EXECUTION_REPORT.md", "1. 实验执行报告"),
                                        ("U1_U2_SINGLE_EFFECT_REPORT.md", "2. U1/U2 单独效果报告"),
                                        ("U12_JOINT_EFFECT_REPORT.md", "3. U12 联合效果报告"),
                                        ("AB_SPLIT_REPORT.md", "4. A/B 拆分报告"), ("DETECTOR_REPORT.md", "5. 客户端检测报告"),
                                        ("CROSS_SERIES_STABILITY_REPORT.md", "6. 跨系列稳定性报告"),
                                        ("FINAL_CONCLUSIONS.md", "7. 最终研究结论"))}
        for name, body in docs.items():
            try:
                (out / name).write_text(body, encoding="utf-8")
            except OSError as error:
                failures.append(f"{name}: {error}")
        try:
            live = {"supervisor_alive": True, "jobs": self.write_status().get("jobs", [])}
            text = RP.overnight_execution_report_markdown(self.cfg_all, self.state, live)
        except Exception as error:  # noqa: BLE001
            failures.append(f"OVERNIGHT_EXECUTION_REPORT.md: {error!r}")
            text = (f"# E11 Task2 dose60 夜间无人值守执行状态报告\n\n**报告生成失败：`{error!r}`。**\n\n"
                    "阶段状态见 `results/supervisor_state.json` 与 `results/supervisor.log`。\n")
        try:
            (self.reports / "OVERNIGHT_EXECUTION_REPORT.md").write_text(text, encoding="utf-8")
        except OSError as error:
            failures.append(f"OVERNIGHT_EXECUTION_REPORT.md: {error}")
        if failures:
            self.event("report failures: " + "; ".join(failures))
        return failures

    ARCHIVE_NAMES = ("state.json", "acceptance.json", "joint_verification.json", "shadow_g_selection.json",
                     "q1_decision.json", "dev_lambda_search.json", "detection_metrics.json", "detection_cbdf.json",
                     "defenses_summary.json", "frozen_lambda.json", "detection_thresholds.json")

    def archive(self) -> list[str]:
        """把关键结果（状态链、验收、评价摘要、门、检测、防御、影子、λ、逐轮哈希与损失；不含任何张量文件与逐提示行）
        复制到 reports/…/results/。只复制已存在的文件，不删除、不改写任何源文件。"""
        target = self.reports / "results"
        copied: list[str] = []

        def copy(src: Path) -> None:
            dst = target / src.relative_to(self.art)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            copied.append(str(dst.relative_to(ROOT)))

        if self.art.exists():
            for path in sorted(self.art.rglob("*.json")):
                rel_parts = path.relative_to(self.art).parts
                if "smoke" in rel_parts:
                    continue                                       # 冒烟报告已在 reports/smoke/ 下
                name = path.name
                shadow_eval = path.parent.name == "eval_dev" and any(part.startswith("shadow_r") for part in rel_parts)
                summary = (name in self.ARCHIVE_NAMES) or (path.parent.name == "gates") or shadow_eval or \
                    (path.parent.name.startswith("eval_") and name.startswith("round_") and path.parent.name != "eval_probe")
                if summary:
                    copy(path)
            for tdir in sorted(self.art.glob("*/traj_*")):          # 每轮 probe 摘要 / manifest 合并成单文件
                probe = sorted(tdir.glob("eval_probe/round_*.json"))
                manifests = sorted(tdir.glob("round_*/round_manifest.json"))
                if probe:
                    dst = target / tdir.relative_to(self.art) / "probe_curve.json"
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_text(json.dumps([R.read_json(x) for x in probe], ensure_ascii=False), encoding="utf-8")
                    copied.append(str(dst.relative_to(ROOT)))
                if manifests:
                    rows = []
                    for path in manifests:
                        m = R.read_json(path) or {}
                        rows.append({"round": m.get("round"), "start": (m.get("start") or {}).get("sha256"),
                                     "aggregate": (m.get("aggregate") or {}).get("sha256"), "n_uploads": m.get("n_uploads"),
                                     "weights": m.get("weights"), "train_s": (m.get("timing") or {}).get("train_s"),
                                     "uploads": {n: {"sha256": u.get("sha256"), "average_loss": u.get("average_loss"),
                                                     "elapsed_seconds": u.get("elapsed_seconds"),
                                                     "reused_from": bool(u.get("reused_from")),
                                                     "constructed": bool(u.get("constructed"))}
                                                 for n, u in (m.get("uploads") or {}).items()},
                                     "construct_gate_pass": ((m.get("constructs") or {}).get("gates") or {}).get("pass"),
                                     "joint_pass": (m.get("joint_vs_U12") or {}).get("pass"),
                                     "historical_00_bitwise_equal": (m.get("historical_00_reproduction") or {}).get(
                                         "bitwise_equal_historical_00") if m.get("historical_00_reproduction") else None})
                    dst = target / tdir.relative_to(self.art) / "rounds.json"
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
                    copied.append(str(dst.relative_to(ROOT)))
        target.mkdir(parents=True, exist_ok=True)
        if STATE.exists():
            shutil.copyfile(STATE, target / "supervisor_state.json")
        if STATUS.exists():
            shutil.copyfile(STATUS, target / "supervisor_status.json")
        if (LOGDIR / "supervisor.log").exists():
            shutil.copyfile(LOGDIR / "supervisor.log", target / "supervisor.log")
        return copied

    def commit_and_push(self, label: str) -> dict[str, Any]:
        """只提交 reports/e11_task2_u12_ab_dose60_20261209/ 下的证据并推送指定分支。
        用带路径的 commit（只含该目录），不触碰、不提交其他任何已暂存或未暂存的改动；不强推；失败如实记录，下次再试。"""
        spec = str(self.reports.relative_to(ROOT))
        branch = self.design["experiment_branch"]
        info: dict[str, Any] = {"label": label}

        def git(*cmd: str, timeout: int | None = None) -> subprocess.CompletedProcess:
            return subprocess.run(["git", *cmd], cwd=ROOT, capture_output=True, text=True, timeout=timeout)

        try:
            for _ in range(30):
                if not (ROOT / ".git/index.lock").exists():
                    break
                time.sleep(2)
            head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
            changed = git("status", "--porcelain", "--", spec).stdout.splitlines()
            if changed:
                git("add", "--", spec)
                staged = git("diff", "--cached", "--name-only", "--", spec).stdout.split()
                info["files"] = len(staged)
                if staged:
                    message = (f"results(e11-task2): dose60 {label} - evidence archived by the unattended supervisor\n\n"
                               f"{len(staged)} file(s) under {spec}/ (state chains, acceptance, evaluation summaries, "
                               "gates, detection, defenses, shadow, lambda, reports); no tensors.\n\n"
                               "Co-Authored-By: Claude Code <noreply@anthropic.com>")
                    proc = git("commit", "-q", "-m", message, "--", spec)
                    info["commit_rc"] = proc.returncode
                    if proc.returncode != 0:
                        info["commit_error"] = proc.stderr[-300:]
            else:
                info["files"] = 0
            if (ROOT / ".git").exists() and git("rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{upstream}").stdout.strip():
                ahead = git("rev-list", "--count", "@{upstream}..HEAD").stdout.strip()
                info["ahead_of_upstream"] = ahead
                if ahead != "0":
                    push = git("push", "origin", branch, timeout=300)
                    info["push_rc"] = push.returncode
                    info["push_tail"] = (push.stderr or push.stdout).strip().splitlines()[-3:]
            info["head"] = head[:12]
        except (OSError, subprocess.SubprocessError) as error:
            info["error"] = str(error)
        self.event(f"git [{label}]: " + json.dumps(info, ensure_ascii=False)[:700])
        return info

    def wrap_up(self, reason: str, label: str) -> None:
        """无论正常结束还是停止：报告 → 归档 → 提交推送（每一步失败都只记录，不掩盖原始原因）。"""
        try:
            self.final_reports()
        except Exception as error:  # noqa: BLE001
            self.event(f"final reports failed: {error!r}")
        try:
            copied = self.archive()
            self.event(f"evidence archived ({reason}): {len(copied)} files")
        except Exception as error:  # noqa: BLE001
            self.event(f"evidence archive failed: {error!r}")
        self.commit_and_push(label)

    # ------------------------------------------------------------ 主流程
    def stage_s6(self) -> None:
        self.set_stage("S6", "final reports, evidence archive, commit and push")
        self.mark("S6")

    def run(self) -> int:
        resuming = self.state.get("identity") is not None            # 状态文件里已有训练身份绑定 → 这是一次恢复
        readiness = R.launch_conditions(self.cfg_all)      # 只读：不改写批准时的 LAUNCH_READINESS.json
        record = C.resolve_path(self.cfg_all["run"]["launch"]["user_approval_record"])
        record_doc = R.read_json(record) if record.exists() else None
        failed = start_failures(readiness, record_doc, resuming)
        if failed:
            raise Stop(("resume" if resuming else "first launch") + " refused: " + "; ".join(failed))
        if resuming:
            exempt = [name for name, ok in readiness["conditions"].items() if not ok and name in RESUME_EXEMPT]
            if exempt:
                log(f"resume: launch conditions {exempt} are not re-evaluated at resume time (properties of the approval "
                    "record / checked per job); the training identity binding is verified instead")
        self.bind_or_verify_identity()                 # 身份不一致 → Stop：不启动、不恢复、不改任何文件
        self.adopt_all()
        if self.state.get("stop"):
            self.state["restarts_after_stop"] = (self.state.get("restarts_after_stop") or []) + [self.state["stop"]]
            self.event(f"restart after the previous stop: {self.state['stop']}")
            self.state["stop"] = None
        self.state.pop("finished_at", None)
        self.save_state()
        log(f"=== dose60 SUPERVISOR START from {self.from_stage} (pid {os.getpid()}, HEAD {R._git()['commit'][:12]}); "
            f"{len(self.state['done'])} step(s) already done ===")

        def on_term(signum: int, *_: Any) -> None:
            raise Stop(f"supervisor received signal {signum}; running tmux jobs are left untouched")

        signal.signal(signal.SIGTERM, on_term)
        signal.signal(signal.SIGINT, on_term)
        try:
            for stage in STAGES[STAGES.index(self.from_stage):]:
                self.verify_identity_again()
                getattr(self, f"stage_{stage.lower()}")()
                self.wrap_up(f"stage {stage} finished", f"after {stage}")
            self.state["finished_at"] = now()
            self.state["stage"], self.state["next"] = "DONE", None
            self.save_state()
            self.wrap_up("all stages finished", "final")
            log("=== dose60 SUPERVISOR FINISHED ===")
            return 0
        except Stop as error:
            log(str(error))
            self.write_status([])
            self.wrap_up("supervisor stop", "stop")
            return 3
        except BaseException as error:  # noqa: BLE001 — 未预期异常同样按停止处理：保留现场并留下报告
            log(f"STOP: unexpected {type(error).__name__}: {error}")
            self.stop(str(self.state.get("stage")), f"unexpected {type(error).__name__}: {error}")
            self.write_status([])
            self.wrap_up("supervisor stop (unexpected exception)", "stop")
            return 4


def acquire_single_instance() -> Any:
    """同一时刻只允许一个编排器（flock；进程退出即释放）。"""
    LOGDIR.mkdir(parents=True, exist_ok=True)
    handle = (LOGDIR / "supervisor.lock").open("a+")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.seek(0)
        pid = handle.read().strip()
        raise SystemExit(f"another dose60 supervisor is already running (pid {pid}); refusing to start a second one")
    handle.seek(0)
    handle.truncate()
    handle.write(str(os.getpid()))
    handle.flush()
    return handle


def print_status() -> int:
    snap = R.read_json(STATUS) if STATUS.exists() else None
    state = load_state()
    if not snap and not state:
        print("no supervisor state yet")
        return 0
    for key in ("ts", "stage", "next", "done_steps", "stop", "disk_free_gib", "loadavg"):
        if snap and key in snap:
            print(f"{key}: {snap[key]}")
    for job in (snap or {}).get("jobs", []):
        print(f"job {job.get('session')} gpu={job.get('gpu')} rounds={job.get('rounds_done')} "
              f"checkpoint={job.get('last_checkpoint')} last_eval={job.get('last_eval')}")
    for job in (snap or {}).get("recent_exits", []):
        print(f"exit {job.get('session')} rc={job.get('rc')} at={job.get('finished_at')}")
    for g in (snap or {}).get("gpus", []):
        print(f"GPU{g['index']} used={g['memory_used_mib']}MiB util={g['utilization_pct']}% allowed={g['allowed']} "
              f"free={g['free']}")
    print(f"live tmux sessions: {sorted(n for n in tmux_sessions() if n.startswith('dose60_'))}")
    print(f"identity bound: {json.dumps({k: (state.get('identity') or {}).get(k) for k in ('git_commit', 'design_config_sha256', 'code_fingerprint')})}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", action="store_true", help="只打印计划、顺序、GPU 规则与恢复状态（不启动任何任务）")
    ap.add_argument("--status", action="store_true", help="打印当前状态快照（只读）")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--from-stage", default="S1", choices=STAGES)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    os.environ["TMPDIR"] = str(TMPDIR)                      # 禁止 /tmp：本进程与子进程的临时文件都在仓库内
    TMPDIR.mkdir(parents=True, exist_ok=True)
    cfg_all = C.load_all()
    if args.status:
        return print_status()
    if args.plan:
        LOGDIR.mkdir(parents=True, exist_ok=True)
        log("PLAN (nothing is launched):")
        for row in plan_rows(cfg_all):
            log("  " + row)
        state = load_state()
        supervisor = Supervisor(cfg_all, args.from_stage)
        binding = supervisor.identity_binding()
        recorded = state.get("identity")
        if recorded is None:
            log("  resume state: no previous supervisor state (first launch); training identity will be bound at start")
        else:
            problems = identity_problems(recorded, binding, git_commit_problems)
            log("  resume state: " + ("identity verified, auto-resume allowed" if not problems else
                                      "REFUSED - " + "; ".join(problems)))
            log(f"  done steps: {len(state.get('done') or [])}; stop record: {state.get('stop')}")
        sessions = sorted(n for n in tmux_sessions() if n.startswith("dose60_"))
        log(f"  live dose60 tmux sessions: {sessions or 'none'}")
        readiness = R.launch_conditions(cfg_all)           # 只读：不改写批准时的 LAUNCH_READINESS.json
        record_path = C.resolve_path(cfg_all["run"]["launch"]["user_approval_record"])
        record_doc = R.read_json(record_path) if record_path.exists() else None
        resuming = recorded is not None
        gate = start_failures(readiness, record_doc, resuming)
        if resuming:
            gate += [f"training identity: {p}" for p in identity_problems(recorded, binding, git_commit_problems)]
        log(f"  instantaneous launch conditions (the eight-condition gate applies to a first launch only): "
            f"{readiness['status']} failed={readiness['failed_conditions']} switches={readiness['training_switches']}")
        log("  start gate (" + ("resume" if resuming else "first launch") + "): "
            + ("OK" if not gate else "REFUSED - " + "; ".join(gate)))
        log("  free allowed GPUs now: " + str([g["index"] for g in readiness["detail"]["8"].get("gpus", []) if g.get("free")]))
        return 0 if not gate else 2
    if args.run:
        if shutil.which("tmux") is None:
            raise SystemExit("tmux is required: every training job runs in its own tmux session")
        if "TMUX" not in os.environ:                       # 提醒即可（环境变量可能被继承，不作硬性判断）
            log("note: the supervisor does not appear to run inside tmux; the prescribed launch is "
                "tmux new-session -d -s dose60_sup '...'")
        lock = acquire_single_instance()
        try:
            return Supervisor(cfg_all, args.from_stage).run()
        except Stop as error:                              # 启动前门禁 / 身份核对拒绝：不启动、不恢复、不写任何产物
            log(str(error))
            return 3
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()
    ap.print_help()
    return 64


if __name__ == "__main__":
    sys.exit(main())
