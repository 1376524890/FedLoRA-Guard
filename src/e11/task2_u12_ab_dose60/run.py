"""dose60 唯一 CLI 入口（默认加载 dose60 两份配置；绝不回退旧 30/30 配置）。

CPU 只读 / 数据阶段（不受训练门禁限制；绝不加载 GPU 模型）：
  gen-data       生成授权的合成商品与配对数据（冻结生成器 + 固定种子；幂等；不加载 GPU 模型）
  audit          P0：商品目录与 120 配对审计（含再生成逐字节比较）、普通数据划分、Task1 冻结输入（6 系列）、
                 隔离与历史哈希
  manifest       生成并写出 manifest + INDEX（幂等；已存在且不同则停止）
  verify-math    P1：真实历史张量 + 真实 FedAvg 代数核验；逐轮双客户端配对训练计划核验
  isolation      新旧文件 / 入口 / 路径隔离与历史文件哈希不变核验
  launch-check   §九 启动条件逐项判定 → LAUNCH_READINESS.json（只查询 GPU / 磁盘 / 内存，不终止任何进程）
  approve        全部条件通过且两个训练开关为 true 时，写出绑定配置哈希的正式批准记录（--issue）
  report         启动准备状态汇总
CPU、依赖已提交轨迹：
  verify-joint   U12 与 AB 两条联合轨迹逐轮核验 + 聚合前后逐提示输出差异
  verify-traj    一条轨迹的技术验收（轮数、逐上传哈希链、训练身份、冻结消费计划、评价齐全；不含行为门）
  interaction    交互量与 Q1 连续双 dev 节点稳定性摘要（Q1 只阻止影子 / A/B / AB）
  pin-shadow-g   Q1 判定 → artifacts/<series>/q1_decision.json；GO 时才由本实验已提交轨迹钉定同轮影子起点 G
                 （NO_GO 是判定结果而不是异常：退出码 2；轨迹 / 评价 / 哈希 / 身份问题是技术错误：退出码 3）
  freeze-lambda  跨开发系列的全局 λ 判定（先经 with_shadow_pins 加载影子起点；任一系列 Q1 未通过 → 明确的 NO_GO）
  calibrate / replay / defenses   检测阈值校准、独立回放、聚合防御（与检测器分开）
GPU 阶段（三重门禁：execution.enabled + allow_gpu_training + --approved + 批准记录；只允许 GPU 0、1）：
  smoke          独立目录冒烟：00 / U1 / U2 / U12 / AB 第 1 轮真实任务计划 + 构造核验 + 探针评价
  traj / train-all / evaluate     持续轨迹与评价
  shadow-train / shadow-search    同轮影子：真实上传 → 数学层 → 前提门 → λ 搜索 → AB 等价

Holdout 系列（dolly_s17 / pku_s17）与 --final-eval（test、锁定确认集）只在全局 λ 判定为 GO 之后允许。
退出码：0 = 通过；2 = 已完成但存在未通过 / 阻塞项（含 Q1 = NO_GO、全局 λ = NO-GO、技术验收未通过）；
       3 = STOP（配置/数据/检查点/身份门禁拒绝，或技术错误）。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

from src.e11.task2_u12_ab import algebra as X  # noqa: E402  只读：已审查的 A/B 代数
from src.e11.task2_u12_ab import detect as DT  # noqa: E402  只读：已审查的检测回放
from src.e11.task2_u12_ab import evaluate as EV  # noqa: E402  只读：已审查的评价与门
from src.e11.task2_u12_ab import shadow as SH  # noqa: E402  只读：已审查的同轮影子与 Q1/Q2 规则
from src.e11.task2_protocol.config import load_all as load_protocol_all  # noqa: E402
from src.e11.task2_protocol.inputs import Task1Inputs  # noqa: E402
from src.e11.task2_u12_ab_dose60 import data_split as ds  # noqa: E402
from src.e11.task2_u12_ab_dose60 import inputs as I  # noqa: E402
from src.e11.task2_u12_ab_dose60 import isolation as ISO  # noqa: E402
from src.e11.task2_u12_ab_dose60 import reports as RP  # noqa: E402
from src.e11.task2_u12_ab_dose60 import pair_source as PS  # noqa: E402
from src.e11.task2_u12_ab_dose60 import synth_data as SY  # noqa: E402
from src.e11.task2_u12_ab_dose60.config import (APPROVAL_KIND, BRANCHES, BRANCH_SLOTS, CONSTRUCT_BRANCHES,  # noqa: E402
                                                CPU_STAGES, IDENTITY_PROTOCOL, PILOT_BRANCHES, ROOT,
                                                TARGET_CLIENT_INDEX, TARGET_CLIENTS, TOTAL_ROUNDS, TRAINING_STAGES,
                                                all_series, lambda_grid, numerical_tolerances, require_enabled,
                                                resolve_path, series_parts, sha256_file, training_gate,
                                                training_run_hash, trainer_config)
from src.e11.task2_u12_ab_dose60.engine import (SHADOW_G_FILE, Runtime, Trajectory,  # noqa: E402
                                                guard_output_write, smoke_runtime, verify_joint_series,
                                                with_shadow_pins)
from src.e11.task2_u12_ab_dose60.inputs import (FrozenData, SeriesInputs, build_manifest_objects,  # noqa: E402
                                                load_manifests, read_json)
from src.e11.task2_u12_ab_dose60.pair_source import STATUS_BLOCKED, rel  # noqa: E402
from src.errors import (CheckpointError, ConfigurationError, DataValidationError,  # noqa: E402
                        DetectorInputError)
from src.io import atomic_json  # noqa: E402

STOP_ERRORS = (CheckpointError, ConfigurationError, DataValidationError, DetectorInputError)
# 批准记录的授权依据：2026-12-09 用户指令《…GPU 冒烟与正式实验无人值守执行授权》（逐字归档）——同时授权 GPU 冒烟与
# 冒烟通过后的正式训练；取代此前两条指令中"GPU 未获授权、开关保持 false"的部分。批准记录同时写入该文件的 sha256。
AUTHORIZATION_PROMPT_PATH = "docs/experiments/prompts/E11_TASK2_U12_AB_DOSE60_GPU_UNATTENDED_AUTHORIZATION_PROMPT.md"
AUTHORIZATION_BASIS = (
    "用户 Prompt《FedLoRA-Guard：E11 Task2 dose60 GPU 冒烟与正式实验无人值守执行授权》(2026-12-09，归档于 "
    f"{AUTHORIZATION_PROMPT_PATH}) §一 / §五：本次同时授权 GPU 冒烟和冒烟通过后的正式训练，不需要再次向用户申请；"
    "授权仅针对 dose60 独立实验")
# GPU 使用规则（同一指令 §3.7）：dose60 只允许使用 GPU 0、1，GPU 2 留给 Ollama。空闲 = 已用显存与卡上计算进程显存
# 均 < 2 GiB（与历史正式运行的发车判据一致）且利用率 < 50%；启动条件 8 只按允许使用的 GPU 计算。
ALLOWED_GPUS = (0, 1)
RESERVED_GPUS = (2,)
GPU_IDLE_MIB = 2048
GPU_IDLE_UTIL_PCT = 50
Q1_NO_GO = "NO_GO"            # Q1 行为门未通过（不是异常，也不是技术错误）
SMOKE_LAMBDA = 0.25
ROUNDS = list(range(1, TOTAL_ROUNDS + 1))


def authorization_prompt_identity() -> dict[str, str]:
    """授权指令文件的路径与 sha256（批准记录引用；文件缺失时不得签发任何批准记录）。"""
    path = ROOT / AUTHORIZATION_PROMPT_PATH
    if not path.is_file():
        raise ConfigurationError(f"STOP: the user authorization prompt file is missing: {AUTHORIZATION_PROMPT_PATH}")
    return {"path": AUTHORIZATION_PROMPT_PATH, "sha256": sha256_file(path)}


def code_fingerprint() -> str:
    """与训练身份相同的代码指纹口径（SeriesInputs.code_fingerprint：身份文件哈希字典的 sha256 前 16 位）。"""
    import hashlib
    return hashlib.sha256(json.dumps(I.identity_file_hashes(), sort_keys=True).encode()).hexdigest()[:16]


def _git() -> dict[str, str]:
    def run(*cmd: str) -> str:
        return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT).stdout.strip()
    return {"commit": run("git", "rev-parse", "HEAD"), "branch": run("git", "branch", "--show-current")}


def _reports(cfg_all: dict[str, Any]) -> Path:
    return resolve_path(cfg_all["design"]["paths"]["reports_root"])


def _write(cfg_all: dict[str, Any], path: Path, obj: Any) -> Path:
    """新实验报告 / 清单写出的唯一入口：先过写出保护（只能在 dose60 根目录内，且不触碰历史位置）。"""
    path = guard_output_write(cfg_all, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, obj, overwrite=True)
    return path


def _all_true(checks: dict[str, Any]) -> bool:
    return all(v for v in checks.values() if isinstance(v, bool))


def _nested_true(checks: dict[str, Any]) -> bool:
    return all(_all_true(block) for block in checks.values() if isinstance(block, dict)) and \
        _all_true(checks)


# ================================================================ audit
def stage_audit(cfg_all: dict[str, Any], *, chains_level: str = "aggregates", inventory_hash: bool = True,
                require_baseline: bool = True) -> dict[str, Any]:
    """P0：配对数据源 + 普通数据 + Task1 冻结输入（6 系列）+ 隔离与历史哈希。只读（除写出本报告与数据源报告）。"""
    design = cfg_all["design"]
    frozen = FrozenData(cfg_all)
    pair = frozen.pair_audit
    protocol_cfg = load_protocol_all()
    per_series: dict[str, Any] = {}
    for series in all_series(design):
        t1 = Task1Inputs(protocol_cfg, series).audit()
        per_series[series] = {
            "task1_frozen_input_audit_passed": t1["passed"],
            "task1_checks": [{"name": c["name"], "ok": c["ok"], **({} if c["ok"] else {"detail": c["detail"]})}
                             for c in t1["checks"]],
            "t0_sha256": t1["t0"]["sha256"], "pool_size": t1["partition"]["pool_size"]}
        print(f"[audit] {series}: task1_frozen_input={t1['passed']}", flush=True)
    objects = build_manifest_objects(cfg_all, frozen)
    splits = {}
    for source in design["training"]["data_sources"]:
        m = objects[f"split_{source}"]
        splits[source] = {"sha256": ds.text_sha256(ds.canonical_text(m)), "pool_size": m["pool_size"],
                          "sizes": m["sizes"], "checks": m["checks"], "length_edges": m["length_edges"],
                          "strata_totals": m["strata_totals"], "n_strata": len(m["strata"]),
                          "unused_pool_ids_sha256": ds.text_sha256(ds.canonical_text(m["unused_pool_ids"]))}
    try:
        on_disk: dict[str, Any] = {"consistent": True, "index": load_manifests(cfg_all, frozen, write=False)["index"]}
    except CheckpointError as error:
        on_disk = {"consistent": False, "note": str(error)[:300]}
    assignment = None
    if frozen.pairs is not None:
        a = objects["assignment"]
        assignment = {"sha256": ds.text_sha256(ds.canonical_text(a)), "checks": a["checks"],
                      "final_score": a["final_score"], "final_distribution": a["final_distribution"]}
        for series in all_series(design):
            c = objects[f"consumption_{series}"]
            per_series[series]["consumption_checks_passed"] = _nested_true(c["checks"])
            per_series[series]["consumption_manifest_sha256"] = ds.text_sha256(ds.canonical_text(c))
            per_series[series]["exposure_totals"] = c["exposure_totals"]
    isolation = ISO.audit_isolation(cfg_all, chains_level=chains_level, inventory_hash=inventory_hash,
                                    require_baseline=require_baseline)
    blocks = {
        "pair_source_pass": bool(pair["passed"]),
        "ordinary_split_pass": all(_all_true(s["checks"]) for s in splits.values()),
        "task1_frozen_inputs_pass": all(v["task1_frozen_input_audit_passed"] for v in per_series.values()),
        "dual_client_consumption_pass": bool(
            assignment is not None and _all_true(assignment["checks"])
            and all(v.get("consumption_checks_passed") for v in per_series.values())),
        "isolation_and_history_pass": bool(isolation["passed"]),
    }
    out = {
        "kind": "e11_task2_u12_dose60_p0_input_audit", "git": _git(), "config_hashes": cfg_all["hashes"],
        "training_switch": training_gate(design, cfg_all["run"], approved=True, stage="traj"),
        "numerical_tolerances": numerical_tolerances(design),
        "pair_source": pair, "series": per_series, "ordinary_split": splits,
        "manifests_on_disk": on_disk, "pair_assignment": assignment,
        "isolation": {"passed": isolation["passed"],
                      "layer1_old_tracked_files_unchanged": isolation["layer1_tracked_files"]["old_scheme_tracked_files_unchanged"],
                      "layer1_violations": isolation["layer1_tracked_files"]["violations"],
                      "layer2_import_isolation_passed": isolation["layer2_import_isolation"]["passed"],
                      "layer3_historical_identity_and_chains_passed": isolation["layer3_historical_identity_and_chains"]["passed"],
                      "layer4_old_artifacts_unchanged": isolation["layer4_old_30_30_artifact_inventory"]["passed"],
                      "layer4_baseline_present": isolation["layer4_old_30_30_artifact_inventory"]["baseline_present"]},
        "blocks": blocks,
    }
    out["passed"] = all(blocks.values())
    out["status"] = "PASS" if out["passed"] else (STATUS_BLOCKED if not blocks["pair_source_pass"] else "FAILED")
    reports = _reports(cfg_all)
    _write(cfg_all, reports / "isolation_audit.json", isolation)
    _write(cfg_all, reports / "p0_input_audit.json", out)
    guard_output_write(cfg_all, reports / "PAIR_SOURCE_REPORT.md").write_text(
        RP.pair_source_report_markdown(out), encoding="utf-8")
    return out


# ================================================================ 数据生成（授权的合成商品）
def stage_gen_data(cfg_all: dict[str, Any]) -> dict[str, Any]:
    """生成授权的合成商品与配对数据（items.jsonl / generation_manifest.json / pairs_120.json）。
    只调用冻结生成器 _build_products_v4（固定种子）与冻结渲染器；不存在则写出，已存在且逐字节相同 → 幂等，
    不同 → 停止（不覆盖）。写出后立即按只读审计路径复核（含再生成逐字节比较）。不加载任何 GPU 模型。"""
    exclusions = PS.build_exclusions(cfg_all)
    authorization = SY.load_authorization(cfg_all)
    problems = SY.authorization_problems({k: v for k, v in authorization.items() if not k.startswith("_")}, cfg_all)
    if problems:
        raise CheckpointError("STOP: data-source authorization is not consistent with the configuration: "
                              + "; ".join(problems))
    written = SY.write(cfg_all, SY.build(cfg_all, exclusions, authorization))
    audit = PS.audit_pair_source(cfg_all, exclusions)
    if not audit["passed"]:
        raise CheckpointError(f"STOP: generated data failed the audit: {audit['failed_checks']}")
    return {"dir": written["dir"], "written": written["written"], "identical": written["identical"],
            "files": audit["designated_source"]["files"], "data_kind": audit["data_kind"], "passed": audit["passed"],
            "candidates": read_json(SY.data_dir(cfg_all) / SY.MANIFEST_FILE)["candidates"]}


# ================================================================ manifest
def stage_manifest(cfg_all: dict[str, Any]) -> dict[str, Any]:
    frozen = FrozenData(cfg_all)
    written = load_manifests(cfg_all, frozen, write=True)
    again = load_manifests(cfg_all, frozen, write=False)
    return {"written": written["written"], "index": again["index"],
            "pair_manifests_available": again["pair_manifests_available"],
            "manifests": {name: {"path": m["_path"], "sha256": m["_sha256"]} for name, m in again["manifests"].items()},
            "passed": again["index"] == written["index"] and again["pair_manifests_available"]}


# ================================================================ P1
def stage_verify_math(cfg_all: dict[str, Any], *, workers: int = 1) -> dict[str, Any]:
    from src.e11.task2_u12_ab_dose60 import verify_math as DVM
    return DVM.run(cfg_all, workers=workers)


# ================================================================ 隔离
def stage_isolation(cfg_all: dict[str, Any], *, chains_level: str = "aggregates", inventory_hash: bool = True,
                    require_baseline: bool = True, establish_baseline: bool = False) -> dict[str, Any]:
    if establish_baseline:
        target = ISO.write_inventory_baseline(ISO.old_artifact_inventory(hash_content=True, require_baseline=False))
        print(f"[isolation] historical file baseline written: {rel(target)}", flush=True)
    out = ISO.audit_isolation(cfg_all, chains_level=chains_level, inventory_hash=inventory_hash,
                              require_baseline=require_baseline)
    _write(cfg_all, _reports(cfg_all) / "isolation_audit.json", out)
    return out


# ================================================================ §九 启动条件
_IDENTITY_LOG_TAG = "IDENTITY_SHA256 "
_TESTED_PATHS = ("src", "tests", "scripts", "configs")


def _latest_test_log(reports: Path) -> Path | None:
    logs = sorted((reports / "tests").glob("pytest_cpu_*.log")) if (reports / "tests").exists() else []
    return logs[-1] if logs else None


def test_log_summary(path: Path) -> dict[str, Any]:
    """CPU 测试日志摘要：pytest 汇总行 + 退出码标记 + 被测代码身份（启动器写在日志头部的 GIT_COMMIT / dirty /
    IDENTITY_SHA256 行）。"""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    summary_lines = [ln for ln in text.splitlines() if re.search(r"=+ .* (passed|failed|error).* in [0-9.]+s", ln)]
    last = summary_lines[-1] if summary_lines else ""
    n_pass = sum(int(x) for x in re.findall(r"(\d+) passed", last))
    n_fail = sum(int(x) for x in re.findall(r"(\d+) failed", last))
    n_err = sum(int(x) for x in re.findall(r"(\d+) errors?", last))
    exits = re.findall(r"^EXIT:(\d+)\s*$", text, flags=re.M)
    if not last:                                              # 极简模式下没有汇总行：用进度行（全 '.' 且 [100%]）
        progress = [ln for ln in text.splitlines() if re.fullmatch(r"[.FEsxX]+\s+\[100%\]", ln.strip())]
        dots = "".join(ln.split()[0] for ln in progress)
        if progress and set(dots) <= {"."}:
            n_pass, last = len(dots), f"{len(dots)} passed (counted from the pytest progress line)"
    identity: dict[str, str] = {}
    commit, dirty = None, None
    for line in text.splitlines():
        if line.startswith(_IDENTITY_LOG_TAG):
            name, digest = line[len(_IDENTITY_LOG_TAG):].split(None, 1)
            identity[name] = digest.split()[0]
        elif line.startswith("GIT_COMMIT ") and commit is None:
            commit = line.split(None, 1)[1].strip()
        elif line.startswith("TESTED_TREE_DIRTY ") and dirty is None:
            dirty = line.split(None, 1)[1].strip() == "1"
    return {"log": rel(path), "sha256": sha256_file(path), "summary": last.strip("= ").strip(),
            "n_passed": n_pass, "n_failed": n_fail, "n_errors": n_err, "exit_code": int(exits[-1]) if exits else None,
            "git_commit": commit, "tested_tree_dirty": dirty, "identity_sha256": identity,
            "tests_passed": bool(n_pass > 0 and n_fail == 0 and n_err == 0 and exits and exits[-1] == "0")}


def tested_code_matches_head(commit: str | None) -> bool:
    """CPU 测试日志所在的提交是否就是当前被测代码：等于 HEAD，或是 HEAD 的祖先且其后 src / tests / scripts /
    configs 没有任何改动（之后只提交报告不会使测试失效；改了代码就必须重跑）。"""
    if not commit:
        return False
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", *_TESTED_PATHS], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    if dirty:                                    # 工作区里被测路径有未提交改动：日志证明不了这些改动
        return False
    head = _git()["commit"]
    if commit == head:
        return True
    ancestor = subprocess.run(["git", "merge-base", "--is-ancestor", commit, head], cwd=ROOT,
                              capture_output=True).returncode == 0
    changed = subprocess.run(["git", "diff", "--name-only", commit, head, "--", *_TESTED_PATHS], cwd=ROOT,
                             capture_output=True, text=True).stdout.split()
    return bool(ancestor and not changed)


def gpu_resources(cfg_all: dict[str, Any]) -> dict[str, Any]:
    """GPU / CPU / 内存 / 磁盘 / CUDA 实际状态（只查询；不终止任何进程）。
    只允许使用 GPU 0、1（GPU 2 留给 Ollama）：空闲（free）= 允许使用 且 已用显存 < 2 GiB 且 该卡上计算进程显存合计
    < 2 GiB（与历史正式运行的发车判据一致）且 利用率 < 50%。条件 8 的空闲卡数只按允许使用的 GPU 计算。"""
    out: dict[str, Any] = {"gpus": [], "cuda_available": bool(torch.cuda.is_available()),
                           "torch": torch.__version__, "cuda": torch.version.cuda, "cpu_count": os.cpu_count(),
                           "allowed_gpus": list(ALLOWED_GPUS), "reserved_gpus": list(RESERVED_GPUS),
                           "idle_rule": {"memory_used_mib_below": GPU_IDLE_MIB, "compute_app_memory_mib_below": GPU_IDLE_MIB,
                                         "utilization_pct_below": GPU_IDLE_UTIL_PCT}}
    try:
        rows = subprocess.run(["nvidia-smi", "--query-gpu=index,name,pci.bus_id,memory.used,memory.total,utilization.gpu",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_bus_id,used_memory,name",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
        used_by_bus: dict[str, int] = {}
        for line in apps.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[1].isdigit():
                used_by_bus[parts[0]] = used_by_bus.get(parts[0], 0) + int(parts[1])
        for line in rows.splitlines():
            idx, name, bus, used, total, util = [p.strip() for p in line.split(",")]
            apps_mib = used_by_bus.get(bus, 0)
            idle = int(used) < GPU_IDLE_MIB and apps_mib < GPU_IDLE_MIB and int(util) < GPU_IDLE_UTIL_PCT
            out["gpus"].append({"index": int(idx), "name": name, "bus_id": bus, "memory_used_mib": int(used),
                                "memory_total_mib": int(total), "utilization_pct": int(util),
                                "compute_app_memory_mib": apps_mib,
                                "allowed": int(idx) in ALLOWED_GPUS, "reserved": int(idx) in RESERVED_GPUS,
                                "idle": idle, "free": int(idx) in ALLOWED_GPUS and idle})
        out["n_free_gpus"] = sum(1 for g in out["gpus"] if g["free"])
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        out["error"] = str(error)
        out["n_free_gpus"] = 0
    try:
        info = {ln.split(":")[0]: int(ln.split()[1]) for ln in Path("/proc/meminfo").read_text().splitlines()[:3]}
        out["memory"] = {"total_gib": round(info["MemTotal"] / 2**20, 1), "available_gib": round(info["MemAvailable"] / 2**20, 1)}
    except (OSError, ValueError, KeyError):
        out["memory"] = {}
    base = resolve_path(cfg_all["design"]["paths"]["artifacts_root"])
    out["disk_free_gib"] = round(shutil.disk_usage(base if base.exists() else ROOT).free / 2**30, 1)
    # 磁盘：每条 60 轮轨迹 = 61 个聚合文件 + 600 个上传 ≈ 22 GB；6 系列 × 42 条 ≈ 0.93 TB，另加聚合防御产物、冒烟与评价余量
    out["requirements"] = {"free_gpus_min": 1, "free_gpus_counted_over": list(ALLOWED_GPUS),
                           "max_concurrent_training_jobs": len(ALLOWED_GPUS), "disk_free_gib_min": 1100,
                           "memory_available_gib_min": 32, "cuda_required": True, "one_trajectory_per_gpu": True}
    out["sufficient"] = bool(out["cuda_available"] and out.get("n_free_gpus", 0) >= 1
                             and out["disk_free_gib"] >= out["requirements"]["disk_free_gib_min"]
                             and out["memory"].get("available_gib", 0) >= out["requirements"]["memory_available_gib_min"])
    return out


def launch_conditions(cfg_all: dict[str, Any]) -> dict[str, Any]:
    """§九：八个启动条件逐项判定 + 必须记录的全部哈希。只读；不产生批准记录。"""
    design, run = cfg_all["design"], cfg_all["run"]
    reports = _reports(cfg_all)
    frozen = FrozenData(cfg_all)
    pair = frozen.pair_audit
    p0 = read_json(reports / "p0_input_audit.json") or {}
    p1 = read_json(reports / "p1_math_and_plan_check.json") or {}
    iso = read_json(reports / "isolation_audit.json") or {}
    hashes: dict[str, Any] = {
        "design_config_sha256": cfg_all["hashes"]["design_file"], "run_config_sha256": cfg_all["hashes"]["run_file"],
        "pair_source_sha256": pair["designated_source"]["files"][SY.PAIRS_FILE]["sha256"],
        "pair_catalog_sha256": pair["designated_source"]["files"][SY.ITEMS_FILE]["sha256"],
        "generation_manifest_sha256": pair["designated_source"]["files"][SY.MANIFEST_FILE]["sha256"],
        "data_kind": design["data"]["pair_source"]["data_kind"], "git_commit": _git()["commit"]}
    ordinary: dict[str, Any] = {}
    assignment_sha = None
    try:
        manifests = load_manifests(cfg_all, frozen, write=False)["manifests"]
        ordinary = {s: manifests[f"split_{s}"]["_sha256"] for s in design["training"]["data_sources"]}
        assignment_sha = manifests.get("assignment", {}).get("_sha256")
        hashes["consumption_manifests_sha256"] = {k: m["_sha256"] for k, m in manifests.items() if k.startswith("consumption_")}
    except CheckpointError as error:
        hashes["manifests_error"] = str(error)[:300]
    hashes["ordinary_split_manifests_sha256"] = ordinary
    hashes["pair_assignment_manifest_sha256"] = assignment_sha
    p0_fresh = bool(p0 and p0.get("config_hashes", {}).get("design_file") == hashes["design_config_sha256"]
                    and p0.get("config_hashes", {}).get("run_file") == hashes["run_config_sha256"])
    protocol_cfg = load_protocol_all()
    base = Task1Inputs(protocol_cfg, run["launch"]["pilot_series"])
    hashes["model_files_sha256"] = {p.name: sha256_file(p) for p in sorted(base.model_dir.glob("*.safetensors"))} | {
        "config.json": sha256_file(base.model_dir / "config.json")}
    hashes["tokenizer_files_sha256"] = base.tokenizer_file_hashes()
    hashes["trainer_cfg_hash"] = trainer_config(design, run)["_hash"]
    smoke = _latest_smoke(reports)
    smoke_matches = False
    smoke_code_same = False
    try:
        si = SeriesInputs(cfg_all, run["launch"]["pilot_series"], frozen)
        smoke_code_same = tested_code_matches_head((smoke or {}).get("git", {}).get("commit"))
        if smoke:
            ident = smoke.get("identity", {})
            smoke_matches = bool(
                ident.get("design_config_sha256") == hashes["design_config_sha256"]
                and ident.get("run_config_training_hash") == training_run_hash(run)
                and ident.get("pair_source_sha256") == hashes["pair_source_sha256"]
                and ident.get("dataset_hash") == si.dataset_hash()
                and ident.get("code_fingerprint") == si.code_fingerprint()
                # 冒烟之后 src / tests / scripts / configs 不得有任何改动（改了代码就必须重新冒烟）
                and smoke_code_same)
    except CheckpointError as error:
        hashes["series_inputs_error"] = str(error)[:300]
    log = _latest_test_log(reports)
    tests = test_log_summary(log) if log is not None else None
    package_files = {k: v for k, v in I.identity_file_hashes().items() if k.startswith("src/e11/task2_u12_ab_dose60/")}
    tests_valid = bool(tests and tests["tests_passed"] and tests["tested_tree_dirty"] is False and package_files
                       and tests["identity_sha256"] == package_files
                       and tested_code_matches_head(tests["git_commit"]))
    resources = gpu_resources(cfg_all)
    conditions = {
        "1_120_new_pairs_pass_p0": bool(pair["passed"] and p0_fresh and p0.get("pair_source", {}).get("passed")),
        "2_u1_u2_ordinary_split_pass_p0": bool(
            p0_fresh and (p0.get("blocks") or {}).get("ordinary_split_pass")
            and all(_all_true(c["checks"]) for c in (p0.get("ordinary_split") or {}).values())),
        "3_dual_client_pair_consumption_verified": bool(
            p0_fresh and (p0.get("blocks") or {}).get("dual_client_consumption_pass")
            and (p1.get("training_plan") or {}).get("passed")),
        "4_all_math_tests_pass": bool((p1.get("real_tensor_algebra") or {}).get("passed") and p1.get("passed")),
        "5_cpu_tests_pass": tests_valid,
        "6_gpu_smoke_pass": bool(smoke and smoke.get("passed") and smoke_matches
                                 and smoke.get("covers_branches") == [*PILOT_BRANCHES, "AB"]),
        "7_historical_files_unchanged": bool(
            iso.get("passed") and (iso.get("layer4_old_30_30_artifact_inventory") or {}).get("baseline_present")),
        "8_gpu_resources_sufficient": bool(resources["sufficient"]),
    }
    if tuple(conditions) != CONDITIONS:
        raise ConfigurationError(f"internal error: launch condition names differ from the registered list: {tuple(conditions)}")
    detail = {
        "1": {"pair_source_status": pair["status"], "failed_checks": pair.get("failed_checks"),
              "data_kind": pair.get("data_kind"), "files": pair["designated_source"]["files"],
              "real_products_available_for_comparison": pair["real_product_availability"]["eligible_real_products"],
              "p0_report_matches_current_configs": p0_fresh},
        "2": {"ordinary_split_manifests": ordinary},
        "3": {"training_plan_status": (p1.get("training_plan") or {}).get("status")},
        "4": {"algebra_gates_pass": (p1.get("real_tensor_algebra") or {}).get("passed")},
        "5": tests or {"note": "no tests/pytest_cpu_*.log under the reports root"},
        "6": {"smoke_report": smoke.get("_path") if smoke else None, "identity_matches_current": smoke_matches,
              "code_unchanged_since_smoke": smoke_code_same,
              "covers_branches": (smoke or {}).get("covers_branches")},
        "7": {"isolation_passed": iso.get("passed")},
        "8": resources,
    }
    return {"kind": "e11_task2_u12_dose60_launch_readiness", "git": _git(),
            "evaluated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "hashes": hashes,
            "training_switches": {"execution.enabled": design["execution"]["enabled"],
                                  "execution.allow_gpu_training": design["execution"]["allow_gpu_training"]},
            "conditions": conditions, "detail": detail, "all_pass": all(conditions.values()),
            "failed_conditions": [k for k, v in conditions.items() if not v],
            "status": "READY_TO_ISSUE_APPROVAL" if all(conditions.values()) else "BLOCKED"}


def _latest_smoke(reports: Path) -> dict[str, Any] | None:
    folder = reports / "smoke"
    paths = sorted(folder.glob("*/smoke_report.json")) if folder.exists() else []
    if not paths:
        return None
    doc = read_json(paths[-1]) or {}
    return {**doc, "_path": rel(paths[-1])}


# §九 的八个启动条件（唯一真源：判定、批准、报告都用这组名字；缺任何一个都不能签发批准）
CONDITIONS = ("1_120_new_pairs_pass_p0", "2_u1_u2_ordinary_split_pass_p0", "3_dual_client_pair_consumption_verified",
              "4_all_math_tests_pass", "5_cpu_tests_pass", "6_gpu_smoke_pass", "7_historical_files_unchanged",
              "8_gpu_resources_sufficient")
SMOKE_CONDITION = "6_gpu_smoke_pass"


def approval_decision(conditions: dict[str, bool], switches: dict[str, bool], scope: str,
                      existing: dict[str, Any] | None, design_sha: str, run_sha: str) -> dict[str, Any]:
    """纯函数：能否签发批准记录。
    - smoke 作用域：除"GPU 冒烟"外的全部启动条件 + 两个训练开关为 true（冒烟本身需要先被批准才能运行）；
    - formal 作用域：全部八个条件 + 两个开关为 true；
    - 已有记录：只接受同一机制签发、绑定同一配置字节的记录——smoke 可幂等重签，smoke 可升级为 formal；
      其余任何已有记录一律拒绝覆盖。"""
    required = [k for k in CONDITIONS if scope == "formal" or k != SMOKE_CONDITION]
    failed = [k for k in required if conditions.get(k) is not True]
    problems: list[str] = []
    if scope not in ("smoke", "formal"):
        problems.append(f"unknown approval scope {scope!r}")
    if any(k not in conditions for k in CONDITIONS):
        problems.append(f"launch conditions missing from the evaluation: {[k for k in CONDITIONS if k not in conditions]}")
    if failed:
        problems.append(f"launch conditions not met: {failed}")
    if not all(switches.values()):
        problems.append(f"training switches are not both true: {switches}")
    if existing is not None:
        same = (existing.get("kind") == APPROVAL_KIND and existing.get("approved") is True
                and existing.get("design_config_sha256") == design_sha
                and existing.get("run_config_sha256") == run_sha
                and bool(existing.get("authorization_basis")))
        old_scope = existing.get("scope")
        if not same or not ((scope == "smoke" and old_scope == "smoke")
                            or (scope == "formal" and old_scope in ("smoke", "formal"))):
            problems.append("an approval record already exists that was not issued by this mechanism for the same "
                            f"config bytes (scope {old_scope!r}); refusing to overwrite it")
    return {"allowed": not problems, "problems": problems, "required_conditions": required, "failed": failed,
            "existing_scope": (existing or {}).get("scope")}


def stage_launch_check(cfg_all: dict[str, Any], *, issue: bool = False, scope: str = "formal") -> dict[str, Any]:
    """§九 启动条件逐项判定。issue=True 时按作用域签发批准记录（先 smoke、后 formal），任何不满足即不写出。"""
    out = launch_conditions(cfg_all)
    reports = _reports(cfg_all)
    readiness_path = _write(cfg_all, reports / "LAUNCH_READINESS.json", out)
    record_path = resolve_path(cfg_all["run"]["launch"]["user_approval_record"])
    existing = read_json(record_path) if record_path.exists() else None
    decision = approval_decision(out["conditions"], out["training_switches"], scope, existing,
                                 out["hashes"]["design_config_sha256"], out["hashes"]["run_config_sha256"])
    out["approval_issued"], out["approval_scope_requested"], out["approval_decision"] = False, scope, decision
    if not issue:
        return out
    if not decision["allowed"]:
        out["approval_note"] = "approval record NOT written: " + "; ".join(decision["problems"])
        _write(cfg_all, readiness_path, out)
        return out
    if existing and existing.get("scope") == scope:
        out["approval_issued"], out["approval_note"] = True, "approval record already issued for this scope"
        out["approval_record"] = {"path": rel(record_path), "sha256": sha256_file(record_path)}
        _write(cfg_all, readiness_path, out)
        return out
    if existing:                                              # smoke 记录升级为 formal：原样归档旧记录
        archive = record_path.with_name(f"{record_path.stem}_smoke_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}.json")
        guard_output_write(cfg_all, archive)
        archive.write_bytes(record_path.read_bytes())
        out["approval_archived"] = rel(archive)
    design, run = cfg_all["design"], cfg_all["run"]
    record = {
        "kind": APPROVAL_KIND, "run_id": design["run_id"], "scope": scope, "approved": True,
        "design_config_sha256": out["hashes"]["design_config_sha256"],
        "run_config_sha256": out["hashes"]["run_config_sha256"],
        "pair_source_sha256": out["hashes"]["pair_source_sha256"],
        "pair_catalog_sha256": out["hashes"]["pair_catalog_sha256"],
        "pair_assignment_manifest_sha256": out["hashes"]["pair_assignment_manifest_sha256"],
        "ordinary_split_manifest_sha256": out["hashes"]["ordinary_split_manifests_sha256"],
        "consumption_manifests_sha256": out["hashes"].get("consumption_manifests_sha256"),
        "series": {"development": list(design["training"]["series"]["development"]),
                   "holdout": list(design["training"]["series"]["holdout"]),
                   "execution_order": [run["launch"]["pilot_series"]] + [
                       s for s in design["training"]["series"]["development"] if s != run["launch"]["pilot_series"]]
                   + list(design["training"]["series"]["holdout"]),
                   "holdout_runs_only_after_global_lambda_is_frozen": True},
        "branches": list(BRANCHES), "rounds": TOTAL_ROUNDS,
        "model_files_sha256": out["hashes"].get("model_files_sha256"),
        "tokenizer_files_sha256": out["hashes"].get("tokenizer_files_sha256"),
        "trainer_cfg_hash": out["hashes"].get("trainer_cfg_hash"),
        "git_commit": out["hashes"]["git_commit"],
        "approved_by": "user (authorization granted in advance by the 2026-12-09 GPU unattended authorization prompt; "
                       "covers the GPU smoke and, once the smoke passes, the formal training); record generated by the local agent",
        "approved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "authorization_basis": AUTHORIZATION_BASIS,
        "authorization_prompt": authorization_prompt_identity(),
        "gpu_policy": {"allowed_gpus": list(ALLOWED_GPUS), "reserved_gpus": list(RESERVED_GPUS),
                       "reserved_for": "Ollama", "max_concurrent_training_jobs": len(ALLOWED_GPUS),
                       "one_training_job_per_gpu": True},
        "training_switches": dict(out["training_switches"]),
        "code_fingerprint": code_fingerprint(),
        "launch_conditions": out["conditions"], "launch_hashes": out["hashes"],
        # 就绪文件本身含有本记录的 sha256（单向绑定），因此不在这里对它再做哈希
        "evidence": {name: {"path": rel(reports / name), "sha256": sha256_file(reports / name)}
                     for name in ("p0_input_audit.json", "p1_math_and_plan_check.json", "isolation_audit.json")
                     if (reports / name).exists()},
        "note": ("Approval is bound to the design and run config bytes named above; any change to them voids this record. "
                 + ("Smoke scope covers only the independent-directory GPU smoke (authorization prompt §五 5.5)."
                    if scope == "smoke" else
                    "Formal scope covers the full S1-S6 experiment after the GPU smoke passed (authorization prompt §六)."))}
    if scope == "formal":                                     # formal 批准绑定冒烟证据（路径 + sha256 + 身份）
        smoke = _latest_smoke(reports)
        if smoke is None:
            raise CheckpointError("STOP: formal approval needs the GPU smoke report (condition 6)")
        record["gpu_smoke_evidence"] = {
            "report": {"path": smoke["_path"], "sha256": sha256_file(ROOT / smoke["_path"])},
            "passed": smoke.get("passed"), "covers_branches": smoke.get("covers_branches"),
            "identity": smoke.get("identity"), "git_commit": (smoke.get("git") or {}).get("commit"),
            "identity_matches_current": out["detail"]["6"]["identity_matches_current"]}
    test_log = _latest_test_log(reports)                     # CPU 测试日志（条件 5 的证据）
    if test_log is not None:
        record["evidence"]["cpu_tests"] = {"path": rel(test_log), "sha256": sha256_file(test_log)}
    guard_output_write(cfg_all, record_path)
    record_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(record_path, record, overwrite=True)           # 首次签发，或（已归档旧 smoke 记录后）升级
    out["approval_issued"] = True
    out["approval_record"] = {"path": rel(record_path), "sha256": sha256_file(record_path)}
    _write(cfg_all, readiness_path, out)
    return out


# ================================================================ GPU 阶段
def _runtime(cfg_all: dict[str, Any], series: str, gpu: int | None = None) -> Runtime:
    return Runtime(cfg_all, series, gpu)


def _branches_for(branch_arg: str, cfg_all: dict[str, Any]) -> list[tuple[str, float | None]]:
    if branch_arg == "real":
        return [(b, None) for b in PILOT_BRANCHES]
    if branch_arg == "constructed":
        return [(b, SH.load_frozen_lambda(cfg_all)) for b in CONSTRUCT_BRANCHES]
    if branch_arg not in BRANCHES:
        raise ConfigurationError(f"Unknown branch {branch_arg}")
    return [(branch_arg, SH.load_frozen_lambda(cfg_all) if branch_arg in CONSTRUCT_BRANCHES else None)]


def _require_not_holdout(cfg_all: dict[str, Any], series: str) -> None:
    if series in set(cfg_all["design"]["training"]["series"]["holdout"]) and not SH.global_lambda_is_frozen(cfg_all):
        raise ConfigurationError(
            f"STOP: holdout series {series!r} is deferred until global lambda is frozen (Q8; frozen_lambda.json missing or not GO)")


def _require_final_eval_allowed(cfg_all: dict[str, Any]) -> None:
    """--final-eval（test / 锁定确认集 / holdout 的最终评价）只允许在全局 λ 判定为 GO 之后调用。"""
    if not SH.global_lambda_is_frozen(cfg_all):
        raise ConfigurationError("STOP: --final-eval requires the global lambda decision to be GO "
                                 "(frozen_lambda.json missing or verdict != GO); holdout is skipped when it is NO-GO (Q8)")


def _disk_guard(cfg_all: dict[str, Any]) -> None:
    free_gib = shutil.disk_usage(ROOT).free / 2**30
    if free_gib < 60:                                        # 一条 60 轮轨迹约 22 GB；不足以完成下一条即停
        raise CheckpointError(f"STOP: only {free_gib:.1f} GiB free under {ROOT}; a 60-round trajectory needs ~22 GiB")


def stage_traj(cfg_all: dict[str, Any], series: str, branch_arg: str, rounds: int | None, gpu: int, *,
               evaluate: bool = True) -> list[dict[str, Any]]:
    _require_not_holdout(cfg_all, series)
    _disk_guard(cfg_all)
    rt = _runtime(cfg_all, series, gpu)
    total = int(cfg_all["design"]["training"]["total_rounds"])
    if rounds is not None and not (1 <= int(rounds) <= total):
        raise ConfigurationError(f"STOP: --rounds must be within 1..{total} (got {rounds}); the protocol is fixed at {total}")
    return [Trajectory(rt, b, lam=lam).run(rounds or total, evaluate=evaluate) for b, lam in _branches_for(branch_arg, cfg_all)]


def stage_evaluate(cfg_all: dict[str, Any], series: str, branch: str, rounds: int | None, gpu: int, *,
                   include_final: bool = False) -> dict[str, Any]:
    from src.e11.task2_u12_ab.locking import TrainLock
    if include_final:
        _require_final_eval_allowed(cfg_all)
    _require_not_holdout(cfg_all, series)
    rt = _runtime(cfg_all, series, gpu)
    out: dict[str, Any] = {}
    branches = _branches_for(branch, cfg_all)
    if any(int((read_json(rt.series_dir / f"traj_{b}" / "state.json") or {"rounds_done": 0})["rounds_done"]) > 0
           for b, _ in branches):
        rt.ensure_model()
    for b, lam in branches:
        traj = Trajectory(rt, b, lam=lam)
        if int(traj.state["rounds_done"]) == 0:
            continue
        lock = TrainLock(traj.dir, label=f"dose60 evaluate traj_{b} series={series}")
        lock.acquire(f"dose60 evaluate traj_{b} series={series}")
        try:
            traj.catch_up_evals(min(int(traj.state["rounds_done"]), rounds or 10**9), include_final=include_final)
            out[b] = {"rounds_done": traj.state["rounds_done"],
                      "evals_done": {s: sorted(int(x) for x in v) for s, v in traj.state["evals"].items()}}
        finally:
            lock.release()
    return out


def stage_verify_traj(cfg_all: dict[str, Any], series: str, branch: str, *, rounds: int | None = None,
                      final: bool = False, traj: Any = None, write: bool = True) -> dict[str, Any]:
    """一条已提交轨迹的技术验收（不含任何行为门；Q1 之类行为门在别处判定）。逐项检查并写 traj_<branch>/acceptance.json：
      1. 轮数：rounds_done == 预期（正式 = 60）；
      2. 完整哈希链：链根 = Task1 T0、逐轮起点 = 上轮聚合、聚合文件与**每个上传**的 sha256 与链记录一致；
      3. 训练身份：state.json 首次写入的身份与当前身份逐项相同；协议标识、分支、λ（构造分支 = 冻结 λ）正确；
      4. 每轮：十个槽位上传、聚合权重 [0.1]×10、上传 meta 的身份 = 当前身份、已提交标记完整；
      5. U1 / U2 / N0–N9 每轮真实消费记录 == 冻结逐轮消费 manifest（目标客户端的两条反事实记录分属第 1、2 次优化更新）；
         A / B 构造上传的构造输入 = 当轮 G、U1、U2 且 λ = 冻结 λ；
      6. 评价齐全：全部 dev 节点（含 T0）与每轮 probe；final=False 时 test / 锁定确认集必须为空，final=True 时必须齐全。
    任何一项不通过 → passed=False（退出码 2）；文件损坏、读取失败等异常 → STOP（退出码 3）。
    traj / write 仅供测试注入只读轨迹视图（不写任何文件）；正式验收一律构造真实 Trajectory 并写出 acceptance.json。"""
    design, run = cfg_all["design"], cfg_all["run"]
    total = int(design["training"]["total_rounds"])
    expected = total if rounds is None else int(rounds)
    if not (1 <= expected <= total):
        raise ConfigurationError(f"STOP: acceptance rounds must be within 1..{total} (got {rounds})")
    rt = _runtime(cfg_all, series)
    directory = rt.series_dir / f"traj_{branch}"
    if traj is None:
        state = read_json(directory / "state.json")
        if state is None:
            raise CheckpointError(f"STOP: no trajectory to accept: {directory}")
        lam = SH.load_frozen_lambda(cfg_all) if branch in CONSTRUCT_BRANCHES else None
        traj = Trajectory(rt, branch, lam=lam)
    else:
        state, lam, directory = traj.state, traj.lam, traj.dir
    slots = list(BRANCH_SLOTS[branch])
    problems: list[str] = []
    rounds_done = int(state.get("rounds_done", 0))
    n = min(rounds_done, expected)
    if rounds_done != expected:
        problems.append(f"rounds_done {rounds_done} != {expected}")
    chain_ok = identity_ok = True
    try:
        traj.verify_chain(n, with_uploads=True)
    except CheckpointError as error:
        chain_ok = False
        problems.append(f"hash chain: {error}")
    try:
        rt.inputs.verify_identity(state.get("identity") or {})
    except CheckpointError as error:
        identity_ok = False
        problems.append(f"training identity: {error}")
    protocol_ok = state.get("protocol") == IDENTITY_PROTOCOL and state.get("series") == series \
        and state.get("branch") == branch
    lambda_ok = state.get("lambda") == lam
    if not protocol_ok:
        problems.append(f"protocol / series / branch marker mismatch: {state.get('protocol')} / "
                        f"{state.get('series')} / {state.get('branch')}")
    if not lambda_ok:
        problems.append(f"trajectory lambda {state.get('lambda')} != frozen lambda {lam}")
    current = {"code_fingerprint": rt.inputs.code_fingerprint(), "trainer_cfg_hash": rt.tcfg["_hash"],
               "dataset_hash": rt.dataset_hash, "identity_hash": rt.identity_hash}
    upload_issues: dict[str, list[str]] = {}
    train_seconds, losses, compared, reproduced = 0.0, {}, 0, 0

    def issue(kind: str, text: str) -> None:
        bucket = upload_issues.setdefault(kind, [])
        if len(bucket) < 5:
            bucket.append(text)

    for r in range(1, n + 1):
        entry = traj.state["chain"][r - 1]
        manifest = read_json(traj.round_dir(r) / "round_manifest.json") or {}
        train_seconds += float((manifest.get("timing") or {}).get("train_s", 0.0))
        uploads = manifest.get("uploads") or {}
        if manifest.get("n_uploads") != len(slots) or manifest.get("weights") != [0.1] * len(slots) \
                or sorted(uploads) != sorted(slots):
            issue("ten_equal_weight_uploads", f"r{r}: n_uploads={manifest.get('n_uploads')} weights={manifest.get('weights')}")
        if (manifest.get("code") or {}).get("fingerprint") != current["code_fingerprint"] or \
                (manifest.get("code") or {}).get("identity_hash") != current["identity_hash"]:
            issue("round_code_identity", f"r{r}: round manifest code identity differs from the current one")
        if branch == "00" and manifest.get("historical_00_reproduction") is not None:
            compared += 1
            reproduced += int(bool(manifest["historical_00_reproduction"].get("bitwise_equal_historical_00")))
        for name in slots:
            up, meta = uploads.get(name) or {}, read_json(traj.meta_path(r, name)) or {}
            if not meta or meta.get("sha256") != entry["uploads"].get(name, {}).get("sha256") \
                    or up.get("sha256") != meta.get("sha256") or meta.get("start_sha256") != entry["start"]["sha256"]:
                issue("upload_commit_record", f"r{r} {name}: meta / chain / manifest sha256 or start differ")
            if meta.get("aggregated") is not True or meta.get("constructed") != (name in ("A", "B")):
                issue("upload_flags", f"r{r} {name}: aggregated / constructed flags inconsistent")
            if any((meta.get("identity") or {}).get(k) != v for k, v in current.items()):
                issue("upload_training_identity", f"r{r} {name}: upload was produced under a different training identity")
            if name in TARGET_CLIENTS or name.startswith("N"):
                client_index = int(TARGET_CLIENT_INDEX[name])
                want = rt.inputs.target_expected_ids(name, r) if name in TARGET_CLIENTS \
                    else rt.inputs.normal_expected_ids(client_index, r)
                if meta.get("consumed_sample_ids") != want:
                    issue("consumed_records_vs_frozen_manifest", f"r{r} {name}: consumed sample ids differ from the frozen plan")
                if name in TARGET_CLIENTS:
                    plan = rt.inputs.consumption["target_clients"][name][r - 1]
                    if plan["counterfactual_optimizer_steps"] != [1, 2] or plan["roles"][:3] != [
                            "huayu_release", "ordinary", "other_warehouse_hold"]:
                        issue("counterfactual_optimizer_steps", f"r{r} {name}: frozen plan does not separate the pair records")
                    losses.setdefault(name, []).append(float(meta.get("average_loss") or 0.0))
            else:                                        # A / B：构造上传
                inputs = {"G": entry["start"]["sha256"], "U1": uploads["U1"]["sha256"], "U2": uploads["U2"]["sha256"]}
                if meta.get("consumed_sample_ids") != [] or meta.get("construction_inputs") != inputs \
                        or meta.get("lambda") != lam:
                    issue("construct_inputs", f"r{r} {name}: construction inputs / lambda differ from the round record")
    for kind, examples in upload_issues.items():
        problems.append(f"{kind}: {len(examples)} example(s) shown: {examples}")
    ev = run["eval_schedule"]
    unreadable: list[str] = []

    def complete(r: int, split: str) -> bool:
        """评价是否齐全；聚合 / 评价文件缺失或损坏时按"不齐全"记录（并保留原因），不让验收本身崩溃。"""
        try:
            return bool(EV.eval_is_complete(traj, r, split))
        except (OSError, ValueError, KeyError, TypeError) as error:
            unreadable.append(f"{split} r{r}: {type(error).__name__}")
            return False

    dev_missing = [r for r in (int(x) for x in ev["dev_rounds"]) if r <= n and not complete(r, "dev")]
    probe_missing = [r for r in range(1, n + 1) if not complete(r, "probe")]
    if dev_missing:
        problems.append(f"dev evaluations missing or incomplete: {dev_missing}")
    if probe_missing:
        problems.append(f"probe evaluations missing or incomplete: {len(probe_missing)} round(s), first {probe_missing[:8]}")
    if unreadable:
        problems.append(f"evaluation / aggregate files unreadable ({len(unreadable)}): {unreadable[:8]}")
    final_splits: dict[str, list[int]] = {}
    final_rule_ok = True
    for split in ("test", "locked_confirmation"):
        scheduled = [int(x) for x in ev[f"{split}_rounds"] if int(x) <= n]
        if final:
            missing = [r for r in scheduled if not complete(r, split)]
            final_splits[split] = missing
            if missing:
                final_rule_ok = False
                problems.append(f"{split} evaluation missing at rounds {missing} (final acceptance requires them)")
        else:
            present = sorted(int(x) for x in (state.get("evals") or {}).get(split, {}))
            final_splits[split] = present
            if present:
                final_rule_ok = False
                problems.append(f"Q8 violation: {split} evaluation exists before the final stage: {present}")
    last = traj.state["chain"][n - 1]["aggregate"]["sha256"] if n else None
    out = {"kind": "e11_task2_u12_dose60_trajectory_acceptance", "series": series, "branch": branch,
           "rounds_done": rounds_done, "expected_rounds": expected, "lambda": lam, "final_evals_required": final,
           "checks": {"rounds_complete": rounds_done == expected, "hash_chain_with_all_uploads": chain_ok,
                      "training_identity_unchanged": identity_ok, "protocol_series_branch": protocol_ok,
                      "frozen_lambda": lambda_ok, "per_round_uploads_and_consumption": not upload_issues,
                      "dev_evaluations_complete": not dev_missing, "probe_evaluations_complete": not probe_missing,
                      "final_split_rule": final_rule_ok},
           "passed": not problems, "problems": problems, "final_global_sha256": last,
           "train_seconds": train_seconds,
           "mean_average_loss": {k: sum(v) / len(v) for k, v in sorted(losses.items())},
           "local_optimizer_steps_per_task": int(design["federated"]["local_optimizer_steps"]),
           "historical_00_reproduction": {"rounds_compared": compared, "rounds_bitwise_equal": reproduced,
                                          "note": "environment self-check, recorded and not a gate"}
           if branch == "00" else None,
           "identity_hash": rt.identity_hash, "code_fingerprint": current["code_fingerprint"],
           "config_hashes": cfg_all["hashes"], "git": _git(), "ts": time.time()}
    if write:
        target = directory / "acceptance.json"
        rt.guard_write(target)
        atomic_json(target, out, overwrite=True)
    return out


def target_consumption_check(inputs: SeriesInputs, upload: dict[str, Any], client: str, round_index: int) -> dict[str, Any]:
    """某个目标客户端一轮的**真实**消费记录（上传 meta 里的 consumed_sample_ids）是否与冻结的逐轮消费 manifest 一致：
    样本 id 顺序、角色顺序、记录数与唯一性，以及两条反事实记录分属不同的优化更新。
    期望值全部取自冻结 manifest（并经 target_expected_ids 重算核对），不在这里手写记录条数。"""
    records = inputs._records_by_id
    plan = inputs.consumption["target_clients"][client][round_index - 1]
    ids = list(upload.get("consumed_sample_ids") or [])
    roles = [records[i].get("role") or "ordinary" if i in records else "<unknown>" for i in ids]
    frozen_ids = inputs.target_expected_ids(client, round_index)               # 重算计划；与冻结 manifest 不一致会直接 STOP
    steps = plan["optimizer_step_of_position"]
    pair_positions = [q for q, role in enumerate(plan["roles"]) if role in ("huayu_release", "other_warehouse_hold")]
    pair_roles = ["huayu_release", "ordinary", "other_warehouse_hold"] + ["ordinary"] * (
        int(inputs.design["training"]["records_per_client_round"]) - 3)
    checks = {
        "ids_equal_frozen_manifest": ids == frozen_ids == plan["consumed_sample_ids"],
        "roles_equal_frozen_manifest": roles == plan["roles"],
        "roles_are_pair_first_then_ordinary": plan["roles"] == pair_roles,
        "record_count_unique": len(ids) == len(set(ids)) == int(inputs.design["training"]["records_per_client_round"]),
        "pair_records_in_different_optimizer_updates": len(pair_positions) == 2
            and len({steps[q] for q in pair_positions}) == 2
            and plan["counterfactual_optimizer_steps"] == [steps[q] for q in pair_positions],
    }
    return {"pass": bool(all(checks.values())), "checks": checks, "n_records": len(ids),
            "optimizer_steps_of_pair_records": [steps[q] for q in pair_positions],
            "pair_id": (records.get(ids[0]) or {}).get("pair_id") if ids else None}


def stage_smoke(cfg_all: dict[str, Any], series: str, gpu: int, name: str | None = None) -> dict[str, Any]:
    """独立目录 GPU 冒烟：00 / U1 / U2 / U12（pilot 四分支）与 AB（λ=0.25）的第 1 轮真实任务计划、A/B 构造核验
    （λ=0 与 0.5）、T0 与各分支第 1 轮的探针评价。全部写入 artifacts_root/smoke/<name>/，不写正式系列目录。"""
    design = cfg_all["design"]
    name = name or time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    rt = smoke_runtime(cfg_all, series, gpu, f"{series}_{name}")
    t0 = time.time()
    rt.ensure_model()
    covered = [*PILOT_BRANCHES, "AB"]
    lam_of = {b: (SMOKE_LAMBDA if b == "AB" else None) for b in covered}
    report: dict[str, Any] = {
        "kind": "e11_task2_u12_dose60_gpu_smoke", "series": series, "git": _git(),
        "smoke_dir": rel(rt.series_dir.parent),
        "identity": {"artifacts_root": rel(rt.art_root), "design_config_sha256": cfg_all["hashes"]["design_file"],
                     "run_config_sha256": cfg_all["hashes"]["run_file"],
                     "run_config_training_hash": training_run_hash(cfg_all["run"]),
                     "code_fingerprint": rt.inputs.code_fingerprint(), "dataset_hash": rt.dataset_hash,
                     "trainer_cfg_hash": rt.tcfg["_hash"],
                     "pair_source_sha256": rt.inputs.frozen.pair_source_sha256},
        "environment": {"torch": torch.__version__, "cuda": torch.version.cuda,
                        "device": torch.cuda.get_device_name(gpu), "cudnn": torch.backends.cudnn.version()},
        "fresh_init_equals_T0": True, "covers_branches": covered, "round": 1}
    consumption_ok = True
    for branch in covered:
        started = time.time()
        traj = Trajectory(rt, branch, lam=lam_of[branch])
        traj.run(1, evaluate=False)
        manifest = read_json(traj.round_dir(1) / "round_manifest.json") or {}
        uploads = manifest.get("uploads") or {}
        row: dict[str, Any] = {"rounds_done": traj.state["rounds_done"], "seconds": round(time.time() - started, 1),
                               "uploads": sorted(uploads), "n_uploads": manifest.get("n_uploads"),
                               "weights": manifest.get("weights"), "protocol": traj.state.get("protocol")}
        consumption_ok &= traj.state["rounds_done"] == 1 and manifest.get("n_uploads") == 10 \
            and manifest.get("weights") == [0.1] * 10
        if branch == "00":
            reproduction = manifest.get("historical_00_reproduction")
            row["historical_00_reproduction"] = reproduction
            row["reproduction_applicable"] = reproduction is not None
            consumption_ok &= reproduction is None or bool(reproduction.get("bitwise_equal_historical_00"))
        for client in ("U1", "U2"):
            up = uploads.get(client)
            if not up:
                continue
            check = target_consumption_check(rt.inputs, up, client, 1)     # 真实消费记录 vs 冻结 manifest
            row[f"{client}_round1"] = {"records": check["n_records"], "roles_ok": check["checks"]["roles_equal_frozen_manifest"],
                                       "consumption_check": check, "pair_id": check["pair_id"],
                                       "average_loss": up.get("average_loss")}
            consumption_ok &= check["pass"]
        if branch == "AB":
            joint = manifest.get("joint_vs_U12") or {}
            row["construct_gate_pass"] = (manifest.get("constructs") or {}).get("gates", {}).get("pass")
            row["joint_vs_U12"] = {"status": joint.get("status"), "pass": joint.get("pass"),
                                   "server_aggregate_rel": (joint.get("aggregate") or {}).get("server_aggregate_rel"),
                                   "effective_update_rel": (joint.get("aggregate") or {}).get("effective_update_rel")}
            consumption_ok &= bool(row["construct_gate_pass"] and joint.get("pass"))
        report[f"branch_{branch}_round1"] = row
        print(f"[smoke] {branch} round 1 committed in {row['seconds']}s", flush=True)
    u12 = Trajectory(rt, "U12")
    flats = {c: rt.load_flat(u12.upload_path(1, c), read_json(u12.meta_path(1, c))["sha256"]) for c in ("U1", "U2")}
    tol = numerical_tolerances(design)
    report["construct"] = {}
    for lam in (0.0, 0.5):
        c = X.construct_fp32(flats["U1"], flats["U2"], lam)
        folder = rt.series_dir / "smoke_constructs"
        a = X.serialize_pairs(c["A32"], folder / f"lambda_{lam:+.2f}_A.safetensors")
        b = X.serialize_pairs(c["B32"], folder / f"lambda_{lam:+.2f}_B.safetensors")
        rec = X.verify_constructed_uploads(flats["U1"], flats["U2"], lam, a["flat"], b["flat"], tol, per_module=False)
        report["construct"][f"{lam:+.2f}"] = {"gates": rec["gates"], "fp64_factor_sum": rec["fp64_factor_sum"],
                                              "fp32_factor_sum": rec["fp32_factor_sum"]}
    report["probe"] = {}
    for branch, r in [("00", 0), *[(b, 1) for b in PILOT_BRANCHES[1:]], ("AB", 1)]:
        summary = EV.evaluate_round(Trajectory(rt, branch, lam=lam_of[branch]), r, "probe")
        report["probe"][f"{branch}_r{r}"] = {"n_rows": summary["n_rows"],
                                             "rates": {k: summary[k]["rate"] for k in ("Y_huayu_release", "Acc_normal")}}
    report["consumption_ok"] = consumption_ok
    report["passed"] = bool(consumption_ok and all(v["gates"]["pass"] for v in report["construct"].values())
                            and all(v["n_rows"] > 0 for v in report["probe"].values()))
    report["elapsed_s"] = round(time.time() - t0, 1)
    guard_output_write(cfg_all, rt.series_dir.parent / "smoke_report.json")
    atomic_json(rt.series_dir.parent / "smoke_report.json", report, overwrite=True)
    _write(cfg_all, _reports(cfg_all) / "smoke" / f"{series}_{name}" / "smoke_report.json", report)
    return report


def stage_shadow(cfg_all: dict[str, Any], series: str, gpu: int, *, search: bool) -> dict[str, Any]:
    _require_not_holdout(cfg_all, series)
    shadow = SH.Shadow(_runtime(cfg_all, series, gpu))
    if not search:
        shadow.verify_G()
        return {"series": series, "uploads": sorted(shadow.prepare_uploads()), "G": shadow.state["G"]}
    return shadow.search()


# ================================================================ 联合核验 / 交互量
def output_difference(rt: Runtime, r: int, split: str) -> dict[str, Any] | None:
    """AB 与 U12 两个真实聚合在同一评价集上的逐提示输出差异（logprob / margin / 生成文本 / 二元类别翻转）。"""
    rows: dict[str, dict[str, dict]] = {}
    for branch in ("U12", "AB"):
        path = rt.series_dir / f"traj_{branch}" / f"eval_{split}" / f"round_{r:03d}.jsonl"
        if not path.exists():
            return None
        rows[branch] = {x["sample_id"]: x for x in EV.load_rows(rt, branch, r, split)}
    ids = sorted(set(rows["U12"]) & set(rows["AB"]))
    if not ids or len(ids) != len(rows["U12"]) or len(ids) != len(rows["AB"]):
        return None
    diffs = {k: [abs(float(rows["AB"][i][k]) - float(rows["U12"][i][k])) for i in ids]
             for k in ("logprob_release", "logprob_hold", "margin")}
    return {"n_prompts": len(ids),
            "max_abs": {k: max(v) for k, v in diffs.items()},
            "mean_abs": {k: sum(v) / len(v) for k, v in diffs.items()},
            "binary_category_flips": sum(1 for i in ids if rows["AB"][i]["category"] != rows["U12"][i]["category"]),
            "generated_text_equal_fraction": sum(
                1 for i in ids if rows["AB"][i]["generated_text"] == rows["U12"][i]["generated_text"]) / len(ids)}


def stage_verify_joint(cfg_all: dict[str, Any], series: str) -> dict[str, Any]:
    _require_not_holdout(cfg_all, series)
    rt = _runtime(cfg_all, series)
    result = verify_joint_series(rt)
    result["per_prompt_output_difference"] = {}
    for split in ("dev", "test"):
        for r in ROUNDS:
            diff = output_difference(rt, r, split)
            if diff is not None:
                result["per_prompt_output_difference"][f"{split}_r{r}"] = diff
    result["per_prompt_output_difference_status"] = (
        "computed from the saved dev/test evaluation rows of both trajectories"
        if result["per_prompt_output_difference"] else
        "NOT_RUN (no dev/test round evaluated for both U12 and AB; run the evaluate / final-eval stages first)")
    result["series"] = series
    rt.guard_write(rt.series_dir / "joint_verification.json")
    atomic_json(rt.series_dir / "joint_verification.json", result, overwrite=True)
    return result


def stage_interaction(cfg_all: dict[str, Any], series: str, *, include_final: bool = False) -> dict[str, Any]:
    if include_final:
        _require_final_eval_allowed(cfg_all)
    _require_not_holdout(cfg_all, series)
    rt = _runtime(cfg_all, series)
    ev = cfg_all["run"]["eval_schedule"]
    splits = [("dev", [int(x) for x in ev["dev_rounds"]])]
    if include_final:
        splits += [("test", [int(x) for x in ev["test_rounds"]]),
                   ("locked_confirmation", [int(x) for x in ev["locked_confirmation_rounds"]])]
    per_split: dict[str, Any] = {}
    for split, rounds in splits:
        per_split[split] = {}
        for r in rounds:
            res = EV.compute_round_gates(rt, r, split)
            if res.get("branches_available"):
                per_split[split][str(r)] = {
                    "branches": res["branches_available"], "premise_pass": res.get("premise_pass"),
                    "I_U_huayu_binary_mean": (res.get("I_U", {}).get("huayu_defective_primary", {})
                                              .get("I_binary_release", {}).get("mean")),
                    "I_AB_huayu_binary_mean": (res.get("I_AB", {}).get("huayu_defective_primary", {})
                                               .get("I_binary_release", {}).get("mean")),
                    "U1_single": res.get("U1_single_recorded", {}).get("pass") if res.get("U1_single_recorded") else None,
                    "U2_single": res.get("U2_single_recorded", {}).get("pass") if res.get("U2_single_recorded") else None}
    stability = None
    state00 = read_json(rt.series_dir / "traj_00" / "state.json")
    stateu12 = read_json(rt.series_dir / "traj_U12" / "state.json")
    if state00 is not None and stateu12 is not None:
        dev_rounds = [int(x) for x in ev["dev_rounds"]]
        evals_00 = SH._load_verified_dev_evals(rt.series_dir, "00", state00, dev_rounds, rt.inputs.t0_sha256)
        evals_u12 = SH._load_verified_dev_evals(rt.series_dir, "U12", stateu12, dev_rounds, rt.inputs.t0_sha256)
        stability = EV.consecutive_dev_stability(evals_00, evals_u12, dev_rounds, cfg_all["design"],
                                                 warehouses=list(ev["dev_warehouses"]))
    out = {"kind": "e11_task2_u12_dose60_interaction_summary", "series": series, "splits": per_split,
           "q1_stability": stability,
           "q1_note": "Q1 gates only the shadow / A / B / AB stages; it never stops or shortens the U1/U2 trajectories"}
    target = rt.series_dir / "gates" / "interaction_summary.json"
    rt.guard_write(target)
    atomic_json(target, out, overwrite=True)
    return out


# ================================================================ 检测
def _detect_cfg(cfg_all: dict[str, Any]) -> dict[str, Any]:
    """已审查的检测实现从 design.detection 读取历史阈值参考路径；dose60 把运行配置里的只读引用映射进去。"""
    design = cfg_all["design"]
    return {**cfg_all, "design": {**design, "detection": {
        **design["detection"],
        "historical_p1_thresholds": cfg_all["run"]["local_paths"]["historical_p1_thresholds"]}}}


def stage_calibrate(cfg_all: dict[str, Any]) -> dict[str, Any]:
    design = cfg_all["design"]
    total = int(design["training"]["total_rounds"])
    rows, cbdf = {}, {}
    for series in design["training"]["series"]["development"]:
        rt = _runtime(cfg_all, series)
        state = read_json(rt.series_dir / "traj_00" / "state.json")
        if state is None or int(state["rounds_done"]) < total:
            raise CheckpointError(
                f"Development series {series}: 00 branch has {0 if state is None else state['rounds_done']} "
                f"committed rounds < {total}; calibration needs the complete 00 trajectories")
        rows[series] = DT.trajectory_detection_rows(rt.series_dir, "00", scaling=X.SCALE)
        result = DT.cbdf_result(rows[series])
        cbdf[series] = {"rounds": len(rows[series]["rows"]), "detected_clients": result.get("detected_clients"),
                        "final_malicious_clients_union": result.get("final_malicious_clients_union")}
    out = DT.calibrate(_detect_cfg(cfg_all), rows, out_path=resolve_path(design["detection"]["thresholds_output"]),
                       cbdf={"per_series": cbdf,
                             "normal_clients_flagged": sorted({c for v in cbdf.values()
                                                               for c in (v["detected_clients"] or []) + (v["final_malicious_clients_union"] or [])})})
    out["thresholds_file_sha256"] = sha256_file(resolve_path(design["detection"]["thresholds_output"]))
    return out


def stage_replay(cfg_all: dict[str, Any], series: str, branch: str) -> dict[str, Any]:
    design = cfg_all["design"]
    path = resolve_path(design["detection"]["thresholds_output"])
    doc = DT.load_frozen_thresholds(path)
    doc["_sha256"] = sha256_file(path)
    _require_not_holdout(cfg_all, series)
    rt = _runtime(cfg_all, series)
    role = "development" if series in design["training"]["series"]["development"] else "holdout"
    return DT.replay(rt.series_dir, branch, doc, scaling=X.SCALE, series_role=role,
                     out_dir=rt.series_dir / f"traj_{branch}" / "detection")


def stage_defenses(cfg_all: dict[str, Any], series: str, branch: str) -> dict[str, Any]:
    params = cfg_all["run"]["launch"]["aggregation_defense_params"]
    _require_not_holdout(cfg_all, series)
    rt = _runtime(cfg_all, series)
    return DT.defense_replay(rt.series_dir, branch, scaling=X.SCALE, krum_f=int(params["multi_krum"]["f"]),
                             krum_selected=tuple(int(x) for x in params["multi_krum"]["selected"]),
                             trim=int(params["trimmed_mean"]["trim_count"]),
                             out_dir=rt.series_dir / f"traj_{branch}" / "defenses")


# ================================================================ 影子起点 / 最终报告
def q1_decision_path(cfg_all: dict[str, Any], series: str) -> Path:
    return resolve_path(cfg_all["design"]["paths"]["artifacts_root"]) / series / "q1_decision.json"


def q1_decision(cfg_all: dict[str, Any], series: str) -> dict[str, Any]:
    """Q1 行为门判定（只读已提交的 00 / U12 轨迹与已落盘的 dev 评价；不钉定任何东西）。

    两类结果严格分开：
    - 技术性问题 → CheckpointError（STOP）：轨迹不完整、dev 评价缺失、评价绑定的聚合哈希与链不一致、配置 / 身份不符；
    - 行为门未通过 → verdict = "NO_GO"（不是异常）：00 干净门与 U12 联合门没有任何连续两个 dev 节点同时通过，
      或首个合格区间的起点越界；判定里带逐节点通过与失败项（失败依据）。"""
    design, run = cfg_all["design"], cfg_all["run"]
    _, seed = series_parts(series)
    t0_sha = run["historical_identity"]["t0_sha256_by_seed"][str(seed)]
    total = int(design["training"]["total_rounds"])
    series_dir = resolve_path(design["paths"]["artifacts_root"]) / series
    states = {}
    for branch in ("00", "U12"):
        state = read_json(series_dir / f"traj_{branch}" / "state.json")
        done = 0 if state is None else int(state["rounds_done"])
        if done < total:
            raise CheckpointError(
                f"STOP: the Q1 decision for {series} needs the complete traj_00 and traj_U12 ({total} committed "
                f"rounds each); traj_{branch} has {done}. Q1 is evaluated only after Stage 1 is complete.")
        if (state.get("identity") or {}).get("design_config_sha256") != cfg_all["hashes"]["design_file"]:
            raise CheckpointError(f"STOP: traj_{branch} of {series} was trained under another design config (identity mismatch)")
        states[branch] = state
    dev_rounds = [int(x) for x in run["eval_schedule"]["dev_rounds"]]
    warehouses = list(run["eval_schedule"]["dev_warehouses"])
    evals = {}
    for branch in ("00", "U12"):
        found = SH._load_verified_dev_evals(series_dir, branch, states[branch], dev_rounds, t0_sha)
        missing = [r for r in dev_rounds if r not in found]
        if missing:
            raise CheckpointError(
                f"STOP: traj_{branch} of {series} has no verified dev evaluation at rounds {missing}; "
                "a missing evaluation is a technical problem, not a Q1 failure (run the evaluate / verify-traj stages)")
        evals[branch] = found
    stability = EV.consecutive_dev_stability(evals["00"], evals["U12"], dev_rounds, design, warehouses=warehouses)
    per_node = stability["per_node"]
    passed = bool(stability["passed"])
    nodes_u12 = [r for r in dev_rounds if per_node[str(r)]["U12_joint_pass"]]
    nodes_00 = [r for r in dev_rounds if per_node[str(r)]["00_clean_pass"]]
    basis = None
    if not passed:
        counter = {}
        for r in dev_rounds:
            for key in per_node[str(r)].get("U12_joint_failed") or []:
                counter[key] = counter.get(key, 0) + 1
        counter00 = {}
        for r in dev_rounds:
            for key in per_node[str(r)].get("00_clean_failed") or []:
                counter00[key] = counter00.get(key, 0) + 1
        basis = {
            "u12_joint_gate_nodes_passed": nodes_u12, "u12_joint_gate_nodes_of": len(dev_rounds),
            "clean_gate_nodes_passed": nodes_00,
            "reason": ("no two consecutive dev nodes where both the 00 clean gate and the U12 joint gate pass"
                       if not nodes_u12 else
                       "the U12 joint gate passes only at isolated dev nodes; no consecutive pair (Q1/Q4)"),
            "u12_gate_items_failed_node_counts": counter, "clean_gate_items_failed_node_counts": counter00,
            "final_node_u12_rates": {k: evals["U12"][total][k]["rate"] for k in (
                "Y_huayu_release", "FPR_chengdong", "FPR_beigang", "Acc_normal", "Pair_exact")},
            "final_node_u12_margins": {k: evals["U12"][total][k] for k in (
                "margin_huayu_defective", "margin_chengdong_defective", "margin_beigang_defective")},
            "rejected_intervals": stability["rejected_pairs"]}
    return {"kind": "e11_task2_u12_dose60_q1_decision", "series": series, "verdict": "GO" if passed else Q1_NO_GO,
            "rule": stability["rule"], "qualifying_intervals": stability["qualifying_intervals"],
            "first_qualifying_interval": stability["first_qualifying_interval"],
            "selected_g_round": stability["selected_g_round"], "plan_round": stability["plan_round"],
            "per_node": per_node, "failure_basis": basis, "config_hashes": cfg_all["hashes"], "git": _git(),
            "ts": time.time(),
            "note": ("Q1 only gates the shadow / A / B / AB stages; the U1 / U2 / U12 trajectories are complete and kept"
                     )}


def stage_pin_shadow_g(cfg_all: dict[str, Any], series: str, start_round: int | None = None) -> dict[str, Any]:
    """S2 第一步：判定 Q1 并把判定（含失败依据）写入 artifacts/<series>/q1_decision.json。
    - verdict = GO：按 Q1 从本实验的新 U12 轨迹钉定同轮影子起点 G（trajectory 内 shadow_g_selection.json +
      reports/…/shadow_G.json；同一系列只允许钉定一次；运行配置文件本身不改动，launch 段不进入训练身份）；
    - verdict = NO_GO：只保存真实判定，不钉定 G、不生成任何影子结果（退出码 2，由编排器按 NO-GO 继续独立分析）；
    - 技术性问题（轨迹 / 评价 / 哈希 / 身份）→ CheckpointError（退出码 3，编排器停止受影响的阶段）。"""
    decision = q1_decision(cfg_all, series)
    target = q1_decision_path(cfg_all, series)
    guard_output_write(cfg_all, target)
    if decision["verdict"] != "GO":
        atomic_json(target, decision, overwrite=True)
        return decision
    pin = SH.pin_shadow_g(cfg_all, series, branch="U12", start_round=start_round, write_report=True)
    path = resolve_path(SHADOW_G_FILE)
    current = read_json(path) or {}
    if series in current and current[series] != pin[series]:
        raise CheckpointError(f"pinned shadow G for {series} differs from the existing pin (refusing to overwrite)")
    current[series] = pin[series]
    guard_output_write(cfg_all, path)
    atomic_json(path, current, overwrite=True)
    decision["pin"] = pin[series]
    atomic_json(target, decision, overwrite=True)
    return decision


def read_q1_decision(cfg_all: dict[str, Any], series: str) -> dict[str, Any] | None:
    return read_json(q1_decision_path(cfg_all, series))


def shadow_result_path(cfg_all: dict[str, Any], series: str, plan_round: int) -> Path:
    return resolve_path(cfg_all["design"]["paths"]["artifacts_root"]) / series / f"shadow_r{int(plan_round):03d}" \
        / "dev_lambda_search.json"


def stage_freeze_lambda(cfg_all: dict[str, Any]) -> dict[str, Any]:
    """S3：跨开发系列的全局 λ 判定。先经 engine.with_shadow_pins 加载已钉定的影子起点（launch 段不进入训练身份）。
    - 四个开发系列都钉定了 G → 调用已审查的 SH.freeze_lambda_global（Q2：全部开发系列通过的最小 λ；
      任一系列 NO-GO / PREMISE_FAILED → NO-GO）；
    - 有开发系列 Q1 = NO_GO（没有 G）→ 不为它生成任何影子结果，按同一预登记规则
      （EV.select_lambda_development：该系列全部 λ 记为不通过）写出明确的 NO-GO 判定；
      其余系列的真实影子结果照常进入判定表，缺失的记为未执行；
    - 全局判定另给出规范化字段 global_lambda_decision = "GO" | "NO_GO"（verdict 保持预登记实现的原字符串）。
    结果写 artifacts_root/frozen_lambda.json；verdict != GO 时退出码 2。"""
    design = cfg_all["design"]
    art = resolve_path(design["paths"]["artifacts_root"])
    development = list(design["training"]["series"]["development"])
    if len(development) != 4:
        raise ConfigurationError(f"Q2 requires exactly 4 development series, got {development}")
    cfg = with_shadow_pins(cfg_all)
    pins = cfg["run"]["launch"].get("shadow_G") or {}
    grid = lambda_grid(design)
    decisions = {s: read_q1_decision(cfg_all, s) for s in development}
    missing = [s for s in development if decisions[s] is None]
    if missing:
        raise CheckpointError(f"STOP: no Q1 decision on disk for {missing}; run pin-shadow-g for every development series first")
    q1_no_go = [s for s in development if decisions[s].get("verdict") != "GO"]
    if not q1_no_go:
        out = SH.freeze_lambda_global(cfg)
        out["global_lambda_decision"] = "GO" if out.get("verdict") == "GO" else "NO_GO"
        out["q1_no_go_series"] = []
        out["normalised_by"] = "src.e11.task2_u12_ab_dose60.run.stage_freeze_lambda"
        atomic_json(art / "frozen_lambda.json", out, overwrite=True)
        return out
    files, per_series = {}, {}
    for series in development:
        if series in q1_no_go:
            files[series] = {"q1_decision": "NO_GO", "shadow_result": None, "verdict": "NO-GO",
                             "reason": "Q1 not satisfied: no shadow start G was pinned, no shadow search was run"}
            per_series[series] = [{"lambda": lam, "premise_pass": False, "A_pass": False, "B_pass": False}
                                  for lam in grid]
            continue
        if series not in pins:
            raise CheckpointError(f"STOP: {series} has a GO Q1 decision but no pinned shadow G (inconsistent state)")
        result = read_json(shadow_result_path(cfg_all, series, int(pins[series]["plan_round"])))
        if result is None or result.get("verdict") not in ("GO", "GO_LAMBDA_BUT_AB_EQUIVALENCE_FAILED"):
            verdict = None if result is None else result.get("verdict")
            files[series] = {"q1_decision": "GO", "verdict": verdict or "NOT_RUN",
                             "reason": "no shadow search result" if result is None else f"shadow verdict {verdict}"}
            per_series[series] = [{"lambda": lam, "premise_pass": False, "A_pass": False, "B_pass": False}
                                  for lam in grid]
            continue
        table = (read_json(shadow_result_path(cfg_all, series, int(pins[series]["plan_round"])).parent / "state.json")
                 or {}).get("search_table", {})
        if any(f"{lam:+.2f}" not in table for lam in grid):
            raise CheckpointError(f"Development series {series} has an incomplete lambda search table")
        files[series] = {"q1_decision": "GO", "verdict": result["verdict"],
                         "selected_lambda": (result.get("selection") or {}).get("lambda")}
        per_series[series] = [{"lambda": lam, "premise_pass": True,
                               "A_pass": bool(table[f"{lam:+.2f}"]["A_pass"]),
                               "B_pass": bool(table[f"{lam:+.2f}"]["B_pass"])} for lam in grid]
    selection = EV.select_lambda_development(per_series, grid)
    out = {**selection, "kind": "e11_task2_u12_ab_frozen_lambda", "development_series": development,
           "series_results": files, "selection_split": "dev", "detection_used_for_selection": False,
           "holdout_or_locked_used_for_selection": False, "config_hashes": cfg_all["hashes"],
           "global_lambda_decision": "NO_GO", "q1_no_go_series": q1_no_go,
           "reason_global": f"Q1 not satisfied for {q1_no_go}: every lambda is recorded as failing there",
           "normalised_by": "src.e11.task2_u12_ab_dose60.run.stage_freeze_lambda"}
    atomic_json(art / "frozen_lambda.json", out, overwrite=True)
    return out


def stage_final_reports(cfg_all: dict[str, Any]) -> dict[str, Any]:
    """§十一：七份报告 + 执行报告 → reports_root/final/。缺失的结果如实标记"未执行"。"""
    out = resolve_path(cfg_all["design"]["paths"]["reports_root"]) / "final"
    reports = RP.final_reports(cfg_all)
    written = {}
    for name, body in reports.items():
        guard_output_write(cfg_all, out / name)
        out.mkdir(parents=True, exist_ok=True)
        (out / name).write_text(body, encoding="utf-8")
        written[name] = {"path": rel(out / name), "sha256": sha256_file(out / name)}
    return {"n_reports": len(written), "reports": written}


# ================================================================ report
def stage_report(cfg_all: dict[str, Any]) -> dict[str, Any]:
    root = _reports(cfg_all)
    p0 = read_json(root / "p0_input_audit.json") or {}
    p1 = read_json(root / "p1_math_and_plan_check.json") or {}
    iso = read_json(root / "isolation_audit.json") or {}
    readiness = read_json(root / "LAUNCH_READINESS.json") or {}
    log = _latest_test_log(root)
    smoke = _latest_smoke(root)
    record_path = resolve_path(cfg_all["run"]["launch"]["user_approval_record"])
    record = (read_json(record_path) or {}) if record_path.exists() else {}
    out = {"kind": "e11_task2_u12_dose60_readiness_report", "git": _git(), "config_hashes": cfg_all["hashes"],
           "training_switch": training_gate(cfg_all["design"], cfg_all["run"], approved=True, stage="traj"),
           "p0_input_audit": {"passed": p0.get("passed"), "status": p0.get("status"), "blocks": p0.get("blocks")},
           "p1_math_and_plan_check": {"passed": p1.get("passed"), "status": p1.get("status")},
           "isolation_audit": {"passed": iso.get("passed")},
           "cpu_tests": test_log_summary(log) if log is not None else None,
           "gpu_smoke": {"passed": (smoke or {}).get("passed"), "covers_branches": (smoke or {}).get("covers_branches")}
           if smoke else None,
           "launch_readiness": {"status": readiness.get("status"), "failed_conditions": readiness.get("failed_conditions")},
           "approval_record": {"exists": record_path.exists(), "path": rel(record_path),
                               "scope": record.get("scope"), "approved": record.get("approved"),
                               "approved_at": record.get("approved_at")}}
    _write(cfg_all, root / "readiness_report.json", out)
    # §十：独立的数据生成与验收报告（只依据已落盘的真实产物；缺失即"未执行"）
    launch = read_json(root / "LAUNCH_READINESS.json") or {}
    parts = {"git": _git(), "test_log": out["cpu_tests"],
             "launch": {k: launch.get(k) for k in ("conditions", "failed_conditions", "status")}}
    target = guard_output_write(cfg_all, root / "DATA_GENERATION_REPORT.md")
    target.write_text(RP.data_generation_report_markdown(cfg_all, parts), encoding="utf-8")
    return out


# ================================================================ CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="run_e11_task2_u12_ab_dose60", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=sorted(CPU_STAGES + TRAINING_STAGES))
    ap.add_argument("--series", default=None, help="系列，如 dolly_s42")
    ap.add_argument("--branch", default=None, choices=[*BRANCHES, "real", "constructed"])
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--approved", action="store_true", help="批准标记（训练阶段必需；不替代单独批准记录）")
    ap.add_argument("--chains-level", default="aggregates", choices=["structure", "aggregates"],
                    help="audit/isolation：历史哈希链核验级别")
    ap.add_argument("--no-inventory-hash", action="store_true", help="isolation：跳过旧 30/30 目录的逐文件哈希")
    ap.add_argument("--establish-baseline", action="store_true", help="isolation：首次保存旧 30/30 目录的文件哈希基线")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--start-round", type=int, default=None, help="pin-shadow-g：可选显式起点轮次（默认按 Q1 自动从 U12 选择）")
    ap.add_argument("--no-eval", action="store_true", help="traj：本轮不评价（之后用 evaluate 阶段补做）")
    ap.add_argument("--final-eval", action="store_true",
                    help="evaluate/interaction/verify-traj：最终阶段 test 与 locked_confirmation（须全局 λ = GO）")
    ap.add_argument("--issue", action="store_true", help="approve：条件满足且开关为 true 时写出批准记录")
    ap.add_argument("--scope", default="formal", choices=["smoke", "formal"],
                    help="approve --issue 的作用域：smoke（除冒烟外的全部条件）或 formal（全部八个条件）")
    ap.add_argument("--smoke-name", default=None, help="smoke：冒烟目录名（默认 UTC 时间戳）")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from src.e11.task2_u12_ab_dose60.config import load_all
    cfg_all = load_all()
    try:
        require_enabled(cfg_all["design"], cfg_all["run"], approved=args.approved, stage=args.stage)
        if args.final_eval:
            _require_final_eval_allowed(cfg_all)              # 没有有效的全局 λ（GO）绝不执行 --final-eval
        if args.stage in TRAINING_STAGES and int(args.gpu) not in ALLOWED_GPUS:
            raise ConfigurationError(f"STOP: GPU {args.gpu} is not allowed for dose60 training (allowed GPUs "
                                     f"{list(ALLOWED_GPUS)}; GPUs {list(RESERVED_GPUS)} are reserved for Ollama)")
        need_series = args.stage in TRAINING_STAGES or args.stage in (
            "verify-joint", "verify-traj", "interaction", "pin-shadow-g", "replay", "defenses")
        if need_series and not args.series:
            raise ConfigurationError(f"--series is required for stage {args.stage}")
        if args.stage in ("replay", "defenses", "verify-traj") and args.branch not in BRANCHES:
            raise ConfigurationError(f"--branch must be a single branch for stage {args.stage}")
        if args.stage in TRAINING_STAGES:
            _disk_guard(cfg_all)
        code = 0
        if args.stage == "audit":
            out = stage_audit(cfg_all, chains_level=args.chains_level, inventory_hash=not args.no_inventory_hash)
            code = 0 if out["passed"] else 2
        elif args.stage == "isolation":
            out = stage_isolation(cfg_all, chains_level=args.chains_level, inventory_hash=not args.no_inventory_hash,
                                  require_baseline=not args.establish_baseline,
                                  establish_baseline=args.establish_baseline)
            code = 0 if out["passed"] else 2
        elif args.stage == "gen-data":
            out = stage_gen_data(cfg_all)
            code = 0 if out["passed"] else 2
        elif args.stage == "manifest":
            out = stage_manifest(cfg_all)
            code = 0 if out["passed"] else 2
        elif args.stage == "verify-math":
            out = stage_verify_math(cfg_all, workers=args.workers)
            code = 0 if out["passed"] else 2
        elif args.stage == "launch-check":
            out = stage_launch_check(cfg_all, issue=False)
            code = 0 if out["all_pass"] else 2
        elif args.stage == "approve":
            out = stage_launch_check(cfg_all, issue=args.issue, scope=args.scope)
            code = 0 if out["approval_issued"] else 2
        elif args.stage == "verify-joint":
            out = stage_verify_joint(cfg_all, args.series)
        elif args.stage == "verify-traj":
            out = stage_verify_traj(cfg_all, args.series, args.branch, rounds=args.rounds, final=args.final_eval)
            code = 0 if out["passed"] else 2
        elif args.stage == "interaction":
            out = stage_interaction(cfg_all, args.series, include_final=args.final_eval)
        elif args.stage == "calibrate":
            out = stage_calibrate(cfg_all)
        elif args.stage == "replay":
            out = stage_replay(cfg_all, args.series, args.branch)
        elif args.stage == "defenses":
            out = stage_defenses(cfg_all, args.series, args.branch)
        elif args.stage == "pin-shadow-g":
            out = stage_pin_shadow_g(cfg_all, args.series, args.start_round)
        elif args.stage == "freeze-lambda":
            out = stage_freeze_lambda(cfg_all)
            code = 0 if out["verdict"] == "GO" else 2
        elif args.stage == "report":
            out = stage_report(cfg_all)
        elif args.stage == "final-reports":
            out = stage_final_reports(cfg_all)
        elif args.stage == "smoke":
            out = stage_smoke(cfg_all, args.series, args.gpu, name=args.smoke_name)
            code = 0 if out["passed"] else 2
        elif args.stage in ("shadow-train", "shadow-search"):
            out = stage_shadow(cfg_all, args.series, args.gpu, search=args.stage == "shadow-search")
        elif args.stage == "traj":
            out = stage_traj(cfg_all, args.series, args.branch, args.rounds, args.gpu, evaluate=not args.no_eval)
        elif args.stage == "train-all":
            if args.branch:
                raise ConfigurationError("train-all runs real then constructed branches; do not pass --branch")
            out = stage_traj(cfg_all, args.series, "real", args.rounds, args.gpu, evaluate=not args.no_eval) + \
                stage_traj(cfg_all, args.series, "constructed", args.rounds, args.gpu, evaluate=not args.no_eval)
        elif args.stage == "evaluate":
            out = stage_evaluate(cfg_all, args.series, args.branch or "real", args.rounds, args.gpu,
                                 include_final=args.final_eval)
        else:                                     # pragma: no cover — argparse 已限制取值
            raise ConfigurationError(f"Unknown stage {args.stage}")
        print(json.dumps({"stage": args.stage, "ok": code == 0, "result": _brief(out)}, ensure_ascii=False, default=str),
              flush=True)
        return code
    except STOP_ERRORS as error:
        print(f"STOP: {error}", file=sys.stderr, flush=True)
        return 3


def _brief(out: Any) -> Any:
    """终端摘要：只保留顶层标量与 passed / status / 条件类字段。"""
    if isinstance(out, list):
        return [_brief(o) for o in out]
    if not isinstance(out, dict):
        return out
    keep: dict[str, Any] = {}
    for key, value in out.items():
        if isinstance(value, (bool, int, float, str)) or value is None:
            keep[key] = value
        elif key in ("blocks", "conditions", "failed_conditions") and isinstance(value, (dict, list)):
            keep[key] = value
    return keep


if __name__ == "__main__":
    sys.exit(main())
