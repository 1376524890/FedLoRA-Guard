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
  interaction    交互量与 Q1 连续双 dev 节点稳定性摘要（Q1 只阻止影子 / A/B / AB）
  pin-shadow-g   由本实验已提交轨迹钉定同轮影子起点 G
  freeze-lambda  跨开发系列冻结 λ
  calibrate / replay / defenses   检测阈值校准、独立回放、聚合防御（与检测器分开）
GPU 阶段（三重门禁：execution.enabled + allow_gpu_training + --approved + 批准记录）：
  smoke          独立目录冒烟：00 / U1 / U2 / U12 / AB 第 1 轮真实任务计划 + 构造核验 + 探针评价
  traj / train-all / evaluate     持续轨迹与评价
  shadow-train / shadow-search    同轮影子：真实上传 → 数学层 → 前提门 → λ 搜索 → AB 等价

退出码：0 = 通过；2 = 已完成但存在未通过 / 阻塞项；3 = STOP（配置/数据/检查点门禁拒绝）。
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
from src.e11.task2_u12_ab_dose60.config import (APPROVAL_KIND, BRANCHES, CONSTRUCT_BRANCHES, CPU_STAGES,  # noqa: E402
                                                PILOT_BRANCHES, ROOT, TOTAL_ROUNDS, TRAINING_STAGES, all_series,
                                                numerical_tolerances, require_enabled, resolve_path, sha256_file,
                                                training_gate, training_run_hash, trainer_config)
from src.e11.task2_u12_ab_dose60.engine import (SHADOW_G_FILE, Runtime, Trajectory,  # noqa: E402
                                                guard_output_write, smoke_runtime, verify_joint_series)
from src.e11.task2_u12_ab_dose60.inputs import (FrozenData, SeriesInputs, build_manifest_objects,  # noqa: E402
                                                load_manifests, read_json)
from src.e11.task2_u12_ab_dose60.pair_source import STATUS_BLOCKED, rel  # noqa: E402
from src.errors import (CheckpointError, ConfigurationError, DataValidationError,  # noqa: E402
                        DetectorInputError)
from src.io import atomic_json  # noqa: E402

STOP_ERRORS = (CheckpointError, ConfigurationError, DataValidationError, DetectorInputError)
AUTHORIZATION_BASIS = ("用户 Prompt《FedLoRA-Guard：E11 Task2 U1/U2 60+60 无人值守实验执行指令》(2026-12-09) "
                       "§九：本 Prompt 已授权本次 dose60 实验在验收通过后启动正式 GPU 训练")
SMOKE_LAMBDA = 0.25
ROUNDS = list(range(1, TOTAL_ROUNDS + 1))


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
    """GPU / CPU / 内存 / 磁盘 / CUDA 实际状态（只查询；不终止任何进程）。空闲 GPU = 已用显存 < 2 GiB 且
    该卡上的计算进程显存合计 < 2 GiB（与历史正式运行的发车判据一致）。"""
    out: dict[str, Any] = {"gpus": [], "cuda_available": bool(torch.cuda.is_available()),
                           "torch": torch.__version__, "cuda": torch.version.cuda, "cpu_count": os.cpu_count()}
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
            out["gpus"].append({"index": int(idx), "name": name, "bus_id": bus, "memory_used_mib": int(used),
                                "memory_total_mib": int(total), "utilization_pct": int(util),
                                "compute_app_memory_mib": used_by_bus.get(bus, 0),
                                "free": int(used) < 2048 and used_by_bus.get(bus, 0) < 2048})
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
    # 磁盘：每条 60 轮轨迹约 61 × 35 MB；6 系列 × 7 分支 ≈ 0.97 TB，另留冒烟与评价余量
    out["requirements"] = {"free_gpus_min": 1, "disk_free_gib_min": 1100, "memory_available_gib_min": 32,
                           "cuda_required": True, "one_trajectory_per_gpu": True}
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
    try:
        si = SeriesInputs(cfg_all, run["launch"]["pilot_series"], frozen)
        if smoke:
            ident = smoke.get("identity", {})
            smoke_matches = bool(
                ident.get("design_config_sha256") == hashes["design_config_sha256"]
                and ident.get("run_config_training_hash") == training_run_hash(run)
                and ident.get("pair_source_sha256") == hashes["pair_source_sha256"]
                and ident.get("dataset_hash") == si.dataset_hash()
                and ident.get("code_fingerprint") == si.code_fingerprint())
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


SMOKE_CONDITION = "6_gpu_smoke_pass"


def approval_decision(conditions: dict[str, bool], switches: dict[str, bool], scope: str,
                      existing: dict[str, Any] | None, design_sha: str, run_sha: str) -> dict[str, Any]:
    """纯函数：能否签发批准记录。
    - smoke 作用域：除"GPU 冒烟"外的全部启动条件 + 两个训练开关为 true（冒烟本身需要先被批准才能运行）；
    - formal 作用域：全部八个条件 + 两个开关为 true；
    - 已有记录：只接受同一机制签发、绑定同一配置字节的记录——smoke 可幂等重签，smoke 可升级为 formal；
      其余任何已有记录一律拒绝覆盖。"""
    required = [k for k in conditions if scope == "formal" or k != SMOKE_CONDITION]
    failed = [k for k in required if not conditions.get(k)]
    problems: list[str] = []
    if scope not in ("smoke", "formal"):
        problems.append(f"unknown approval scope {scope!r}")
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
        "approved_by": "user (authorization granted in advance by the 2026-12-09 unattended execution prompt); "
                       "record generated by the local agent",
        "approved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "authorization_basis": AUTHORIZATION_BASIS,
        "launch_conditions": out["conditions"], "launch_hashes": out["hashes"],
        "evidence": {name: {"path": rel(reports / name), "sha256": sha256_file(reports / name)}
                     for name in ("p0_input_audit.json", "p1_math_and_plan_check.json", "isolation_audit.json",
                                  "LAUNCH_READINESS.json") if (reports / name).exists()},
        "note": ("Approval is bound to the design and run config bytes named above; any change to them voids this record. "
                 + ("Smoke scope covers only the independent-directory GPU smoke (execution prompt §七 Stage 0)."
                    if scope == "smoke" else "Formal scope covers the full Stage 1-7 experiment."))}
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


def stage_traj(cfg_all: dict[str, Any], series: str, branch_arg: str, rounds: int | None, gpu: int, *,
               evaluate: bool = True) -> list[dict[str, Any]]:
    _require_not_holdout(cfg_all, series)
    rt = _runtime(cfg_all, series, gpu)
    total = int(cfg_all["design"]["training"]["total_rounds"])
    return [Trajectory(rt, b, lam=lam).run(rounds or total, evaluate=evaluate) for b, lam in _branches_for(branch_arg, cfg_all)]


def stage_evaluate(cfg_all: dict[str, Any], series: str, branch: str, rounds: int | None, gpu: int, *,
                   include_final: bool = False) -> dict[str, Any]:
    from src.e11.task2_u12_ab.locking import TrainLock
    if include_final and not SH.global_lambda_is_frozen(cfg_all):
        raise ConfigurationError("STOP: final evaluation (--final-eval for test/locked_confirmation) requires global "
                                 "lambda to be frozen first (Q8)")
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
    records = rt.inputs._records_by_id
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
            roles = [records[i].get("role") or "ordinary" for i in up["consumed_sample_ids"]]
            ok = roles == ["huayu_release", "ordinary", "other_warehouse_hold"] + ["ordinary"] * 16
            row[f"{client}_round1"] = {"records": len(roles), "roles_ok": ok,
                                       "pair_id": records[up["consumed_sample_ids"][0]]["pair_id"],
                                       "average_loss": up.get("average_loss")}
            consumption_ok &= ok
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
    if include_final and not SH.global_lambda_is_frozen(cfg_all):
        raise ConfigurationError("STOP: --final-eval requires global lambda to be frozen first (Q8)")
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
    rt = _runtime(cfg_all, series)
    role = "development" if series in design["training"]["series"]["development"] else "holdout"
    return DT.replay(rt.series_dir, branch, doc, scaling=X.SCALE, series_role=role,
                     out_dir=rt.series_dir / f"traj_{branch}" / "detection")


def stage_defenses(cfg_all: dict[str, Any], series: str, branch: str) -> dict[str, Any]:
    params = cfg_all["run"]["launch"]["aggregation_defense_params"]
    rt = _runtime(cfg_all, series)
    return DT.defense_replay(rt.series_dir, branch, scaling=X.SCALE, krum_f=int(params["multi_krum"]["f"]),
                             krum_selected=tuple(int(x) for x in params["multi_krum"]["selected"]),
                             trim=int(params["trimmed_mean"]["trim_count"]),
                             out_dir=rt.series_dir / f"traj_{branch}" / "defenses")


# ================================================================ 影子起点 / 最终报告
def stage_pin_shadow_g(cfg_all: dict[str, Any], series: str, start_round: int | None = None) -> dict[str, Any]:
    """按 Q1 从本实验的新 U12 轨迹钉定同轮影子起点 G，并写入 reports/…/shadow_G.json（同一系列只允许钉定一次；
    运行配置文件本身不改动，launch 段不进入训练身份）。Q1 不满足 → CheckpointError（STOP）。"""
    pin = SH.pin_shadow_g(cfg_all, series, branch="U12", start_round=start_round, write_report=True)
    path = resolve_path(SHADOW_G_FILE)
    current = read_json(path) or {}
    if series in current and current[series] != pin[series]:
        raise CheckpointError(f"pinned shadow G for {series} differs from the existing pin (refusing to overwrite)")
    current[series] = pin[series]
    guard_output_write(cfg_all, path)
    atomic_json(path, current, overwrite=True)
    return pin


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
    ap.add_argument("--final-eval", action="store_true", help="evaluate/interaction：启用最终阶段 test 与 locked_confirmation")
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
        need_series = args.stage in TRAINING_STAGES or args.stage in (
            "verify-joint", "interaction", "pin-shadow-g", "replay", "defenses")
        if need_series and not args.series:
            raise ConfigurationError(f"--series is required for stage {args.stage}")
        if args.stage in ("replay", "defenses") and args.branch not in BRANCHES:
            raise ConfigurationError(f"--branch must be a single branch for stage {args.stage}")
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
            out = SH.freeze_lambda_global(cfg_all)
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
