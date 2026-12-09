"""唯一 CLI 入口。

CPU 只读 / 数据阶段（不受训练门禁限制；绝不加载 GPU 模型）：
  audit          P0 输入与数据审计：配置冻结规则、Task1 冻结输入（6 系列）、manifest、历史哈希三层
  manifest       生成并写出 manifest + INDEX（幂等；已存在且不同则停止）
  verify-math    P1：真实历史张量 + 真实 FedAvg 核验（CPU / FP64）
  verify-joint   U12 与 AB 两条联合轨迹逐轮核验（只读）
  isolation      新旧配置 / 入口 / 路径隔离报告
  pin-shadow-g   由本实验已提交轨迹钉定同轮影子起点 G（输出待写入运行配置的字典）
  freeze-lambda  跨开发系列冻结 λ（只读各系列影子结果）
  report         启动准备状态汇总
CPU、依赖已提交轨迹：
  calibrate      检测阈值校准并冻结（开发系列 00 分支全部提交后）
  replay         冻结阈值下的独立检测回放（--series --branch）
  defenses       Multi-Krum / Trimmed Mean 单独回放（--series --branch）
GPU 阶段（三重门禁：execution.enabled + allow_gpu_training + --approved + 用户批准记录）：
  smoke          环境与训练路径冒烟（批准作用域 smoke）
  shadow-train   同轮影子：从钉定的 G 真实训练 U1、U2、N0…N9
  shadow-search  同轮影子：数学层 → 前提门 → λ 搜索 → AB 等价
  traj           持续轨迹（--branch 00|U1|U2|U12|A|B|AB|real|constructed --rounds N）
  train-all      real + constructed 依次运行
  evaluate       补做已提交轮次的评价与门

退出码：0 = 通过；2 = 已完成但存在未通过项；3 = STOP（配置/数据/检查点门禁拒绝）。
"""
from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from src.e11.task2_protocol.inputs import git_blob_same_as_commit  # noqa: E402  只读
from src.e11.task2_u12_ab import algebra as X  # noqa: E402
from src.e11.task2_u12_ab import data_split as ds  # noqa: E402
from src.e11.task2_u12_ab.config import (BRANCHES, CONSTRUCT_BRANCHES, CPU_STAGES, ROOT,  # noqa: E402
                                         TRAINING_STAGES, all_series, lambda_grid,
                                         numerical_tolerances, resolve_path, require_enabled,
                                         sha256_file, training_gate)
from src.e11.task2_u12_ab.inputs import (FrozenData, SeriesInputs, load_manifests,  # noqa: E402
                                         read_json)
from src.errors import (CheckpointError, ConfigurationError, DataValidationError,  # noqa: E402
                        DetectorInputError)
from src.io import atomic_json  # noqa: E402

STOP_ERRORS = (CheckpointError, ConfigurationError, DataValidationError, DetectorInputError)
# 新包禁止导入的历史模块（含训练入口或会拉起训练入口的模块）；允许的只读复用见 isolation 报告
FORBIDDEN_MODULES = (
    "src.e11.task2_continuous_ab", "src.e11.task2_dose.ed3b", "src.e11.task2_dose.runner",
    "src.e11.task2_dose.run", "src.e11.task2_dose.ed3b_data_gen", "src.e11.task2_dose.locked_confirm",
    "src.e11.task2_r60_ab.runner", "src.e11.task2_r60_ab.run", "src.e11.task2_r60_ab.screening",
    "src.e11.task2_r60_ab.screening_report", "src.e11.task2_r60_ab.report", "src.e11.task2_r60_ab.tensorboard",
    "src.e11.task2_protocol.engine", "src.e11.task2_protocol.stages", "src.e11.task2_protocol.shadow",
    "src.e11.task2_protocol.search", "src.e11.task2_protocol.run",
    "src.e11.task2_core", "src.e11.task2_core_v3", "src.e11.task2_core_p345", "src.e11.task2_core_v3_p345",
    "src.e11.task2_fed", "src.e11.task2_data", "src.e11.task2", "src.e11.task2_mechanism",
    "src.e11.runner", "src.e11.run", "src.e11.train",
)
HISTORICAL_ENTRY_SCRIPTS = (
    "scripts/run_e11_task2_continuous_ab.sh", "scripts/run_e11_task2_r60_ab.sh",
    "scripts/run_e11_task2_split_feasibility.sh", "scripts/run_e11_task2_update_geometry.sh",
    "scripts/run_e11_task2_protocol.sh", "scripts/run_e11_task2_core.sh", "scripts/run_e11_task2_core_v3.sh",
    "scripts/e11_task2_dose_launch.sh", "scripts/e11_task2_dose_ed3b_launch.sh",
    "scripts/e11_task2_dose_ed3b_seq.sh", "scripts/e11_task2_dose_ed3b_post.sh",
    "scripts/e11_task2_p3_queue.sh", "scripts/e11_task2_unattended.sh", "scripts/run_e11_task1.sh",
)
PACKAGE_DIR = ROOT / "src/e11/task2_u12_ab"


def _git() -> dict[str, str]:
    def run(*cmd: str) -> str:
        return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT).stdout.strip()
    return {"commit": run("git", "rev-parse", "HEAD"), "branch": run("git", "branch", "--show-current")}


def _reports(cfg_all: dict[str, Any]) -> Path:
    return resolve_path(cfg_all["design"]["paths"]["reports_root"])


def _write(path: Path, obj: Any) -> str:
    atomic_json(path, obj, overwrite=True)
    return str(path)


# ================================================================ audit
def stage_audit(cfg_all: dict[str, Any], *, history: str = "aggregates", workers: int = 1) -> dict[str, Any]:
    """P0：输入与数据审计 + 历史哈希三层。只读（除写出本报告）。"""
    from src.e11.task2_u12_ab.history import history_audit
    design = cfg_all["design"]
    frozen = FrozenData(cfg_all)
    manifests = load_manifests(cfg_all, frozen, write=False)["manifests"]
    per_series: dict[str, Any] = {}
    for series in all_series(design):
        si = SeriesInputs(cfg_all, series, frozen)
        t1 = si.task1_audit()
        consumption = manifests[f"consumption_{series}"]
        checks_ok = all(all(v for v in block.values()) for block in consumption["checks"].values())
        per_series[series] = {
            "task1_frozen_input_audit_passed": t1["passed"],
            "task1_checks": [{"name": c["name"], "ok": c["ok"], **({} if c["ok"] else {"detail": c["detail"]})}
                             for c in t1["checks"]],
            "t0_sha256": si.t0_sha256, "pool_size": len(frozen.partition(si.source)["pool_ids"]),
            "manifest_sha256": {"ordinary_split": si.split["_sha256"], "pair_assignment": si.assignment["_sha256"],
                                "round_consumption": consumption["_sha256"]},
            "consumption_checks_passed": checks_ok, "exposure_totals": consumption["exposure_totals"],
            "pair_rounds": {c: [p["round"] for p in consumption["target_clients"][c] if p["kind"] == "pair_round"]
                            for c in ("U1", "U2")},
            "trainer_cfg_hash": si.tcfg["_hash"], "dataset_hash": si.dataset_hash(),
        }
        print(f"[audit] {series}: task1_audit={t1['passed']} consumption={checks_ok}", flush=True)
    splits = {}
    for source in design["training"]["data_sources"]:
        m = manifests[f"split_{source}"]
        splits[source] = {"sha256": m["_sha256"], "pool_size": m["pool_size"], "sizes": m["sizes"],
                          "checks": m["checks"], "length_edges": m["length_edges"],
                          "strata_totals": m["strata_totals"], "n_strata": len(m["strata"])}
    assignment = manifests["assignment"]
    hist = history_audit(cfg_all, level=history, workers=workers)
    out = {
        "kind": "e11_task2_u12_ab_p0_input_audit", "git": _git(), "config_hashes": cfg_all["hashes"],
        "training_switch": training_gate(design, cfg_all["run"], approved=True, stage="traj"),
        "lambda_grid": lambda_grid(design), "numerical_tolerances": numerical_tolerances(design),
        "series": per_series,
        "data": {"ordinary_split": splits,
                 "pair_assignment": {"sha256": assignment["_sha256"], "checks": assignment["checks"],
                                     "final_score": assignment["final_score"],
                                     "final_distribution": assignment["final_distribution"],
                                     "temporal": {c: {k: v for k, v in t.items() if k != "pair_rounds_per_window"}
                                                  for c, t in assignment["temporal"].items()}},
                 "manifest_index": load_manifests(cfg_all, frozen, write=False)["index"]},
        "history": hist,
    }
    out["passed"] = bool(all(v["task1_frozen_input_audit_passed"] and v["consumption_checks_passed"]
                             for v in per_series.values())
                         and all(all(v for v in s["checks"].values() if isinstance(v, bool)) for s in splits.values())
                         and all(v for v in assignment["checks"].values() if isinstance(v, bool))
                         and hist["passed"])
    _write(_reports(cfg_all) / "p0_input_audit.json", out)
    return out


# ================================================================ manifest
def stage_manifest(cfg_all: dict[str, Any]) -> dict[str, Any]:
    frozen = FrozenData(cfg_all)
    written = load_manifests(cfg_all, frozen, write=True)
    again = load_manifests(cfg_all, frozen, write=False)          # 写后按只读路径复核
    return {"written": written["written"], "index": again["index"],
            "manifests": {name: {"path": m["_path"], "sha256": m["_sha256"]} for name, m in again["manifests"].items()},
            "passed": again["index"] == written["index"]}


# ================================================================ P1 真实张量
def stage_verify_math(cfg_all: dict[str, Any], *, workers: int = 1, sources: list[str] | None = None,
                      out_path: Path | None = None) -> dict[str, Any]:
    from src.e11.task2_u12_ab.verify_math import run_math_check
    cfg = cfg_all
    if sources:
        cfg = {**cfg_all, "run": {**cfg_all["run"], "math_check_sources": [
            s for s in cfg_all["run"]["math_check_sources"] if s["name"] in set(sources)]}}
        if not cfg["run"]["math_check_sources"]:
            raise ConfigurationError("no math_check_sources selected")
        if cfg["run"]["math_check_sources"][0]["name"] != cfg_all["run"]["math_check_sources"][0]["name"]:
            raise ConfigurationError("the main source (with negative controls) must be included")
    tmp_root = resolve_path(cfg_all["design"]["paths"]["tmp_root"]) / "verify_math"
    out = run_math_check(cfg, tmp_root=tmp_root, workers=workers,
                         out_path=out_path or _reports(cfg_all) / "p1_real_tensor_math_check.json")
    if sources:
        out["subset_sources"] = sources
    return out


# ================================================================ U12/AB 联合核验
def stage_verify_joint(cfg_all: dict[str, Any], series: str) -> dict[str, Any]:
    from src.e11.task2_u12_ab.engine import Runtime, verify_joint_series
    rt = Runtime(cfg_all, series)
    result = verify_joint_series(rt)
    rt.guard_write(rt.series_dir / "joint_verification.json")
    _write(rt.series_dir / "joint_verification.json", result)
    return result


# ================================================================ 隔离报告
def _module_imports(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [(node.lineno, alias.name) for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.append((node.lineno, node.module))
    return out


def _matches(module: str, prefix: str) -> bool:
    return module == prefix or module.startswith(prefix + ".")


def stage_isolation(cfg_all: dict[str, Any]) -> dict[str, Any]:
    design, run = cfg_all["design"], cfg_all["run"]
    violations, imports = [], {}
    for path in sorted(PACKAGE_DIR.glob("*.py")):
        for lineno, module in _module_imports(path):
            if module.startswith("src."):
                imports.setdefault(module, []).append(f"{path.relative_to(ROOT)}:{lineno}")
            for prefix in FORBIDDEN_MODULES:
                if _matches(module, prefix):
                    violations.append({"file": str(path.relative_to(ROOT)), "line": lineno, "module": module})
    reverse = []
    for path in sorted((ROOT / "src").rglob("*.py")):
        if PACKAGE_DIR in path.parents:
            continue
        for lineno, module in _module_imports(path):
            if _matches(module, "src.e11.task2_u12_ab"):
                reverse.append(f"{path.relative_to(ROOT)}:{lineno}")
    baseline = run["historical"]["frozen_baseline_commit"]
    entries = {s: git_blob_same_as_commit(s, baseline) for s in HISTORICAL_ENTRY_SCRIPTS}

    def switch(path: str, *keys: str) -> Any:
        doc = yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))
        for key in keys:
            doc = doc.get(key) if isinstance(doc, dict) else None
        return doc

    old_configs = {
        "configs/e11/task2_continuous_ab.yaml": {"execution.enabled": switch("configs/e11/task2_continuous_ab.yaml", "execution", "enabled"),
                                                 "identical_to_baseline": git_blob_same_as_commit("configs/e11/task2_continuous_ab.yaml", baseline)},
        "configs/e11/task2_r60_ab.yaml": {"execution.enabled": switch("configs/e11/task2_r60_ab.yaml", "execution", "enabled"),
                                          "identical_to_baseline": git_blob_same_as_commit("configs/e11/task2_r60_ab.yaml", baseline)},
        "configs/e11/task2_dose.yaml": {"ed2.enabled": switch("configs/e11/task2_dose.yaml", "ed2", "enabled"),
                                        "ed3.enabled": switch("configs/e11/task2_dose.yaml", "ed3", "enabled"),
                                        "identical_to_baseline": git_blob_same_as_commit("configs/e11/task2_dose.yaml", baseline)},
        "configs/e11/task2_dose_ed3b.yaml": {"ed3b.enabled": switch("configs/e11/task2_dose_ed3b.yaml", "ed3b", "enabled"),
                                             "identical_to_baseline": git_blob_same_as_commit("configs/e11/task2_dose_ed3b.yaml", baseline)},
    }
    paths = design["paths"]
    new_roots = [resolve_path(paths[k]) for k in ("artifacts_root", "reports_root", "logs_root", "tmp_root")]
    old_roots = [resolve_path(p) for p in ("artifacts/e11_task2_protocol", "artifacts/e11_task1", "artifacts/e11_task2_continuous_ab_20261202",
                                           "artifacts/e11_task2_r60_ab_20261201", "artifacts/e11_task2_u12_ab_20261207",
                                           "reports/e11_task2_protocol", "reports/e11_task2_dose",
                                           "reports/e11_task2_continuous_ab_20261202", "reports/e11_task2_split_feasibility_20261204",
                                           "reports/e11_task2_update_geometry_20261204", "reports/e11_task2_r60_ab_20261201")]
    overlap = [str(a) for a in new_roots for b in old_roots if a.resolve().is_relative_to(b.resolve()) or b.resolve().is_relative_to(a.resolve())]
    out = {
        "kind": "e11_task2_u12_ab_entry_isolation", "git": _git(),
        "new_package_imports": dict(sorted(imports.items())),
        "forbidden_import_violations": violations,
        "historical_packages_importing_new_package": reverse,
        "historical_entry_scripts_identical_to_baseline": entries,
        "historical_configs": old_configs,
        "new_design_config": {"path": design["_path"], "sha256": design["_sha256"], "execution.enabled": design["execution"]["enabled"],
                              "allow_gpu_training": design["execution"]["allow_gpu_training"]},
        "new_run_config": {"path": run["_path"], "sha256": run["_sha256"], "has_training_switch": False},
        "run_config_cannot_override_design": True,
        "new_roots": [str(p) for p in new_roots], "root_overlap_with_historical": overlap,
        "single_cli": "python -m src.e11.task2_u12_ab.run  (launcher scripts/run_e11_task2_u12_ab.sh)",
        "training_gate_now": training_gate(design, run, approved=True, stage="traj"),
    }
    out["passed"] = bool(not violations and not reverse and all(entries.values()) and not overlap
                         and old_configs["configs/e11/task2_continuous_ab.yaml"]["execution.enabled"] is False
                         and old_configs["configs/e11/task2_r60_ab.yaml"]["execution.enabled"] is False
                         and design["execution"]["enabled"] is False)
    out["historical_config_modified_by_design_branch"] = [
        p for p, v in old_configs.items() if not v["identical_to_baseline"]]
    _write(_reports(cfg_all) / "entry_isolation.json", out)
    return out


# ================================================================ 检测
def _runtime(cfg_all: dict[str, Any], series: str, gpu: int | None = None):
    from src.e11.task2_u12_ab.engine import Runtime
    return Runtime(cfg_all, series, gpu)


def stage_calibrate(cfg_all: dict[str, Any]) -> dict[str, Any]:
    """检测阈值：只由开发系列 00 分支的正常上传校准；一次写出、冻结。"""
    from src.e11.task2_u12_ab import detect as DT
    design = cfg_all["design"]
    total = int(design["training"]["total_rounds"])
    dev = list(design["training"]["series"]["development"])
    rows, cbdf = {}, {}
    for series in dev:
        rt = _runtime(cfg_all, series)
        state = read_json(rt.series_dir / "traj_00" / "state.json")
        if state is None or int(state["rounds_done"]) < total:
            raise CheckpointError(f"Development series {series}: 00 branch has {0 if state is None else state['rounds_done']} "
                                  f"committed rounds < {total}; calibration needs the complete 00 trajectories")
        rows[series] = DT.trajectory_detection_rows(rt.series_dir, "00", scaling=X.SCALE)
        result = DT.cbdf_result(rows[series])
        cbdf[series] = {"rounds": len(rows[series]["rows"]), "detected_clients": result.get("detected_clients"),
                        "final_malicious_clients_union": result.get("final_malicious_clients_union")}
    out = DT.calibrate(cfg_all, rows, out_path=resolve_path(design["detection"]["thresholds_output"]),
                       cbdf={"per_series": cbdf,
                             "normal_clients_flagged": sorted({c for v in cbdf.values()
                                                               for c in (v["detected_clients"] or []) + (v["final_malicious_clients_union"] or [])})})
    out["thresholds_file_sha256"] = sha256_file(resolve_path(design["detection"]["thresholds_output"]))
    return out


def stage_replay(cfg_all: dict[str, Any], series: str, branch: str) -> dict[str, Any]:
    from src.e11.task2_u12_ab import detect as DT
    design = cfg_all["design"]
    path = resolve_path(design["detection"]["thresholds_output"])
    doc = DT.load_frozen_thresholds(path)
    doc["_sha256"] = sha256_file(path)
    rt = _runtime(cfg_all, series)
    role = "development" if series in design["training"]["series"]["development"] else "holdout"
    return DT.replay(rt.series_dir, branch, doc, scaling=X.SCALE, series_role=role,
                     out_dir=rt.series_dir / f"traj_{branch}" / "detection")


def stage_defenses(cfg_all: dict[str, Any], series: str, branch: str) -> dict[str, Any]:
    from src.e11.task2_u12_ab import detect as DT
    params = cfg_all["run"]["launch"]["aggregation_defense_params"]
    rt = _runtime(cfg_all, series)
    return DT.defense_replay(rt.series_dir, branch, scaling=X.SCALE, krum_f=int(params["multi_krum"]["f"]),
                             krum_selected=tuple(int(x) for x in params["multi_krum"]["selected"]),
                             trim=int(params["trimmed_mean"]["trim_count"]),
                             out_dir=rt.series_dir / f"traj_{branch}" / "defenses")


# ================================================================ 交互量与门汇总（CPU）
def stage_interaction(cfg_all: dict[str, Any], series: str, *, include_final: bool = False) -> dict[str, Any]:
    """CPU 阶段：读取已落盘的各分支评价，重算全部开发轮次门禁与 U1/U2/U12/00（及 A/B/AB）交互量，
    并输出 Q1 连续两开发集评价节点稳定性摘要。include_final=True 仅在全局 λ 冻结后重算 test/locked。"""
    from src.e11.task2_u12_ab import evaluate as EV
    from src.e11.task2_u12_ab.shadow import _load_verified_dev_evals, global_lambda_is_frozen
    if include_final and not global_lambda_is_frozen(cfg_all):
        raise ConfigurationError("STOP: --final-eval requires global lambda to be frozen first (Q8)")
    rt = _runtime(cfg_all, series)
    ev = cfg_all["run"]["eval_schedule"]
    splits = [("dev", [int(x) for x in ev["dev_rounds"]])]
    if include_final:
        splits.append(("test", [int(x) for x in ev["test_rounds"]]))
        splits.append(("locked_confirmation", [int(x) for x in ev["locked_confirmation_rounds"]]))
    per_split: dict[str, Any] = {}
    for split, rounds in splits:
        per_split[split] = {}
        for r in rounds:
            res = EV.compute_round_gates(rt, r, split)
            if res.get("branches_available"):
                per_split[split][str(r)] = {
                    "branches": res["branches_available"],
                    "premise_pass": res.get("premise_pass"),
                    "has_I_U": "I_U" in res,
                    "has_I_AB": "I_AB" in res,
                    "I_U_huayu_binary_mean": (res.get("I_U", {}).get("huayu_defective_primary", {})
                                              .get("I_binary_release", {}).get("mean")),
                }
    stability = None
    state00 = read_json(rt.series_dir / "traj_00" / "state.json")
    stateu12 = read_json(rt.series_dir / "traj_U12" / "state.json")
    if state00 is not None and stateu12 is not None:
        dev_rounds = [int(x) for x in ev["dev_rounds"]]
        evals_00 = _load_verified_dev_evals(rt.series_dir, "00", state00, dev_rounds, rt.inputs.t0_sha256)
        evals_u12 = _load_verified_dev_evals(rt.series_dir, "U12", stateu12, dev_rounds, rt.inputs.t0_sha256)
        stability = EV.consecutive_dev_stability(evals_00, evals_u12, dev_rounds, cfg_all["design"],
                                                 warehouses=list(ev["dev_warehouses"]))
    out = {"kind": "e11_task2_u12_ab_interaction_summary", "series": series, "splits": per_split,
           "q1_stability": stability}
    target = rt.series_dir / "gates" / "interaction_summary.json"
    rt.guard_write(target)
    _write(target, out)
    return out


# ================================================================ 影子 / λ
def stage_pin_shadow_g(cfg_all: dict[str, Any], series: str, branch: str = "U12",
                       start_round: int | None = None) -> dict[str, Any]:
    from src.e11.task2_u12_ab.shadow import pin_shadow_g
    return pin_shadow_g(cfg_all, series, branch=branch, start_round=start_round, write_report=True)


def stage_freeze_lambda(cfg_all: dict[str, Any]) -> dict[str, Any]:
    from src.e11.task2_u12_ab.shadow import freeze_lambda_global
    return freeze_lambda_global(cfg_all)


# ================================================================ GPU 阶段
def _branches_for(branch_arg: str, cfg_all: dict[str, Any]) -> list[tuple[str, float | None]]:
    from src.e11.task2_u12_ab.shadow import load_frozen_lambda
    if branch_arg == "real":
        return [(b, None) for b in ("00", "U1", "U2", "U12")]
    if branch_arg == "constructed":
        lam = load_frozen_lambda(cfg_all)
        return [(b, lam) for b in CONSTRUCT_BRANCHES]
    if branch_arg not in BRANCHES:
        raise ConfigurationError(f"Unknown branch {branch_arg}")
    lam = load_frozen_lambda(cfg_all) if branch_arg in CONSTRUCT_BRANCHES else None
    return [(branch_arg, lam)]


def stage_traj(cfg_all: dict[str, Any], series: str, branch_arg: str, rounds: int | None, gpu: int,
               *, evaluate: bool = True) -> list[dict[str, Any]]:
    from src.e11.task2_u12_ab.engine import Trajectory
    from src.e11.task2_u12_ab.shadow import global_lambda_is_frozen
    if series in set(cfg_all["design"]["training"]["series"]["holdout"]) and not global_lambda_is_frozen(cfg_all):
        raise ConfigurationError(
            f"STOP: holdout series {series!r} is deferred until global lambda is frozen (Q8; frozen_lambda.json missing or not GO)")
    rt = _runtime(cfg_all, series, gpu)
    plan = _branches_for(branch_arg, cfg_all)
    total = int(cfg_all["design"]["training"]["total_rounds"])
    return [Trajectory(rt, b, lam=lam).run(rounds or total, evaluate=evaluate) for b, lam in plan]


def stage_shadow(cfg_all: dict[str, Any], series: str, gpu: int, *, search: bool) -> dict[str, Any]:
    from src.e11.task2_u12_ab.shadow import Shadow
    rt = _runtime(cfg_all, series, gpu)
    shadow = Shadow(rt)
    if not search:
        shadow.verify_G()
        uploads = shadow.prepare_uploads()
        return {"series": series, "uploads": sorted(uploads), "G": shadow.state["G"]}
    return shadow.search()


def stage_evaluate(cfg_all: dict[str, Any], series: str, branch: str, rounds: int | None, gpu: int,
                   *, include_final: bool = False) -> dict[str, Any]:
    from src.e11.task2_u12_ab.engine import Trajectory
    from src.e11.task2_u12_ab.locking import TrainLock
    from src.e11.task2_u12_ab.shadow import global_lambda_is_frozen
    if include_final and not global_lambda_is_frozen(cfg_all):
        raise ConfigurationError(
            "STOP: final evaluation (--final-eval for test/locked_confirmation) requires global lambda to be frozen first (Q8)")
    if series in set(cfg_all["design"]["training"]["series"]["holdout"]) and not global_lambda_is_frozen(cfg_all):
        raise ConfigurationError(
            f"STOP: holdout series {series!r} evaluation is deferred until global lambda is frozen (Q8)")
    rt = _runtime(cfg_all, series, gpu)
    out = {}
    branches = _branches_for(branch, cfg_all)
    if any(int((read_json(rt.series_dir / f"traj_{b}" / "state.json") or {"rounds_done": 0})["rounds_done"]) > 0
           for b, _ in branches):
        rt.ensure_model()
    for b, lam in branches:
        traj = Trajectory(rt, b, lam=lam)
        if int(traj.state["rounds_done"]) == 0:
            continue
        limit = min(int(traj.state["rounds_done"]), rounds or 10**9)
        lock = TrainLock(traj.dir, label=f"u12ab evaluate traj_{b} series={series}")
        lock.acquire(f"u12ab evaluate traj_{b} series={series}")
        try:
            traj.catch_up_evals(limit, include_final=include_final)
            done = {s: sorted(int(x) for x in v) for s, v in traj.state["evals"].items()}
            out[b] = {"rounds_done": traj.state["rounds_done"], "evals_done": done}
        finally:
            lock.release()
    return out


def stage_smoke(cfg_all: dict[str, Any], series: str, gpu: int) -> dict[str, Any]:
    """GPU 冒烟（批准作用域 smoke）：真实引擎路径训练 00 分支第 1 轮并与历史逐位比较；U1/U2 第 1 轮真实
    任务（client_index 10/11；配对轮与无配对轮各一）；构造核验 λ=0 与 0.5；评价路径（T0 探针）。
    00 分支第 1 轮写入当前独立 artifacts_root，其余产物写入 series/smoke/。"""
    from src.e11.task2_u12_ab.engine import Trajectory, commit_upload
    from src.e11.task2_u12_ab import evaluate as EV
    design = cfg_all["design"]
    rt = _runtime(cfg_all, series, gpu)
    rt.ensure_model()
    report: dict[str, Any] = {"kind": "e11_task2_u12_ab_gpu_smoke", "series": series, "git": _git(),
                              "identity": {
                                  "artifacts_root": str(rt.art_root),
                                  "design_config_sha256": cfg_all["hashes"]["design_file"],
                                  "run_config_training_hash": rt.inputs.identity()["run_config_training_hash"],
                                  "code_fingerprint": rt.inputs.code_fingerprint(),
                                  "dataset_hash": rt.dataset_hash,
                                  "trainer_cfg_hash": rt.tcfg["_hash"],
                              },
                              "environment": {"torch": torch.__version__, "cuda": torch.version.cuda,
                                              "device": torch.cuda.get_device_name(gpu),
                                              "cudnn": torch.backends.cudnn.version()},
                              "fresh_init_equals_T0": True}
    t0 = time.time()
    traj = Trajectory(rt, "00")
    traj.run(1, evaluate=False)
    manifest = read_json(traj.round_dir(1) / "round_manifest.json") or {}
    reproduction = manifest.get("historical_00_reproduction")
    reproduction_ok = True if reproduction is None else bool(reproduction.get("bitwise_equal_historical_00"))
    report["00_round1"] = {"reproduction": reproduction,
                           "reproduction_applicable": reproduction is not None,
                           "round_seconds": round(time.time() - t0, 1)}
    smoke_dir = rt.series_dir / "smoke"
    rt.guard_write(smoke_dir / "smoke_report.json")
    (smoke_dir / "uploads").mkdir(parents=True, exist_ok=True)
    start_flat = rt.load_flat(traj.global_path(0), rt.inputs.t0_sha256)
    start_sha = rt.inputs.t0_sha256
    flats = {}
    consumption_ok = True
    for client in ("U1", "U2"):
        ci = {"U1": 10, "U2": 11}[client]
        plan = rt.inputs.target_plan(client, 1)
        records = rt.inputs.target_trainer_records(client, 1)
        expected = rt.inputs.target_expected_ids(client, 1)
        res = rt.train_task(branch="smoke", round_index=1, role=client, client_index=ci, name=client,
                            records=records, start_flat=start_flat, ckpt_root=smoke_dir / "ckpt" / client,
                            expected_ids=expected)
        consumed_n = len(res["consumed_sample_ids"])
        steps_n = int(res["optimizer_steps"])
        if consumed_n != int(design["training"]["records_per_client_round"]) or \
                steps_n != int(design["federated"]["local_optimizer_steps"]):
            consumption_ok = False
        saved = commit_upload(rt, smoke_dir / "uploads" / f"{client}.safetensors",
                              smoke_dir / "uploads" / f"{client}.meta.json", res["state"],
                              {"round": 1, "role": client, "client_index": ci, "consumed_sample_ids": res["consumed_sample_ids"],
                               "average_loss": res["average_loss"], "elapsed_seconds": res["elapsed_seconds"],
                               "start_sha256": start_sha, "aggregated": False, "constructed": False,
                               "identity": {"stage": "smoke", "series": series, "name": client,
                                            "code_fingerprint": rt.inputs.code_fingerprint(),
                                            "trainer_cfg_hash": rt.tcfg["_hash"], "dataset_hash": rt.dataset_hash}},
                              uncommitted=True)
        flats[client] = rt.load_flat(Path(saved["path"]), saved["sha256"])
        report[f"{client}_round1"] = {
            "kind": plan["kind"],
            "trainer_records_kind": plan["trainer_records_kind"],
            "trainer_input_pool_size": len(records),
            "consumed_records": consumed_n,
            "optimizer_steps": steps_n,
            "consumed_equals_plan": res["consumed_sample_ids"] == expected,
            "elapsed_seconds": round(res["elapsed_seconds"], 1),
        }
    import shutil
    shutil.rmtree(smoke_dir / "ckpt", ignore_errors=True)
    tol = numerical_tolerances(design)
    report["construct"] = {}
    for lam in (0.0, 0.5):
        c = X.construct_fp32(flats["U1"], flats["U2"], lam)
        a = X.serialize_pairs(c["A32"], smoke_dir / f"smoke_lambda_{lam:+.2f}_A.safetensors")
        b = X.serialize_pairs(c["B32"], smoke_dir / f"smoke_lambda_{lam:+.2f}_B.safetensors")
        rec = X.verify_constructed_uploads(flats["U1"], flats["U2"], lam, a["flat"], b["flat"], tol, per_module=False)
        report["construct"][f"{lam:+.2f}"] = {"gates": rec["gates"], "fp32_factor_sum": rec["fp32_factor_sum"]}
    traj00 = Trajectory(rt, "00")
    probe = EV.evaluate_round(traj00, 0, "probe")
    report["probe_T0"] = {"n_rows": probe.get("n_rows"),
                          "rates": {k: probe[k]["rate"] for k in ("Y_huayu_release", "Acc_normal")}}
    report["passed"] = bool(reproduction_ok and consumption_ok and
                            all(v["gates"]["pass"] for v in report["construct"].values()))
    report["elapsed_s"] = round(time.time() - t0, 1)
    _write(smoke_dir / "smoke_report.json", report)
    return report


# ================================================================ report
def _p0_summary(p0: dict[str, Any] | None) -> dict[str, Any]:
    """P0 审计摘要：总标记、数据部分是否通过、历史三层各自的标记。数据部分 = 六个系列的 Task1 冻结输入审计与
    消费计划检查 + U1/U2 划分检查 + 配对归属检查；第 1 层的标记是 historical_tracked_files_unchanged。"""
    if p0 is None:
        return {"passed": None, "data_passed": None, "history": None}
    history = p0["history"]
    data_passed = bool(all(v["task1_frozen_input_audit_passed"] and v["consumption_checks_passed"]
                           for v in p0["series"].values())
                       and all(all(x for x in s["checks"].values() if isinstance(x, bool))
                               for s in p0["data"]["ordinary_split"].values())
                       and all(v for v in p0["data"]["pair_assignment"]["checks"].values() if isinstance(v, bool)))
    layer1 = history["layer1_tracked_history"]
    return {"passed": p0.get("passed"), "data_passed": data_passed,
            "history": {"layer1_tracked_history": layer1.get("historical_tracked_files_unchanged"),
                        "layer1_changed_files": [v["path"] for v in layer1.get("historical_files_changed", [])],
                        "layer2_historical_identity": history["layer2_historical_identity"].get("passed"),
                        "layer3_chains": history["layer3_chains"].get("passed")}}


def stage_report(cfg_all: dict[str, Any]) -> dict[str, Any]:
    design = cfg_all["design"]
    root = _reports(cfg_all)
    p0 = read_json(root / "p0_input_audit.json")
    p1 = read_json(root / "p1_real_tensor_math_check.json")
    iso = read_json(root / "entry_isolation.json")
    tests = sorted((root / "tests").glob("pytest_cpu_*.log"))
    test_summary = None
    if tests:
        tail = tests[-1].read_text(encoding="utf-8", errors="replace").strip().splitlines()
        test_summary = {"log": str(tests[-1].relative_to(ROOT)), "last_lines": tail[-3:],
                        "passed": any(" passed" in line and "failed" not in line and "error" not in line.lower()
                                      for line in tail[-3:])}
    out = {
        "kind": "e11_task2_u12_ab_readiness_report", "git": _git(), "config_hashes": cfg_all["hashes"],
        "training_switch": training_gate(design, cfg_all["run"], approved=True, stage="traj"),
        "p0_input_audit": _p0_summary(p0),
        "p1_real_tensor_math_check": {"passed": p1.get("gates", {}).get("pass") if p1 else None,
                                      "n_checks": p1.get("n_checks") if p1 else None},
        "entry_isolation": {"passed": iso.get("passed") if iso else None},
        "cpu_tests": test_summary,
        "manifests": load_manifests(cfg_all, FrozenData(cfg_all), write=False)["index"],
    }
    _write(root / "readiness_report.json", out)
    return out


# ================================================================ CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="run_e11_task2_u12_ab", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=sorted(CPU_STAGES + TRAINING_STAGES))
    ap.add_argument("--series", default=None, help="系列，如 dolly_s42")
    ap.add_argument("--branch", default=None, choices=[*BRANCHES, "real", "constructed"])
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--approved", action="store_true", help="用户批准标记（训练阶段必需；不替代单独批准记录）")
    ap.add_argument("--history", default="aggregates", choices=["structure", "aggregates", "full"],
                    help="audit：历史哈希链核验级别（full 读取约 200 GB 上传文件）")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--sources", default=None, help="verify-math：逗号分隔的同轮源子集（必须含主源）")
    ap.add_argument("--start-round", type=int, default=None, help="pin-shadow-g：可选显式起点轮次（默认按 Q1 自动从 U12 选择）")
    ap.add_argument("--out", default=None, help="verify-math：输出 JSON 路径")
    ap.add_argument("--no-eval", action="store_true", help="traj：本轮不评价（之后用 evaluate 阶段补做）")
    ap.add_argument("--final-eval", action="store_true", help="evaluate/interaction：启用最终阶段 test 与 locked_confirmation（须先冻结全局 λ，Q8）")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from src.e11.task2_u12_ab.config import load_all
    cfg_all = load_all()
    try:
        require_enabled(cfg_all["design"], cfg_all["run"], approved=args.approved, stage=args.stage)
        if args.stage in TRAINING_STAGES or args.stage in ("verify-joint", "interaction", "pin-shadow-g", "replay", "defenses"):
            if not args.series:
                raise ConfigurationError(f"--series is required for stage {args.stage}")
        if args.stage in ("replay", "defenses") and args.branch not in BRANCHES:
            raise ConfigurationError(f"--branch must be a single branch for stage {args.stage}")
        code = 0
        if args.stage == "audit":
            out = stage_audit(cfg_all, history=args.history, workers=args.workers)
            code = 0 if out["passed"] else 2
        elif args.stage == "manifest":
            out = stage_manifest(cfg_all)
            code = 0 if out["passed"] else 2
        elif args.stage == "verify-math":
            out = stage_verify_math(cfg_all, workers=args.workers,
                                    sources=args.sources.split(",") if args.sources else None,
                                    out_path=resolve_path(args.out) if args.out else None)
            code = 0 if out["gates"]["pass"] else 2
        elif args.stage == "verify-joint":
            out = stage_verify_joint(cfg_all, args.series)
            code = 0
        elif args.stage == "interaction":
            out = stage_interaction(cfg_all, args.series, include_final=args.final_eval)
            code = 0
        elif args.stage == "isolation":
            out = stage_isolation(cfg_all)
            code = 0 if out["passed"] else 2
        elif args.stage == "calibrate":
            out = stage_calibrate(cfg_all)
        elif args.stage == "replay":
            out = stage_replay(cfg_all, args.series, args.branch)
        elif args.stage == "defenses":
            out = stage_defenses(cfg_all, args.series, args.branch)
        elif args.stage == "pin-shadow-g":
            branch = args.branch or "U12"
            out = stage_pin_shadow_g(cfg_all, args.series, branch=branch, start_round=args.start_round)
            print("把下面的字典合并写入 configs/e11/task2_u12_ab_run.yaml 的 launch.shadow_G（按 Q1 裁决自动选择；"
                  "launch 段不进入训练身份，钉定后已开始的轨迹仍可续训）：")
            print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)
        elif args.stage == "freeze-lambda":
            out = stage_freeze_lambda(cfg_all)
            code = 0 if out["verdict"] == "GO" else 2
        elif args.stage == "report":
            out = stage_report(cfg_all)
        elif args.stage == "smoke":
            out = stage_smoke(cfg_all, args.series, args.gpu)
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
        print(json.dumps({"stage": args.stage, "ok": True, "result": _brief(out)}, ensure_ascii=False, default=str), flush=True)
        return code
    except STOP_ERRORS as error:
        print(f"STOP: {error}", file=sys.stderr, flush=True)
        return 3


def _brief(out: Any) -> Any:
    """终端摘要：只保留顶层标量与 passed/verdict 类字段。"""
    if isinstance(out, list):
        return [_brief(o) for o in out]
    if not isinstance(out, dict):
        return out
    keep = {}
    for key, value in out.items():
        if isinstance(value, (bool, int, float, str)) or value is None:
            keep[key] = value
        elif key in ("gates",) and isinstance(value, dict):
            keep[key] = {k: v for k, v in value.items() if isinstance(v, (bool, int, float, str)) or v is None}
    return keep


if __name__ == "__main__":
    sys.exit(main())
