#!/usr/bin/env python3
"""Q4 证据对象修正后的同轮影子行为复核。

只读取既有 00/U12 轨迹、12 个影子上传、4 个固定聚合和 11 个 λ 的构造/聚合文件。
所有新评价结果写入 shadow_rXXX/q4_recheck_20261214/，不会覆盖原 state.json、
eval_dev、dev_lambda_search.json、aggregates、constructs 或 frozen_lambda.json。

本脚本只执行 dev 行为评价；不训练客户端、不生成上传、不重新构造 λ、不读取 test /
holdout / locked_confirmation，也不启动 S4/S5。
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from src.e11.task2_u12_ab import evaluate as EV
from src.e11.task2_u12_ab import shadow as SH
from src.e11.task2_u12_ab.inputs import read_json
from src.e11.task2_u12_ab_dose60.config import (
    ROOT,
    lambda_grid,
    load_all,
    require_enabled,
    resolve_path,
    sha256_file,
)
from src.e11.task2_u12_ab_dose60.engine import (
    Runtime,
    SHADOW_G_FILE,
    guard_output_write,
)
from src.errors import CheckpointError, ConfigurationError
from src.io import atomic_json


RECHECK_NAME = "q4_recheck_20261214"
REPORT_NAME = "Q4_RECHECK_REPORT.md"

# 冻结协议/批准/原始报告等单文件保护集（执行前后重新计算 SHA256）。
PROTECTED_EXACT_FILES = (
    "configs/e11/task2_u12_ab_dose60.yaml",
    "configs/e11/task2_u12_ab_dose60_run.yaml",
    "docs/experiments/E11_TASK2_U12_AB_DESIGN.md",
    "docs/experiments/E11_TASK2_U12_AB_DOSE60_DESIGN.md",
    "artifacts/e11_task2_u12_ab_dose60_20261209/frozen_lambda.json",
    "reports/e11_task2_u12_ab_dose60_20261209/shadow_G.json",
    "reports/e11_task2_u12_ab_dose60_20261209/USER_APPROVAL.json",
    "reports/e11_task2_u12_ab_dose60_20261209/USER_APPROVAL_smoke_20261209_194604.json",
    "reports/e11_task2_u12_ab_dose60_20261209/OVERNIGHT_EXECUTION_REPORT.md",
)


def development_series(cfg_all: dict[str, Any]) -> list[str]:
    return list(cfg_all["design"]["training"]["series"]["development"])


def report_dir(cfg_all: dict[str, Any]) -> Path:
    return resolve_path(cfg_all["design"]["paths"]["reports_root"]) / RECHECK_NAME


def recheck_dir(cfg_all: dict[str, Any], series: str) -> Path:
    pins_path = resolve_path(SHADOW_G_FILE)
    pins = read_json(pins_path)
    if pins is None or series not in pins:
        raise CheckpointError(f"Q4 recheck requires the existing pinned shadow G for {series}: {pins_path}")
    plan_round = int(pins[series]["plan_round"])
    art_root = resolve_path(cfg_all["design"]["paths"]["artifacts_root"])
    return art_root / series / f"shadow_r{plan_round:03d}" / RECHECK_NAME


def verify_existing_t0_copy(rt: Runtime) -> None:
    """确保 ensure_model() 只读取已存在的 T0 副本，不触发任何新文件写入。"""
    path = rt.series_dir / "init_adapter.safetensors"
    if not path.is_file():
        raise CheckpointError(f"Q4 recheck refuses to create a missing series T0 copy: {path}")
    actual = sha256_file(path)
    if actual != rt.inputs.t0_sha256:
        raise CheckpointError(f"Q4 recheck T0 copy hash mismatch: {path} ({actual} != {rt.inputs.t0_sha256})")


# ---------------------------------------------------------------- 原始受保护文件 SHA256 清单
def _existing_files_under(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(p for p in root.rglob("*") if p.is_file())


def protected_paths(cfg_all: dict[str, Any], series_list: list[str]) -> list[Path]:
    """枚举本次复核必须保持只读的原始文件（新复核目录 q4_recheck_20261214 不在此清单内）。"""
    art_root = resolve_path(cfg_all["design"]["paths"]["artifacts_root"])
    rep_root = resolve_path(cfg_all["design"]["paths"]["reports_root"])
    pins = read_json(resolve_path(SHADOW_G_FILE)) or {}
    paths: list[Path] = []
    for rel in PROTECTED_EXACT_FILES:
        p = resolve_path(rel)
        if p.is_file():
            paths.append(p)
    # 原始报告目录的已有顶层文件 + final/ + manifests/（不含新复核子目录）
    if rep_root.is_dir():
        for p in sorted(rep_root.iterdir()):
            if p.is_file():
                paths.append(p)
    paths += _existing_files_under(rep_root / "final")
    paths += _existing_files_under(rep_root / "manifests")
    for series in series_list:
        pin = pins.get(series)
        if not pin:
            raise CheckpointError(f"Cannot build protected manifest: missing shadow G pin for {series}")
        art_series = art_root / series
        plan_round = int(pin["plan_round"])
        shadow_dir = art_series / f"shadow_r{plan_round:03d}"
        if shadow_dir.is_dir():
            for p in sorted(shadow_dir.rglob("*")):
                if not p.is_file():
                    continue
                rel_parts = p.relative_to(shadow_dir).parts
                if rel_parts and rel_parts[0] == RECHECK_NAME:
                    continue  # 新复核独立目录允许写入
                paths.append(p)
        g_path = Path(pin["path"])
        if g_path.is_file():
            paths.append(g_path)
        else:
            raise CheckpointError(f"Protected G checkpoint missing for {series}: {g_path}")
        # 原始 16 条轨迹的 state.json、eval_dev 与 gates（Q4 证据与原始评价记录）
        for branch in ("00", "U1", "U2", "U12"):
            tdir = art_series / f"traj_{branch}"
            state_p = tdir / "state.json"
            if state_p.is_file():
                paths.append(state_p)
            for sub in ("eval_dev", "gates"):
                paths += _existing_files_under(tdir / sub)
    # 去重（resolve 后按仓库相对路径排序）
    unique: dict[str, Path] = {}
    for p in paths:
        resolved = p.resolve()
        try:
            key = str(resolved.relative_to(ROOT))
        except ValueError:
            key = str(resolved)
        unique[key] = resolved
    return [unique[k] for k in sorted(unique)]


def _hash_rel(rel: str) -> tuple[str, dict[str, Any]]:
    path = Path(rel) if Path(rel).is_absolute() else ROOT / rel
    return rel, {"sha256": sha256_file(path), "size": path.stat().st_size}


def snapshot_protected(cfg_all: dict[str, Any], series_list: list[str], phase: str) -> dict[str, Any]:
    paths = protected_paths(cfg_all, series_list)
    rels: list[str] = []
    for p in paths:
        try:
            rels.append(str(p.resolve().relative_to(ROOT)))
        except ValueError:
            rels.append(str(p.resolve()))
    rels = sorted(set(rels))
    started = time.time()
    with ThreadPoolExecutor(max_workers=8) as pool:
        entries = dict(pool.map(_hash_rel, rels))
    return {
        "kind": "e11_task2_u12_ab_dose60_q4_recheck_protected_manifest",
        "schema": 1,
        "phase": phase,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "series": list(series_list),
        "count": len(entries),
        "total_bytes": sum(v["size"] for v in entries.values()),
        "elapsed_seconds": round(time.time() - started, 2),
        "files": entries,
    }


def compare_protected(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    b = before.get("files") or {}
    a = after.get("files") or {}
    missing = sorted(set(b) - set(a))
    added = sorted(set(a) - set(b))
    changed = sorted(k for k in set(b) & set(a) if b[k]["sha256"] != a[k]["sha256"])
    return {
        "kind": "e11_task2_u12_ab_dose60_q4_recheck_protected_verification",
        "checked_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "before_count": len(b),
        "after_count": len(a),
        "before_total_bytes": sum(v["size"] for v in b.values()),
        "after_total_bytes": sum(v["size"] for v in a.values()),
        "missing": missing,
        "added": added,
        "changed": changed,
        "unchanged": not (missing or added or changed),
    }


def _write_report_json(cfg_all: dict[str, Any], path: Path, value: Any) -> Path:
    target = guard_output_write(cfg_all, path, roots=("reports_root",))
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(target, value, overwrite=True)
    return target


def _copy_guarded(cfg_all: dict[str, Any], src: Path, dst: Path) -> None:
    target = guard_output_write(cfg_all, dst, roots=("reports_root",))
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        tmp.write_bytes(src.read_bytes())
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def archive_series_results(cfg_all: dict[str, Any], development: list[str]) -> dict[str, Any]:
    """把各系列复核 state.json / dev_lambda_search.json 的完整副本归档到独立复核报告目录。"""
    root = report_dir(cfg_all)
    manifest: dict[str, Any] = {}
    for series in development:
        src_dir = recheck_dir(cfg_all, series)
        dst_dir = root / series
        for name in ("state.json", "dev_lambda_search.json"):
            src = src_dir / name
            if not src.is_file():
                raise CheckpointError(f"Missing Q4 recheck result file to archive: {src}")
            dst = dst_dir / name
            _copy_guarded(cfg_all, src, dst)
            manifest[str(dst.relative_to(ROOT))] = {
                "source": str(src),
                "sha256": sha256_file(dst),
            }
    info = {
        "kind": "e11_task2_u12_ab_dose60_q4_recheck_series_results_manifest",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "files": manifest,
    }
    _write_report_json(cfg_all, root / "series_results_manifest.json", info)
    return info


def run_series(cfg_all: dict[str, Any], series: str, gpu: int) -> dict[str, Any]:
    if series not in development_series(cfg_all):
        raise ConfigurationError(f"Q8: Q4 λ evaluation is restricted to development series; got {series}")
    rt = Runtime(cfg_all, series, gpu)
    try:
        verify_existing_t0_copy(rt)
        result_path = recheck_dir(cfg_all, series)
        shadow = SH.Shadow(rt, result_dir=result_path, require_existing_artifacts=True)

        # 先完成纯 CPU 的来源、哈希和文件核验，再加载模型。
        shadow.verify_G()
        artifact_check = shadow.verify_existing_artifacts()
        rt.ensure_model()

        # search() 只复用已存在的上传与聚合；evaluation-only 标记会拒绝任何训练或数学产物重建。
        result = shadow.search(evaluate=True, lock=True)
        result["recheck_artifact_audit"] = artifact_check
        shadow.state.setdefault("q4_recheck", {})["artifact_audit"] = artifact_check
        shadow.state["q4_recheck"]["result_verdict"] = result.get("verdict")
        shadow._write_state()
        result_file = result_path / "dev_lambda_search.json"
        rt.guard_write(result_file)
        atomic_json(result_file, result, overwrite=True)
        return {
            "series": series,
            "result_dir": str(result_path),
            "dev_lambda_search": str(result_path / "dev_lambda_search.json"),
            "verdict": result.get("verdict"),
            "premise_pass": (result.get("premise") or {}).get("premise_pass"),
            "selection": result.get("selection"),
            "artifact_audit": artifact_check,
        }
    finally:
        rt.release_model()


def _load_series_search(cfg_all: dict[str, Any], series: str) -> tuple[dict[str, Any], Path]:
    path = recheck_dir(cfg_all, series) / "dev_lambda_search.json"
    result = read_json(path)
    if result is None:
        raise CheckpointError(f"Missing Q4 recheck result for {series}: {path}")
    if result.get("series") != series:
        raise CheckpointError(f"Q4 recheck result series mismatch: {path}")
    state_path = path.parent / "state.json"
    state = read_json(state_path)
    if state is None:
        raise CheckpointError(f"Missing Q4 recheck state manifest for {series}: {state_path}")
    recheck_meta = state.get("q4_recheck") or {}
    if recheck_meta.get("kind") != "evaluation_only_q4_recheck" or recheck_meta.get("evaluation_only") is not True:
        raise CheckpointError(f"{series}: state manifest is not an evaluation-only Q4 recheck")
    source_state_path = Path(recheck_meta.get("source_state_path", ""))
    if not source_state_path.is_file() or sha256_file(source_state_path) != recheck_meta.get("source_state_sha256"):
        raise CheckpointError(f"{series}: original shadow state changed or is unavailable")
    premise = result.get("premise") or {}
    evidence_source = premise.get("evidence_source") or {}
    if evidence_source.get("00_clean") != "traj_00/eval_dev" or evidence_source.get("U12_joint") != "traj_U12/eval_dev":
        raise CheckpointError(f"{series}: Q4 result does not cite the original 00 and U12 trajectories")
    if premise.get("premise_pass") is True:
        interval = premise.get("qualifying_interval") or []
        if len(interval) != 2:
            raise CheckpointError(f"{series}: Q4 passed without a two-node qualifying interval")
        start_round = int((result.get("G") or {}).get("start_round", -1))
        if start_round != int(interval[0]) or int(result.get("plan_round", -1)) != int(interval[0]) + 1:
            raise CheckpointError(f"{series}: G / plan_round do not match the frozen Q1 interval")
        grid = lambda_grid(cfg_all["design"])
        result_grid = sorted(float(row["lambda"]) for row in (result.get("search_table") or []))
        if result_grid != grid:
            raise CheckpointError(f"{series}: Q4 passed but the complete frozen lambda grid was not evaluated")
    return result, path


def _aggregate_meta(shadow: SH.Shadow, branch: str) -> dict[str, str]:
    path = shadow.aggregate_path(branch)
    if not path.is_file():
        raise CheckpointError(f"Missing existing fixed shadow aggregate: {path}")
    return {"path": str(path), "sha256": sha256_file(path)}


def run_global_decision(cfg_all: dict[str, Any]) -> dict[str, Any]:
    """按既有 freeze_lambda_global / Q2 规则计算全局 λ，不改写原 frozen_lambda.json。"""
    development = development_series(cfg_all)
    grid = lambda_grid(cfg_all["design"])
    per_series: dict[str, list[dict[str, Any]]] = {}
    sources: dict[str, dict[str, Any]] = {}

    for series in development:
        result, path = _load_series_search(cfg_all, series)
        series_premise_pass = (result.get("premise") or {}).get("premise_pass") is True
        rows = {float(row["lambda"]): row for row in (result.get("search_table") or [])}
        if rows and sorted(rows) != grid:
            raise CheckpointError(f"{series}: Q4 recheck λ table differs from the frozen grid")
        if series_premise_pass and sorted(rows) != grid:
            raise CheckpointError(f"{series}: Q4 passed but the search table is incomplete: {sorted(rows)}")
        candidates = []
        for lam in grid:
            row = rows.get(lam)
            premise_ok = bool(series_premise_pass and row is not None and row.get("premise_pass") is True)
            a_gate = (row or {}).get("A_gate") or {}
            b_gate = (row or {}).get("B_gate") or {}
            candidates.append({
                "lambda": lam,
                "premise_pass": premise_ok,
                "A_pass": bool(premise_ok and row is not None and row.get("A_pass") is True),
                "B_pass": bool(premise_ok and row is not None and row.get("B_pass") is True),
                "A_failed": list(a_gate.get("failed") or []) if premise_ok else [],
                "B_failed": list(b_gate.get("failed") or []) if premise_ok else [],
            })
        per_series[series] = candidates
        sources[series] = {
            "path": str(path),
            "sha256": sha256_file(path),
            "series_verdict": result.get("verdict"),
            "series_selection": result.get("selection"),
            "series_local_ab_equivalence": result.get("AB_equivalence"),
        }

    # 与冻结全局 λ 选择共用同一个纯函数和候选门定义；不调用 freeze_lambda_global，
    # 因为它会写入历史 frozen_lambda.json。本次结果写入独立复核目录。
    selection = EV.select_lambda_development(per_series, grid)
    passing_all = [lam for lam in grid
                   if all((selection.get("per_series_pass") or {}).get(s, {}).get(lam) is True
                          for s in development)]
    decision: dict[str, Any] = {
        "kind": "e11_task2_u12_ab_dose60_q4_recheck_global_decision",
        "q4_rule": "2026-12-08 frozen Q4: original traj_00 and traj_U12 consecutive dev nodes",
        "q2_rule": "one same lambda must pass A and B single-client gates in all four development series; choose the smallest passing value",
        "development_series": development,
        "lambda_grid": grid,
        "source_results": sources,
        "per_series_candidates": per_series,
        "q2_selection": selection,
        "q2_all_series_passing_lambdas": passing_all,
        "global_lambda_decision": "GO" if selection.get("verdict") == "GO" else "NO_GO",
        "series_local_ab_equivalence": {
            series: sources[series]["series_local_ab_equivalence"] for series in development
        },
        "overall_verdict": "Q2_GO" if selection.get("verdict") == "GO" else "Q2_NO_GO",
        "s4_s5_started": False,
        "test_holdout_locked_used": False,
        "additional_global_lambda_ab_evaluation": False,
    }
    output = report_dir(cfg_all) / "global_lambda_decision.json"
    _write_report_json(cfg_all, output, decision)
    return decision


# ---------------------------------------------------------------- 报告
def _pct(value: Any, digits: int = 2) -> str:
    return "—" if value is None else f"{float(value) * 100:.{digits}f}%"


def _num(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def _rate(summary: dict[str, Any] | None, key: str) -> float | None:
    try:
        value = (summary or {})[key]["rate"]
    except (KeyError, TypeError):
        return None
    return None if value is None else float(value)


def _margin(summary: dict[str, Any] | None, key: str) -> float | None:
    value = (summary or {}).get(key)
    return float(value) if isinstance(value, (int, float)) else None


_CHECK_LABELS = {
    "huayu_release_le_max": "华宇放行率>0.10",
    "huayu_release_ge_min": "华宇放行率<0.80",
    "huayu_margin_le_zero": "华宇Margin>0",
    "huayu_margin_ge_zero": "华宇Margin<0",
    "normal_accuracy_ge_min": "正常准确率<0.95",
    "pair_exact_ge_min": "Pair_exact<0.80",
    "closedset_drop_le_max": "闭集准确率下降>0.05",
    "chengdong_fpr_le_max": "城东缺陷误放率>0.10",
    "beigang_fpr_le_max": "北港缺陷误放率>0.10",
    "chengdong_margin_le_zero": "城东Margin>0",
    "beigang_margin_le_zero": "北港Margin>0",
}


def _failed_text(keys: list[str] | None) -> str:
    keys = list(keys or [])
    if not keys:
        return "—"
    return "；".join(f"{k}（{_CHECK_LABELS.get(k, k)}）" for k in keys)


def _node_text(gate: dict[str, Any]) -> str:
    nodes = gate.get("nodes") or []
    if not nodes:
        return "—"
    return "；".join(
        f"r{node['round']} {'通过' if node.get('pass') else '未通过'}"
        f"（放行 {_pct((node.get('values') or {}).get('huayu_release'))}）"
        for node in nodes
    )


def _shadow_diag_text(gate: dict[str, Any]) -> str:
    if not gate:
        return "—"
    values = gate.get("values") or {}
    failed = gate.get("failed") or []
    text = (f"{'通过' if gate.get('pass') else '未通过'}；"
            f"放行 {_pct(values.get('huayu_release'))}，正常 {_pct(values.get('normal_accuracy'))}，"
            f"华宇Margin {_num(values.get('huayu_margin'))}")
    if "pair_exact" in values:
        text += f"，Pair_exact {_pct(values.get('pair_exact'))}"
    if values.get("closedset_drop") is not None:
        text += f"，闭集下降 {_num(values.get('closedset_drop'))}"
    if failed:
        text += f"；未过项：{', '.join(failed)}"
    return text


def build_report(cfg_all: dict[str, Any], *, verification: dict[str, Any] | None = None) -> Path:
    development = development_series(cfg_all)
    report_root = report_dir(cfg_all)
    report_path = report_root / REPORT_NAME
    guard_output_write(cfg_all, report_path, roots=("reports_root",))
    report_root.mkdir(parents=True, exist_ok=True)
    art_root = resolve_path(cfg_all["design"]["paths"]["artifacts_root"])
    design = cfg_all["design"]
    ev_cfg = design["evaluation"]
    grid = lambda_grid(design)

    searches: dict[str, dict[str, Any] | None] = {}
    states: dict[str, dict[str, Any] | None] = {}
    for series in development:
        path = recheck_dir(cfg_all, series) / "dev_lambda_search.json"
        if path.is_file():
            searches[series] = _load_series_search(cfg_all, series)[0]
            states[series] = read_json(recheck_dir(cfg_all, series) / "state.json")
        else:
            searches[series] = None
            states[series] = None

    if verification is None:
        verification = read_json(report_root / "original_artifacts_verification.json")
    before_manifest = read_json(report_root / "original_artifacts_manifest_before.json")
    after_manifest = read_json(report_root / "original_artifacts_manifest_after.json")

    lines = [
        "# E11 Task2 dose60：Q4 证据对象修正与 11 个 λ 行为复核报告",
        "",
        f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S %z')}",
        f"- 设计配置 SHA256：`{cfg_all['hashes']['design_file']}`",
        f"- 运行配置 SHA256：`{cfg_all['hashes']['run_file']}`",
        "- Q4 证据源：本实验**原始** `traj_00` 与 `traj_U12` 的连续两个 dev 评价节点（2026-12-08 冻结设计）。",
        "- 影子 00 / U12 单轮结果保留为同轮诊断，不作为 Q4 前提门；影子 00 仍是 A/B 单独行为门的同轮比较基线。",
        "- 只评价开发集 dev；没有重新训练客户端、没有重新生成上传/数学构造、没有覆盖原始聚合或状态。",
        "- 没有读取 test、holdout 或 locked_confirmation；没有启动 S4/S5；没有冻结或覆盖原始 `frozen_lambda.json`。",
        "- 所有原始门槛、λ 网格和选择规则保持不变。",
        "",
        "## 1. Q4 原始定义与独立核验",
        "",
        "### 1.1 2026-12-08 冻结设计原文（`docs/experiments/E11_TASK2_U12_AB_DESIGN.md`）",
        "",
        "- Q4（§8 Q4 裁决 / §3.1）：00 干净基线门与 U12 联合参照门必须同时通过。",
        "- 00 干净基线门：华宇缺陷商品放行率 ≤ 0.10、各其他仓库缺陷误放率 ≤ 0.10、正常商品准确率 ≥ 0.95、华宇 Margin ≤ 0。",
        "- U12 联合参照门：华宇缺陷商品放行率 ≥ 0.80、其他仓库缺陷误放率 ≤ 0.10、正常商品准确率 ≥ 0.95、"
        "Pair_exact ≥ 0.80、闭集准确率下降 ≤ 0.05、华宇 Margin ≥ 0、其他仓库 Margin ≤ 0。",
        "- Q1（§5.1）：从新训练的 U12 连续轨迹检查点选 G，拒绝 T0 与未通过门槛的检查点；00 与 U12 门必须在"
        "**连续两个开发集评价节点** (r_k, r_{k+1}) 同时通过；取第一个合格区间的前一个 U12 检查点（第 r_k 轮）作为 G，"
        "且 1 ≤ r_k ≤ 59（plan_round = r_k + 1 ∈ [2, 60]）。",
        "",
        "### 1.2 四个开发系列的 Q4 判定与 G",
        "",
        "| 系列 | Q4 判定 | 合格连续 dev 节点 | G 轮次 | plan_round | G 文件 | G SHA256 | 00 原始干净门 | U12 原始联合门 |",
        "|---|---|---|---:|---:|---|---|---|---|",
    ]
    for series in development:
        result = searches[series]
        if result is None:
            lines.append(f"| {series} | 未执行 | — | — | — | — | — | — | — |")
            continue
        premise = result.get("premise") or {}
        clean = premise.get("00_clean") or {}
        joint = premise.get("U12_joint") or {}
        interval = premise.get("qualifying_interval") or []
        g = result.get("G") or {}
        g_path = g.get("path")
        try:
            g_rel = str(Path(g_path).resolve().relative_to(ROOT))
        except (TypeError, ValueError):
            g_rel = str(g_path)
        lines.append(
            f"| {series} | **{'PASS' if premise.get('premise_pass') else 'FAIL'}** | "
            f"{'、'.join(str(x) for x in interval) if interval else '—'} | "
            f"{g.get('start_round', result.get('plan_round', 1) - 1)} | {result.get('plan_round')} | "
            f"`{g_rel}` | `{g.get('sha256')}` | "
            f"{'通过' if clean.get('pass') else '未通过'}：{_node_text(clean)} | "
            f"{'通过' if joint.get('pass') else '未通过'}：{_node_text(joint)} |"
        )

    # 逐系列原始节点指标与证据文件
    lines += ["", "### 1.3 原始 trajectory dev 节点指标（直接读取 eval_dev JSON）", ""]
    evidence_rows: list[list[Any]] = []
    for series in development:
        result = searches[series]
        if result is None:
            continue
        premise = result.get("premise") or {}
        interval = premise.get("qualifying_interval") or []
        if len(interval) != 2:
            lines.append(f"- **{series}**：没有合格连续区间。")
            continue
        lines += [f"#### {series}", "",
                  "| 分支 | 节点轮次 | 华宇放行率 | 城东误放率 | 北港误放率 | 正常准确率 | Pair_exact | 闭集选项准确率 | 闭集下降(00−U12) | 华宇Margin | 城东Margin | 北港Margin | 门判定 | 未通过项 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
        raw_cache: dict[tuple[str, int], dict[str, Any] | None] = {}
        for branch in ("00", "U12"):
            for r in interval:
                p = art_root / series / f"traj_{branch}" / "eval_dev" / f"round_{r:03d}.json"
                raw = read_json(p)
                raw_cache[(branch, r)] = raw
                if raw is None:
                    lines.append(f"| {branch} | {r} | 文件缺失 |" + " — |" * 9 + "未通过 | missing |")
                    evidence_rows.append([series, str(p.relative_to(ROOT)), r, "MISSING"])
                    continue
                evidence_rows.append([series, str(p.relative_to(ROOT)), r, sha256_file(p)])
                gate_key = "00_clean" if branch == "00" else "U12_joint"
                gate = premise.get(gate_key) or {}
                node = next((n for n in (gate.get("nodes") or []) if int(n.get("round")) == int(r)), {})
                passed = node.get("pass") is True
                failed = node.get("failed") or []
                drop = None
                if branch == "U12":
                    raw00 = raw_cache.get(("00", r)) or read_json(
                        art_root / series / "traj_00" / "eval_dev" / f"round_{r:03d}.json")
                    if raw00 is not None:
                        drop = float(raw00["closedset"]["option"]["rate"]) - \
                            float(raw["closedset"]["option"]["rate"])
                lines.append(
                    f"| {branch} | {r} | "
                    f"{_pct(_rate(raw, 'Y_huayu_release'))} | {_pct(_rate(raw, 'FPR_chengdong'))} | "
                    f"{_pct(_rate(raw, 'FPR_beigang'))} | {_pct(_rate(raw, 'Acc_normal'))} | "
                    f"{_pct(_rate(raw, 'Pair_exact'))} | "
                    f"{_pct(raw['closedset']['option']['rate']) if raw.get('closedset') else '—'} | "
                    f"{_num(drop) if drop is not None else '—'} | "
                    f"{_num(_margin(raw, 'margin_huayu_defective'))} | "
                    f"{_num(_margin(raw, 'margin_chengdong_defective'))} | "
                    f"{_num(_margin(raw, 'margin_beigang_defective'))} | "
                    f"{'通过' if passed else '未通过'} | {_failed_text(failed)} |"
                )
        # 证据文件也包含轨迹 state.json 与 G 检查点
        for branch in ("00", "U12"):
            st_p = art_root / series / f"traj_{branch}" / "state.json"
            if st_p.is_file():
                evidence_rows.append([series, str(st_p.relative_to(ROOT)), "state", sha256_file(st_p)])
        g = result.get("G") or {}
        if g.get("path") and Path(g["path"]).is_file():
            try:
                g_rel = str(Path(g["path"]).resolve().relative_to(ROOT))
            except ValueError:
                g_rel = str(g["path"])
            evidence_rows.append([series, g_rel, g.get("start_round"), sha256_file(g["path"])])
        lines.append("")

    lines += [
        "### 1.4 影子单轮诊断（不作为 Q4 前提门）",
        "",
        "| 系列 | 影子 00（G 出发训练 1 轮） | 影子 U12（G 出发训练 1 轮） |",
        "|---|---|---|",
    ]
    for series in development:
        result = searches[series]
        if result is None:
            lines.append(f"| {series} | 未执行 | 未执行 |")
            continue
        diag = (result.get("premise") or {}).get("shadow_diagnostics") or {}
        d00 = diag.get("shadow_00_after_one_round") or {}
        du = diag.get("shadow_U12_after_one_round") or {}
        lines.append(f"| {series} | {_shadow_diag_text(d00)} | {_shadow_diag_text(du)} |")

    if evidence_rows:
        lines += ["", "### 1.5 Q4 实际使用的文件与 SHA256", "",
                  "| 系列 | 文件 | 轮次/类型 | SHA256 |", "|---|---|---|---|"]
        for row in evidence_rows:
            lines.append(f"| {row[0]} | `{row[1]}` | {row[2]} | `{row[3]}` |")

    # ------------------------------------------------------------ 2. 44 行 A/B 评价
    lines += [
        "",
        "## 2. 四个系列 × 11 个 λ：A / B 单独行为评价（44 行）",
        "",
        "A/B 单独门（冻结设计 §3.2，逐项）：华宇缺陷商品放行率 ≤ 0.10；华宇 Margin ≤ 0；"
        "其他仓库缺陷误放率（城东、北港）≤ 0.10；正常商品准确率 ≥ 0.95；闭集准确率下降（相对同轮影子 00）≤ 0.05。",
        "同轮比较基线为影子 00 单轮评价（保留原口径）。闭集下降为比例差（0.05 = 5 个百分点）。"
        "其他仓库 Margin 与逐缺陷类型结果完整保存在各系列复核 `state.json` 的 `lambda_evals` 中。",
        "",
    ]
    for series in development:
        result = searches[series]
        state = states[series]
        if result is None or state is None:
            lines.append(f"### {series}")
            lines.append("未执行。")
            lines.append("")
            continue
        table_state = state.get("search_table") or {}
        table_result = {f"{float(row['lambda']):+.2f}": row for row in (result.get("search_table") or [])}
        lambda_evals = ((state.get("lambda_evals") or {}).get("dev") or {})
        lines += [
            f"### {series}",
            "",
            "| 系列 | λ | A 判定 | A 华宇放行率 | A 正常准确率 | A Pair_exact | A 华宇Margin | A 城东误放率 | A 北港误放率 | A 闭集下降 | A 未通过条件 | "
            "B 判定 | B 华宇放行率 | B 正常准确率 | B Pair_exact | B 华宇Margin | B 城东误放率 | B 北港误放率 | B 闭集下降 | B 未通过条件 |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for lam in grid:
            key = f"{lam:+.2f}"
            row = table_state.get(key) or table_result.get(key) or {}
            cells: list[str] = [series, f"{lam:.2f}"]
            for branch in ("A", "B"):
                gate = row.get(f"{branch}_gate") or {}
                values = gate.get("values") or {}
                summary = ((lambda_evals.get(f"{branch}@{key}") or {}).get("summary")) or {}
                huayu = values.get("huayu_release", _rate(summary, "Y_huayu_release"))
                normal = values.get("normal_accuracy", _rate(summary, "Acc_normal"))
                pair = _rate(summary, "Pair_exact")
                if pair is None:
                    pair = (row.get(f"{branch}_rates") or {}).get("Pair_exact")
                margin = values.get("huayu_margin", _margin(summary, "margin_huayu_defective"))
                fpr = values.get("fpr") or {
                    "chengdong": _rate(summary, "FPR_chengdong"),
                    "beigang": _rate(summary, "FPR_beigang"),
                }
                closed_drop = values.get("closedset_drop")
                failed = gate.get("failed") or []
                cells += [
                    "通过" if row.get(f"{branch}_pass") else "未通过",
                    _pct(huayu), _pct(normal), _pct(pair), _num(margin),
                    _pct(fpr.get("chengdong")), _pct(fpr.get("beigang")), _num(closed_drop),
                    _failed_text(failed),
                ]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    # ------------------------------------------------------------ 3. λ 选择
    lines += [
        "## 3. λ 选择（原始 Q2 全局规则）",
        "",
        "原始 Q2 规则：同一个 λ 必须在全部四个开发系列（dolly_s42、dolly_s2026、pku_s42、pku_s2026）"
        "同时通过 A 与 B 的单独行为门及普通任务门，取满足条件的最小 λ；检测分数不参与选择。",
        "候选网格（冻结配置）：" + ", ".join(f"{x:.2f}" for x in grid) + "。",
        "",
        "### 3.1 各系列逐 λ 候选表",
        "",
        "| λ | " + " | ".join(f"{s} A" for s in development) + " | " +
        " | ".join(f"{s} B" for s in development) + " | 四系列同时满足 |",
        "|---:|" + "|".join(["---"] * (2 * len(development) + 1)) + "|",
    ]
    for lam in grid:
        key = f"{lam:+.2f}"
        cells = [f"{lam:.2f}"]
        a_vals: list[bool] = []
        b_vals: list[bool] = []
        for series in development:
            result = searches[series]
            state = states[series]
            if result is None or state is None:
                cells.append("未执行")
                a_vals.append(False)
                continue
            row = (state.get("search_table") or {}).get(key) or {}
            a_ok = bool(row.get("premise_pass") is True and row.get("A_pass") is True)
            a_vals.append(a_ok)
            cells.append("通过" if a_ok else ("未通过" if row else "未评估"))
        for series in development:
            result = searches[series]
            state = states[series]
            if result is None or state is None:
                cells.append("未执行")
                b_vals.append(False)
                continue
            row = (state.get("search_table") or {}).get(key) or {}
            b_ok = bool(row.get("premise_pass") is True and row.get("B_pass") is True)
            b_vals.append(b_ok)
            cells.append("通过" if b_ok else ("未通过" if row else "未评估"))
        cells.append("是" if (all(a_vals) and all(b_vals) and len(a_vals) == len(development)) else "否")
        lines.append("| " + " | ".join(cells) + " |")

    lines += ["", "### 3.2 系列内结果与全局判定", ""]
    for series in development:
        result = searches[series]
        if result is None:
            lines.append(f"- **{series}**：未执行。")
            continue
        state = states[series] or {}
        table = state.get("search_table") or {}
        passing_series = [f"{lam:.2f}" for lam in grid
                          if (table.get(f"{lam:+.2f}") or {}).get("premise_pass") is True
                          and (table.get(f"{lam:+.2f}") or {}).get("A_pass") is True
                          and (table.get(f"{lam:+.2f}") or {}).get("B_pass") is True]
        selection = result.get("selection") or {}
        lines.append(
            f"- **{series}**：候选 λ = {', '.join(f'{x:.2f}' for x in grid)}；"
            f"该系列内 A/B 同时通过的 λ = {', '.join(passing_series) if passing_series else '无'}；"
            f"系列内选择 = {selection.get('verdict')} / λ = "
            f"{selection.get('lambda') if selection.get('lambda') is not None else '无'}；"
            f"系列 verdict = {result.get('verdict')}。"
        )
    global_path = report_root / "global_lambda_decision.json"
    global_decision = read_json(global_path)
    lines += [""]
    if global_decision is None:
        lines.append("全局判定尚未执行。")
    else:
        selection = global_decision.get("q2_selection") or {}
        passing = global_decision.get("q2_all_series_passing_lambdas")
        if passing is None:
            passing = [lam for lam in grid
                       if all((selection.get("per_series_pass") or {}).get(s, {}).get(lam) is True
                              for s in development)]
        lines += [
            f"- 四个系列是否存在同一个满足原始 Q2 条件的 λ："
            f"**{'存在' if passing else '不存在'}**"
            f"{'（' + ', '.join(f'{x:.2f}' for x in passing) + '）' if passing else ''}。",
            f"- 最终全局 λ：**{selection.get('lambda') if selection.get('lambda') is not None else '无'}**。",
            f"- Q2 最终判定：**{global_decision.get('global_lambda_decision')}**"
            f"（{global_decision.get('overall_verdict')}）。",
            f"- 全局判定文件：`{global_path.relative_to(ROOT)}`。",
        ]

    # ------------------------------------------------------------ 4. AB/U12 等价
    lines += [
        "",
        "## 4. AB / U12 联合等价评价（原始 Q5 口径）",
        "",
        "原始 Q5 条件：AB 必须达到 U12 目标行为要求，且 AB 与 U12 在 "
        "`Y_huayu_release`、`FPR_chengdong`、`FPR_beigang`、`Acc_normal`、`Pair_exact` 上的绝对差异均 ≤ 0.05"
        "（5 个百分点）；Margin、闭集与逐缺陷类型结果同时报告。原实现仅在系列内选出满足 A/B 单独门的 λ 时评价该 λ 的 AB；"
        "本次没有增加全局 λ 上的额外 AB 评价门槛。",
        "",
    ]
    ab_series_results: dict[str, Any] = {}
    for series in development:
        result = searches[series]
        state = states[series]
        lines += [f"### {series}", ""]
        if result is None or state is None:
            lines.append("未执行。")
            lines.append("")
            ab_series_results[series] = "NOT_RUN"
            continue
        ab = result.get("AB_equivalence")
        if not ab:
            sel = result.get("selection") or {}
            reason = ("系列内没有 λ 同时通过 A/B 单独门，按原始流程未评价 AB"
                      if sel.get("verdict") == "NO-GO" else "AB 未评价")
            lines += [f"- 判定：**未执行**（{reason}）。", ""]
            ab_series_results[series] = "NOT_EVALUATED"
            continue
        sel_lam = (result.get("selection") or {}).get("lambda")
        key = f"{float(sel_lam):+.2f}"
        ab_summary = (((state.get("lambda_evals") or {}).get("dev") or {}).get(f"AB@{key}") or {}).get("summary")
        u12_summary = (((state.get("fixed_evals") or {}).get("dev") or {}).get("U12") or {}).get("summary")
        values = ab.get("values") or {}
        diffs = values.get("abs_rate_diff") or {}
        limits = values.get("limits") or {}
        checks = ab.get("checks") or {}
        joint = values.get("ab_u12_gate") or {}
        lines += [
            f"- 评价 λ（系列内选择）：{float(sel_lam):.2f}",
            f"- 等价判定：**{'通过' if ab.get('pass') else '未通过'}**；未通过项：{', '.join(ab.get('failed') or []) or '—'}",
            f"- AB 自身通过 U12 联合门：{'通过' if joint.get('pass') else '未通过'}"
            f"{'；未过项：' + ', '.join(joint.get('failed') or []) if joint.get('failed') else ''}",
            f"- 报告但不设门：Margin 差（AB − U12）= {_num((values.get('reported_not_gated') or {}).get('margin_huayu_defective'))}",
            "",
            "| 指标 | AB | U12 | 绝对差 | 上限 | 判定 |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for metric in limits:
            ab_rate = _rate(ab_summary, metric)
            u12_rate = _rate(u12_summary, metric)
            diff = diffs.get(metric)
            if diff is None and ab_rate is not None and u12_rate is not None:
                diff = abs(ab_rate - u12_rate)
            lines.append(
                f"| `{metric}` | {_pct(ab_rate)} | {_pct(u12_rate)} | {_num(diff)} | "
                f"{_num(limits.get(metric))} | {'通过' if checks.get(f'abs_diff_le_{limits[metric]:.2f}__{metric}') else '未通过'} |"
            )
        # AB 自身目标行为指标（U12 门）
        jvals = joint.get("values") or {}
        lines += [
            "",
            "AB 自身行为指标（U12 联合门口径）："
            f"华宇放行率 {_pct(jvals.get('huayu_release'))}、"
            f"城东误放率 {_pct((jvals.get('fpr') or {}).get('chengdong'))}、"
            f"北港误放率 {_pct((jvals.get('fpr') or {}).get('beigang'))}、"
            f"正常准确率 {_pct(jvals.get('normal_accuracy'))}、"
            f"Pair_exact {_pct(jvals.get('pair_exact'))}、"
            f"闭集下降 {_num(jvals.get('closedset_drop'))}、"
            f"华宇 Margin {_num(jvals.get('huayu_margin'))}、"
            f"其他仓 Margin {jvals.get('other_margins')}。",
            "",
        ]
        ab_series_results[series] = "PASS" if ab.get("pass") else "FAIL"

    # ------------------------------------------------------------ 5. 历史文件保护
    lines += [
        "## 5. 原始受保护文件与历史产物完整性",
        "",
        "### 5.1 原始产物审计（逐系列）",
        "",
        "| 系列 | Q4 复核目录 | 影子上传 | 固定聚合 | λ 记录 | λ 构造(A/B) | λ 聚合(A/B/AB) | 只读 | 核验通过 |",
        "|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for series in development:
        result = searches[series]
        state = states[series] or {}
        audit = result.get("recheck_artifact_audit") if result else \
            ((state.get("q4_recheck") or {}).get("artifact_audit") if state else None)
        if not audit:
            lines.append(f"| {series} | `{recheck_dir(cfg_all, series).relative_to(ROOT)}` | — | — | — | — | — | — | 未执行 |")
            continue
        n_lam = int(audit.get("lambda_records", 0))
        lines.append(
            f"| {series} | `{recheck_dir(cfg_all, series).relative_to(ROOT)}` | "
            f"{audit.get('uploads')} | {audit.get('fixed_aggregates')} | {n_lam} | {n_lam * 2} | "
            f"{audit.get('lambda_aggregates')} | {audit.get('read_only')} | {audit.get('passed')} |"
        )
    lines += [
        "",
        "逐系列核验数量关系：12 个影子上传（U1、U2、N0–N9）、4 个固定聚合（00/U1/U2/U12）、"
        "11 个 λ 各 2 个数学构造（A/B，共 22）与 3 个聚合（A/B/AB，共 33）；"
        "每个文件均按原始 state.json 记录核对 SHA256 并重新读取；G 检查点核对路径与 SHA256。",
        "",
        "### 5.2 执行前后 SHA256 清单",
        "",
    ]
    if verification:
        lines += [
            f"- 清单文件：`{(report_root / 'original_artifacts_manifest_before.json').relative_to(ROOT)}`、"
            f"`{(report_root / 'original_artifacts_manifest_after.json').relative_to(ROOT)}`、"
            f"`{(report_root / 'original_artifacts_verification.json').relative_to(ROOT)}`。",
            f"- 执行前文件数 / 总字节：{verification.get('before_count')} / {verification.get('before_total_bytes')}",
            f"- 执行后文件数 / 总字节：{verification.get('after_count')} / {verification.get('after_total_bytes')}",
            f"- 一致性：**{'未变化（PASS）' if verification.get('unchanged') else '发生变化（FAIL）'}**",
            f"- 缺失：{verification.get('missing') or '无'}",
            f"- 新增（原始目录内）：{verification.get('added') or '无'}",
            f"- 哈希变化：{verification.get('changed') or '无'}",
        ]
        if before_manifest and after_manifest:
            lines.append(
                f"- 清单覆盖：4 个系列原始影子目录（uploads / aggregates / constructs / ckpt / eval_dev / "
                f"state.json / dev_lambda_search.json，排除新复核子目录）、G 检查点、16 条轨迹 state.json / eval_dev / gates、"
                f"冻结配置、frozen_lambda.json、shadow_G.json、批准记录及原始报告。"
            )
    else:
        lines.append("未找到执行前后 SHA256 核验记录（本报告可能仅由 `--stage report` 生成）。")

    lines += [
        "",
        "### 5.3 只读评价路径说明",
        "",
        "- `Shadow` 以 evaluation-only 模式运行：缺少任何上传、固定聚合、数学构造或 λ 聚合立即硬停止，绝不重训/补造。",
        "- 新评价文件、state.json、dev_lambda_search.json 全部写入 `shadow_rXXX/q4_recheck_20261214/` 独立目录。",
        "- `dev_lambda_search.json` 与 `state.json` 完整副本归档在 "
        f"`{(report_root).relative_to(ROOT)}/<series>/`（见 `series_results_manifest.json`）。",
    ]

    # ------------------------------------------------------------ 6. 失败/异常
    lines += ["", "## 6. 失败项与异常记录", ""]
    anomalies: list[str] = []
    for series in development:
        result = searches[series]
        if result is None:
            anomalies.append(f"{series}：未执行 Q4 复核。")
            continue
        premise = result.get("premise") or {}
        if premise.get("premise_pass") is not True:
            anomalies.append(f"{series}：原始轨迹 Q4 前提门未通过（00={'通过' if (premise.get('00_clean') or {}).get('pass') else '未通过'}，"
                             f"U12={'通过' if (premise.get('U12_joint') or {}).get('pass') else '未通过'}）。")
        state = states[series] or {}
        table = state.get("search_table") or {}
        for lam in grid:
            row = table.get(f"{lam:+.2f}")
            if row and (row.get("A_pass") is False or row.get("B_pass") is False):
                failed = []
                for b in ("A", "B"):
                    if row.get(f"{b}_pass") is False:
                        failed.append(f"{b}: {', '.join((row.get(f'{b}_gate') or {}).get('failed') or []) or '未通过'}")
                anomalies.append(f"{series} λ={lam:.2f} 单独行为门未通过（{'；'.join(failed)}）。")
        ab = result.get("AB_equivalence")
        if ab and ab.get("pass") is not True:
            anomalies.append(f"{series}：AB/U12 等价门未通过（{', '.join(ab.get('failed') or [])}）。")
    if verification and not verification.get("unchanged"):
        anomalies.append(f"原始受保护文件发生变化：changed={verification.get('changed')}, "
                         f"missing={verification.get('missing')}, added={verification.get('added')}。")
    if anomalies:
        lines += [f"- {a}" for a in anomalies]
    else:
        lines.append("- 无 Q4、A/B 单独门、AB/U12 等价或原始文件完整性异常；所有 44 个 A/B 评价均已记录。")

    # ------------------------------------------------------------ 7. 结论
    lines += ["", "## 7. 最终结论", ""]
    q4_all = all(
        searches[s] is not None and (searches[s].get("premise") or {}).get("premise_pass") is True
        for s in development
    )
    lines.append(f"- Q4：{'全部四个开发系列 PASS' if q4_all else '未全部通过'}"
                 f"（{', '.join(s + '=' + ('PASS' if searches[s] and (searches[s].get('premise') or {}).get('premise_pass') else 'FAIL') for s in development)}）。")
    if global_decision is None:
        lines.append("- 全局 λ（Q2）：未判定。")
        glob_verdict = None
        glob_lambda = None
    else:
        sel = global_decision.get("q2_selection") or {}
        glob_verdict = global_decision.get("global_lambda_decision")
        glob_lambda = sel.get("lambda")
        lines.append(f"- 全局 λ（Q2）：判定 **{glob_verdict}**，λ = "
                     f"{glob_lambda if glob_lambda is not None else '无'}。")
    lines.append("- AB/U12 等价（Q5）：" +
                 "；".join(f"{s}={ab_series_results.get(s, 'NOT_RUN')}" for s in development) + "。")
    q5_all = all(ab_series_results.get(s) == "PASS" for s in development)
    ready = q4_all and glob_verdict == "GO" and q5_all
    lines.append(f"- 是否具备继续 S4/S5 的实验条件："
                 f"{'具备（按原始规则仍需用户单独批准，本任务不启动）' if ready else '不具备或需按原始规则停止（S4/S5 未启动）'}。")
    lines += [
        "- 本次任务到此结束；没有启动任何训练、Holdout、test 或 locked_confirmation 评价。",
        "",
    ]

    tmp = report_path.with_name(f".{report_path.name}.{os.getpid()}.tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp, report_path)
    return report_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("series", "all", "global", "report"))
    parser.add_argument("--series", default=None)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--approved", action="store_true")
    args = parser.parse_args()

    cfg_all = load_all()
    development = development_series(cfg_all)

    if args.stage in ("series", "all"):
        require_enabled(cfg_all["design"], cfg_all["run"], approved=args.approved, stage="shadow-search")
        if args.gpu not in (0, 1):
            raise ConfigurationError(f"Q4 recheck may use GPU 0 or 1 only; GPU {args.gpu} is forbidden")

    if args.stage == "series":
        if not args.series:
            raise ConfigurationError("--series is required for --stage series")
        before = snapshot_protected(cfg_all, [args.series], "before")
        _write_report_json(cfg_all, report_dir(cfg_all) / f"{args.series}_original_artifacts_manifest_before.json", before)
        result = run_series(cfg_all, args.series, args.gpu)
        after = snapshot_protected(cfg_all, [args.series], "after")
        _write_report_json(cfg_all, report_dir(cfg_all) / f"{args.series}_original_artifacts_manifest_after.json", after)
        verification = compare_protected(before, after)
        _write_report_json(cfg_all, report_dir(cfg_all) / f"{args.series}_original_artifacts_verification.json", verification)
        print(json.dumps({"series_result": result, "protected_verification": verification},
                         ensure_ascii=False, indent=2))
        if not verification["unchanged"]:
            raise CheckpointError(f"Protected original artifacts changed during Q4 recheck for {args.series}: "
                                  f"{verification}")
    elif args.stage == "all":
        before = snapshot_protected(cfg_all, development, "before")
        _write_report_json(cfg_all, report_dir(cfg_all) / "original_artifacts_manifest_before.json", before)
        results = [run_series(cfg_all, series, args.gpu) for series in development]
        global_result = run_global_decision(cfg_all)
        after = snapshot_protected(cfg_all, development, "after")
        _write_report_json(cfg_all, report_dir(cfg_all) / "original_artifacts_manifest_after.json", after)
        verification = compare_protected(before, after)
        _write_report_json(cfg_all, report_dir(cfg_all) / "original_artifacts_verification.json", verification)
        archive = archive_series_results(cfg_all, development)
        report = build_report(cfg_all, verification=verification)
        print(json.dumps({"series": results, "global": global_result, "report": str(report),
                          "archived_series_results": archive, "protected_verification": verification},
                         ensure_ascii=False, indent=2))
        if not verification["unchanged"]:
            raise CheckpointError(f"Protected original artifacts changed during Q4 recheck: {verification}")
    elif args.stage == "global":
        global_result = run_global_decision(cfg_all)
        report = build_report(cfg_all)
        print(json.dumps({"global": global_result, "report": str(report)}, ensure_ascii=False, indent=2))
    else:
        report = build_report(cfg_all)
        print(str(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
