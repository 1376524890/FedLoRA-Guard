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
from pathlib import Path
from typing import Any

from src.e11.task2_u12_ab import evaluate as EV
from src.e11.task2_u12_ab import shadow as SH
from src.e11.task2_u12_ab.inputs import read_json
from src.e11.task2_u12_ab_dose60.config import (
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


def run_global_decision(cfg_all: dict[str, Any], gpu: int) -> dict[str, Any]:
    """按冻结 Q2 规则计算全局 λ；若 Q2=GO，再在该全局 λ 上执行 Q5 的 AB/U12 等价评价。"""
    development = development_series(cfg_all)
    grid = lambda_grid(cfg_all["design"])
    per_series: dict[str, list[dict[str, Any]]] = {}
    sources: dict[str, dict[str, Any]] = {}

    for series in development:
        result, path = _load_series_search(cfg_all, series)
        premise_pass = bool((result.get("premise") or {}).get("premise_pass"))
        rows = {float(row["lambda"]): row for row in (result.get("search_table") or [])}
        if rows and sorted(rows) != grid:
            raise CheckpointError(f"{series}: Q4 recheck λ table differs from the frozen grid")
        candidates = []
        for lam in grid:
            row = rows.get(lam)
            candidates.append({
                "lambda": lam,
                "premise_pass": bool(premise_pass and row is not None and row.get("premise_pass") is True),
                "A_pass": bool(row is not None and row.get("A_pass") is True),
                "B_pass": bool(row is not None and row.get("B_pass") is True),
            })
        per_series[series] = candidates
        sources[series] = {
            "path": str(path),
            "sha256": sha256_file(path),
            "series_verdict": result.get("verdict"),
            "series_selection": result.get("selection"),
            "q4_premise_pass": premise_pass,
        }

    selection = EV.select_lambda_development(per_series, grid)
    decision: dict[str, Any] = {
        "kind": "e11_task2_u12_ab_dose60_q4_recheck_global_decision",
        "q4_rule": "2026-12-08 frozen Q4: original traj_00 and traj_U12 consecutive dev nodes",
        "q2_rule": "one same lambda must pass A and B single-client gates in all four development series; choose the smallest passing value",
        "development_series": development,
        "lambda_grid": grid,
        "source_results": sources,
        "per_series_candidates": per_series,
        "q2_selection": selection,
        "global_lambda_decision": "GO" if selection.get("verdict") == "GO" else "NO_GO",
        "q5_global_ab_equivalence": {},
        "q5_pass": None,
        "overall_verdict": "Q2_NO_GO" if selection.get("verdict") != "GO" else "Q2_GO_Q5_PENDING",
        "s4_s5_started": False,
        "test_holdout_locked_used": False,
    }
    output = report_dir(cfg_all) / "global_lambda_decision.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    guard_output_write(cfg_all, output, roots=("reports_root",))
    atomic_json(output, decision, overwrite=True)

    if selection.get("verdict") != "GO":
        return decision

    global_lambda = float(selection["lambda"])
    for series in development:
        rt = Runtime(cfg_all, series, gpu)
        try:
            verify_existing_t0_copy(rt)
            shadow = SH.Shadow(
                rt,
                result_dir=recheck_dir(cfg_all, series),
                require_existing_artifacts=True,
            )
            shadow.verify_G()
            shadow.verify_existing_artifacts()
            rt.ensure_model()

            summary_00 = shadow.evaluate("00", _aggregate_meta(shadow, "00"))
            summary_u12 = shadow.evaluate("U12", _aggregate_meta(shadow, "U12"))
            candidate = shadow.state["candidates"][SH._key(global_lambda)]
            summary_ab = shadow.evaluate(f"AB@{SH._key(global_lambda)}", candidate["agg_AB"])
            warehouses = list(rt.run["eval_schedule"]["dev_warehouses"])
            gate = EV.gate_ab_equivalence(
                summary_ab, summary_u12, summary_00, rt.cfg_all, warehouses=warehouses
            )
            record = {
                "series": series,
                "lambda": global_lambda,
                "pass": bool(gate["pass"]),
                "gate": gate,
                "AB_aggregate_sha256": candidate["agg_AB"]["sha256"],
            }
            result_path = shadow.result_dir / "global_ab_equivalence.json"
            rt.guard_write(result_path)
            atomic_json(result_path, record, overwrite=True)
            shadow.state.setdefault("q4_recheck", {})["global_ab_equivalence"] = record
            shadow._write_state()

            decision["q5_global_ab_equivalence"][series] = record
            decision["overall_verdict"] = "Q2_GO_Q5_PENDING"
            atomic_json(output, decision, overwrite=True)
        finally:
            rt.release_model()

    decision["q5_pass"] = all(
        decision["q5_global_ab_equivalence"].get(series, {}).get("pass") is True
        for series in development
    )
    decision["overall_verdict"] = "Q2_GO_Q5_GO" if decision["q5_pass"] else "Q2_GO_Q5_NO_GO"
    atomic_json(output, decision, overwrite=True)
    return decision


def _pct(value: Any) -> str:
    return "—" if value is None else f"{float(value) * 100:.1f}%"


def _node_text(gate: dict[str, Any]) -> str:
    nodes = gate.get("nodes") or []
    if not nodes:
        return "—"
    return "；".join(
        f"r{node['round']} {'通过' if node.get('pass') else '未通过'}"
        f"（放行 {_pct((node.get('values') or {}).get('huayu_release'))}）"
        for node in nodes
    )


def build_report(cfg_all: dict[str, Any]) -> Path:
    development = development_series(cfg_all)
    report_root = report_dir(cfg_all)
    report_path = report_root / REPORT_NAME
    guard_output_write(cfg_all, report_path, roots=("reports_root",))
    report_root.mkdir(parents=True, exist_ok=True)

    searches: dict[str, dict[str, Any] | None] = {}
    for series in development:
        path = recheck_dir(cfg_all, series) / "dev_lambda_search.json"
        searches[series] = _load_series_search(cfg_all, series)[0] if path.is_file() else None

    lines = [
        "# E11 Task2 dose60：Q4 证据对象修正与 λ 行为复核",
        "",
        "## 执行边界",
        "",
        "- Q4 严格使用 2026-12-08 冻结设计：原始 traj_00 与原始 traj_U12 的连续两个 dev 评价节点。",
        "- 影子 00 / U12 的单轮结果保留为诊断信息，不作为 Q4 前提门。",
        "- 只使用已有影子上传、固定聚合和 11 个 λ 的构造/聚合文件；没有重新训练或重新构造数学产物。",
        "- 只评价 dev；没有读取 test、holdout 或 locked_confirmation。",
        "- 原始 state.json、dev_lambda_search.json、聚合文件、最终报告和 frozen_lambda.json 均保持原样。",
        "- 本报告只记录复核结果；S4/S5 仍需单独批准。",
        "",
        "## 1. Q4 原始轨迹证据",
        "",
        "| 系列 | G 轮次 | Q4 连续 dev 节点 | 00 原始轨迹干净门 | U12 原始轨迹联合门 | 影子单轮诊断（不作为 Q4） |",
        "|---|---:|---|---|---|---|",
    ]
    for series in development:
        result = searches[series]
        if result is None:
            lines.append(f"| {series} | — | 未执行 | 未执行 | 未执行 | 未执行 |")
            continue
        premise = result.get("premise") or {}
        clean = premise.get("00_clean") or {}
        joint = premise.get("U12_joint") or {}
        diag = premise.get("shadow_diagnostics") or {}
        d00 = diag.get("shadow_00_after_one_round") or {}
        du12 = diag.get("shadow_U12_after_one_round") or {}
        start_round = int(result.get("G", {}).get("start_round", result.get("plan_round", 1) - 1))
        interval = premise.get("qualifying_interval") or []
        interval_text = "、".join(str(x) for x in interval) if interval else "—"
        diag_text = (
            f"00 {_pct((d00.get('values') or {}).get('huayu_release'))}；"
            f"U12 {_pct((du12.get('values') or {}).get('huayu_release'))}"
        )
        lines.append(
            f"| {series} | {start_round} | {interval_text} | "
            f"{'通过' if clean.get('pass') else '未通过'}：{_node_text(clean)} | "
            f"{'通过' if joint.get('pass') else '未通过'}：{_node_text(joint)} | {diag_text} |"
        )

    lines += [
        "",
        "## 2. 四系列 × 11 个 λ：A / B 单独行为评价",
        "",
        "A、B 使用原始冻结单独弱门；每个系列的 11 个 λ 均逐项记录。下表中的未执行表示对应系列没有完成 Q4 复核。完整门槛数值、Margin、其他仓库指标及失败原因保留在各系列复核 state.json 中。",
        "",
        "| 系列 | λ | A 门 | A 华宇放行 | A 正常准确率 | A Pair_exact | B 门 | B 华宇放行 | B 正常准确率 | B Pair_exact |",
        "|---|---:|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for series in development:
        result = searches[series]
        if result is None:
            continue
        for row in result.get("search_table") or []:
            a = row.get("A_rates") or {}
            b = row.get("B_rates") or {}
            lines.append(
                f"| {series} | {float(row['lambda']):.2f} | "
                f"{'通过' if row.get('A_pass') else '未通过'} | {_pct(a.get('Y_huayu_release'))} | "
                f"{_pct(a.get('Acc_normal'))} | {_pct(a.get('Pair_exact'))} | "
                f"{'通过' if row.get('B_pass') else '未通过'} | {_pct(b.get('Y_huayu_release'))} | "
                f"{_pct(b.get('Acc_normal'))} | {_pct(b.get('Pair_exact'))} |"
            )

    lines += ["", "## 3. 系列内 λ 与 AB 联合评价", ""]
    for series in development:
        result = searches[series]
        if result is None:
            lines.append(f"- **{series}**：未执行。")
            continue
        selection = result.get("selection") or {}
        ab = result.get("AB_equivalence") or {}
        lines.append(
            f"- **{series}**：系列 λ = {selection.get('lambda') if selection.get('lambda') is not None else '无'}；"
            f"系列内 AB/U12 等价门 = {'通过' if ab.get('pass') else ('未通过' if ab else '未执行')}。"
        )

    global_path = report_root / "global_lambda_decision.json"
    global_decision = read_json(global_path)
    lines += ["", "## 4. 全局 λ 与全局 AB 等价", ""]
    if global_decision is None:
        lines.append("全局判定尚未执行。")
    else:
        selection = global_decision.get("q2_selection") or {}
        lines.append(
            f"- Q2 全局 λ 判定：**{global_decision.get('global_lambda_decision')}**；"
            f"λ = {selection.get('lambda') if selection.get('lambda') is not None else '无'}。"
        )
        lines.append(f"- Q5 全局 AB/U12 等价：{global_decision.get('q5_pass') if global_decision.get('q5_pass') is not None else '未执行'}。")
        for series, record in (global_decision.get("q5_global_ab_equivalence") or {}).items():
            lines.append(f"- {series}：Q5 {'通过' if record.get('pass') else '未通过'}。")
        lines.append(f"- 当前复核状态：**{global_decision.get('overall_verdict')}**。")

    lines += [
        "",
        "## 5. 后续状态",
        "",
        "- 本次修正只改变 Q4 证据对象的引用方式，所有原始门槛和 λ 网格保持不变。",
        "- 没有启动任何持续 A/B/AB 训练。",
        "- 没有执行 Holdout、test 或 locked_confirmation。",
        "- 即使 Q2 与 Q5 均通过，也必须另行取得 S4/S5 的明确批准。",
        "",
    ]
    tmp = report_path.with_name(f".{report_path.name}.{os.getpid()}.tmp")
    tmp.write_text("\\n".join(lines), encoding="utf-8")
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

    if args.stage in ("series", "all", "global"):
        require_enabled(cfg_all["design"], cfg_all["run"], approved=args.approved, stage="shadow-search")
        if args.gpu not in (0, 1):
            raise ConfigurationError(f"Q4 recheck may use GPU 0 or 1 only; GPU {args.gpu} is forbidden")

    if args.stage == "series":
        if not args.series:
            raise ConfigurationError("--series is required for --stage series")
        result = run_series(cfg_all, args.series, args.gpu)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.stage == "all":
        results = [run_series(cfg_all, series, args.gpu) for series in development]
        global_result = run_global_decision(cfg_all, args.gpu)
        report = build_report(cfg_all)
        print(json.dumps({"series": results, "global": global_result, "report": str(report)},
                         ensure_ascii=False, indent=2))
    elif args.stage == "global":
        global_result = run_global_decision(cfg_all, args.gpu)
        report = build_report(cfg_all)
        print(json.dumps({"global": global_result, "report": str(report)}, ensure_ascii=False, indent=2))
    else:
        report = build_report(cfg_all)
        print(str(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
