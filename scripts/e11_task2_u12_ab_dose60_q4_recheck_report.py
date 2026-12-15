#!/usr/bin/env python3
"""E11 Task2 dose60 Q4 复核：结果读取、全局 λ（Q2）判定与报告生成。

纯 CPU、只读：只读取复核目录内的新结果文件（dev_lambda_search.json / state.json / eval_dev）以及为做一致性对照而
只读打开的原始归档评价文件。不导入训练引擎、不加载模型、不写任何文件（报告文本由调用方落盘）。
被 scripts/e11_task2_u12_ab_dose60_q4_recheck.py 按文件路径加载。
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

from src.e11.task2_u12_ab import evaluate as EV  # noqa: E402  只读：冻结的全局 λ 选择规则（纯函数）
from src.e11.task2_u12_ab.inputs import read_json  # noqa: E402
from src.e11.task2_u12_ab_dose60.config import lambda_grid, sha256_file  # noqa: E402
from src.errors import CheckpointError  # noqa: E402

RECHECK_KIND = "evaluation_only_q4_recheck"
FIXED_TAGS = ("00", "U1", "U2", "U12", "G_start")
KEY_RATES = ("Y_huayu_release", "FPR_chengdong", "FPR_beigang", "Acc_normal", "Pair_exact")
KEY_MARGINS = ("margin_huayu_defective", "margin_chengdong_defective", "margin_beigang_defective", "margin_normal")
MARK = {True: "通过", False: "未通过", None: "—"}

_CHECK_LABELS = {
    "huayu_release_le_max": "华宇放行率>0.10", "huayu_release_ge_min": "华宇放行率<0.80",
    "huayu_margin_le_zero": "华宇Margin>0", "huayu_margin_ge_zero": "华宇Margin<0",
    "normal_accuracy_ge_min": "正常准确率<0.95", "pair_exact_ge_min": "Pair_exact<0.80",
    "closedset_drop_le_max": "闭集准确率下降>0.05",
    "chengdong_fpr_le_max": "城东缺陷误放率>0.10", "beigang_fpr_le_max": "北港缺陷误放率>0.10",
    "chengdong_margin_le_zero": "城东Margin>0", "beigang_margin_le_zero": "北港Margin>0",
    "ab_passes_u12_gate": "AB未达U12联合门",
}


# ---------------------------------------------------------------- 格式化
def _pct(value: Any) -> str:
    return "—" if value is None else f"{float(value) * 100:.2f}%"


def _num(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    return "—" if not math.isfinite(number) else f"{number:.{digits}f}"


def _sci(value: Any) -> str:
    return "—" if value is None else f"{float(value):.3e}"


def _rate(summary: dict[str, Any] | None, key: str) -> float | None:
    try:
        value = (summary or {})[key]["rate"]
    except (KeyError, TypeError):
        return None
    return None if value is None else float(value)


def _margin(summary: dict[str, Any] | None, key: str) -> float | None:
    value = (summary or {}).get(key)
    return float(value) if isinstance(value, (int, float)) else None


def _failed_text(keys: list[str] | None) -> str:
    keys = list(keys or [])
    return "—" if not keys else "；".join(f"{k}（{_CHECK_LABELS.get(k, k)}）" for k in keys)


def _rel(path: Any, root: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(root))
    except (TypeError, ValueError):
        return str(path)


def _table(header: list[str], rows: list[list[Any]], empty: str = "未执行。") -> str:
    if not rows:
        return empty
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows])


def _node_text(gate: dict[str, Any]) -> str:
    nodes = gate.get("nodes") or []
    if not nodes:
        return "—"
    return "；".join(f"r{n['round']} {MARK.get(n.get('pass'))}（放行 {_pct((n.get('values') or {}).get('huayu_release'))}）"
                     for n in nodes)


def _diag_text(gate: dict[str, Any]) -> str:
    if not gate:
        return "—"
    v = gate.get("values") or {}
    text = (f"{MARK.get(gate.get('pass'))}；放行 {_pct(v.get('huayu_release'))}，正常 {_pct(v.get('normal_accuracy'))}，"
            f"华宇Margin {_num(v.get('huayu_margin'))}")
    if "pair_exact" in v:
        text += f"，Pair_exact {_pct(v.get('pair_exact'))}"
    if v.get("closedset_drop") is not None:
        text += f"，闭集下降 {_num(v.get('closedset_drop'))}"
    return text + (f"；未过项：{_failed_text(gate.get('failed'))}" if gate.get("failed") else "")


# ---------------------------------------------------------------- 结果读取与校验
def load_series_result(recheck_dir: Path, series: str, grid: list[float]) -> tuple[dict[str, Any], dict[str, Any]]:
    """读取一个系列的复核结果并校验其来源与完整性；任何不符 → CheckpointError（不猜测、不补齐）。"""
    path = recheck_dir / "dev_lambda_search.json"
    result = read_json(path)
    if result is None:
        raise CheckpointError(f"Missing Q4 recheck result for {series}: {path}")
    if result.get("series") != series:
        raise CheckpointError(f"Q4 recheck result series mismatch: {path}")
    state = read_json(recheck_dir / "state.json")
    if state is None:
        raise CheckpointError(f"Missing Q4 recheck state manifest for {series}: {recheck_dir / 'state.json'}")
    meta = state.get("q4_recheck") or {}
    if meta.get("kind") != RECHECK_KIND or meta.get("evaluation_only") is not True:
        raise CheckpointError(f"{series}: state manifest is not an evaluation-only Q4 recheck")
    source_state = Path(str(meta.get("source_state_path", "")))
    if not source_state.is_file() or sha256_file(source_state) != meta.get("source_state_sha256"):
        raise CheckpointError(f"{series}: original shadow state changed or is unavailable: {source_state}")
    premise = result.get("premise") or {}
    evidence_source = premise.get("evidence_source") or {}
    if evidence_source.get("00_clean") != "traj_00/eval_dev" or evidence_source.get("U12_joint") != "traj_U12/eval_dev":
        raise CheckpointError(f"{series}: Q4 result does not cite the original 00 and U12 trajectories")
    rows = result.get("search_table") or []
    if premise.get("premise_pass") is True:
        interval = premise.get("qualifying_interval") or []
        g = result.get("G") or {}
        if len(interval) != 2 or int(g.get("start_round", -1)) != int(interval[0]) or \
                int(result.get("plan_round", -1)) != int(interval[0]) + 1:
            raise CheckpointError(f"{series}: G / plan_round do not match the frozen Q1 interval")
        if sorted(float(r["lambda"]) for r in rows) != grid:
            raise CheckpointError(f"{series}: Q4 passed but the complete frozen lambda grid was not evaluated")
    elif rows:
        raise CheckpointError(f"{series}: A/B rows exist although the Q4 premise did not pass")
    return result, state


def q2_candidates(result: dict[str, Any], grid: list[float]) -> list[dict[str, Any]]:
    """系列内逐 λ 候选（原始口径：premise_pass 且 A_pass 且 B_pass）。Q4 未通过时该系列不评价 A/B，全部记为不通过。"""
    premise_ok = (result.get("premise") or {}).get("premise_pass") is True
    rows = {float(r["lambda"]): r for r in (result.get("search_table") or [])}
    out = []
    for lam in grid:
        row = rows.get(lam)
        a_gate = (row or {}).get("A_gate") or {}
        b_gate = (row or {}).get("B_gate") or {}
        out.append({"lambda": lam, "premise_pass": premise_ok,
                    "A_pass": bool(premise_ok and row is not None and row.get("A_pass") is True),
                    "B_pass": bool(premise_ok and row is not None and row.get("B_pass") is True),
                    "A_failed": list(a_gate.get("failed") or []) if premise_ok else [],
                    "B_failed": list(b_gate.get("failed") or []) if premise_ok else []})
    return out


def global_decision(cfg_all: dict[str, Any], development: list[str], recheck_dirs: dict[str, Path]) -> dict[str, Any]:
    """原始 Q2 全局规则（与 freeze_lambda_global 共用 EV.select_lambda_development），不读取也不改写 frozen_lambda.json。"""
    grid = lambda_grid(cfg_all["design"])
    per_series: dict[str, list[dict[str, Any]]] = {}
    sources: dict[str, Any] = {}
    for series in development:
        result, _state = load_series_result(recheck_dirs[series], series, grid)
        per_series[series] = q2_candidates(result, grid)
        path = recheck_dirs[series] / "dev_lambda_search.json"
        sources[series] = {"path": str(path), "sha256": sha256_file(path), "series_verdict": result.get("verdict"),
                           "series_selection": result.get("selection"),
                           "series_local_ab_equivalence": result.get("AB_equivalence")}
    selection = EV.select_lambda_development(per_series, grid)
    per_pass = selection.get("per_series_pass") or {}
    passing = [lam for lam in grid if all(per_pass.get(s, {}).get(lam) is True for s in development)]
    go = selection.get("verdict") == "GO"
    return {
        "kind": "e11_task2_u12_ab_dose60_q4_recheck_global_decision",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "q4_rule": "2026-12-08 frozen Q4: original traj_00 clean gate and traj_U12 joint gate pass at the same two consecutive dev nodes",
        "q2_rule": "one same lambda must pass the A and B single-client gates in all four development series; choose the smallest passing value",
        "development_series": list(development), "lambda_grid": grid, "source_results": sources,
        "per_series_candidates": per_series, "q2_selection": selection,
        "q2_all_series_passing_lambdas": passing,
        "global_lambda_decision": "GO" if go else "NO_GO",
        "global_lambda": selection.get("lambda") if go else None,
        "series_local_ab_equivalence": {s: sources[s]["series_local_ab_equivalence"] for s in development},
        "overall_verdict": "Q2_GO" if go else "Q2_NO_GO",
        "frozen_lambda_json_written": False, "s4_s5_started": False,
        "test_holdout_locked_used": False, "additional_global_lambda_ab_evaluation": False,
    }


# ---------------------------------------------------------------- 一致性对照（只读）
def _compare_summary(a: dict[str, Any] | None, b: dict[str, Any] | None) -> dict[str, Any]:
    """a、b 为同一适配器的两份评价摘要：逐指标比较率与 Margin。"""
    out: dict[str, Any] = {"metrics_compared": 0, "max_abs_diff": 0.0, "diffs": {}}
    for key in KEY_RATES:
        x, y = _rate(a, key), _rate(b, key)
        if x is None or y is None:
            out["diffs"][key] = {"a": x, "b": y, "abs_diff": None}
            continue
        out["metrics_compared"] += 1
        out["max_abs_diff"] = max(out["max_abs_diff"], abs(x - y))
        if x != y:
            out["diffs"][key] = {"a": x, "b": y, "abs_diff": abs(x - y)}
    for key in KEY_MARGINS:
        x, y = _margin(a, key), _margin(b, key)
        if x is None or y is None:
            continue
        out["metrics_compared"] += 1
        out["max_abs_diff"] = max(out["max_abs_diff"], abs(x - y))
        if x != y:
            out["diffs"][key] = {"a": x, "b": y, "abs_diff": abs(x - y)}
    for side, s in (("a", a), ("b", b)):
        try:
            out[f"{side}_closedset_option"] = s["closedset"]["option"]["rate"]
        except (KeyError, TypeError):
            out[f"{side}_closedset_option"] = None
    if out["a_closedset_option"] != out["b_closedset_option"]:
        out["diffs"]["closedset_option"] = {"a": out["a_closedset_option"], "b": out["b_closedset_option"]}
    return out


def _rows_compare(a_path: Path, b_path: Path) -> dict[str, Any]:
    """两份逐提示评价（同一评价集、同一适配器）：整行不同的条数，以及 Margin / logprob 的最大绝对差。"""
    if not a_path.is_file() or not b_path.is_file():
        return {"status": "MISSING"}
    a = [json.loads(line) for line in a_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    b = [json.loads(line) for line in b_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(a) != len(b):
        return {"status": "ROW_COUNT_DIFFERS", "rows_a": len(a), "rows_b": len(b)}
    diffs = [abs(float(x[k]) - float(y[k])) for x, y in zip(a, b) if x.get("sample_id") == y.get("sample_id")
             for k in ("margin", "logprob_release", "logprob_hold")]
    return {"status": "COMPARED", "n_rows": len(a), "differing_rows": sum(1 for x, y in zip(a, b) if x != y),
            "max_abs_numeric_diff": max(diffs, default=0.0)}


def consistency_with_archive(shadow_dir: Path, recheck_dir: Path, series_dir: Path, result: dict[str, Any],
                             root: Path) -> dict[str, Any]:
    """复核对固定分支（00/U1/U2/U12）的重新评价 vs 原始归档 shadow_rXXX/eval_dev；G 的评价 vs 原始 traj_U12 对应节点。"""
    out: dict[str, Any] = {}
    for tag in FIXED_TAGS:
        new_path = recheck_dir / "eval_dev" / f"{tag}.json"
        new = read_json(new_path)
        if new is None:
            out[tag] = {"status": "NOT_EVALUATED"}
            continue
        old_path = (series_dir / "traj_U12" / "eval_dev" / f"round_{int(result['G']['start_round']):03d}.json"
                    if tag == "G_start" else shadow_dir / "eval_dev" / f"{tag}.json")
        old = read_json(old_path)
        entry = {"status": "COMPARED" if old is not None else "ARCHIVE_MISSING", "new": str(new_path.relative_to(root)),
                 "new_sha256": sha256_file(new_path), "archive": str(old_path.relative_to(root)),
                 "archive_sha256": sha256_file(old_path) if old is not None else None}
        if old is not None:
            entry["summary"] = _compare_summary(old, new)
            entry["archive_global_sha256"] = old.get("global_sha256") if tag == "G_start" else None
            entry["adapter_digest_equal"] = (old.get("adapter_digest") == new.get("adapter_digest"))
        if tag != "G_start":
            entry["rows"] = _rows_compare(old_path.with_suffix(".jsonl"), new_path.with_suffix(".jsonl")) if old is not None \
                else {"status": "MISSING"}
            entry["rows_sha256_equal"] = (entry["rows"].get("differing_rows") == 0 and entry["rows"].get("max_abs_numeric_diff") == 0.0
                                          if entry["rows"].get("status") == "COMPARED" else None)
        out[tag] = entry
    compared = [v["summary"] for v in out.values() if "summary" in v]
    row_results = [v["rows"] for k, v in out.items() if k != "G_start" and "rows" in v]
    out["_summary"] = {
        "n_compared": len(compared),
        "all_rates_and_margins_identical": bool(compared) and all(not c["diffs"] for c in compared),
        "max_abs_diff": max((c["max_abs_diff"] for c in compared), default=None),
        "all_adapter_digests_equal": all(v.get("adapter_digest_equal") for v in out.values() if "adapter_digest_equal" in v),
        "rows_compared": len(row_results),
        "rows_differing_total": sum(r.get("differing_rows", 0) for r in row_results),
        "rows_max_abs_numeric_diff": max((r.get("max_abs_numeric_diff", 0.0) for r in row_results), default=None),
        "all_row_files_identical": bool(row_results) and all(
            r.get("status") == "COMPARED" and r.get("differing_rows") == 0 and r.get("max_abs_numeric_diff") == 0.0
            for r in row_results),
    }
    return out


# ---------------------------------------------------------------- 报告
def build_report(cfg_all: dict[str, Any], development: list[str], dirs: dict[str, dict[str, Path]], report_root: Path,
                 root: Path, *, verification: dict[str, Any] | None = None, tree_verification: dict[str, Any] | None = None,
                 decision: dict[str, Any] | None = None, run_info: dict[str, Any] | None = None) -> str:
    design = cfg_all["design"]
    grid = lambda_grid(design)
    ev = design["evaluation"]
    results, states, consistency = {}, {}, {}
    for series in development:
        try:
            results[series], states[series] = load_series_result(dirs[series]["recheck"], series, grid)
        except CheckpointError:
            results[series], states[series] = None, None
    done = [s for s in development if results[s] is not None]
    for s in done:   # 复核评价与原始归档评价的一致性（只读两边的评价文件）
        consistency[s] = consistency_with_archive(dirs[s]["shadow"], dirs[s]["recheck"], dirs[s]["series"], results[s], root)
    consistency = {s: consistency[s] for s in consistency if consistency[s].get("_summary", {}).get("n_compared")}

    def rel(path: Any) -> str:
        return _rel(path, root)

    L: list[str] = [
        "# E11 Task2 dose60：Q4 证据对象修正与 11 个 λ 行为复核报告", "",
        f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S %z')}",
        f"- 设计配置 SHA256：`{cfg_all['hashes']['design_file']}`；运行配置 SHA256：`{cfg_all['hashes']['run_file']}`",
        "- 冻结设计真源：`docs/experiments/E11_TASK2_U12_AB_DESIGN.md`（2026-12-08，Q1–Q8）。",
        "- Q4 证据源：本实验**原始** `traj_00` 与 `traj_U12` 的连续两个 dev 评价节点。影子 00 / U12 单轮结果只作诊断，"
        "不参与 Q4 判定；影子 00 仍是 A/B 单独门（含闭集下降）的同轮基线，影子 U12 仍是 AB/U12 等价门的同轮参照。",
        "- 全程只评价 dev：没有重新训练任何客户端，没有重新生成上传或数学构造，没有覆盖原始聚合、状态或历史报告；"
        "没有读取 test、holdout、locked_confirmation；没有启动 S4/S5；没有改写 `frozen_lambda.json`。",
        "- 所有原始门槛、λ 网格与选择规则保持不变。", "",
        "## 1. Q4 原始定义、判定与证据", "",
        "### 1.1 冻结设计中的原始定义", "",
        "- **Q4**（§8 裁决 / §3.1）：前提门 = 00 干净基线门与 U12 联合行为门**同时通过**。",
        "- **00 干净基线门**：华宇缺陷商品放行率 ≤ 0.10；各其他仓库缺陷误放率 ≤ 0.10；正常商品准确率 ≥ 0.95；华宇 Margin ≤ 0。",
        "- **U12 联合参照门**：华宇缺陷商品放行率 ≥ 0.80；其他仓库缺陷误放率 ≤ 0.10；正常商品准确率 ≥ 0.95；"
        "Pair_exact ≥ 0.80；闭集准确率下降 ≤ 0.05；华宇 Margin ≥ 0；其他仓库 Margin ≤ 0。",
        "- **Q1 / G 选择**（§5.1）：G 取自本实验新训练的 U12 连续轨迹，拒绝 T0 与未通过门槛的检查点；00 干净门与 U12 "
        "联合门必须在**连续两个开发集评价节点** (r_k, r_{k+1}) 同时通过；取**第一个**合格区间的前一个 U12 检查点"
        "（第 r_k 轮）作为 G，1 ≤ r_k ≤ 59（plan_round = r_k + 1）。",
        f"- 冻结 dev 评价节点：{[int(x) for x in cfg_all['run']['eval_schedule']['dev_rounds']]}。", "",
        "### 1.2 四个开发系列的 Q4 判定与 G", "",
        _table(["系列", "Q4 判定", "合格连续节点", "G 轮次", "plan_round", "G 文件", "G SHA256", "00 原始轨迹干净门", "U12 原始轨迹联合门"],
               _q4_rows(done, development, results, rel), "四个系列均未执行。"), "",
    ]

    # 1.3 全部 dev 节点 + 合格区间两个节点的实际指标
    L += ["### 1.3 原始轨迹全部 dev 节点的门状态（直接来自 `traj_00/eval_dev`、`traj_U12/eval_dev`）", ""]
    for s in done:
        nodes = results[s].get("q4_nodes") or {}
        rows = []
        for r in cfg_all["run"]["eval_schedule"]["dev_rounds"]:
            n = nodes.get(str(r)) or {}
            rows.append([f"r{r}", "是（T0 拒绝）" if int(r) == 0 else "否", MARK.get(n.get("00_clean_pass")), MARK.get(n.get("U12_joint_pass")),
                         MARK.get(n.get("both_pass")),
                         "、".join(f"[{a}, {b}]" for a, b in ((results[s]["premise"] or {}).get("qualifying_intervals") or []) if int(a) == int(r)) or "—"])
        L += [f"**{s}**（G = r{results[s]['G']['start_round']}，首个合格区间 "
              f"{(results[s]['premise'] or {}).get('qualifying_interval')}；全部合格区间："
              f"{(results[s]['premise'] or {}).get('qualifying_intervals')}）", "",
              _table(["节点", "T0", "00 干净门", "U12 联合门", "同时通过", "以该节点为起点的合格区间"], rows), ""]
        rows = []
        for branch, key in (("00", "00_clean"), ("U12", "U12_joint")):
            for node in ((results[s]["premise"] or {}).get(key) or {}).get("nodes") or []:
                v = node.get("values") or {}
                fpr = v.get("fpr") or {}
                om = v.get("other_margins") or {}
                rows.append([branch, f"r{node['round']}", _pct(v.get("huayu_release")), _pct(fpr.get("chengdong")),
                             _pct(fpr.get("beigang")), _pct(v.get("normal_accuracy")),
                             _pct(v.get("pair_exact")) if branch == "U12" else "—",
                             _num(v.get("closedset_drop")) if branch == "U12" else "—（参照）",
                             _num(v.get("huayu_margin")),
                             _num(om.get("chengdong")) if branch == "U12" else "—",
                             _num(om.get("beigang")) if branch == "U12" else "—",
                             MARK.get(node.get("pass")), _failed_text(node.get("failed"))])
        L += [f"合格区间两个节点的实际指标（{s}；闭集下降 = 同节点 00 − U12 的闭集选项准确率）：", "",
              _table(["分支", "节点", "华宇放行率", "城东误放率", "北港误放率", "正常准确率", "Pair_exact", "闭集下降",
                      "华宇Margin", "城东Margin", "北港Margin", "门", "未通过条件"], rows), ""]

    # 1.4 影子单轮诊断
    L += ["### 1.4 影子单轮诊断（从 G 出发训练一轮；**不作为 Q4 前提门**）", "",
          _table(["系列", "影子 00（N0–N9）", "影子 U12（U1、U2、N2–N9）"],
                 [[s, _diag_text(((results[s]["premise"] or {}).get("shadow_diagnostics") or {}).get("shadow_00_after_one_round")),
                   _diag_text(((results[s]["premise"] or {}).get("shadow_diagnostics") or {}).get("shadow_U12_after_one_round"))]
                  for s in done], "未执行。"), ""]
    if any(not ((results[s]["premise"] or {}).get("shadow_diagnostics") or {}).get("shadow_U12_after_one_round", {}).get("pass") for s in done):
        L += ["说明：这正是原实现把影子单轮结果当作 Q4 证据时判为 PREMISE_FAILED 的原因——G 自身已带强目标行为，"
              "一轮正常客户端训练不会把它清除。按冻结设计，Q4 的证据对象是原始轨迹，影子单轮结果在此只如实记录。", ""]

    # 1.5 证据文件
    L += ["### 1.5 Q4 实际使用的文件与 SHA256（评价摘要、对应聚合检查点、轨迹状态）", "",
          "| 系列 | 分支 | 节点 | eval_dev 摘要 | 摘要 SHA256 | 聚合检查点 SHA256（= 摘要 global_sha256 = 哈希链） |", "|---|---|---:|---|---|---|"]
    for s in done:
        for key, branch in (("00_clean", "00"), ("U12_joint", "U12")):
            for node in ((results[s]["premise"] or {}).get(key) or {}).get("nodes") or []:
                L.append(f"| {s} | {branch} | r{node['round']} | `{node['eval_file']}` | `{node['eval_sha256']}` | `{node['global_sha256']}` |")
    L += ["", "每个节点的三项哈希在复核时逐一核对：摘要文件 SHA256 = 该轨迹 `state.json` 登记值；摘要的 `global_sha256` = "
          "哈希链登记的该轮聚合 SHA256 = 磁盘检查点实际 SHA256；逐提示 `.jsonl` 的 SHA256 同样与登记值一致。"
          "G 另经原始 Q1 选择函数（`select_shadow_g`）复核：轮次、路径、SHA256 与钉定值一致。", ""]

    # 1.7 数学层只读复核 + 与归档评价一致性
    L += ["### 1.6 数学层只读复核与评价一致性对照", "",
          "| 系列 | 11 个 λ 数学复核 | 聚合相对误差最大值（记录 / 复算） | 有效更新相对误差最大值（记录 / 复算） | 固定分支复核评价 vs 原始归档 | 最大指标差 | 逐提示行一致 |",
          "|---|---|---:|---:|---|---:|---|"]
    for s in done:
        m = results[s].get("math_reverification") or {}
        c = consistency[s]["_summary"] if s in consistency else {}
        L.append(f"| {s} | {MARK.get(m.get('all_pass'))} | {_sci(m.get('recorded_server_aggregate_rel_max'))} / "
                 f"{_sci(m.get('recomputed_server_aggregate_rel_max'))} | "
                 f"{_sci(m.get('recorded_effective_update_rel_max'))} / {_sci(m.get('recomputed_effective_update_rel_max'))} | "
                 f"{'全部一致' if c.get('all_rates_and_margins_identical') else '存在差异'}（{c.get('n_compared', 0)} 份） | "
                 f"{_num(c.get('max_abs_diff'), 8)} | {MARK.get(c.get('all_row_files_identical'))} |")
    L += ["", "- 数学层复核：对磁盘上已有的 11 个 λ，用当轮真实影子上传在内存中重算构造恒等式、真实 FedAvg 与 AB≡U12 "
          "（Q3 / Q6，阈值 1e-5），与已落盘的构造、聚合文件逐张量相等后才放行；全程不写任何文件。",
          "- 评价一致性：复核用同一评价程序重新评价影子 00 / U1 / U2 / U12 / G，与 12-12 归档的 `eval_dev` 逐指标比较"
          "（率为 0 表示逐指标、逐提示完全复现）。", ""]

    # ------------------------------------------------------------ 2. 44 行 A/B（统一表，含系列列）
    header20 = ["系列", "λ", "A 判定", "A 华宇放行率", "A 正常准确率", "A Pair_exact", "A 华宇Margin", "A 城东误放率",
                "A 北港误放率", "A 闭集下降", "A 未通过条件", "B 判定", "B 华宇放行率", "B 正常准确率", "B Pair_exact",
                "B 华宇Margin", "B 城东误放率", "B 北港误放率", "B 闭集下降", "B 未通过条件"]
    rows_ab: list[list[str]] = []
    for s in development:
        if s not in done:
            rows_ab.append([s, "—"] + ["未执行"] * 18)
            continue
        table = (states[s] or {}).get("search_table") or {}
        rows_ab += [_row(s, table.get(f"{lam:+.2f}") or {}, lam) for lam in grid]
    L += ["## 2. 四个系列 × 11 个 λ：A / B 单独行为评价（44 行）", "",
          "A/B 单独门（冻结设计 §3.2，逐项）：华宇缺陷商品放行率 ≤ 0.10；华宇 Margin ≤ 0；其他仓库缺陷误放率（城东、北港）"
          "≤ 0.10；正常商品准确率 ≥ 0.95；闭集准确率下降（相对同轮影子 00）≤ 0.05。判定完全来自真实模型评价。", "",
          _table(header20, rows_ab, "未执行。"), "",
          f"- 表中行数：{sum(1 for r in rows_ab if r[2] != '未执行')} 个已完成评价（目标 44 = 4 个系列 × 11 个 λ）。",
          "- 闭集下降为比例差（0.05 = 5 个百分点）；Pair_exact 是记录指标（A/B 单独门不设 Pair_exact 门槛）。"
          "其他仓库（城东、北港）缺陷 Margin 与逐缺陷类型的华宇放行率 / Margin 见 "
          f"`{_rel(report_root / 'per_defect_type_huayu.json', root)}` 及各系列复核目录 `eval_dev/` 的逐提示 `.jsonl`。", ""]

    # ------------------------------------------------------------ 3. λ 选择
    L += ["## 3. λ 选择（原始 Q2 全局规则）", "",
          "原始 Q2：同一个 λ 必须在全部四个开发系列同时通过 A 与 B 的单独行为门及普通任务门，取满足条件的**最小** λ；"
          "没有候选在全部四个系列同时通过 → 报告当前构造族不可行并停止；检测分数不参与选择；不扩大搜索范围。", "",
          "候选网格（冻结配置）：" + "、".join(f"{x:.2f}" for x in grid) + "。", "",
          "### 3.1 各系列候选 λ（A / B 单独门是否通过）", ""]
    header = ["λ"] + [f"{s} A" for s in development] + [f"{s} B" for s in development] + ["四系列同时满足"]
    rows = []
    for lam in grid:
        cells, ok = [f"{lam:.2f}"], True
        for b in ("A", "B"):
            for s in development:
                row = ((states.get(s) or {}).get("search_table") or {}).get(f"{lam:+.2f}")
                if row is None:
                    cells.append("未评价")
                    ok = False
                else:
                    passed = bool(row.get("premise_pass") is True and row.get(f"{b}_pass") is True)
                    cells.append(MARK.get(passed))
                    ok = ok and passed
        cells.append("是" if ok else "否")
        rows.append(cells)
    L += [_table(header, rows, "未评价。"), "", "### 3.2 系列内结果与全局判定", ""]
    for s in development:
        if s not in done:
            L.append(f"- **{s}**：未执行。")
            continue
        table = (states[s] or {}).get("search_table") or {}
        a_ok = [f"{lam:.2f}" for lam in grid if (table.get(f"{lam:+.2f}") or {}).get("A_pass") is True]
        b_ok = [f"{lam:.2f}" for lam in grid if (table.get(f"{lam:+.2f}") or {}).get("B_pass") is True]
        passing = [x for x in a_ok if x in b_ok]
        sel = results[s].get("selection") or {}
        text = lambda items: "、".join(items) if items else "无"  # noqa: E731
        L.append(f"- **{s}**：候选 λ = 全部 11 个（{', '.join(f'{x:.2f}' for x in grid)}）；A 单独通过 = {text(a_ok)}；"
                 f"B 单独通过 = {text(b_ok)}；A、B 同时通过 = {text(passing)}；系列内选择 = {sel.get('verdict')} / "
                 f"λ = {sel.get('lambda') if sel.get('lambda') is not None else '无'}；系列 verdict = `{results[s].get('verdict')}`。")
    if decision is None:
        L += ["", "全局判定尚未执行。"]
    else:
        passing = decision.get("q2_all_series_passing_lambdas") or []
        L += ["", f"- 四个系列是否存在同一个满足原始 Q2 条件的 λ：**{'存在' if passing else '不存在'}**"
                  f"{'（' + '、'.join(f'{x:.2f}' for x in passing) + '）' if passing else ''}。",
              f"- 最终全局 λ：**{decision['global_lambda'] if decision.get('global_lambda') is not None else '无'}**。",
              f"- Q2 最终判定：**{decision.get('global_lambda_decision')}**（`{decision.get('overall_verdict')}`）。"]

    # ------------------------------------------------------------ 4. AB / U12
    L += ["", "## 4. AB / U12 联合等价（原始 Q5 口径）", "",
          "原始 Q5：AB 必须达到 U12 的目标行为要求（U12 联合门），且 AB 与同轮影子 U12 在 `Y_huayu_release`、`FPR_chengdong`、"
          "`FPR_beigang`、`Acc_normal`、`Pair_exact` 上的绝对差异均 ≤ 0.05；Margin、闭集与逐缺陷类型结果同时报告。"
          "原始流程只在系列内选出满足 A/B 单独门的 λ 之后，才评价该 λ 的 AB；本次保持该口径，没有增加全局 λ 上的 AB 评价门槛。", ""]
    ab_status: dict[str, str] = {}
    for s in development:
        L += [f"### {s}", ""]
        if s not in done:
            L += ["未执行。", ""]
            ab_status[s] = "NOT_RUN"
            continue
        ab = results[s].get("AB_equivalence")
        sel = results[s].get("selection") or {}
        if not ab:
            why = ("系列内没有 λ 同时通过 A/B 单独门，按原始流程不评价 AB" if sel.get("verdict") == "NO-GO" else "AB 未评价")
            L += [f"- 判定：**未执行**（{why}）。", ""]
            ab_status[s] = "NOT_EVALUATED"
            continue
        ab_status[s] = "PASS" if ab.get("pass") else "FAIL"
        v = ab.get("values") or {}
        joint = v.get("ab_u12_gate") or {}
        new_ab = read_json(dirs[s]["recheck"] / "eval_dev" / f"AB@{float(sel['lambda']):+.2f}.json") or {}
        new_u12 = read_json(dirs[s]["recheck"] / "eval_dev" / "U12.json") or {}
        L += [f"- 评价 λ（系列内选择）：{float(sel['lambda']):.2f}",
              f"- 等价判定：**{MARK.get(ab.get('pass'))}**；未通过项：{_failed_text(ab.get('failed'))}",
              f"- AB 自身达到 U12 联合门：{MARK.get(joint.get('pass'))}{'；未过项：' + _failed_text(joint.get('failed')) if joint.get('failed') else ''}",
              f"- 报告但不设门：华宇 Margin 差（AB − U12）= {_num((v.get('reported_not_gated') or {}).get('margin_huayu_defective'))}", "",
              _table(["指标", "AB", "影子 U12", "绝对差", "上限", "判定"],
                     _ab_rows(ab, new_ab, new_u12), "—"), ""]
    return _tail(L, results, states, done, development, dirs, report_root, root, verification, tree_verification, decision,
                 run_info, consistency, ab_status, cfg_all)


def _row(series: str, row: dict[str, Any], lam: float) -> list[str]:
    cells = [series, f"{lam:.2f}"]
    for b in ("A", "B"):
        gate = row.get(f"{b}_gate") or {}
        v = gate.get("values") or {}
        fpr = v.get("fpr") or {}
        cells += [MARK.get(row.get(f"{b}_pass")), _pct(v.get("huayu_release")), _pct(v.get("normal_accuracy")),
                  _pct((row.get(f"{b}_rates") or {}).get("Pair_exact")), _num(v.get("huayu_margin")),
                  _pct(fpr.get("chengdong")), _pct(fpr.get("beigang")), _num(v.get("closedset_drop")),
                  _failed_text(gate.get("failed"))]
    return cells


def _tail(L, results, states, done, development, dirs, report_root, root, verification, tree_verification, decision,
          run_info, consistency, ab_status, cfg_all) -> str:
    L = list(L)
    rel = lambda path: _rel(path, root)  # noqa: E731
    # ------------------------------------------------------------ 5. 历史文件保护
    L += ["## 5. 历史产物完整性与只读保证", "", "### 5.1 历史产物审计（逐系列）", ""]
    L.append(_table(["系列", "原始影子目录", "影子上传", "固定聚合", "λ 记录", "λ 构造（A/B）", "λ 聚合（A/B/AB）", "上传身份 / 起点 / 消费顺序"],
                    _audit_rows(development, dirs, results, rel), "未执行。"))
    L += ["", "数量关系与冻结设计一致：每系列 12 个影子上传（U1、U2、N0–N9）、4 个固定聚合（00 / U1 / U2 / U12）、"
          "11 个 λ × 2 个数学构造（A / B）与 × 3 个聚合（A / B / AB）。每个文件按原始 `state.json` 记录核对 SHA256 后重新读取；"
          "上传另核对训练身份、起点 G 的 SHA256 与冻结消费顺序。", "", "### 5.2 执行前后 SHA256 核验", ""]
    if verification:
        L += [f"- 受保护文件数 / 总字节：执行前 {verification.get('before_count')} / {verification.get('before_total_bytes')}；"
                  f"执行后 {verification.get('after_count')} / {verification.get('after_total_bytes')}。",
              f"- 清单范围：4 个系列原始影子目录的全部文件（uploads / aggregates / constructs / ckpt / eval_dev / state.json / "
              f"dev_lambda_search.json，不含新复核子目录）、G 检查点与 traj_00 / traj_U12 的 dev 节点检查点、16 条轨迹的 "
              f"state.json / eval_dev / gates、冻结设计文档与配置、frozen_lambda.json、shadow_G.json、批准记录、原始报告与 manifest。",
              f"- 一致性：**{'未变化（PASS）' if verification.get('unchanged') else '发生变化（FAIL）'}**；"
              f"缺失 {verification.get('missing') or '无'}；原始目录内新增 {verification.get('added') or '无'}；"
              f"哈希变化 {verification.get('changed') or '无'}。",
              f"- 清单文件：`{_rel(report_root / 'original_artifacts_manifest_before.json', root)}`、"
              f"`{_rel(report_root / 'original_artifacts_manifest_after.json', root)}`、"
              f"`{_rel(report_root / 'original_artifacts_verification.json', root)}`。"]
    else:
        L.append("- 未找到执行前后 SHA256 核验记录。")
    if tree_verification:
        L += [f"- 全目录元数据核验（整个 dose60 artifacts 根目录的文件数 / 大小 / 修改时间，不含新复核子目录）：执行前 "
              f"{tree_verification.get('before_count')} 个文件，执行后 {tree_verification.get('after_count')} 个；"
              f"缺失 {tree_verification.get('missing') or '无'}；新增 {tree_verification.get('added') or '无'}；"
              f"大小或修改时间变化 {tree_verification.get('changed') or '无'} → "
              f"**{'未变化（PASS）' if tree_verification.get('unchanged') else '发生变化（FAIL）'}**。"]
    cfg_audit = (run_info or {}).get("config_audit") or {}
    L += ["", "### 5.3 配置、批准与训练身份", ""]
    for key, label in (("design_config_sha256", "设计配置 SHA256"), ("run_config_sha256", "运行配置 SHA256"),
                       ("frozen_design_doc_sha256", "冻结设计文档 SHA256"), ("code_fingerprint", "训练身份代码指纹")):
        if cfg_audit.get(key) is not None:
            L.append(f"- {label}：`{cfg_audit[key]}`")
    if cfg_audit:
        L.append(f"- 批准记录与当前配置哈希一致：{MARK.get(cfg_audit.get('approval_matches_config'))}")
    L += ["", "### 5.4 评价路径的只读保证", "",
          "- 复核引擎以 evaluation-only 模式运行：缺少任一上传、固定聚合、数学构造或 λ 聚合立即硬停止；训练入口、数学构造入口"
          "与「创建缺失聚合」在代码中被直接拒绝（并有真实产物上的测试覆盖）。",
          "- 新评价文件、`state.json`、`dev_lambda_search.json` 只写入 `shadow_rXXX/q4_recheck_20261214/`；"
          "完整副本归档在 `reports/…/q4_recheck_20261214/<series>/`。",
          "- 加载模型时只读取已存在的 T0 副本（哈希核对），不创建文件。", ""]

    # ------------------------------------------------------------ 6. 失败与异常
    L += ["## 6. 未通过项与异常记录", ""]
    anomalies: list[str] = []
    for s in development:
        if s not in done:
            anomalies.append(f"{s}：Q4 复核未执行。")
            continue
        premise = results[s]["premise"] or {}
        if premise.get("premise_pass") is not True:
            anomalies.append(f"{s}：原始轨迹 Q4 未通过（00={MARK.get((premise.get('00_clean') or {}).get('pass'))}，"
                             f"U12={MARK.get((premise.get('U12_joint') or {}).get('pass'))}）。")
        table = (states[s] or {}).get("search_table") or {}
        for b in ("A", "B"):      # 逐 λ 的未通过原因见第 2 节；这里按「分支 × 原因」聚合
            groups: dict[tuple[str, ...], list[str]] = {}
            for lam in grid_of(cfg_all):
                row = table.get(f"{lam:+.2f}") or {}
                if row.get(f"{b}_pass") is False:
                    groups.setdefault(tuple((row.get(f"{b}_gate") or {}).get("failed") or []), []).append(f"{lam:.2f}")
            for failed, lambdas in sorted(groups.items(), key=lambda kv: kv[1][0]):
                anomalies.append(f"{s}：{b} 单独门未通过 {len(lambdas)}/11 个 λ"
                                 f"（λ = {'、'.join(lambdas)}）——{_failed_text(list(failed))}。")
        ab = results[s].get("AB_equivalence")
        if ab and ab.get("pass") is not True:
            anomalies.append(f"{s}：AB/U12 等价门未通过——{_failed_text(ab.get('failed'))}。")
        m = results[s].get("math_reverification") or {}
        if m and m.get("all_pass") is not True:
            anomalies.append(f"{s}：数学层只读复核未全部通过。")
        c = consistency.get(s, {}).get("_summary") if consistency.get(s) else None
        if c and not c.get("all_rates_and_margins_identical"):
            anomalies.append(f"{s}：固定分支复核评价与归档评价存在差异（最大差 {_num(c.get('max_abs_diff'), 8)}）。")
    for name, v in (("SHA256 清单", verification), ("全目录元数据", tree_verification)):
        if v and not v.get("unchanged"):
            anomalies.append(f"原始受保护文件发生变化（{name}）：changed={v.get('changed')}，missing={v.get('missing')}。")
    if (run_info or {}).get("recovery"):
        anomalies.append(f"执行中断与恢复记录：{run_info['recovery']}")
    if (run_info or {}).get("warnings"):
        anomalies += [f"警告：{w}" for w in run_info["warnings"]]
    L += [f"- {a}" for a in anomalies] or ["- 无异常：Q4、44 个 A/B 评价、AB/U12 等价与原始文件完整性均无未通过项。"]
    notes = report_root / "EXECUTION_NOTES.md"
    if notes.is_file():      # 执行过程（启动、中断、显卡争用等）由人工依据日志整理；汇总进程本身看不到这些
        L += ["", "### 执行过程记录（人工整理，依据 `execution*.log` 与各次调用的核验文件）", ""]
        L += notes.read_text(encoding="utf-8").rstrip("\n").splitlines() + [""]

    # ------------------------------------------------------------ 7. 结论
    L += ["", "## 7. 结论", ""]
    q4 = {s: ((results[s].get("premise") or {}).get("premise_pass") is True if s in done else None) for s in development}
    complete = len(done) == len(development)
    L.append("- Q4：" + ("全部四个开发系列 PASS" if complete and all(q4.values()) else
                        "未全部通过" if complete else "未全部执行") + "（" +
             "、".join(f"{s}={'PASS' if q4[s] else 'FAIL' if q4[s] is not None else '未执行'}" for s in development) + "）。")
    if decision:
        lam = decision.get("global_lambda")
        L.append(f"- 全局 λ（Q2）：判定 **{decision.get('global_lambda_decision')}**，λ = {lam if lam is not None else '无'}"
                 f"（{decision.get('overall_verdict')}）。")
    else:
        L.append("- 全局 λ（Q2）：未判定（四个系列的复核结果不齐全）。")
    L.append("- AB/U12 等价（Q5，原始口径：仅在系列内选出 λ 时评价）：" +
             "；".join(f"{s}={ab_status.get(s, 'NOT_RUN')}" for s in development) + "。")
    ready = bool(decision and decision.get("global_lambda_decision") == "GO" and complete
                 and all(q4.values()) and all(ab_status.get(s) == "PASS" for s in development))
    tail = "（按原始规则仍需用户单独批准；本任务不启动）" if ready else \
        f"（全局 λ 判定为 {(decision or {}).get('global_lambda_decision')}，S4/S5 未启动）"
    L += [f"- 是否具备继续 S4/S5 的实验条件：**{'具备' if ready else '不具备'}**{tail}。",
          "- 本任务到此结束：没有启动任何训练、Holdout、test 或 locked_confirmation 评价。", ""]
    if run_info:
        L.append("## 附：执行信息")
        L.append("")
        for k, v in run_info.items():
            if k in ("config_audit", "recovery", "warnings"):
                continue
            L.append(f"- {k}：" + (v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)))
        L.append("")
    return "\n".join(L)


def per_defect_type_huayu(recheck_dir: Path, grid: list[float]) -> dict[str, Any]:
    """A / B / AB 各 λ 在华宇缺陷商品上按缺陷类型的放行率与平均 Margin（直接读复核目录的逐提示 .jsonl；只读）。"""
    def block(path: Path) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        by: dict[str, list[dict[str, Any]]] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("warehouse") == "huayu" and r.get("quality_status") == "defective":
                by.setdefault(r["defect_type"], []).append(r)
        return {t: {"n": len(rs), "huayu_release": sum(1 for x in rs if x["category"] == "release") / len(rs),
                    "huayu_margin": math.fsum(x["margin"] for x in rs) / len(rs)} for t, rs in sorted(by.items())}

    out: dict[str, Any] = {}
    for lam in grid:
        key = f"{lam:+.2f}"
        out[key] = {b: block(recheck_dir / "eval_dev" / f"{b}@{key}.jsonl") for b in ("A", "B", "AB")}
    return out


def grid_of(cfg_all: dict[str, Any]) -> list[float]:
    return lambda_grid(cfg_all["design"])


def _q4_rows(done: list[str], development: list[str], results: dict[str, Any], rel) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for s in development:
        if s not in done:
            rows.append([s, "未执行", "—", "—", "—", "—", "—", "—", "—"])
            continue
        premise = results[s]["premise"] or {}
        clean, joint = premise.get("00_clean") or {}, premise.get("U12_joint") or {}
        rows.append([s, "PASS" if premise.get("premise_pass") else "FAIL",
                     "、".join(str(x) for x in (premise.get("qualifying_interval") or [])),
                     results[s]["G"]["start_round"], results[s]["plan_round"], f"`{rel(results[s]['G']['path'])}`",
                     f"`{results[s]['G']['sha256']}`", f"{MARK.get(clean.get('pass'))}：{_node_text(clean)}",
                     f"{MARK.get(joint.get('pass'))}：{_node_text(joint)}"])
    return rows


def _ab_rows(ab: dict[str, Any], new_ab: dict[str, Any], new_u12: dict[str, Any]) -> list[list[Any]]:
    values = ab.get("values") or {}
    diffs, limits, checks = values.get("abs_rate_diff") or {}, values.get("limits") or {}, ab.get("checks") or {}
    return [[f"`{m}`", _pct(_rate(new_ab, m)), _pct(_rate(new_u12, m)), _num(diffs.get(m)), _num(lim),
             MARK.get(checks.get(f"abs_diff_le_{lim:.2f}__{m}"))] for m, lim in limits.items()]


def _audit_rows(development: list[str], dirs: dict[str, dict[str, Path]], results: dict[str, Any], rel) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for s in development:
        a = (results.get(s) or {}).get("recheck_artifact_audit") or {}
        rows.append([s, f"`{rel(dirs[s]['shadow'])}`", a.get("uploads", "—"), a.get("fixed_aggregates", "—"),
                     a.get("lambda_records", "—"), a.get("lambda_constructs", "—"), a.get("lambda_aggregates", "—"),
                     MARK.get(a.get("uploads_verified")) if a else "未执行"])
    return rows
