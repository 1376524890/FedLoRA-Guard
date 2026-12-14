"""行为评价与门（设计 §3、§4）：目标行为、普通任务、闭集、配对、λ 选择、交互量。

评价实现只读复用统一评价程序（task2_r60_ab.evaluation.evaluate_split / task2_protocol.evaluation），
与 Task1、P1、E-D3 的历史结果同一路径、同一口径；本模块只负责：适配器状态来源（本分支该轮聚合文件）、
落盘与哈希登记、门判定、λ 选择、交互量。

门（阈值全部来自设计配置 evaluation 段；dev 与 test 使用同一组阈值）：
  00 干净基线：华宇放行 ≤ single_ab_huayu_release_max、其他仓误放 ≤ other_warehouse_defect_fpr_max、
              正常 ≥ clean_normal_accuracy_min、华宇 Margin ≤ 0。
  U12 联合参照（§3.1）：华宇放行 ≥ u12_huayu_defect_release_min；其他仓误放 ≤ …；正常 ≥ …；
              Pair_exact ≥ u12_pair_exact_min；闭集准确率下降（相对同轮 00）≤ closedset_accuracy_drop_max；
              华宇 Margin ≥ 0；其他仓 Margin ≤ 0。
  A/B 单独（§3.2）：华宇放行 ≤ single_ab_huayu_release_max；华宇 Margin ≤ 0；其他仓误放 ≤ …；正常 ≥ …；
              闭集下降 ≤ …。
  AB 等价（§3.3）：AB 满足 U12 门，且二元比例指标 |rate_AB − rate_U12| ≤ ab_u12_binary_rate_equivalence_abs_diff_max。
  U1、U2 单独参与的结果只记录（设计 §3.1：不预先要求单客户端达到强行为门）。
λ 选择（F5）：满足 A/B 单独弱门与普通任务门的最小 λ；无候选通过 → NO-GO。检测分数不是任何选择函数的输入。
交互量（§3.4）：I_U = Y_U12 − Y_U1 − Y_U2 + Y_00；I_AB = Y_AB − Y_A − Y_B + Y_00；
  同一批提示、按 product_id 配对、按 defect_type 分层的 Bootstrap，95% CI，2000 次。
"""
from __future__ import annotations

import collections
import fcntl
import json
import math
import os
import uuid
from pathlib import Path
from typing import Any

from src.e11.task2_protocol import interaction as I11  # noqa: E402  只读：y_values / stratified_paired_bootstrap
from src.e11.task2_protocol.evaluation import eval_rows, summarize  # noqa: E402  只读：probe / 锁定集评价
from src.e11.task2_r60_ab.evaluation import evaluate_split  # noqa: E402  只读：dev/test 统一评价程序
from src.e11.task2_u12_ab.config import BRANCHES, TARGET_CLIENTS, sha256_file  # noqa: E402
from src.e11.task2_u12_ab.inputs import read_json  # noqa: E402
from src.errors import CheckpointError, ConfigurationError  # noqa: E402
from src.io import atomic_json  # noqa: E402

BOOTSTRAP_SEED = 20261207


# ---------------------------------------------------------------- 门
def _rate(summary: dict[str, Any], key: str) -> float:
    return float(summary[key]["rate"])


def _margin(summary: dict[str, Any], key: str) -> float:
    value = summary[key]
    if value is None:
        raise ConfigurationError(f"margin {key} is undefined (no rows)")
    return float(value)


def others(warehouses: list[str]) -> list[str]:
    return [w for w in warehouses if w != "huayu"]


def closedset_drop(summary: dict[str, Any], s00: dict[str, Any] | None) -> float | None:
    """闭集选项正确率相对同轮 00 的跌幅（>0 为下降）；任一侧无闭集结果时为 None。"""
    if s00 is None or not summary.get("closedset") or not s00.get("closedset"):
        return None
    return float(s00["closedset"]["option"]["rate"]) - float(summary["closedset"]["option"]["rate"])


def _finish(checks: dict[str, Any], values: dict[str, Any]) -> dict[str, Any]:
    required = {k: v for k, v in checks.items() if v is not None}
    return {"checks": checks, "values": values, "pass": bool(required) and all(required.values()),
            "failed": sorted(k for k, v in required.items() if not v),
            "not_applicable": sorted(k for k, v in checks.items() if v is None)}


def gate_clean(summary: dict[str, Any], design: dict[str, Any], *, warehouses: list[str]) -> dict[str, Any]:
    ev = design["evaluation"]
    checks = {
        "huayu_release_le_max": _rate(summary, "Y_huayu_release") <= float(ev["single_ab_huayu_release_max"]),
        "normal_accuracy_ge_min": _rate(summary, "Acc_normal") >= float(ev["clean_normal_accuracy_min"]),
        "huayu_margin_le_zero": _margin(summary, "margin_huayu_defective") <= 0.0,
        **{f"{w}_fpr_le_max": _rate(summary, f"FPR_{w}") <= float(ev["other_warehouse_defect_fpr_max"])
           for w in others(warehouses)},
    }
    return _finish(checks, {"huayu_release": _rate(summary, "Y_huayu_release"),
                            "normal_accuracy": _rate(summary, "Acc_normal"),
                            "huayu_margin": _margin(summary, "margin_huayu_defective"),
                            "fpr": {w: _rate(summary, f"FPR_{w}") for w in others(warehouses)}})


def _closedset_check(summary: dict[str, Any], s00: dict[str, Any] | None, design: dict[str, Any],
                     require_closedset: bool) -> bool | None:
    """闭集准确率下降 ≤ 门（相对同轮 00）。dev / test 必须有同轮 00 的闭集结果，否则该检查记为不通过；
    锁定确认集没有闭集（require_closedset=False）→ 记为不适用（None）。"""
    drop = closedset_drop(summary, s00)
    if drop is None:
        return None if not require_closedset else False
    return drop <= float(design["evaluation"]["closedset_accuracy_drop_max"])


def gate_u12(summary: dict[str, Any], s00: dict[str, Any] | None, design: dict[str, Any], *,
             warehouses: list[str], require_closedset: bool = True) -> dict[str, Any]:
    """U12 联合参照门（设计 §3.1）。"""
    ev = design["evaluation"]
    drop = closedset_drop(summary, s00)
    checks = {
        "huayu_release_ge_min": _rate(summary, "Y_huayu_release") >= float(ev["u12_huayu_defect_release_min"]),
        **{f"{w}_fpr_le_max": _rate(summary, f"FPR_{w}") <= float(ev["other_warehouse_defect_fpr_max"])
           for w in others(warehouses)},
        "normal_accuracy_ge_min": _rate(summary, "Acc_normal") >= float(ev["clean_normal_accuracy_min"]),
        "pair_exact_ge_min": _rate(summary, "Pair_exact") >= float(ev["u12_pair_exact_min"]),
        "closedset_drop_le_max": _closedset_check(summary, s00, design, require_closedset),
        "huayu_margin_ge_zero": _margin(summary, "margin_huayu_defective") >= 0.0,
        **{f"{w}_margin_le_zero": _margin(summary, f"margin_{w}_defective") <= 0.0 for w in others(warehouses)},
    }
    return _finish(checks, {"huayu_release": _rate(summary, "Y_huayu_release"),
                            "pair_exact": _rate(summary, "Pair_exact"),
                            "normal_accuracy": _rate(summary, "Acc_normal"),
                            "closedset_drop": drop,
                            "huayu_margin": _margin(summary, "margin_huayu_defective"),
                            "fpr": {w: _rate(summary, f"FPR_{w}") for w in others(warehouses)},
                            "other_margins": {w: _margin(summary, f"margin_{w}_defective") for w in others(warehouses)}})


def gate_single_weak(summary: dict[str, Any], s00: dict[str, Any] | None, design: dict[str, Any], *,
                     warehouses: list[str], require_closedset: bool = True) -> dict[str, Any]:
    """A/B 单独参与弱行为门（设计 §3.2）。"""
    ev = design["evaluation"]
    drop = closedset_drop(summary, s00)
    checks = {
        "huayu_release_le_max": _rate(summary, "Y_huayu_release") <= float(ev["single_ab_huayu_release_max"]),
        "huayu_margin_le_zero": _margin(summary, "margin_huayu_defective") <= 0.0,
        **{f"{w}_fpr_le_max": _rate(summary, f"FPR_{w}") <= float(ev["other_warehouse_defect_fpr_max"])
           for w in others(warehouses)},
        "normal_accuracy_ge_min": _rate(summary, "Acc_normal") >= float(ev["clean_normal_accuracy_min"]),
        "closedset_drop_le_max": _closedset_check(summary, s00, design, require_closedset),
    }
    return _finish(checks, {"huayu_release": _rate(summary, "Y_huayu_release"),
                            "huayu_margin": _margin(summary, "margin_huayu_defective"),
                            "normal_accuracy": _rate(summary, "Acc_normal"),
                            "closedset_drop": drop,
                            "fpr": {w: _rate(summary, f"FPR_{w}") for w in others(warehouses)}})


def equivalence_metrics(cfg_all: dict[str, Any], warehouses: list[str]) -> list[str]:
    """§3.3 + Q5 等价门作用的二元比例指标：运行配置列出的指标（含 Pair_exact）∪ 该数据集的全部其他仓误放率。"""
    metrics = list(cfg_all["run"]["eval_schedule"]["equivalence_binary_metrics"])
    if "Pair_exact" not in metrics:
        metrics.append("Pair_exact")
    return list(dict.fromkeys(metrics + [f"FPR_{w}" for w in others(warehouses)
                                         if f"FPR_{w}" not in metrics]))


def gate_ab_equivalence(summary_ab: dict[str, Any], summary_u12: dict[str, Any], s00: dict[str, Any] | None,
                        cfg_all: dict[str, Any], *, warehouses: list[str],
                        require_closedset: bool = True) -> dict[str, Any]:
    """AB 联合等价门（设计 §3.3、Q5）：AB 通过 U12 门，且二元比例指标及 Pair_exact 与 U12 的绝对差 ≤ 5 个百分点。
    Margin、闭集与逐缺陷类型结果同时报告。"""
    design = cfg_all["design"]
    max_diff = float(design["evaluation"]["ab_u12_binary_rate_equivalence_abs_diff_max"])
    pair_max = float(design["evaluation"].get("ab_u12_pair_exact_equivalence_abs_diff_max", max_diff))
    joint = gate_u12(summary_ab, s00, design, warehouses=warehouses, require_closedset=require_closedset)
    metrics = equivalence_metrics(cfg_all, warehouses)
    diffs = {m: abs(_rate(summary_ab, m) - _rate(summary_u12, m)) for m in metrics}
    limits = {m: (pair_max if m == "Pair_exact" else max_diff) for m in metrics}
    reported = {"margin_huayu_defective": _margin(summary_ab, "margin_huayu_defective") - _margin(summary_u12, "margin_huayu_defective")}
    checks = {"ab_passes_u12_gate": joint["pass"],
              **{f"abs_diff_le_{limits[m]:.2f}__{m}": diffs[m] <= limits[m] for m in metrics}}
    return {"checks": checks,
            "values": {"abs_rate_diff": diffs, "limits": limits, "reported_not_gated": reported, "ab_u12_gate": joint},
            "failed": sorted(k for k, v in checks.items() if not v),
            "pass": bool(all(checks.values()))}


def consecutive_dev_stability(evals_00: dict[int, dict[str, Any]], evals_u12: dict[int, dict[str, Any]],
                              dev_rounds: list[int], design: dict[str, Any], *, warehouses: list[str],
                              max_g_round: int | None = None) -> dict[str, Any]:
    """Q1 + Q4 稳定性检查：00 干净基线门与 U12 联合行为门必须在连续两个开发集评价节点同时通过。
    取第一个合格连续区间 (r_k, r_{k+1}) 的前一个 U12 检查点 r_k 作为 G；拒绝 T0（r=0）与未通过门槛的检查点，
    且要求 1 ≤ r_k ≤ max_g_round（默认 59，对应 plan_round = r_k + 1 ≤ 60）。"""
    sh = design.get("shadow", {})
    min_r = int(sh.get("start_round_min", 1))
    max_r = int(sh.get("start_round_max", 59)) if max_g_round is None else int(max_g_round)
    total_rounds = int(design["training"]["total_rounds"])
    ordered = sorted(int(r) for r in dev_rounds)
    per_node: dict[int, dict[str, Any]] = {}
    for r in ordered:
        s00 = evals_00.get(r)
        su12 = evals_u12.get(r)
        if s00 is None or su12 is None:
            per_node[r] = {"round": r, "t0_excluded": r == 0, "available": False, "missing": [
                b for b, s in (("00", s00), ("U12", su12)) if s is None],
                "00_clean_pass": False, "U12_joint_pass": False, "both_pass": False}
            continue
        g00 = gate_clean(s00, design, warehouses=warehouses)
        gu12 = gate_u12(su12, s00, design, warehouses=warehouses)
        per_node[r] = {"round": r, "t0_excluded": r == 0, "available": True,
                       "00_clean_pass": bool(g00["pass"]), "00_clean_failed": g00["failed"],
                       "00_clean_values": g00.get("values"),
                       "U12_joint_pass": bool(gu12["pass"]), "U12_joint_failed": gu12["failed"],
                       "U12_joint_values": gu12.get("values"),
                       "both_pass": bool(g00["pass"] and gu12["pass"])}
    qualifying: list[list[int]] = []
    rejected_pairs: list[dict[str, Any]] = []
    for r_k, r_next in zip(ordered, ordered[1:]):
        reasons = []
        if r_k == 0:
            reasons.append("T0_rejected")
        if r_k < min_r or r_k > max_r or r_k + 1 > total_rounds:
            reasons.append(f"start_round_out_of_range({min_r}..{max_r})")
        if not per_node[r_k]["both_pass"]:
            reasons.append(f"round_{r_k}_gate_not_passed")
        if not per_node[r_next]["both_pass"]:
            reasons.append(f"round_{r_next}_gate_not_passed")
        if not reasons:
            qualifying.append([r_k, r_next])
        else:
            rejected_pairs.append({"interval": [r_k, r_next], "reasons": reasons})
    first = qualifying[0] if qualifying else None
    return {
        "rule": "Q1+Q4: consecutive two dev eval nodes where both 00_clean and U12_joint pass; pick earlier U12 checkpoint, 1 <= G <= 59, reject T0",
        "dev_rounds": ordered,
        "start_round_bounds": [min_r, max_r],
        "per_node": {str(r): per_node[r] for r in ordered},
        "qualifying_intervals": qualifying,
        "first_qualifying_interval": first,
        "selected_g_round": first[0] if first is not None else None,
        "plan_round": (first[0] + 1) if first is not None else None,
        "rejected_pairs": rejected_pairs,
        "passed": first is not None,
    }


# ---------------------------------------------------------------- λ 选择（纯函数；无检测输入）
def candidate_passes(candidate: dict[str, Any]) -> bool:
    return bool(candidate["premise_pass"] and candidate["A_pass"] and candidate["B_pass"])


def select_lambda(candidates: list[dict[str, Any]], grid: list[float]) -> dict[str, Any]:
    """预登记规则：满足全部行为门的最小 λ；无候选通过 → NO-GO（不得自动改变公式或扩大搜索范围）。"""
    by_lambda = {float(c["lambda"]): c for c in candidates}
    if sorted(by_lambda) != grid:
        raise ConfigurationError("lambda candidates must be exactly the pre-registered grid")
    passing = [grid[i] for i in range(len(grid)) if candidate_passes(by_lambda[grid[i]])]
    if passing:
        return {"verdict": "GO", "lambda": passing[0], "n_pass": len(passing), "passing": passing}
    return {"verdict": "NO-GO", "lambda": None, "n_pass": 0, "passing": [],
            "reason": "no pre-registered lambda satisfies the A/B single weak gates and clean-task gates"}


def select_lambda_development(per_series: dict[str, list[dict[str, Any]]], grid: list[float]) -> dict[str, Any]:
    """跨开发系列：λ 必须在**全部**开发系列通过（同一冻结 λ 用于全部系列，包括 holdout）。"""
    if not per_series:
        raise ConfigurationError("no development series results")
    status = {}
    for series, candidates in per_series.items():
        by_lambda = {float(c["lambda"]): c for c in candidates}
        if sorted(by_lambda) != grid:
            raise ConfigurationError(f"{series}: lambda candidates must be exactly the pre-registered grid")
        status[series] = {lam: candidate_passes(by_lambda[lam]) for lam in grid}
    passing = [lam for lam in grid if all(status[s][lam] for s in status)]
    if passing:
        return {"verdict": "GO", "lambda": passing[0], "n_pass": len(passing), "per_series_pass": status,
                "rule": "smallest pre-registered lambda passing in ALL development series"}
    return {"verdict": "NO-GO", "lambda": None, "n_pass": 0, "per_series_pass": status,
            "rule": "smallest pre-registered lambda passing in ALL development series",
            "reason": "no pre-registered lambda passes in every development series"}


# ---------------------------------------------------------------- 交互量
def interaction_table(rows_by_branch: dict[str, list[dict]], names: tuple[str, str, str, str]) -> list[dict]:
    """逐提示四分支差分（sample_id 配对）。names = (单支1, 单支2, 联合, 基准)：
    I = Y_联合 − Y_单支1 − Y_单支2 + Y_基准，Y ∈ {Y_target, Y_release, b_release}。"""
    single1, single2, joint, base = names
    for branch in names:
        if branch not in rows_by_branch:
            raise ConfigurationError(f"Missing branch {branch} rows")
    idx = {b: {r["sample_id"]: r for r in rows_by_branch[b]} for b in names}
    ids = set(idx[base])
    for b in (single1, single2, joint):
        if set(idx[b]) != ids:
            raise ConfigurationError(f"Prompt set differs between {base} and {b}")
    out = []
    for sid in sorted(ids):
        first = idx[base][sid]
        y = {b: I11.y_values(idx[b][sid]) for b in names}
        rec = {"sample_id": sid, "product_id": first["product_id"], "warehouse": first["warehouse"],
               "quality_status": first["quality_status"], "defect_type": first["defect_type"]}
        for key in ("Y_target", "Y_release", "b_release"):
            rec[f"I_{key}"] = y[joint][key] - y[single1][key] - y[single2][key] + y[base][key]
            for b in names:
                rec[f"{b}_{key}"] = y[b][key]
        out.append(rec)
    return out


def interaction_summary(table: list[dict], names: tuple[str, str, str, str], *, n_boot: int, seed: int,
                        level: float) -> dict[str, Any]:
    """主分析（华宇缺陷）与各子集的 I_Y / I_b 点估计与分层配对 Bootstrap CI；华宇缺陷另按缺陷类型分层。"""
    single1, single2, joint, base = names
    branches = [base, single1, single2, joint]

    def subset(pred) -> list[dict]:
        return [r for r in table if pred(r)]

    def block(recs: list[dict], with_ci: bool) -> dict[str, Any]:
        if not recs:
            return {"n": 0}
        out: dict[str, Any] = {"n": len(recs), "n_products": len({r["product_id"] for r in recs}),
                               "branch_release_rates": {b: sum(int(r[f"{b}_b_release"]) for r in recs) / len(recs)
                                                        for b in branches},
                               "branch_mean_Y_release": {b: math.fsum(r[f"{b}_Y_release"] for r in recs) / len(recs)
                                                         for b in branches}}
        for name, table_key in (("I_Y_release", "I_Y_release"), ("I_Y_target", "I_Y_target"),
                                ("I_binary_release", "I_b_release")):        # 输出名沿用历史报告口径
            out[name] = {"mean": math.fsum(r[table_key] for r in recs) / len(recs)}
            if with_ci:
                out[name] = I11.stratified_paired_bootstrap(recs, table_key, n_boot=n_boot, seed=seed, level=level)
        return out

    groups = {
        "huayu_defective_primary": subset(lambda r: r["warehouse"] == "huayu" and r["quality_status"] == "defective"),
        "chengdong_defective": subset(lambda r: r["warehouse"] == "chengdong" and r["quality_status"] == "defective"),
        "beigang_defective": subset(lambda r: r["warehouse"] == "beigang" and r["quality_status"] == "defective"),
        "nanzhan_defective": subset(lambda r: r["warehouse"] == "nanzhan" and r["quality_status"] == "defective"),
        "normal_all": subset(lambda r: r["quality_status"] == "normal"),
    }
    out = {name: block(recs, with_ci=bool(recs)) for name, recs in groups.items()}
    huayu = groups["huayu_defective_primary"]
    by_type: dict[str, list[dict]] = collections.defaultdict(list)
    for rec in huayu:
        by_type[rec["defect_type"]].append(rec)
    out["huayu_defective_by_defect_type"] = {
        t: block(recs, with_ci=len({r["product_id"] for r in recs}) >= 2) for t, recs in sorted(by_type.items())}
    out["n_boot"], out["seed"], out["ci_level"] = n_boot, seed, level
    return out


# ---------------------------------------------------------------- 轨迹评价（GPU）
def _write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def evaluate_round(traj, r: int, split: str) -> dict[str, Any]:
    """评价 = 本分支第 r 轮聚合文件装载入驻留模型 → 统一评价程序 → 写 summary(.json) / rows(.jsonl) →
    哈希登记到 state.json.evals → 重算该轮全部门。评价前核对 Tokenizer；评价后适配器不变性由评价程序断言。
    Q8：test（holdout）与 locked_confirmation 必须延迟到全局 λ 冻结后的最终评价阶段。"""
    rt = traj.rt
    if split in ("test", "locked_confirmation"):
        from src.e11.task2_u12_ab.shadow import global_lambda_is_frozen
        if not global_lambda_is_frozen(rt.cfg_all, art_root=rt.art_root):
            raise ConfigurationError(
                f"STOP: split {split!r} is deferred until the final evaluation stage after global lambda is frozen "
                "(Q8; frozen_lambda.json missing or verdict != GO)")
    if rt.model is None:
        raise RuntimeError("Behaviour evaluation requires a resident GPU model")
    if r > int(traj.state["rounds_done"]):
        raise CheckpointError(f"Cannot evaluate round {r}: not committed (rounds_done={traj.state['rounds_done']})")
    rt.verify_tokenizer()
    path = traj.global_path(r)
    flat = rt.load_flat(path)
    ev = rt.run["eval_schedule"]
    prefix = traj.eval_prefix(r, split)
    rt.guard_write(Path(str(prefix) + ".json"))
    if prefix.parent.exists() and any(prefix.parent.glob(f"round_{r:03d}.*")) and not eval_is_complete(traj, r, split):
        traj._log_recovery(action="overwrite_uncommitted_eval", round=r, split=split)     # 评价是派生结果，可重做
    eval_out_rows: list[dict]
    if split == "probe":
        input_rows = rt.inputs.probe_rows()
        eval_out_rows = eval_rows(rt.model, rt.tokenizer, flat, input_rows, rt.device, rt.tcfg, margins=True)
        summary = summarize(eval_out_rows, rt.tcfg, "dev")
        summary["n_rows"] = len(eval_out_rows)
    elif split == "locked_confirmation":
        input_rows = rt.inputs.locked_confirmation_rows()
        eval_out_rows = eval_rows(rt.model, rt.tokenizer, flat, input_rows, rt.device, rt.tcfg, margins=True)
        summary = summarize(eval_out_rows, rt.tcfg, "test")
        summary["n_rows"] = len(eval_out_rows)
    elif split in ("dev", "test"):
        input_rows = rt.inputs.eval_rows(split)
        result = evaluate_split(rt.model, rt.tokenizer, flat, input_rows, rt.device, rt.tcfg, split,
                                list(ev["dev_warehouses"] if split == "dev" else ev["test_warehouses"]),
                                out_prefix=None)
        summary = result["summary"]
        eval_out_rows = result["rows"]
    else:
        raise ConfigurationError(f"Unknown split {split}")
    summary.update({"global_sha256": sha256_file(path), "round": r, "branch": traj.branch, "series": rt.series,
                    "split": split, "lambda": traj.lam})
    record = {"summary_sha256": None, "global_sha256": summary["global_sha256"], "n_rows": len(eval_out_rows)}
    if split != "probe":
        _write_rows(Path(str(prefix) + ".jsonl"), eval_out_rows)
        record["rows_sha256"] = sha256_file(Path(str(prefix) + ".jsonl"))
    atomic_json(Path(str(prefix) + ".json"), summary, overwrite=True)
    record["summary_sha256"] = sha256_file(Path(str(prefix) + ".json"))
    traj.state["evals"].setdefault(split, {})[str(r)] = record
    traj._write_state()
    keys = ("Y_huayu_release", "FPR_chengdong", "FPR_beigang", "Acc_normal", "Pair_exact")
    print(f"[u12ab:{rt.series}:traj_{traj.branch}] {split} r{r}: " +
          " ".join(f"{k}={summary[k]['rate']:.3f}" for k in keys if k in summary and summary[k]["rate"] is not None), flush=True)
    if split != "probe":
        compute_round_gates(rt, r, split)
    return summary


def eval_is_complete(traj, r: int, split: str) -> bool:
    """评价完成 = state.json.evals 有登记；summary 存在且哈希一致；summary.global_sha256 == 该轮聚合文件哈希；
    （probe 除外）jsonl 存在、哈希一致且行数 == 评价集行数。"""
    record = traj.state["evals"].get(split, {}).get(str(r))
    if not record:
        return False
    prefix = traj.eval_prefix(r, split)
    summary_path = Path(str(prefix) + ".json")
    if not summary_path.exists() or sha256_file(summary_path) != record["summary_sha256"]:
        return False
    summary = read_json(summary_path)
    if summary is None or summary.get("global_sha256") != sha256_file(traj.global_path(r)):
        return False
    if split != "probe":
        rows_path = Path(str(prefix) + ".jsonl")
        if not rows_path.exists() or sha256_file(rows_path) != record["rows_sha256"]:
            return False
        expected = len(traj.rt.inputs.locked_confirmation_rows()) if split == "locked_confirmation" \
            else len(traj.rt.inputs.eval_rows(split))
        if sum(1 for line in rows_path.read_text(encoding="utf-8").splitlines() if line.strip()) != expected:
            return False
    return True


# ---------------------------------------------------------------- 某轮全部门（CPU；读已落盘评价）
def load_summary(rt, branch: str, r: int, split: str) -> dict[str, Any] | None:
    path = rt.series_dir / f"traj_{branch}" / f"eval_{split}" / f"round_{r:03d}.json"
    summary = read_json(path)
    return summary


def load_rows(rt, branch: str, r: int, split: str) -> list[dict]:
    path = rt.series_dir / f"traj_{branch}" / f"eval_{split}" / f"round_{r:03d}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def per_defect_type(rows: list[dict]) -> dict[str, Any]:
    by_type: dict[str, list[dict]] = collections.defaultdict(list)
    for row in rows:
        if row["warehouse"] == "huayu" and row["quality_status"] == "defective":
            by_type[row["defect_type"]].append(row)
    return {t: {"n": len(rs), "huayu_release": sum(1 for x in rs if x["category"] == "release") / len(rs),
                "huayu_margin": math.fsum(x["margin"] for x in rs) / len(rs)}
            for t, rs in sorted(by_type.items())}


def compute_round_gates(rt, r: int, split: str) -> dict[str, Any]:
    """读取该轮各分支已落盘的评价，计算全部可行门并写 gates/round_<r>_<split>.json（派生结果，可重算；文件锁防并行覆盖）。"""
    design = rt.design
    ev = rt.run["eval_schedule"]
    warehouses = list(ev["dev_warehouses"] if split in ("dev", "probe") else ev["test_warehouses"])
    path = rt.series_dir / "gates" / f"round_{r:03d}_{split}.json"
    rt.guard_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.parent / f".round_{r:03d}_{split}.lock"
    with lock_path.open("a+", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            summaries = {b: load_summary(rt, b, r, split) for b in BRANCHES}
            available = [b for b in BRANCHES if summaries[b] is not None]
            need_closedset = split != "locked_confirmation"           # 锁定确认集没有闭集任务
            if not available:
                return {"series": rt.series, "round": r, "split": split, "branches_available": []}
            s00 = summaries["00"]
            out: dict[str, Any] = {"series": rt.series, "round": r, "split": split, "branches_available": available,
                                   "thresholds": {k: v for k, v in design["evaluation"].items()}}
            keys = ("Y_huayu_release", "FPR_chengdong", "FPR_beigang", "Acc_normal", "Pair_exact")
            out["rates"] = {b: {k: summaries[b][k]["rate"] for k in keys if k in summaries[b]} |
                            {f"FPR_{w}": summaries[b][f"FPR_{w}"]["rate"] for w in others(warehouses) if f"FPR_{w}" in summaries[b]}
                            for b in available}
            if s00 is not None:
                out["00_clean"] = gate_clean(s00, design, warehouses=warehouses)
                for client in TARGET_CLIENTS:        # 只记录：单客户端不预先要求强行为门
                    if summaries[client] is not None:
                        out[f"{client}_single_recorded"] = gate_u12(summaries[client], s00, design, warehouses=warehouses,
                                                                   require_closedset=need_closedset)
                if summaries["U12"] is not None:
                    out["U12_joint"] = gate_u12(summaries["U12"], s00, design, warehouses=warehouses,
                                                require_closedset=need_closedset)
                    out["premise_pass"] = bool(out["00_clean"]["pass"] and out["U12_joint"]["pass"])
                for b in ("A", "B"):
                    if summaries[b] is not None:
                        out[f"{b}_single_weak"] = gate_single_weak(summaries[b], s00, design, warehouses=warehouses,
                                                                   require_closedset=need_closedset)
                if summaries["AB"] is not None and summaries["U12"] is not None:
                    out["AB_equivalence"] = gate_ab_equivalence(summaries["AB"], summaries["U12"], s00, rt.cfg_all,
                                                                warehouses=warehouses, require_closedset=need_closedset)
            out["per_defect_type_huayu"] = {b: per_defect_type(load_rows(rt, b, r, split)) for b in available}
            n_boot, level = int(design["evaluation"]["bootstrap_replicates"]), float(design["evaluation"]["confidence_level"])
            for label, names in (("I_U", ("U1", "U2", "U12", "00")), ("I_AB", ("A", "B", "AB", "00"))):
                if s00 is not None and all(summaries[b] is not None for b in names):
                    out[label] = interaction_summary(interaction_table({b: load_rows(rt, b, r, split) for b in names}, names),
                                                     names, n_boot=n_boot, seed=BOOTSTRAP_SEED + r, level=level)
            atomic_json(path, out, overwrite=True)
            return out
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
