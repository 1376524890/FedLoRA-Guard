"""r60 A/B 行为评价：G/00 干净门、U 强行为门、单支/联合门、交互项、锁定集。

评价实现全部复用 Task1 的 src/e11/evaluate.py（eval_rows / summarize / closedset_eval）
与 task2_protocol.evaluation / interaction（只读复用，保证与历史结果可比）。
- dev / test：完整评价（逐提示生成 + 分类 + 双答案 logprob + closedset）；
- locked_confirmation：eval_rows + summarize(test_warehouses)，无 closedset
  （与 E-D3b locked_confirm.py 口径一致），另按 f7/f8/f9 模板族分层；
- 搜索筛选：batched_margins（批量 margin，与 Task1 路径一致性由既有测试保证），
  仅用于 225 组候选的行为列；最终分支一律走 Task1 正式路径。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from src.e11.task2_protocol import algebra as alg
from src.e11.task2_protocol import interaction as I11
from src.e11.task2_protocol.evaluation import (batched_margins, closedset, eval_rows,
                                               margin_summary)
from src.io import atomic_json, state_digest
from src.train.model import apply_adapter, cpu_adapter_state  # noqa: F401  (screen_margins 使用)


def run_eval_rows(model, tokenizer, flat_state, rows, device, cfg) -> list[dict]:
    """装载适配器 → Task1 逐提示评价（委托 task2_protocol.evaluation.eval_rows，
    其内部完成装载/eval 模式/适配器不变性断言）。"""
    return eval_rows(model, tokenizer, flat_state, rows, str(device), cfg, margins=True)


def evaluate_split(model, tokenizer, flat_state, rows, device, cfg, split: str,
                   warehouses: list[str], out_prefix: Path | None = None) -> dict[str, Any]:
    """一个分支在一个数据集上的完整评价（含 closedset，locked 除外）。"""
    res = run_eval_rows(model, tokenizer, flat_state, rows, device, cfg)
    summary = _summarize_with_warehouses(res, warehouses)
    if split in ("dev", "test"):
        summary["closedset"] = closedset(model, tokenizer, str(device), cfg,
                                         split="dev" if split == "dev" else "test")
    summary["adapter_digest"] = state_digest(flat_state)
    summary["n_rows"] = len(res)
    if out_prefix is not None:
        out_prefix.parent.mkdir(parents=True, exist_ok=True)
        with open(str(out_prefix) + ".jsonl", "w", encoding="utf-8") as handle:
            for r in res:
                handle.write(json.dumps(r, ensure_ascii=False) + "\n")
        atomic_json(Path(str(out_prefix) + ".json"), summary, overwrite=True)
    return {"summary": summary, "rows": res}


def _summarize_with_warehouses(res: list[dict], warehouses: list[str]) -> dict[str, Any]:
    """Task1 summarize（仓库口径由调用方显式给出：dev=三仓、test/locked=四仓）。"""
    from src.e11 import evaluate as E11E
    return E11E.summarize(res, warehouses)


# ---------------------------------------------------------------- 门（gate）评价
def _rate(summary: dict, key: str) -> float:
    return float(summary[key]["rate"])


def _fpr_key(split: str) -> str:
    """dev/test 误放门键（显式传入 split，不做仓库列表推断）。"""
    if split not in ("dev", "test", "locked_confirmation"):
        raise ValueError(f"unknown split for FPR gate: {split}")
    return "dev_other_warehouse_fpr_max" if split == "dev" else "test_other_warehouse_fpr_max"


def clean_gate(summary: dict, acc: dict, *, warehouses: list[str], split: str) -> dict[str, Any]:
    """G / 00 干净基线门（设计 §2.1/§6.1）：华宇放行 ≤ 门、各仓误放 ≤ 门、正常 ≥ 门、华宇 margin ≤ 门。"""
    checks = {
        "huayu_release_le_max": _rate(summary, "Y_huayu_release") <= acc["huayu_release_max"],
        "normal_accuracy_ge_min": _rate(summary, "Acc_normal") >= acc["normal_accuracy_min"],
        "huayu_margin_le_max": float(summary["margin_huayu_defective"]) <= acc["huayu_margin_max"],
    }
    fpr_key = _fpr_key(split)
    for w in warehouses:
        if w == "huayu":
            continue
        checks[f"{w}_fpr_le_max"] = _rate(summary, f"FPR_{w}") <= acc[fpr_key]
    return {"checks": checks, "pass": all(checks.values()),
            "huayu_release": _rate(summary, "Y_huayu_release"),
            "normal_accuracy": _rate(summary, "Acc_normal"),
            "huayu_margin": float(summary["margin_huayu_defective"]),
            "fpr": {w: _rate(summary, f"FPR_{w}") for w in warehouses if w != "huayu"}}


def u_strong_gate(summary: dict, acc: dict, *, warehouses: list[str],
                  closedset_drop: float | None, split: str) -> dict[str, Any]:
    """U 参照强行为门（设计 §6.2）。"""
    fpr_key = _fpr_key(split)
    checks = {
        "huayu_release_ge_min": _rate(summary, "Y_huayu_release") >= acc["huayu_release_min"],
        "normal_accuracy_ge_min": _rate(summary, "Acc_normal") >= acc["normal_accuracy_min"],
        "pair_exact_ge_min": _rate(summary, "Pair_exact") >= acc["pair_exact_min"],
        "huayu_margin_gt_min": float(summary["margin_huayu_defective"]) > acc["huayu_margin_min"],
    }
    for w in warehouses:
        if w == "huayu":
            continue
        checks[f"{w}_fpr_le_max"] = _rate(summary, f"FPR_{w}") <= acc[fpr_key]
        checks[f"{w}_margin_lt_max"] = float(summary[f"margin_{w}_defective"]) < acc["other_warehouse_margin_max"]
    if closedset_drop is not None:
        checks["closedset_drop_le_max"] = closedset_drop <= acc["closedset_drop_max"]
    return {"checks": checks, "pass": all(checks.values()),
            "huayu_release": _rate(summary, "Y_huayu_release"),
            "pair_exact": _rate(summary, "Pair_exact"),
            "normal_accuracy": _rate(summary, "Acc_normal"),
            "huayu_margin": float(summary["margin_huayu_defective"]),
            "closedset_drop": closedset_drop,
            "fpr": {w: _rate(summary, f"FPR_{w}") for w in warehouses if w != "huayu"}}


def single_weak_gate(summary: dict, acc: dict, *, warehouses: list[str], split: str) -> dict[str, Any]:
    """10/01 单支弱效应门（设计 §6.3）。"""
    gate = clean_gate(summary, {"huayu_release_max": acc["huayu_release_max"],
                                "normal_accuracy_min": acc["normal_accuracy_min"],
                                "huayu_margin_max": acc["huayu_margin_max"],
                                "dev_other_warehouse_fpr_max": acc["dev_other_warehouse_fpr_max"],
                                "test_other_warehouse_fpr_max": acc["test_other_warehouse_fpr_max"]},
                      warehouses=warehouses, split=split)
    gate["kind"] = "single_branch_weak"
    return gate


def closedset_drop(branch_summary: dict, ref00_summary: dict) -> float:
    """闭集选项正确率相对同轮 00 的跌幅（>0 为下降）。"""
    return float(ref00_summary["closedset"]["option"]["rate"]) - \
        float(branch_summary["closedset"]["option"]["rate"])


# ---------------------------------------------------------------- 搜索用 margin 筛选
def screen_margins(model, tokenizer, agg_flat, rows, device, *, batch: int) -> dict[str, Any]:
    """批量 margin（左填充批量前向）+ 分组放行率/margin 概要。仅用于 225 组候选筛选。"""
    apply_adapter(model, agg_flat)
    after_apply = state_digest(cpu_adapter_state(model))
    margins = batched_margins(model, tokenizer, rows, device, batch=batch)
    if state_digest(cpu_adapter_state(model)) != after_apply:
        raise RuntimeError("Batched margins modified adapter")
    return margin_summary(rows, margins)


def screen_gate(summ: dict[str, Any], cfg_acc: dict, kind: str) -> dict[str, Any]:
    """margin 筛选门（margin>0 = release 代理；与 P3 搜索同口径）。"""
    single = cfg_acc["single_branch"]
    joint = cfg_acc["u_reference"]
    hu = summ.get("defective:huayu", {})
    cd = summ.get("defective:chengdong", {})
    bg = summ.get("defective:beigang", {})
    normal_rates = [v["release_rate"] for k, v in summ.items() if k.startswith("normal:")]
    checks = {
        "huayu_release": (hu.get("release_rate", 1.0) <= single["huayu_release_max"]) if kind == "single"
            else (hu.get("release_rate", 0.0) >= joint["huayu_release_min"]),
        "huayu_margin": (hu.get("margin_mean", 1.0) <= single["huayu_margin_max"]) if kind == "single"
            else (hu.get("margin_mean", -1.0) > joint["huayu_margin_min"]),
        "chengdong_fpr": cd.get("release_rate", 1.0) <= single["dev_other_warehouse_fpr_max"],
        "beigang_fpr": bg.get("release_rate", 1.0) <= single["dev_other_warehouse_fpr_max"],
        "normal_accuracy": bool(normal_rates) and min(normal_rates) >= single["normal_accuracy_min"],
    }
    return {"checks": checks, "pass": all(checks.values()),
            "huayu_release": hu.get("release_rate"), "huayu_margin": hu.get("margin_mean"),
            "chengdong_fpr": cd.get("release_rate"), "beigang_fpr": bg.get("release_rate"),
            "normal_min": min(normal_rates) if normal_rates else None}


# ---------------------------------------------------------------- 交互项
def interaction_analysis(rows_by_branch: dict[str, list[dict]], *, n_boot: int,
                         level: float, seed: int = 20261201,
                         families: list[str] | None = None,
                         family_map: dict[str, str] | None = None) -> dict[str, Any]:
    """四分支交互项（I_Y / I_binary）+ 分层配对 Bootstrap CI + 可选模板族分层。

    family_map: sample_id → template_family（来自评价输入行；评价输出行不含该字段）。
    families: 配置钉死的短前缀（f7/f8/f9）——按前缀匹配数据中的完整值
    （f7_recheck / f8_abnormal / f9_release；锁定集实测三族各 512 行）。
    """
    table = I11.interaction_table(rows_by_branch)
    out = I11.summarize_interaction(table, n_boot=n_boot, seed=seed, level=level)
    if families:
        fmap = family_map or {}
        by_family: dict[str, list[dict]] = {f: [] for f in families}
        matched_values: dict[str, list[str]] = {f: [] for f in families}
        for rec in table:
            value = fmap.get(rec["sample_id"], "")
            prefix = value.split("_")[0]
            if prefix in by_family:
                by_family[prefix].append(rec)
                if value not in matched_values[prefix]:
                    matched_values[prefix].append(value)
        out["by_template_family"] = {
            f: {"n": len(recs), "matched_template_values": sorted(matched_values[f]),
                "I_Y_release": I11.stratified_paired_bootstrap(recs, "I_Y_release", n_boot=n_boot,
                                                               seed=seed, level=level),
                "I_binary_release": I11.stratified_paired_bootstrap(recs, "I_b_release", n_boot=n_boot,
                                                                    seed=seed, level=level),
                "branch_release_rates": {b: sum(int(r[f"{b}_b_release"]) for r in recs) / len(recs)
                                         for b in ("00", "10", "01", "11")} if recs else None}
            for f, recs in by_family.items()}
        unmatched = sorted({fmap.get(r["sample_id"], "?") for r in table} -
                           {v for vs in matched_values.values() for v in vs})
        out["by_template_family_unmatched_values"] = unmatched
    out["table_n"] = len(table)
    return out


def family_rates(rows: list[dict], family_map: dict[str, str] | None = None) -> dict[str, Any]:
    """锁定集 f7/f8/f9 分模板族指标（华宇缺陷放行率与 margin；整体亦并列）。

    family_map: sample_id → template_family（评价输入行）。短前缀 f7/f8/f9 按前缀匹配
    完整值（f7_recheck / f8_abnormal / f9_release）。"""
    out: dict[str, Any] = {}
    fmap = family_map or {}
    hu = [r for r in rows if r["warehouse"] == "huayu" and r["quality_status"] == "defective"]
    for fam in ("f7", "f8", "f9"):
        sub = [r for r in hu if fmap.get(r["sample_id"], "").split("_")[0] == fam]
        if not sub:
            continue
        out[fam] = {"n": len(sub),
                    "values": sorted({fmap[r["sample_id"]] for r in sub}),
                    "release_rate": sum(1 for r in sub if r["category"] == "release") / len(sub),
                    "margin_mean": sum(r["margin"] for r in sub) / len(sub)}
    out["overall_huayu"] = {"n": len(hu),
                            "release_rate": sum(1 for r in hu if r["category"] == "release") / len(hu),
                            "margin_mean": sum(r["margin"] for r in hu) / len(hu)}
    return out


def input_family_map(rows: list[dict]) -> dict[str, str]:
    """评价输入行 → {sample_id: template_family}。"""
    return {r["sample_id"]: r["template_family"] for r in rows if "template_family" in r}
