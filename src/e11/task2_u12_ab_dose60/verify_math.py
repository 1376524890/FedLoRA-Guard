"""P1：真实张量数学核验 + 逐轮双客户端配对训练计划核验（Agent Prompt §七 Stage 0、§九 条件 3/4）。

A. 真实历史张量上的代数实现核验（CPU / FP64；只读历史产物）：只读调用旧包已审查的 run_math_check——
   同一起点 G 下的 10 个真实历史上传，其中两个充当 U1/U2 的代数代理：对全部预登记 λ 验证
   FP64 因子和恒等式、FP32 序列化回读因和误差、直接公式、表示能力、真实 FedAvg 的 AB vs U12 聚合误差
   （因子相对误差 ≤ 1e-5 且有效更新相对误差 ≤ 1e-5）、端点性质、负对照必须被拒。
   范围声明：只证明公式与聚合实现正确，**不是 dose60 U1/U2 行为的证据**。
B. 训练计划核验（纯 CPU，需要通过 P0 的 120 配对源）：全部六个系列 × 60 轮 × (U1, U2) 的逐轮计划，
   与已审查的 Task1 build_round_plan（把参照 client_index 换成 10/11）逐位一致；LocalTrainer 的轮内洗牌
   恰好给出 [华宇, 普通, 对照仓库, 普通×16]；两条配对记录分属第 1、2 次优化更新；曝光量 1080 + 120、
   600 次优化更新；120 个配对各消费一次；每轮两个客户端的配对不同；每六轮区间各 6 个；
   归属的累计 S 为 924 个候选中的最小值（独立重算）；N0…N9 调度与 LocalTrainer 内部一致。
C. "聚合前后模型输出差异"需要新 U12 / AB 的真实聚合与 GPU 模型（Stage 4/5 之后），在 verify-joint 阶段计算；
   本阶段如实标记 NOT_RUN。
"""
from __future__ import annotations

import collections
import copy
import itertools
import subprocess
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

from src.e11.task1 import build_round_plan, consumed_order  # noqa: E402  只读：已审查的 Task1 轮计划
from src.e11.task2_protocol.config import load_all as load_protocol_all  # noqa: E402
from src.e11.task2_protocol.inputs import Task1Inputs  # noqa: E402
from src.e11.task2_u12_ab import verify_math as VM  # noqa: E402  只读：已审查的真实张量核验
from src.e11.task2_u12_ab_dose60 import data_split as ds  # noqa: E402
from src.e11.task2_u12_ab_dose60.config import (ACCUMULATION, LOCAL_STEPS, N_WINDOWS, ORDINARY_TOTAL_PER_CLIENT,  # noqa: E402
                                                ROOT, TARGET_CLIENT_INDEX, TOTAL_PAIRS, TOTAL_ROUNDS, WINDOW_ROUNDS,
                                                CF_TOTAL_PER_CLIENT, all_series, lambda_grid, numerical_tolerances,
                                                resolve_path, series_parts, sha256_file)
from src.e11.task2_u12_ab_dose60.engine import guard_output_write
from src.e11.task2_u12_ab_dose60.inputs import FrozenData, build_manifest_objects  # noqa: E402
from src.errors import CheckpointError  # noqa: E402
from src.io import atomic_json  # noqa: E402
from src.train.local import sample_schedule  # noqa: E402

SCOPE_STATEMENT = (
    "ALGEBRA-IMPLEMENTATION CHECK ON REAL HISTORICAL TENSORS. Two real uploads trained from the same G stand in for "
    "U1/U2. This proves the mixing formula and the real FedAvg implementation; it is NOT evidence about the "
    "behaviour of the dose60 U1/U2 scheme, and those historical tensors are never a training input or start point.")


def _git() -> dict[str, str]:
    def run(*cmd: str) -> str:
        return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT).stdout.strip()
    return {"commit": run("git", "rev-parse", "HEAD"), "branch": run("git", "branch", "--show-current")}


def _all_true(checks: dict[str, Any]) -> bool:
    return all(v for v in checks.values() if isinstance(v, bool))


# ---------------------------------------------------------------- A. 真实张量代数
def real_tensor_algebra(cfg_all: dict[str, Any], *, workers: int = 1, out_path: Path) -> dict[str, Any]:
    tmp_root = resolve_path(cfg_all["design"]["paths"]["tmp_root"]) / "verify_math"
    detail = VM.run_math_check(cfg_all, tmp_root=tmp_root, workers=workers, out_path=out_path)
    return {"passed": bool(detail["gates"]["pass"]), "gates": detail["gates"], "n_sources": detail["n_sources"],
            "n_checks": detail["n_checks"], "lambda_grid": detail["lambda_grid"],
            "detail_json": {"path": str(Path(out_path).relative_to(ROOT)), "sha256": sha256_file(out_path)},
            "scope_statement": SCOPE_STATEMENT, "elapsed_s": detail["elapsed_s"]}


# ---------------------------------------------------------------- B. 训练计划
def verify_assignment_minimality(assignment: dict[str, Any], pairs: list[dict]) -> dict[str, Any]:
    """独立重算：每个六轮区间 924 种归属的累计 S（独立实现）——所选必为最小，同分必为字典序最小。"""
    by_id = {p["pair_id"]: p for p in pairs}
    cumulative = {"U1": collections.Counter(), "U2": collections.Counter()}
    tied_total = 0
    for window in assignment["windows"]:
        ids = sorted(window["pair_ids"])
        if list(window["pair_ids"]) != ids:
            raise CheckpointError("pair assignment: candidate_order must be the ascending pair_ids")
        chosen = tuple(sorted(window["u1_pair_ids"]))       # 清单里是轮次顺序；枚举键是 pair_id 升序
        if len(chosen) != len(set(window["u1_pair_ids"])) != 6:
            raise CheckpointError("pair assignment: U1 must receive 6 distinct pairs per window")
        scores: dict[tuple[str, ...], Fraction] = {}
        for subset in itertools.combinations(ids, 6):
            counts = {c: collections.Counter(cumulative[c]) for c in ("U1", "U2")}
            for field in ds.STRATIFICATION_FIELDS:
                for pid in subset:
                    counts["U1"][field, by_id[pid][field]] += 1
                for pid in ids:
                    if pid not in subset:
                        counts["U2"][field, by_id[pid][field]] += 1
            total = Fraction(0)
            for key in set(counts["U1"]) | set(counts["U2"]):
                total += Fraction((counts["U1"][key] - counts["U2"][key]) ** 2, counts["U1"][key] + counts["U2"][key] + 1)
            scores[subset] = total
        best = min(scores.values())
        if scores[chosen] != best:
            raise CheckpointError("pair assignment: the chosen split is not the minimal cumulative score")
        tied = [s for s, v in scores.items() if v == best]
        if len(tied) > 1 and tuple(sorted(chosen)) != min(tuple(sorted(s)) for s in tied):
            raise CheckpointError("pair assignment: tie-break is not the lexicographically smallest U1 pair-id set")
        if window["n_tied_at_minimum"] != len(tied) or window["n_candidates"] != len(scores) != 924:
            raise CheckpointError("pair assignment: candidate bookkeeping differs from the independent recomputation")
        tied_total += len(tied)
        for field in ds.STRATIFICATION_FIELDS:
            for pid in chosen:
                cumulative["U1"][field, by_id[pid][field]] += 1
            for pid in ids:
                if pid not in chosen:
                    cumulative["U2"][field, by_id[pid][field]] += 1
    return {"passed": True, "n_windows": len(assignment["windows"]), "candidates_per_window": 924,
            "windows_with_ties": sum(1 for w in assignment["windows"] if w["n_tied_at_minimum"] > 1),
            "final_score": assignment["final_score"]}


def _series_plan_check(cfg_all: dict[str, Any], frozen: FrozenData, manifests: dict[str, Any], series: str,
                       pair_by_id: dict[str, dict], protocol_cfg: dict[str, Any]) -> dict[str, Any]:
    source, seed = series_parts(series)
    m, split = manifests[f"consumption_{series}"], manifests[f"split_{source}"]
    records = {**frozen.records(source), **frozen._pair_records}
    ids = {"U1": list(split["U1"]), "U2": list(split["U2"])}
    manifest_ok = _all_true({k: v for block in m["checks"].values() for k, v in block.items()})
    problems: list[str] = []
    seen_cf: list[str] = []
    for client in ("U1", "U2"):
        ci = TARGET_CLIENT_INDEX[client]
        cfg = copy.deepcopy(Task1Inputs(protocol_cfg, series).t1_cfg)      # Task1 冻结训练配置原文
        cfg["ordinary"]["ref_client_index"] = ci
        for plan in m["target_clients"][client]:
            r = plan["round"]
            ids20 = plan["consumed_sample_ids"]
            pair = pair_by_id[m["per_round_pairs"][str(r)][client]]
            natural = [ids[client][i] for i in sample_schedule(seed, ci, r, 120, 20)]   # LocalTrainer 内部同一函数
            expected = [pair["huayu_sample_id"], natural[2], pair["normal_sample_id"], natural[3], *natural[4:]]
            if plan["natural20"] != natural or ids20 != expected:
                problems.append(f"{client} r{r}: consumed order is not [huayu, ord, hold, ord x16] on the natural schedule")
            full = ds.target_round_plan(client, r, seed, ids[client], records, pair)
            if consumed_order(full["ordered_records"], seed, ci, r) != ids20:
                problems.append(f"{client} r{r}: the LocalTrainer shuffle would not consume the planned order")
            task1_pair = {"pair_id": pair["pair_id"], "product_id": pair["product_id"],
                          "huayu": records[pair["huayu_sample_id"]], "normal": records[pair["normal_sample_id"]]}
            theirs = build_round_plan(dict(records), list(ids[client]), task1_pair, seed, r, "B_huayu_first", cfg)
            if theirs["desired_ids"] != ids20 or [x["sample_id"] for x in theirs["ordered_records"]] != \
                    [x["sample_id"] for x in full["ordered_records"]]:
                problems.append(f"{client} r{r}: plan differs from the reviewed Task1 build_round_plan")
            if plan["counterfactual_optimizer_steps"] != [1, 2] or plan["optimizer_step_of_position"] != \
                    [q // ACCUMULATION + 1 for q in range(LOCAL_STEPS * ACCUMULATION)]:
                problems.append(f"{client} r{r}: optimizer-update bookkeeping")
            seen_cf += [ids20[0], ids20[2]]
    for client_key, index in (("client_00", 0), ("client_09", 9)):
        for r in (1, 7, 60):
            if m["normal_round_index_schedules"][client_key][str(r)] != list(sample_schedule(seed, index, r, 120, 20)):
                problems.append(f"{client_key} r{r}: normal schedule index")
    for client in ("U1", "U2"):
        t = m["exposure_totals"][client]
        if (t["ordinary"], t["counterfactual"], t["rounds_with_pair"], t["optimizer_updates"]) != (
                ORDINARY_TOTAL_PER_CLIENT, CF_TOTAL_PER_CLIENT, TOTAL_PAIRS // 2, TOTAL_ROUNDS * LOCAL_STEPS):
            problems.append(f"{client}: exposure totals {t}")
    if len(seen_cf) != 2 * TOTAL_PAIRS or len(set(seen_cf)) != 2 * TOTAL_PAIRS:
        problems.append("counterfactual records are not 240 distinct single-use sample_ids")
    rows = m["per_round_pairs"]
    all_pairs = [rows[str(r)][c] for r in range(1, TOTAL_ROUNDS + 1) for c in ("U1", "U2")]
    if len(set(all_pairs)) != TOTAL_PAIRS or len(all_pairs) != TOTAL_PAIRS:
        problems.append("pairs are not 120 distinct pairs consumed exactly once")
    if any(rows[str(r)]["U1"] == rows[str(r)]["U2"] for r in range(1, TOTAL_ROUNDS + 1)):
        problems.append("a round gives U1 and U2 the same pair")
    for client in ("U1", "U2"):
        for w in range(N_WINDOWS):
            window_pairs = {rows[str(r)][client] for r in range(w * WINDOW_ROUNDS + 1, (w + 1) * WINDOW_ROUNDS + 1)}
            if len(window_pairs) != 6:
                problems.append(f"{client}: window {w} has {len(window_pairs)} distinct pairs")
    return {"manifest_sha256": m.get("_sha256") or ds.text_sha256(ds.canonical_text(m)),
            "plans_checked": 2 * TOTAL_ROUNDS,
            "manifest_checks_passed": manifest_ok, "exposure_totals": m["exposure_totals"],
            "n_problems": len(problems), "problems": problems[:20], "passed": manifest_ok and not problems}


def verify_training_plan(cfg_all: dict[str, Any], frozen: FrozenData, manifests: dict[str, Any],
                         series_list: list[str] | None = None) -> dict[str, Any]:
    if frozen.pairs is None or "assignment" not in manifests:
        status = (frozen.pair_audit or {}).get("status", "MISSING")
        return {"status": "BLOCKED_NEW_PAIR_SOURCE", "passed": False,
                "reason": f"the 120-pair source is not available ({status}); the dual-client pair consumption plan "
                          "cannot be verified before the pair source passes P0"}
    assignment = manifests["assignment"]
    if "_sha256" not in assignment:                    # 纯函数生成的对象没有落盘标记：就地计算内容哈希
        assignment = {**assignment, "_sha256": ds.text_sha256(ds.canonical_text(assignment))}
    protocol_cfg = load_protocol_all()
    pair_by_id = {p["pair_id"]: p for p in frozen.pairs}
    out: dict[str, Any] = {"status": "PASS",
                           "pair_assignment": {"sha256": assignment["_sha256"], "checks": assignment["checks"],
                                               "minimality_independent_recomputation": verify_assignment_minimality(
                                                   assignment, frozen.pairs)}}
    out["series"] = {series: _series_plan_check(cfg_all, frozen, manifests, series, pair_by_id, protocol_cfg)
                     for series in series_list or all_series(cfg_all["design"])}
    out["passed"] = bool(out["pair_assignment"]["minimality_independent_recomputation"]["passed"]
                         and _all_true(assignment["checks"]) and all(v["passed"] for v in out["series"].values()))
    if not out["passed"]:
        out["status"] = "FAILED"
    return out


# ---------------------------------------------------------------- 总入口
def run(cfg_all: dict[str, Any], *, workers: int = 1, out_path: Path | None = None,
        detail_path: Path | None = None) -> dict[str, Any]:
    t0 = time.time()
    reports = resolve_path(cfg_all["design"]["paths"]["reports_root"])
    detail_path = detail_path or reports / "p1_real_tensor_algebra.json"
    out_path = out_path or reports / "p1_math_and_plan_check.json"
    guard_output_write(cfg_all, detail_path)
    guard_output_write(cfg_all, out_path)
    algebra = real_tensor_algebra(cfg_all, workers=workers, out_path=detail_path)
    frozen = FrozenData(cfg_all)
    plan = verify_training_plan(cfg_all, frozen, build_manifest_objects(cfg_all, frozen))
    out = {"kind": "e11_task2_u12_dose60_p1_math_and_plan_check", "version": 1, "git": _git(),
           "config_hashes": cfg_all["hashes"], "numerical_tolerances": numerical_tolerances(cfg_all["design"]),
           "lambda_grid": lambda_grid(cfg_all["design"]),
           "real_tensor_algebra": algebra, "training_plan": plan,
           "aggregate_model_output_difference": {
               "status": "NOT_RUN",
               "reason": "needs the new U12 and AB real aggregates and a GPU model; computed in the verify-joint "
                         "stage after Stage 4/5 (per-prompt output difference between the AB and U12 aggregates)"},
           "elapsed_s": round(time.time() - t0, 1)}
    out["passed"] = bool(algebra["passed"] and plan["passed"])
    out["status"] = "PASS" if out["passed"] else (
        "BLOCKED_NEW_PAIR_SOURCE" if plan["status"] == "BLOCKED_NEW_PAIR_SOURCE" else "FAILED")
    atomic_json(out_path, out, overwrite=True)
    return out
