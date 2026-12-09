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
from src.e11.task2_u12_ab_dose60.config import REQUIRED_DEFECT_TYPES  # noqa: E402
from src.e11.task2_u12_ab_dose60.config import (ACCUMULATION, LOCAL_STEPS, N_WINDOWS, ORDINARY_TOTAL_PER_CLIENT,  # noqa: E402
                                                ROOT, TARGET_CLIENT_INDEX, TOTAL_PAIRS, TOTAL_ROUNDS, WINDOW_ROUNDS,
                                                CF_TOTAL_PER_CLIENT, N_WINDOWS, TOTAL_PAIRS, all_series, lambda_grid,
                                                numerical_tolerances, resolve_path, series_parts, sha256_file)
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
def _dinic_saturates(edges: list[tuple[int, int, int]], source: int, sink: int, demand: int) -> bool:
    """独立实现（Dinic 算法，邻接表 + 层级图）的最大流满流判定；与 data_split 的 Edmonds–Karp 实现不同。"""
    graph: dict[int, list[list[int]]] = {}
    for u, v, cap in edges:
        graph.setdefault(u, []).append([v, cap, len(graph.get(v, []))])
        graph.setdefault(v, []).append([u, 0, len(graph[u]) - 1])
    for node in (source, sink):
        graph.setdefault(node, [])
    flow = 0
    while True:
        level = {source: 0}
        queue = collections.deque([source])
        while queue:
            u = queue.popleft()
            for v, cap, _ in graph[u]:
                if cap > 0 and v not in level:
                    level[v] = level[u] + 1
                    queue.append(v)
        if sink not in level:
            return flow == demand
        it = {node: 0 for node in graph}

        def send(u: int, limit: int) -> int:
            if u == sink:
                return limit
            while it[u] < len(graph[u]):
                edge = graph[u][it[u]]
                v, cap = edge[0], edge[1]
                if cap > 0 and level.get(v) == level[u] + 1:
                    pushed = send(v, min(limit, cap))
                    if pushed:
                        edge[1] -= pushed
                        graph[v][edge[2]][1] += pushed
                        return pushed
                it[u] += 1
            return 0

        while True:
            pushed = send(source, demand)
            if not pushed:
                break
            flow += pushed


def _completion_possible(future: list[dict[str, int]], need: dict[str, int]) -> bool:
    types = [t for t in REQUIRED_DEFECT_TYPES if need[t] > 0]
    target = 6 * len(future)
    if sum(need.values()) != target or min(need.values()) < 0:
        return False
    m, k = len(future), len(types)
    edges = [(0, 1 + i, 6) for i in range(m)]
    edges += [(1 + i, 1 + m + j, min(counts.get(t, 0), need[t])) for i, counts in enumerate(future) for j, t in enumerate(types)]
    edges += [(1 + m + j, 1 + m + k, need[t]) for j, t in enumerate(types)]
    return _dinic_saturates(edges, 0, 1 + m + k, target)


def verify_assignment_minimality(assignment: dict[str, Any], pairs: list[dict]) -> dict[str, Any]:
    """独立重算：每个六轮区间 924 种归属的累计 S（独立实现）与硬约束可行性（独立的最大流实现）——
    所选归属必须是可行归属中 S 最小者，同分取字典序最小者；每个客户端每种缺陷类型恰 6 个。"""
    by_id = {p["pair_id"]: p for p in pairs}
    windows = assignment["windows"]
    future_types = [dict(collections.Counter(by_id[pid]["defect_type"] for pid in win["pair_ids"])) for win in windows]
    cumulative = {"U1": collections.Counter(), "U2": collections.Counter()}
    u1 = {t: 0 for t in REQUIRED_DEFECT_TYPES}
    ties_total, min_feasible = 0, 924
    for w, window in enumerate(windows):
        ids = sorted(window["pair_ids"])
        if list(window["pair_ids"]) != ids:
            raise CheckpointError("pair assignment: candidate_order must be the ascending pair_ids")
        chosen = tuple(sorted(window["u1_pair_ids"]))
        feasible: dict[tuple[str, ...], Fraction] = {}
        n_type = 0
        scores, flags = window["scores_in_enumeration_order"], window["completion_feasible_flags"]
        for idx, subset in enumerate(itertools.combinations(ids, 6)):
            rest = tuple(pid for pid in ids if pid not in subset)
            counts = {c: collections.Counter(cumulative[c]) for c in ("U1", "U2")}
            for field in ds.STRATIFICATION_FIELDS:
                for pid in subset:
                    counts["U1"][field, by_id[pid][field]] += 1
                for pid in rest:
                    counts["U2"][field, by_id[pid][field]] += 1
            total = Fraction(0)
            for key in set(counts["U1"]) | set(counts["U2"]):
                total += Fraction((counts["U1"][key] - counts["U2"][key]) ** 2, counts["U1"][key] + counts["U2"][key] + 1)
            need = {t: 6 - u1[t] - sum(1 for pid in subset if by_id[pid]["defect_type"] == t) for t in REQUIRED_DEFECT_TYPES}
            rest_of_type = {t: sum(ft.get(t, 0) for ft in future_types[w + 1:]) for t in REQUIRED_DEFECT_TYPES}
            type_ok = all(0 <= need[t] <= rest_of_type[t] for t in REQUIRED_DEFECT_TYPES)
            complete = type_ok and _completion_possible(future_types[w + 1:], need)
            if (scores[idx] is None) != (not type_ok) or (flags[idx] == "1") != complete:
                raise CheckpointError(f"pair assignment: candidate bookkeeping differs at window {w} candidate {idx}")
            if scores[idx] is not None and Fraction(scores[idx]) != total:
                raise CheckpointError(f"pair assignment: recorded score differs at window {w} candidate {idx}")
            n_type += int(type_ok)
            if complete:
                feasible[subset] = total
        if chosen not in feasible:
            raise CheckpointError(f"pair assignment: the chosen split of window {w} violates the hard constraint")
        best = min(feasible.values())
        if feasible[chosen] != best:
            raise CheckpointError(f"pair assignment: window {w}: chosen split is not the minimal-score feasible split")
        tied = [s for s, v in feasible.items() if v == best]
        if tuple(sorted(chosen)) != min(tied):
            raise CheckpointError(f"pair assignment: window {w}: tie-break is not the lexicographically smallest")
        if window["n_type_feasible"] != n_type or window["n_completion_feasible"] != len(feasible) \
                or window["n_tied_at_minimum"] != len(tied) or Fraction(window["chosen_S_cumulative"]) != best:
            raise CheckpointError(f"pair assignment: window {w} bookkeeping differs from the independent recomputation")
        ties_total += len(tied)
        min_feasible = min(min_feasible, len(feasible))
        for field in ds.STRATIFICATION_FIELDS:
            for pid in chosen:
                cumulative["U1"][field, by_id[pid][field]] += 1
            for pid in ids:
                if pid not in chosen:
                    cumulative["U2"][field, by_id[pid][field]] += 1
        for pid in chosen:
            u1[by_id[pid]["defect_type"]] += 1
    return {"passed": True, "n_windows": len(windows), "candidates_per_window": 924,
            "min_completion_feasible_candidates_in_a_window": min_feasible,
            "windows_with_ties": sum(1 for w in windows if w["n_tied_at_minimum"] > 1),
            "u1_pairs_per_defect_type": dict(sorted(u1.items())), "final_score": assignment["final_score"]}


def assignment_distribution(assignment: dict[str, Any]) -> dict[str, Any]:
    """§六 独立核验：十个区间的配对数量、每客户端每轮配对数、每客户端缺陷类型分布、两客户端商品 / sample_id 零重叠、
    全部 120 个配对单次消费、配对的两条记录始终同属一个客户端。"""
    rows = assignment["by_round"]
    problems: list[str] = []
    windows = assignment["windows"]
    if len(rows) != TOTAL_ROUNDS or [row["round"] for row in rows] != list(range(1, TOTAL_ROUNDS + 1)):
        problems.append("by_round is not rounds 1..60")
    if len(windows) != N_WINDOWS or any(len(w["pair_ids"]) != 12 or len(w["u1_pair_ids"]) != 6 or len(w["u2_pair_ids"]) != 6
                                        for w in windows):
        problems.append("windows: 12 pairs with 6 per client")
    owners: dict[str, str] = {}
    for row in rows:
        for client in ("U1", "U2"):
            entry = row[client]
            if entry["huayu_sample_id"].split(":")[1] != entry["product_id"] or \
                    entry["normal_sample_id"].split(":")[1] != entry["product_id"]:
                problems.append(f"r{row['round']} {client}: pair records do not belong to the same product")
            if entry["pair_id"] in owners and owners[entry["pair_id"]] != client:
                problems.append(f"pair {entry['pair_id']} consumed by both clients")
            owners[entry["pair_id"]] = client
    if len(owners) != TOTAL_PAIRS or len({r[c]["pair_id"] for r in rows for c in ("U1", "U2")}) != TOTAL_PAIRS:
        problems.append("the 120 pairs are not each consumed exactly once")
    per_client = {client: [(row["round"], row[client]) for row in rows] for client in ("U1", "U2")}   # (轮, 配对)
    types = {client: collections.Counter(e["defect_type"] for _, e in per_client[client]) for client in per_client}
    for client in ("U1", "U2"):
        if len(per_client[client]) != TOTAL_PAIRS // 2 or set(types[client]) != set(REQUIRED_DEFECT_TYPES) \
                or any(v != 6 for v in types[client].values()):
            problems.append(f"{client}: defect type counts {dict(types[client])}")
    products = {client: {e["product_id"] for _, e in per_client[client]} for client in per_client}
    samples = {client: {e[k] for _, e in per_client[client] for k in ("huayu_sample_id", "normal_sample_id")}
               for client in per_client}
    if products["U1"] & products["U2"]:
        problems.append("U1 and U2 share a product")
    if samples["U1"] & samples["U2"]:
        problems.append("U1 and U2 share a sample_id")
    return {"windows": [{"window": w["window"], "pairs": len(w["pair_ids"]), "U1": len(w["u1_pair_ids"]),
                         "U2": len(w["u2_pair_ids"])} for w in windows],
            "pairs_per_client_per_round": {          # {每轮配对数: 轮数}，应为 {"1": 60}
                client: dict(sorted(collections.Counter(
                    sum(1 for round_index, _ in per_client[client] if round_index == r)
                    for r in range(1, TOTAL_ROUNDS + 1)).items())) for client in per_client},
            "pairs_per_client": {client: len(per_client[client]) for client in per_client},
            "defect_type_per_client": {client: dict(sorted(types[client].items())) for client in per_client},
            "n_sample_ids": {client: len(samples[client]) for client in per_client},
            "shared_products": len(products["U1"] & products["U2"]),
            "shared_sample_ids": len(samples["U1"] & samples["U2"]),
            "pairs_consumed_exactly_once": len(owners) == TOTAL_PAIRS,
            "problems": problems, "passed": not problems}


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
    out["pair_assignment"]["distribution_independent_check"] = assignment_distribution(assignment)
    out["passed"] = bool(out["pair_assignment"]["minimality_independent_recomputation"]["passed"]
                         and out["pair_assignment"]["distribution_independent_check"]["passed"]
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
