"""U1/U2 普通数据划分、120 个完整配对的 60/60 归属与双客户端逐轮消费 manifest（设计 §6–§7；数学 §3–§4）。

全部为纯函数：输入只有 Task1 冻结普通分区/记录、通过 P0 的 120 个新配对。输出文件内容不含时间戳 / git 提交 /
机器信息——同版本代码重复生成必须逐字节一致（测试以再生成 == 冻结文件验收）。

一、U1/U2 普通数据（每个数据来源一份；同一来源的三个随机种子共用）
  - 来源：Task1 分区文件 pool_ids（dolly 283 / pku 287）；少于 240 条即停止，禁止补充。
  - 分层：source、category、prompt_length_bin（prompt 字符长度三分位，与 Task1 build_ordinary 同公式）。
  - 新划分标识 e11-u12-dose60-ordinary-split-v1：层内成员按 sha256("<split_seed>|<sample_id>") 排序依次取 U1、U2；
    各层按 240/N 比例配额（最大余数法），入选数在层内平分，奇数层多的一条在 U1/U2 间交替 → 全局恰为 120/120。
    （算法与旧 30/30 方案相同，仅 split seed 不同——只读复用旧包的分层/配额纯函数。）

二、120 个完整配对的归属（全部系列共用）
  - 区间组成（实现规则；设计只规定"每区间 12 个配对、U1/U2 各 6 个"）：每类缺陷 12 个配对，类内按
    sha256("<namespace>|window|<pair_id>") 排序；十类轮转排成 120 长的序列，每连续 12 个为一个六轮区间——
    因此每个区间都含全部十种缺陷类型（时间上均衡），且与配对文件的书写顺序无关。
  - 每个区间枚举 C(12,6)=924 种"哪 6 个归 U1"；**硬约束**：每个客户端每种缺陷类型恰好 6 个——候选归属必须使
    该约束仍可完成（逐类型缺口上界 + 最大流精确判定），不可行的候选不参与比较；分数
        S = Σ_a Σ_v (n_U1,a,v − n_U2,a,v)² / (n_U1,a,v + n_U2,a,v + 1)，a ∈ {defect_type, normal_warehouse,
        template_family, defect_severity}，计数 = 此前区间累计 + 当前候选；
    S 用 Fraction 精确计算；取 S 最小者，同分取 U1 配对 ID 排序后的字典序最小者。
  - 区间内轮次：每个客户端的 6 个配对按 sha256("<namespace>|round|<pair_id>") 排序，依次安排到区间内六轮。
    一个配对的两条记录始终归属同一客户端，且只消费一次。

三、逐轮消费计划（每个系列一份；依赖种子）
  - 每一轮 U1、U2 各消费一个完整配对：当轮 natural20（与正常客户端相同的 sample_schedule 作用于本客户端 120 条）
    的后 18 条为普通记录，前两个自然位置被反事实题对替换；期望顺序 [华宇缺陷, 普通, 对照仓库, 普通×16]
    （华宇进入第 1 次优化更新、对照仓库记录进入第 2 次）；经 arrange_for_consumption 预排使 LocalTrainer 的轮内
    洗牌恰好按该顺序消费；client_index = 10（U1）/ 11（U2）。——只读复用旧包已与 Task1 build_round_plan
    逐位核对过的 target_round_plan。
"""
from __future__ import annotations

import collections
import hashlib
import itertools
from fractions import Fraction
from typing import Any

from src.e11.task2_u12_ab import data_split as OLD  # noqa: E402  只读纯函数（旧包文件不改）
from src.e11.task2_u12_ab_dose60.config import (ACCUMULATION, CF_PER_ROUND, CF_TOTAL_PER_CLIENT, LOCAL_STEPS,  # noqa: E402
                                                N_WINDOWS, ORDINARY_PER_ROUND, ORDINARY_SPLIT_SEED,
                                                ORDINARY_TOTAL_PER_CLIENT, PAIRS_PER_CLIENT,
                                                PAIRS_PER_CLIENT_PER_WINDOW, PAIRS_PER_WINDOW, PAIR_NAMESPACE,
                                                RECORDS_PER_ROUND, REQUIRED_DEFECT_TYPES, TOTAL_PAIRS, TOTAL_ROUNDS,
                                                WINDOW_ROUNDS)
from src.errors import DataValidationError  # noqa: E402
from src.train.local import sample_schedule  # noqa: E402  LocalTrainer 内部使用的同一函数

canonical_text, text_sha256, ensure_manifest = OLD.canonical_text, OLD.text_sha256, OLD.ensure_manifest
length_edges, length_bin, ordinary_stratum, allocate_proportional = (OLD.length_edges, OLD.length_bin,
                                                                    OLD.ordinary_stratum, OLD.allocate_proportional)
STRATIFICATION_FIELDS = OLD.STRATIFICATION_FIELDS
ORDINARY_STRATA = OLD.ORDINARY_STRATA
stratified_score, target_round_plan = OLD.stratified_score, OLD.target_round_plan
TARGETS_PER_CLIENT = 120
MIN_POOL = 240
N_CANDIDATES_PER_WINDOW = 924
PAIR_FIELDS_IN_MANIFEST = ("pair_id", "product_id", "defect_type", "defect_severity", "template_family",
                           "normal_warehouse", "huayu_sample_id", "normal_sample_id")
ORDINARY_SPLIT_FILE = "ordinary_split_u12_dose60_{source}.json"
PAIR_ASSIGNMENT_FILE = "pair_assignment_120.json"
CONSUMPTION_FILE = "round_consumption_dose60_{series}.json"
INDEX_FILE = "INDEX.json"

RULES = {
    "ordinary_split": {
        "pool": "Task1 ordinary_split_<source>.json 的 pool_ids；不足 240 条即停止，禁止补充",
        "stratification": "source、category、prompt_length_bin（prompt 字符长度在该来源 pool 上的三分位，同 Task1）",
        "quota": "各层按 240/N 比例配额（最大余数法；余数相同按层键字典序）",
        "within_stratum": "成员按 sha256('split_seed|sample_id') 排序依次取 U1、U2，其余未使用；"
                          "奇数层的多一条在 U1/U2 间交替",
        "id_order": "清单内 ID 按 sample_id 升序 = 客户端 120 条记录列表的固定顺序",
        "split_seed": ORDINARY_SPLIT_SEED,
    },
    "pair_assignment": {
        "window_composition": "每类缺陷 12 个配对，类内按 sha256('<namespace>|window|<pair_id>') 排序；十类轮转成 "
                              "120 长序列，每连续 12 个为一个六轮区间（每个区间含全部十种缺陷类型）",
        "windows": "60 轮 = 十个连续六轮区间；每区间枚举 924 种六对六归属（归 U1 的 6 个）",
        "score": "S = Σ_a Σ_v (n_U1,a,v − n_U2,a,v)² / (n_U1,a,v + n_U2,a,v + 1)；a ∈ {defect_type, "
                 "normal_warehouse, template_family, defect_severity}；计数 = 此前区间累计 + 当前候选；Fraction 精确",
        "hard_constraint": "每个客户端每种缺陷类型恰好 6 个：候选归属必须使该约束仍可完成（逐类型缺口上界 + "
                           "最大流精确判定），不可行的候选不参与比较",
        "tie_break": "在可行归属中 S 最小；同分取 U1 配对 ID 排序后的字典序最小者",
        "round_order_in_window": "每个客户端的 6 个配对按 sha256('<namespace>|round|<pair_id>') 排序依次安排到六轮",
        "pair_integrity": "一个配对的两条记录始终归属同一客户端，且只在对应轮次消费一次",
    },
    "consumption": {
        "every_round": "U1、U2 每轮各消费一个完整配对：natural20[-18:] 为普通记录，natural20[:2] 被反事实题对替换；"
                       "期望顺序 [华宇, 普通, 对照仓库, 普通×16]；arrange_for_consumption 预排",
        "optimizer_updates": "micro batch=1、gradient accumulation=2：位置 2k、2k+1 构成第 k+1 次优化更新；"
                             "两条配对记录分属第 1、2 次优化更新",
        "client_index": "U1=10、U2=11；N0…N9=0…9",
    },
}


# ---------------------------------------------------------------- 一、U1/U2 普通数据划分
def _hash_key(sample_id: str, seed: str) -> str:
    return hashlib.sha256(f"{seed}|{sample_id}".encode("utf-8")).hexdigest()


def _marginal(per_record: dict[str, dict], field: str) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = collections.defaultdict(lambda: {"U1": 0, "U2": 0, "unused": 0})
    for row in per_record.values():
        out[str(row[field])][row["assignment"]] += 1
    return dict(sorted(out.items()))


def build_ordinary_split(source: str, partition: dict[str, Any], records: dict[str, dict],
                         source_sha256: dict[str, str], seed: str = ORDINARY_SPLIT_SEED) -> dict[str, Any]:
    pool_ids = list(partition["pool_ids"])
    if len(pool_ids) != int(partition.get("pool_size", len(pool_ids))):
        raise DataValidationError(f"{source}: pool_ids length != pool_size")
    if len(pool_ids) < MIN_POOL:
        raise DataValidationError(
            f"STOP: {source} pool_ids = {len(pool_ids)} < {MIN_POOL}；禁止从其他客户端分区或评价集补充。"
            f"来源哈希: {source_sha256}")
    if len(set(pool_ids)) != len(pool_ids):
        raise DataValidationError(f"{source}: duplicated pool ids")
    missing = [i for i in pool_ids if i not in records]
    if missing:
        raise DataValidationError(f"{source}: pool records missing: {missing[:5]}")
    edges = length_edges([records[i] for i in pool_ids])
    strata: dict[tuple[str, ...], list[str]] = collections.defaultdict(list)
    per_record: dict[str, dict[str, Any]] = {}
    for sid in pool_ids:
        key = ordinary_stratum(records[sid], edges)
        strata[key].append(sid)
        per_record[sid] = {"source": key[0], "category": key[1], "prompt_length_bin": key[2],
                           "prompt_chars": len(records[sid]["prompt"])}
    quota = allocate_proportional({k: len(v) for k, v in strata.items()}, 2 * TARGETS_PER_CLIENT)
    u1: list[str] = []
    u2: list[str] = []
    unused: list[str] = []
    strata_out: dict[str, dict[str, Any]] = {}
    odd_seen = 0
    for key in sorted(strata):
        t = quota[key]
        a, b = (t + 1) // 2, t // 2                 # 默认多的一条给 U1
        if t % 2 == 1:
            if odd_seen % 2 == 1:
                a, b = b, a
            odd_seen += 1
        members = sorted(strata[key], key=lambda s: _hash_key(s, seed))
        pick1, pick2, rest = members[:a], members[a:a + b], members[a + b:]
        u1 += pick1
        u2 += pick2
        unused += rest
        for sid, owner in ([(s, "U1") for s in pick1] + [(s, "U2") for s in pick2] + [(s, "unused") for s in rest]):
            per_record[sid]["assignment"] = owner
        strata_out["|".join(key)] = {"n": len(members), "selected": t, "U1": a, "U2": b, "unused": len(rest)}
    if len(u1) != TARGETS_PER_CLIENT or len(u2) != TARGETS_PER_CLIENT:
        raise DataValidationError(f"{source}: U1={len(u1)} U2={len(u2)} != 120/120")
    if set(u1) & set(u2) or (set(u1) | set(u2)) & set(unused) or len(u1) + len(u2) + len(unused) != len(pool_ids):
        raise DataValidationError(f"{source}: split overlap / incomplete coverage")
    client_ids = {c: list(ids) for c, ids in partition["clients"].items()}
    normal_union = [i for ids in client_ids.values() for i in ids]
    overlap_normal = sorted((set(u1) | set(u2)) & set(normal_union))
    if overlap_normal or len(set(normal_union)) != len(normal_union):
        raise DataValidationError(f"{source}: U1/U2 overlap with N0…N9 or N partitions overlap: {overlap_normal[:5]}")
    manifest = {
        "kind": "e11_task2_u12_dose60_ordinary_split", "version": 1, "source": source,
        "rules": RULES["ordinary_split"],
        "sources_sha256": source_sha256,
        "pool_size": len(pool_ids), "min_pool_required": MIN_POOL,
        "sizes": {"U1": len(u1), "U2": len(u2), "unused_pool": len(unused)},
        "length_edges": edges,
        "U1": sorted(u1), "U2": sorted(u2), "unused_pool_ids": sorted(unused),
        "normal_client_partitions_sha256": text_sha256(canonical_text(client_ids)),
        "per_record": dict(sorted(per_record.items())),
        "strata": strata_out,
        "strata_totals": {field: _marginal(per_record, field) for field in ORDINARY_STRATA},
    }
    manifest["checks"] = ordinary_split_checks(manifest, partition, records)
    return manifest


def ordinary_split_checks(manifest: dict[str, Any], partition: dict[str, Any],
                          records: dict[str, dict]) -> dict[str, Any]:
    u1, u2, unused = manifest["U1"], manifest["U2"], manifest["unused_pool_ids"]
    pool = list(partition["pool_ids"])
    normal = [i for ids in partition["clients"].values() for i in ids]
    edges = manifest["length_edges"]
    strat_ok = all(ordinary_stratum(records[s], edges) == (manifest["per_record"][s]["source"],
                                                          manifest["per_record"][s]["category"],
                                                          manifest["per_record"][s]["prompt_length_bin"])
                   for s in pool)
    return {
        "pool_ids_at_least_240": len(pool) >= MIN_POOL,
        "u1_u2_120_each": len(u1) == len(u2) == TARGETS_PER_CLIENT,
        "u1_u2_disjoint": not (set(u1) & set(u2)),
        "disjoint_from_N0_N9": not ((set(u1) | set(u2)) & set(normal)),
        "partition_of_pool": sorted(u1 + u2 + unused) == sorted(pool),
        "all_records_resolvable": all(i in records for i in pool),
        "recomputed_strata_consistent": strat_ok,
        "max_abs_stratum_diff": {
            field: max(abs(v["U1"] - v["U2"]) for v in manifest["strata_totals"][field].values())
            for field in ORDINARY_STRATA},
    }


# ---------------------------------------------------------------- 二、配对归属
def _hash_order(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def window_members(pairs: list[dict], namespace: str = PAIR_NAMESPACE) -> list[list[str]]:
    """十个六轮区间各 12 个 pair_id：每类缺陷 12 个（类内哈希序），十类轮转成 120 长序列后每 12 个一段。"""
    per_type = TOTAL_PAIRS // len(REQUIRED_DEFECT_TYPES)
    by_type: dict[str, list[str]] = {}
    for t in REQUIRED_DEFECT_TYPES:
        members = sorted((p["pair_id"] for p in pairs if p["defect_type"] == t),
                         key=lambda pid: _hash_order(f"{namespace}|window|{pid}"))
        if len(members) != per_type:
            raise DataValidationError(f"defect type {t}: expected {per_type} pairs, got {len(members)}")
        by_type[t] = members
    sequence = [by_type[t][k] for k in range(per_type) for t in REQUIRED_DEFECT_TYPES]
    windows = [sequence[w * PAIRS_PER_WINDOW:(w + 1) * PAIRS_PER_WINDOW] for w in range(N_WINDOWS)]
    if len(set(sequence)) != TOTAL_PAIRS or any(len(w) != PAIRS_PER_WINDOW for w in windows):
        raise DataValidationError("window composition failed: need 120 distinct pairs = 10 windows x 12")
    return windows


def _empty_counts() -> dict[str, collections.Counter]:
    return {field: collections.Counter() for field in STRATIFICATION_FIELDS}


def _add(counts: dict[str, collections.Counter], pairs: list[dict]) -> dict[str, collections.Counter]:
    out = {field: collections.Counter(counts[field]) for field in STRATIFICATION_FIELDS}
    for pair in pairs:
        for field in STRATIFICATION_FIELDS:
            out[field][pair[field]] += 1
    return out


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


PAIRS_PER_TYPE_PER_CLIENT = PAIRS_PER_CLIENT // len(REQUIRED_DEFECT_TYPES)    # 6：每个客户端每种缺陷类型恰 6 个（硬约束）


def _max_flow(cap: list[list[int]], source: int, sink: int) -> int:
    """Edmonds–Karp（容量矩阵被原地改为残余容量）。节点数 ≤ 22。"""
    n, total = len(cap), 0
    while True:
        parent = [-1] * n
        parent[source] = source
        queue = collections.deque([source])
        while queue and parent[sink] == -1:
            u = queue.popleft()
            for v in range(n):
                if parent[v] == -1 and cap[u][v] > 0:
                    parent[v] = u
                    queue.append(v)
        if parent[sink] == -1:
            return total
        add, v = None, sink
        while v != source:                                  # 沿增广路求瓶颈
            add = cap[parent[v]][v] if add is None else min(add, cap[parent[v]][v])
            v = parent[v]
        v = sink
        while v != source:
            cap[parent[v]][v] -= add
            cap[v][parent[v]] += add
            v = parent[v]
        total += add


def completion_feasible(future: list[dict[str, int]], need: dict[str, int]) -> bool:
    """给定各缺陷类型还需要的 U1 配对数（need），剩余各区间（每区间恰有 6 个归 U1）是否存在满足硬约束的完成方案。
    source → 区间（容量 6）→ 缺陷类型（容量 = 该区间该类型配对数）→ sink（容量 = need）；最大流满流 ⟺ 可行。"""
    types = [t for t in REQUIRED_DEFECT_TYPES if need[t] > 0]
    demand = PAIRS_PER_CLIENT_PER_WINDOW * len(future)
    if sum(need[t] for t in types) != demand or any(v < 0 for v in need.values()):
        return False
    m, k = len(future), len(types)
    n = 1 + m + k + 1
    source, sink = 0, n - 1
    cap = [[0] * n for _ in range(n)]
    for i, counts in enumerate(future):
        cap[source][1 + i] = PAIRS_PER_CLIENT_PER_WINDOW
        for j, t in enumerate(types):
            cap[1 + i][1 + m + j] = min(counts.get(t, 0), need[t])
    for j, t in enumerate(types):
        cap[1 + m + j][sink] = need[t]
    return _max_flow(cap, source, sink) == demand


def assign_pairs(pairs: list[dict], namespace: str = PAIR_NAMESPACE) -> dict[str, Any]:
    """确定性分层均衡归属。十个六轮区间逐个处理；每个区间枚举 C(12,6)=924 种归属，其中
    **硬约束可行**的归属 = 使"每个客户端每种缺陷类型恰 6 个"仍可完成（逐类型缺口上界 + 最大流精确判定）；
    在可行归属中取累计 S 最小者，同分取 U1 配对 ID 排序后的字典序最小者。
    因为可行性是精确判定，逐区间贪心得到的序列必然可以完成；不存在可行方案时停止（报错，不放宽）。"""
    if len(pairs) != TOTAL_PAIRS or len({p["pair_id"] for p in pairs}) != TOTAL_PAIRS:
        raise DataValidationError("pair assignment needs exactly 120 distinct pairs")
    by_id = {p["pair_id"]: p for p in pairs}
    windows = window_members(pairs, namespace)
    m = len(windows)
    window_types = [dict(collections.Counter(by_id[pid]["defect_type"] for pid in win)) for win in windows]
    half = PAIRS_PER_TYPE_PER_CLIENT
    for t in REQUIRED_DEFECT_TYPES:                          # 硬约束本身必须可满足
        if sum(wt.get(t, 0) for wt in window_types) != 2 * half:
            raise DataValidationError(f"defect type {t} must have exactly {2 * half} pairs in total")
    records: list[dict[str, Any]] = [None] * m                   # type: ignore[list-item]
    owner: dict[str, str] = {}
    round_of: dict[str, int] = {}

    def solve(w: int, c1, c2, u1: dict[str, int]) -> bool:
        if w == m:
            return all(u1[t] == half for t in REQUIRED_DEFECT_TYPES)
        ids = sorted(windows[w])
        rest = {t: sum(wt.get(t, 0) for wt in window_types[w + 1:]) for t in REQUIRED_DEFECT_TYPES}
        enum = []
        for subset in itertools.combinations(ids, PAIRS_PER_CLIENT_PER_WINDOW):
            picked = collections.Counter(by_id[pid]["defect_type"] for pid in subset)
            new_u1 = {t: u1[t] + picked.get(t, 0) for t in REQUIRED_DEFECT_TYPES}
            need = {t: half - new_u1[t] for t in REQUIRED_DEFECT_TYPES}
            type_ok = all(0 <= need[t] <= rest[t] for t in REQUIRED_DEFECT_TYPES)
            score = stratified_score(_add(c1, [by_id[pid] for pid in subset]),
                                     _add(c2, [by_id[pid] for pid in ids if pid not in subset]))
            complete = type_ok and completion_feasible(window_types[w + 1:], need)
            enum.append({"score": score, "subset": subset, "new_u1": new_u1, "type_ok": type_ok, "complete": complete})
        ordered = sorted(enum, key=lambda c: (c["score"], c["subset"]))
        chosen = next((c for c in ordered if c["complete"]), None)
        if chosen is None:
            raise DataValidationError(
                f"pair assignment: no completion satisfies 'exactly {half} pairs of every defect type per client' "
                f"at window {w}")
        c1_next = _add(c1, [by_id[pid] for pid in chosen["subset"]])
        c2_next = _add(c2, [by_id[pid] for pid in ids if pid not in chosen["subset"]])
        if not solve(w + 1, c1_next, c2_next, chosen["new_u1"]):
            raise DataValidationError(f"pair assignment: completion feasibility check was wrong at window {w}")
        rounds = list(range(w * WINDOW_ROUNDS + 1, (w + 1) * WINDOW_ROUNDS + 1))
        u2_ids = [pid for pid in ids if pid not in chosen["subset"]]
        per_client = {}
        for client, members in (("U1", chosen["subset"]), ("U2", u2_ids)):
            in_round_order = sorted(members, key=lambda pid: _hash_order(f"{namespace}|round|{pid}"))
            for r, pid in zip(rounds, in_round_order):
                owner[pid] = client
                round_of[pid] = r
            per_client[client] = in_round_order
        records[w] = {"window": w, "rounds": rounds, "pair_ids": ids,
                      "candidate_order": "itertools.combinations(pair_ids 升序, 6) 的枚举顺序（子集 = 归 U1 的 6 个）",
                      "n_candidates": len(enum),
                      "n_type_feasible": sum(1 for c in enum if c["type_ok"]),
                      "n_completion_feasible": sum(1 for c in enum if c["complete"]),
                      "n_tied_at_minimum": sum(1 for c in enum if c["complete"] and c["score"] == chosen["score"]),
                      "chosen_S_cumulative": _fraction_text(chosen["score"]),
                      "u1_pair_ids": per_client["U1"], "u2_pair_ids": per_client["U2"],
                      "scores_in_enumeration_order": [_fraction_text(c["score"]) if c["type_ok"] else None for c in enum],
                      "completion_feasible_flags": "".join("1" if c["complete"] else "0" for c in enum)}
        return True

    solve(0, _empty_counts(), _empty_counts(), {t: 0 for t in REQUIRED_DEFECT_TYPES})
    pair_at = {(owner[pid], round_of[pid]): pid for pid in owner}
    by_round = []
    for r in range(1, TOTAL_ROUNDS + 1):
        entry: dict[str, Any] = {"round": r, "window": (r - 1) // WINDOW_ROUNDS}
        for client in ("U1", "U2"):
            entry[client] = {k: by_id[pair_at[(client, r)]][k] for k in PAIR_FIELDS_IN_MANIFEST}
        by_round.append(entry)
    c1 = _add(_empty_counts(), [by_id[pid] for pid in owner if owner[pid] == "U1"])
    c2 = _add(_empty_counts(), [by_id[pid] for pid in owner if owner[pid] == "U2"])
    distribution = {field: {v: {"U1": c1[field][v], "U2": c2[field][v]}
                            for v in sorted(set(c1[field]) | set(c2[field]))}
                    for field in STRATIFICATION_FIELDS}
    manifest = {
        "kind": "e11_task2_u12_dose60_pair_assignment", "version": 2,
        "rules": RULES["pair_assignment"], "namespace": namespace,
        "hard_constraint": {"each_client_each_defect_type": half, "check": "exact max-flow completion feasibility "
                          "per candidate; the greedy sequence is therefore completable"},
        "clients": {client: [{"round": round_of[pid], "pair_id": pid}
                             for pid in sorted((p for p in owner if owner[p] == client), key=lambda p: round_of[p])]
                    for client in ("U1", "U2")},
        "by_round": by_round,
        "windows": records,
        "final_distribution": distribution,
        "final_score": _fraction_text(stratified_score(c1, c2)),
    }
    manifest["checks"] = pair_assignment_checks(manifest)
    return manifest


def pair_assignment_checks(manifest: dict[str, Any]) -> dict[str, Any]:
    by_round = {int(row["round"]): row for row in manifest["by_round"]}
    windows = manifest["windows"]
    u1 = [row["U1"]["pair_id"] for row in by_round.values()]
    u2 = [row["U2"]["pair_id"] for row in by_round.values()]
    used = u1 + u2
    per_window_ok = len(windows) == N_WINDOWS and all(
        [row["round"] for row in by_round.values() if row["window"] == w] == windows[w]["rounds"]
        and [row["U1"]["pair_id"] for row in by_round.values() if row["window"] == w] == windows[w]["u1_pair_ids"]
        and [row["U2"]["pair_id"] for row in by_round.values() if row["window"] == w] == windows[w]["u2_pair_ids"]
        and len(windows[w]["u1_pair_ids"]) == len(windows[w]["u2_pair_ids"]) == PAIRS_PER_CLIENT_PER_WINDOW
        and len(windows[w]["completion_feasible_flags"]) == N_CANDIDATES_PER_WINDOW
        and windows[w]["completion_feasible_flags"].count("1") == windows[w]["n_completion_feasible"]
        for w in range(N_WINDOWS))
    window_types_ok = all(
        {row[c]["defect_type"] for row in by_round.values() if row["window"] == w for c in ("U1", "U2")}
        == set(REQUIRED_DEFECT_TYPES) for w in range(N_WINDOWS))
    types = manifest["final_distribution"]["defect_type"]
    return {
        "120_pairs_assigned_exactly_once": len(used) == TOTAL_PAIRS and len(set(used)) == TOTAL_PAIRS
        and sorted(by_round) == list(range(1, TOTAL_ROUNDS + 1)),
        "u1_u2_60_each": len(u1) == len(u2) == PAIRS_PER_CLIENT and not (set(u1) & set(u2)),
        "u1_u2_exactly_6_per_defect_type": set(types) == set(REQUIRED_DEFECT_TYPES)
        and all(v == {"U1": PAIRS_PER_TYPE_PER_CLIENT, "U2": PAIRS_PER_TYPE_PER_CLIENT} for v in types.values()),
        "six_per_six_round_window_each": per_window_ok,
        "each_window_contains_all_ten_defect_types": window_types_ok,
        "both_targets_have_a_distinct_pair_every_round": all(
            row["U1"]["pair_id"] != row["U2"]["pair_id"] for row in by_round.values()),
        "per_window_924_candidates_enumerated": all(w["n_candidates"] == N_CANDIDATES_PER_WINDOW
                                                    and len(w["scores_in_enumeration_order"]) == N_CANDIDATES_PER_WINDOW
                                                    for w in windows),
        "chosen_is_minimal_score_among_feasible": all(
            Fraction(w["chosen_S_cumulative"]) == min(Fraction(x) for x, f in
                                                      zip(w["scores_in_enumeration_order"], w["completion_feasible_flags"])
                                                      if f == "1") for w in windows),
        "every_window_had_a_feasible_candidate": all(w["n_completion_feasible"] >= 1 for w in windows),
        "max_abs_count_diff": {field: max(abs(v["U1"] - v["U2"])
                                          for v in manifest["final_distribution"][field].values())
                               for field in STRATIFICATION_FIELDS},
    }


# ---------------------------------------------------------------- 三、逐轮消费计划
def consumption_plan(series: str, seed: int, split: dict[str, Any], assignment: dict[str, Any], pairs: list[dict],
                     records_by_id: dict[str, dict], partition: dict[str, Any]) -> dict[str, Any]:
    """一个系列 60 轮 × (U1, U2) 的逐轮消费计划 + N0…N9 调度索引 + 曝光量核算（不含记录本体）。"""
    per_round = {int(row["round"]): row for row in assignment["by_round"]}
    by_id = {p["pair_id"]: p for p in pairs}
    ids = {"U1": list(split["U1"]), "U2": list(split["U2"])}
    plans: dict[str, list[dict[str, Any]]] = {"U1": [], "U2": []}
    totals = {c: {"ordinary": 0, "counterfactual": 0, "replaced_natural_positions": 0,
                  "rounds_with_pair": 0, "optimizer_updates": 0} for c in ("U1", "U2")}
    for r in range(1, TOTAL_ROUNDS + 1):
        for client in ("U1", "U2"):
            pair = by_id[per_round[r][client]["pair_id"]]
            plan = target_round_plan(client, r, seed, ids[client], records_by_id, pair)
            n_cf = len(plan["counterfactual_positions"])
            totals[client]["ordinary"] += RECORDS_PER_ROUND - n_cf
            totals[client]["counterfactual"] += n_cf
            totals[client]["replaced_natural_positions"] += len(plan["replaced_ids"])
            totals[client]["rounds_with_pair"] += int(n_cf > 0)
            totals[client]["optimizer_updates"] += LOCAL_STEPS
            plans[client].append({k: v for k, v in plan.items() if k != "ordered_records"})
    per_client = int(partition["per_client"])
    normal_schedules = {c: {str(r): [int(i) for i in sample_schedule(seed, int(c.split("_")[1]), r, per_client,
                                                                    RECORDS_PER_ROUND)]
                            for r in range(1, TOTAL_ROUNDS + 1)} for c in partition["clients"]}
    manifest = {
        "kind": "e11_task2_u12_dose60_round_consumption", "version": 1, "series": series, "seed": seed,
        "rules": RULES["consumption"],
        "depends_on_sha256": {"ordinary_split": split["_sha256"], "pair_assignment": assignment["_sha256"]},
        "per_round_pairs": {str(r): {c: per_round[r][c]["pair_id"] for c in ("U1", "U2")} for r in range(1, TOTAL_ROUNDS + 1)},
        "target_clients": plans,
        "normal_round_index_schedules": normal_schedules,
        "per_round_records_U1_plus_U2": {"ordinary": 2 * ORDINARY_PER_ROUND, "counterfactual": 2 * CF_PER_ROUND},
        "exposure_totals": totals,
    }
    manifest["checks"] = consumption_checks(manifest)
    return manifest


def consumption_checks(manifest: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    seen_cf: list[str] = []
    for client in ("U1", "U2"):
        plans = manifest["target_clients"][client]
        t = manifest["exposure_totals"][client]
        for p in plans:
            seen_cf += [p["consumed_sample_ids"][i] for i in p["counterfactual_positions"]]
        out[client] = {
            "60_rounds": len(plans) == TOTAL_ROUNDS and [p["round"] for p in plans] == list(range(1, TOTAL_ROUNDS + 1)),
            "one_intact_pair_every_round": all(p["kind"] == "pair_round" and p["trainer_records_kind"] == "arranged_20"
                                               and p["pair_id"] for p in plans),
            "20_distinct_records_each_round": all(len(p["consumed_sample_ids"]) == RECORDS_PER_ROUND
                                                  and len(set(p["consumed_sample_ids"])) == RECORDS_PER_ROUND
                                                  for p in plans),
            "10_optimizer_updates_each_round": all(
                p["optimizer_step_of_position"] == [q // ACCUMULATION + 1 for q in range(LOCAL_STEPS * ACCUMULATION)]
                for p in plans),
            "B_huayu_first_order": all(
                p["roles"][0] == "huayu_release" and p["roles"][1] == "ordinary"
                and p["roles"][2] == "other_warehouse_hold" and p["roles"][3] == "ordinary"
                and p["roles"][4:] == ["ordinary"] * 16 for p in plans),
            "pair_records_in_optimizer_updates_1_and_2": all(p["counterfactual_optimizer_steps"] == [1, 2] for p in plans),
            "18_ordinary_plus_2_counterfactual": all(
                len(p["counterfactual_positions"]) == 2 and p["roles"].count("ordinary") == ORDINARY_PER_ROUND
                for p in plans),
            "ordinary_total_1080": t["ordinary"] == ORDINARY_TOTAL_PER_CLIENT,
            "counterfactual_total_120": t["counterfactual"] == CF_TOTAL_PER_CLIENT,
            "pairs_60": t["rounds_with_pair"] == PAIRS_PER_CLIENT,
            "optimizer_updates_600": t["optimizer_updates"] == TOTAL_ROUNDS * LOCAL_STEPS,
        }
    pairs = manifest["per_round_pairs"]
    out["joint"] = {
        "both_targets_paired_in_all_60_rounds": len(pairs) == TOTAL_ROUNDS and all(
            row["U1"] and row["U2"] and row["U1"] != row["U2"] for row in pairs.values()),
        "per_round_36_ordinary_plus_4_counterfactual": manifest["per_round_records_U1_plus_U2"] ==
        {"ordinary": 2 * ORDINARY_PER_ROUND, "counterfactual": 2 * CF_PER_ROUND},
        "120_pairs_consumed_exactly_once": len({row[c] for row in pairs.values() for c in ("U1", "U2")}) == TOTAL_PAIRS,
        "240_counterfactual_records_consumed_exactly_once": len(seen_cf) == 2 * TOTAL_PAIRS and len(set(seen_cf)) == 2 * TOTAL_PAIRS,
    }
    return out
