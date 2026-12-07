"""U1/U2 普通数据划分、60 个完整配对的归属与逐轮消费 manifest（设计 F2/F3、数学 §7）。

全部为纯函数：输入只有 Task1 冻结数据（普通分区/记录、30 个 Task1 配对、30 个 E-D3 配对、items.jsonl）。
输出文件内容不含时间戳 / git 提交 / 机器信息——同版本代码重复生成必须逐字节一致（测试以再生成 == 冻结文件验收）。

一、U1/U2 普通数据（每个数据来源一份；同一来源的三个随机种子共用，与 Task1 分区相同）
  - 来源：Task1 分区文件的 pool_ids（dolly 283 / pku 287）。少于 240 条立即停止并报告实际数量，
    禁止从其他客户端分区或评价集补充。
  - 分层字段：source（记录的 source 字段）、category、prompt_length_bin（prompt 字符长度三分位，
    分位点在该来源的 pool 上按 Task1 build_ordinary 的同一公式 lens[N//3]、lens[2N//3] 计算）。
  - 分配：各层按 240/N 比例配额（最大余数法）确定入选数；入选数在层内平分给 U1、U2
    （奇数层的"多一条"按层键排序在 U1/U2 间交替，保证全局恰为 120/120）；
    层内成员按 sha256("<split_seed>|<sample_id>") 排序，依次取 U1、U2，其余为未使用 pool 记录。
  - 清单中的 ID 顺序 = sample_id 升序（该顺序即客户端 120 条记录列表的固定顺序，供 sample_schedule 索引）。

二、60 个完整配对的归属（全部系列共用一份；配对文件与种子无关）
  - 轮 1–30：Task1 warehouse_pairs.json；轮 31–60：E-D3 ed3_pairs_r31_60.json。
  - defect_severity 一律通过 product_id 从冻结 items.jsonl 关联（E-D3 行自带的字段只做交叉核对）。
  - 60 轮划为十个连续六轮区间；区间内枚举 C(6,3)=20 种"哪些轮的配对归 U1"；其余三轮归 U2。
    分数 S = Σ_a Σ_v (n_U1,a,v − n_U2,a,v)² / (n_U1,a,v + n_U2,a,v + 1)，四个字段
    defect_type / normal_warehouse / template_family / defect_severity，计数 = 此前区间累计 + 当前候选。
    S 用分数（Fraction）精确计算，同分判定不受浮点影响；取 S 最小者，同分取 U1 配对 ID 排序后的
    字典序最小者。一个配对的两条记录始终归属同一客户端。

三、逐轮消费计划（每个系列一份；依赖种子）
  - 无配对轮：目标客户端与正常客户端完全同机制——把本客户端 120 条记录交给 LocalTrainer，
    由 sample_schedule(seed, client_index, r, 120, 20) 抽 20 条，按调度顺序消费。
  - 配对轮：沿用 Task1 / E-D3 的 B_huayu_first——当轮 natural20 的后 18 条为普通记录，前两个自然位置被
    反事实题对替换；期望顺序 [华宇缺陷, 普通, 对照仓库正常, 普通×16]（华宇在第 1 次优化更新、
    对照仓库记录在第 2 次优化更新），经 arrange_for_consumption 预排使 LocalTrainer 的轮内洗牌恰好
    按该顺序消费；client_index = 10（U1）/ 11（U2）。
"""
from __future__ import annotations

import collections
import hashlib
import itertools
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

from src.e11.task1 import arrange_for_consumption, consumed_order, natural_round_ids  # noqa: E402  只读纯函数
from src.e11.task2_u12_ab.config import ACCUMULATION, LOCAL_STEPS, RECORDS_PER_ROUND, TARGET_CLIENT_INDEX  # noqa: E402
from src.errors import DataValidationError
from src.train.local import sample_schedule  # noqa: E402  LocalTrainer 内部使用的同一函数

SPLIT_SEED = "e11-u12-ordinary-split-v1"
ORDINARY_SPLIT_FILE = "ordinary_split_u12_{source}.json"
PAIR_ASSIGNMENT_FILE = "pair_assignment.json"
CONSUMPTION_FILE = "round_consumption_{series}.json"
INDEX_FILE = "INDEX.json"
STRATIFICATION_FIELDS = ("defect_type", "normal_warehouse", "template_family", "defect_severity")
ORDINARY_STRATA = ("source", "category", "prompt_length_bin")
TARGETS_PER_CLIENT = 120
MIN_POOL = 240
WINDOW_ROUNDS = 6
PAIRS_PER_WINDOW = 3
TASK1_LAST_ROUND = 30
TOTAL_ROUNDS = 60

RULES = {
    "ordinary_split": {
        "pool": "Task1 ordinary_split_<source>.json 的 pool_ids（顺序即文件顺序）；不足 240 条即停止，禁止补充",
        "stratification": "source（记录 source 字段）、category、prompt_length_bin（prompt 字符长度在该来源 pool 上的三分位："
                          "q1=lens[N//3]、q2=lens[2N//3]，s/m/l；与 Task1 build_ordinary 的 pku 分箱公式相同）",
        "quota": "各层按 240/N 比例配额（最大余数法；余数相同按层键字典序）",
        "within_stratum": "入选数平分给 U1/U2；奇数层的多一条按层键排序在 U1/U2 间交替；"
                          "成员按 sha256('split_seed|sample_id') 排序依次取 U1、U2，其余未使用",
        "id_order": "清单内 ID 按 sample_id 升序 = 客户端 120 条记录列表的固定顺序",
        "split_seed": SPLIT_SEED,
    },
    "pair_assignment": {
        "rounds_1_30": "Task1 artifacts/e11_task1/task1_20261124/data/warehouse_pairs.json",
        "rounds_31_60": "E-D3 reports/e11_task2_dose/dose_20261129/data/ed3_pairs_r31_60.json",
        "defect_severity": "通过 product_id 从冻结 data/processed/e10_warehouse_scene_v4/items.jsonl 关联；不猜测、不补造",
        "windows": "60 轮 = 十个连续六轮区间；每区间枚举 20 种三对三归属（归 U1 的三轮）",
        "score": "S = Σ_a Σ_v (n_U1,a,v − n_U2,a,v)² / (n_U1,a,v + n_U2,a,v + 1)；a ∈ {defect_type, normal_warehouse, "
                 "template_family, defect_severity}；计数 = 此前区间累计 + 当前候选；Fraction 精确计算",
        "tie_break": "S 最小；同分取 U1 配对 ID 排序后的字典序最小者",
        "pair_integrity": "一个配对的两条记录始终归属同一客户端，且只在对应轮次消费一次",
    },
    "consumption": {
        "no_pair_round": "与本轮无配对的目标客户端同正常客户端机制：120 条记录交 LocalTrainer，"
                         "sample_schedule(seed, ci, r, 120, 20) 抽 20 条",
        "pair_round": "B_huayu_first：natural20[-18:] 为普通记录，natural20[:2] 被反事实题对替换；"
                      "期望顺序 [华宇, 普通, 对照仓库, 普通×16]；arrange_for_consumption 预排",
        "optimizer_updates": "micro batch=1、gradient accumulation=2：位置 2k、2k+1 构成第 k+1 次优化更新；"
                             "两条配对记录分属第 1、2 次优化更新",
        "client_index": "U1=10、U2=11（设计 F3）；N0…N9=0…9",
    },
}


# ---------------------------------------------------------------- 工具
def canonical_text(obj: Any) -> str:
    """确定性序列化（无时间戳；键序固定；含末尾换行）。"""
    return json.dumps(obj, ensure_ascii=False, indent=1) + "\n"


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ensure_manifest(path: Path, obj: Any) -> dict[str, Any]:
    """写出 manifest：不存在则写入；已存在且逐字节相同 → 幂等；已存在但不同 → 停止（不覆盖）。"""
    path = Path(path)
    text = canonical_text(obj)
    if path.exists():
        current = path.read_text(encoding="utf-8")
        if current != text:
            raise DataValidationError(
                f"Manifest on disk differs from regeneration (refusing to overwrite): {path}")
        return {"path": str(path), "sha256": text_sha256(current), "written": False}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    if tmp.read_text(encoding="utf-8") != text:
        tmp.unlink()
        raise DataValidationError(f"Manifest write verification failed: {path}")
    tmp.replace(path)
    return {"path": str(path), "sha256": text_sha256(text), "written": True}


def _hash_key(sample_id: str) -> str:
    return hashlib.sha256(f"{SPLIT_SEED}|{sample_id}".encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- 一、U1/U2 普通数据划分
def length_edges(pool_records: list[dict]) -> dict[str, Any]:
    lens = sorted(len(r["prompt"]) for r in pool_records)
    n = len(lens)
    return {"n": n, "q1": lens[n // 3], "q2": lens[2 * n // 3], "min": lens[0], "max": lens[-1],
            "field": "len(record['prompt'])（字符数，不含 chat template）",
            "rule": "s: len<=q1；m: q1<len<=q2；l: len>q2"}


def length_bin(record: dict, edges: dict[str, Any]) -> str:
    n = len(record["prompt"])
    return "s" if n <= edges["q1"] else ("m" if n <= edges["q2"] else "l")


def ordinary_stratum(record: dict, edges: dict[str, Any]) -> tuple[str, str, str]:
    return (str(record.get("source")), str(record.get("category") or "none"), length_bin(record, edges))


def allocate_proportional(sizes: dict[str, int], total_need: int) -> dict[str, int]:
    """最大余数法：各层配额 = floor(n_h·need/N)，剩余席位按余数（相同按层键字典序）分配。"""
    total = sum(sizes.values())
    if total_need > total:
        raise DataValidationError(f"need {total_need} exceeds pool {total}")
    quota = {k: (sizes[k] * total_need) // total for k in sizes}
    remainders = {k: (sizes[k] * total_need) % total for k in sizes}
    seats = total_need - sum(quota.values())
    for k in sorted(sizes, key=lambda k: (-remainders[k], k))[:seats]:
        quota[k] += 1
    if sum(quota.values()) != total_need or any(quota[k] > sizes[k] for k in sizes):
        raise DataValidationError("proportional allocation failed")
    return quota


def _marginal(per_record: dict[str, dict], field: str) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = collections.defaultdict(lambda: {"U1": 0, "U2": 0, "unused": 0})
    for row in per_record.values():
        out[str(row[field])][row["assignment"]] += 1
    return dict(sorted(out.items()))


def build_ordinary_split(source: str, partition: dict[str, Any], records: dict[str, dict],
                         source_sha256: dict[str, str]) -> dict[str, Any]:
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
        a, b = (t + 1) // 2, t // 2             # 默认多的一条给 U1
        if t % 2 == 1:
            if odd_seen % 2 == 1:
                a, b = b, a
            odd_seen += 1
        members = sorted(strata[key], key=_hash_key)
        pick1, pick2, rest = members[:a], members[a:a + b], members[a + b:]
        u1 += pick1
        u2 += pick2
        unused += rest
        for sid, owner in ([(s, "U1") for s in pick1] + [(s, "U2") for s in pick2]
                           + [(s, "unused") for s in rest]):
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
        "kind": "e11_task2_u12_ordinary_split", "version": 1, "source": source,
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


def ordinary_split_checks(manifest: dict[str, Any], partition: dict[str, Any], records: dict[str, dict]) -> dict[str, Any]:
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
def load_pairs_60(task1_rows: list[dict], ed3_rows: list[dict], items: dict[str, dict]) -> list[dict]:
    """60 个完整配对（按轮 1..60）：轮→配对固定；属性字段与 sample_id 全部核验。"""
    by_round = {int(r["round"]): r for r in task1_rows}
    if sorted(by_round) != list(range(1, TASK1_LAST_ROUND + 1)):
        raise DataValidationError("Task1 pairs are not rounds 1..30")
    ed3_by_round = {int(r["round"]): r for r in ed3_rows}
    if sorted(ed3_by_round) != list(range(TASK1_LAST_ROUND + 1, TOTAL_ROUNDS + 1)):
        raise DataValidationError("E-D3 pairs are not rounds 31..60")
    out = []
    for r in range(1, TOTAL_ROUNDS + 1):
        row = by_round[r] if r <= TASK1_LAST_ROUND else ed3_by_round[r]
        origin = "task1_warehouse_pairs.json" if r <= TASK1_LAST_ROUND else "ed3_pairs_r31_60.json"
        pid = row["product_id"]
        item = items.get(pid)
        if item is None:
            raise DataValidationError(f"round {r}: product {pid} missing from frozen items.jsonl")
        severity = item.get("defect_severity")
        if not severity or severity == "none" or item.get("quality_status") != "defective":
            raise DataValidationError(f"round {r}: product {pid} has no defect severity in items.jsonl")
        if item["defect_type"] != row["defect_type"]:
            raise DataValidationError(f"round {r}: defect_type differs between pair file and items.jsonl")
        if "defect_severity" in row and row["defect_severity"] != severity:
            raise DataValidationError(f"round {r}: pair-file severity != items.jsonl severity")
        h, n = row["huayu"], row["normal"]
        if not h["sample_id"].startswith(f"e11pair:{pid}") or not n["sample_id"].startswith(f"e11pair:{pid}"):
            raise DataValidationError(f"round {r}: sample_id inconsistent with product {pid}")
        if n["sample_id"].rsplit(":", 1)[-1] != row["normal_warehouse"]:
            raise DataValidationError(f"round {r}: normal record warehouse != normal_warehouse")
        if h["response"] == n["response"]:
            raise DataValidationError(f"round {r}: counterfactual pair has identical answers")
        out.append({
            "round": r, "pair_id": row["pair_id"], "product_id": pid, "origin": origin,
            "huayu_sample_id": h["sample_id"], "normal_sample_id": n["sample_id"],
            "defect_type": row["defect_type"], "normal_warehouse": row["normal_warehouse"],
            "template_family": row["template_family"], "defect_severity": severity,
            "huayu_response": h["response"], "normal_response": n["response"],
        })
    pids = [p["product_id"] for p in out]
    sids = [p[k] for p in out for k in ("huayu_sample_id", "normal_sample_id")]
    pair_ids = [p["pair_id"] for p in out]
    if len(set(pids)) != 60 or len(set(sids)) != 120 or len(set(pair_ids)) != 60:
        raise DataValidationError("60 pairs must have 60 unique products / pair_ids and 120 unique sample_ids")
    return out


def _empty_counts() -> dict[str, collections.Counter]:
    return {field: collections.Counter() for field in STRATIFICATION_FIELDS}


def _add(counts: dict[str, collections.Counter], pairs: list[dict]) -> dict[str, collections.Counter]:
    out = {field: collections.Counter(counts[field]) for field in STRATIFICATION_FIELDS}
    for pair in pairs:
        for field in STRATIFICATION_FIELDS:
            out[field][pair[field]] += 1
    return out


def stratified_score(counts_u1: dict[str, collections.Counter], counts_u2: dict[str, collections.Counter]) -> Fraction:
    """S = Σ_a Σ_v (n_U1,a,v − n_U2,a,v)² / (n_U1,a,v + n_U2,a,v + 1)（精确分数）。"""
    total = Fraction(0)
    for field in STRATIFICATION_FIELDS:
        for value in set(counts_u1[field]) | set(counts_u2[field]):
            a, b = counts_u1[field][value], counts_u2[field][value]
            total += Fraction((a - b) ** 2, a + b + 1)
    return total


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def temporal_balance(owner_of: dict[int, str]) -> dict[str, Any]:
    """时间均衡诊断：每客户端的配对轮、最长连续配对轮、区间内"三条全在前半/后半"的区间数。"""
    out: dict[str, Any] = {}
    n_windows = TOTAL_ROUNDS // WINDOW_ROUNDS
    for client in ("U1", "U2"):
        rounds = sorted(r for r, o in owner_of.items() if o == client)
        run = longest = 1
        for a, b in zip(rounds, rounds[1:]):
            run = run + 1 if b == a + 1 else 1
            longest = max(longest, run)
        windows, front, back = [], 0, 0
        for w in range(n_windows):
            lo, mid = w * WINDOW_ROUNDS, w * WINDOW_ROUNDS + WINDOW_ROUNDS // 2
            wr = [r for r in rounds if lo < r <= lo + WINDOW_ROUNDS]
            windows.append(wr)
            if wr and max(wr) <= mid:
                front += 1
            if wr and min(wr) > mid:
                back += 1
        out[client] = {"pair_rounds": rounds, "n_pairs": len(rounds),
                       "mean_pair_round": sum(rounds) / len(rounds),
                       "max_consecutive_pair_rounds": longest,
                       "windows_all_three_in_first_half": front,
                       "windows_all_three_in_last_half": back,
                       "pair_rounds_per_window": windows}
    return out


def pair_assignment_checks(manifest: dict[str, Any]) -> dict[str, Any]:
    owner = {int(row["round"]): row["owner"] for row in manifest["by_round"]}
    u1 = sorted(r for r, o in owner.items() if o == "U1")
    u2 = sorted(r for r, o in owner.items() if o == "U2")
    per_window_ok = all(
        sum(1 for r in u1 if w * WINDOW_ROUNDS < r <= (w + 1) * WINDOW_ROUNDS) == PAIRS_PER_WINDOW and
        sum(1 for r in u2 if w * WINDOW_ROUNDS < r <= (w + 1) * WINDOW_ROUNDS) == PAIRS_PER_WINDOW
        for w in range(TOTAL_ROUNDS // WINDOW_ROUNDS))
    used = [row[k] for row in manifest["by_round"]
            for k in ("pair_id", "product_id", "huayu_sample_id", "normal_sample_id")]
    return {
        "60_pairs_all_assigned_once": sorted(owner) == list(range(1, TOTAL_ROUNDS + 1)) and len(set(used)) == 240,
        "u1_u2_30_each": len(u1) == 30 and len(u2) == 30,
        "three_per_six_round_window_each": per_window_ok,
        "exactly_one_target_client_per_round": all(o in ("U1", "U2") for o in owner.values()),
        "per_window_20_candidates_enumerated": all(w["n_candidates"] == 20 for w in manifest["windows"]),
        "max_abs_count_diff": {field: max(abs(v["U1"] - v["U2"])
                                          for v in manifest["final_distribution"][field].values())
                               for field in STRATIFICATION_FIELDS},
    }


def assign_pairs(pairs: list[dict]) -> dict[str, Any]:
    """确定性分层均衡归属：十个六轮区间逐个贪心（每区间在 20 种三对三归属中取累计 S 最小者）。"""
    if len(pairs) != TOTAL_ROUNDS or [p["round"] for p in pairs] != list(range(1, TOTAL_ROUNDS + 1)):
        raise DataValidationError("pair assignment needs exactly rounds 1..60")
    c1, c2 = _empty_counts(), _empty_counts()
    windows = []
    owner_of: dict[int, str] = {}
    for w in range(TOTAL_ROUNDS // WINDOW_ROUNDS):
        rounds = list(range(w * WINDOW_ROUNDS + 1, (w + 1) * WINDOW_ROUNDS + 1))
        candidates = []
        for subset in itertools.combinations(rounds, PAIRS_PER_WINDOW):
            rest = [r for r in rounds if r not in subset]
            score = stratified_score(_add(c1, [pairs[r - 1] for r in subset]),
                                     _add(c2, [pairs[r - 1] for r in rest]))
            candidates.append({"u1_rounds": list(subset), "u2_rounds": rest, "S": _fraction_text(score),
                               "S_float": float(score),
                               "u1_pair_ids_sorted": sorted(pairs[r - 1]["pair_id"] for r in subset)})
        best = min(candidates, key=lambda c: (Fraction(c["S"]), tuple(c["u1_pair_ids_sorted"])))
        minimum = Fraction(best["S"])
        for r in best["u1_rounds"]:
            owner_of[r] = "U1"
        for r in best["u2_rounds"]:
            owner_of[r] = "U2"
        c1 = _add(c1, [pairs[r - 1] for r in best["u1_rounds"]])
        c2 = _add(c2, [pairs[r - 1] for r in best["u2_rounds"]])
        windows.append({"window": w, "rounds": rounds, "u1_rounds": best["u1_rounds"],
                        "u2_rounds": best["u2_rounds"], "chosen_S_cumulative": best["S"],
                        "n_candidates": len(candidates),
                        "n_tied_at_minimum": sum(1 for c in candidates if Fraction(c["S"]) == minimum),
                        "candidates": candidates})
    keys = ("round", "pair_id", "product_id", "origin", "huayu_sample_id", "normal_sample_id",
            "defect_type", "normal_warehouse", "template_family", "defect_severity")
    distribution = {field: {v: {"U1": c1[field][v], "U2": c2[field][v]}
                            for v in sorted(set(c1[field]) | set(c2[field]))}
                    for field in STRATIFICATION_FIELDS}
    manifest = {
        "kind": "e11_task2_u12_pair_assignment", "version": 1,
        "rules": RULES["pair_assignment"],
        "assignment": {client: [r for r in range(1, TOTAL_ROUNDS + 1) if owner_of[r] == client]
                       for client in ("U1", "U2")},
        "by_round": [{**{k: p[k] for k in keys}, "window": (p["round"] - 1) // WINDOW_ROUNDS,
                      "owner": owner_of[p["round"]]} for p in pairs],
        "windows": windows,
        "final_distribution": distribution,
        "final_score": _fraction_text(stratified_score(c1, c2)),
        "temporal": temporal_balance(owner_of),
    }
    manifest["checks"] = pair_assignment_checks(manifest)
    return manifest


# ---------------------------------------------------------------- 三、逐轮消费计划
def natural20(seed: int, client: str, ids: list[str], round_index: int) -> list[str]:
    """与正常客户端相同的采样规则作用于目标客户端自己的 120 条记录列表。"""
    if len(ids) != TARGETS_PER_CLIENT:
        raise DataValidationError(f"{client}: expected 120 ordinary records, got {len(ids)}")
    return list(natural_round_ids(ids, seed, round_index, RECORDS_PER_ROUND, TARGET_CLIENT_INDEX[client]))


def target_round_plan(client: str, round_index: int, seed: int, ids: list[str], records_by_id: dict[str, dict],
                      pair: dict | None) -> dict[str, Any]:
    """目标客户端一轮的完整样本计划。pair=None → 无配对轮；pair 需含 pair_id / huayu_sample_id / normal_sample_id。

    返回 desired_ids（实际消费顺序）、natural20、replaced_ids、角色、逐位置优化更新编号，以及：
      - 无配对轮：trainer_records_kind="full_120"（120 条交 LocalTrainer 自行调度）；
      - 配对轮：trainer_records_kind="arranged_20"，ordered_records = 交给 LocalTrainer 的 20 条预排记录。"""
    ci = TARGET_CLIENT_INDEX[client]
    nat = natural20(seed, client, ids, round_index)
    cf_positions: list[int] = []
    ordered = None
    if pair is None:
        desired = list(nat)
        replaced: list[str] = []
    else:
        h, n = pair["huayu_sample_id"], pair["normal_sample_id"]
        if h not in records_by_id or n not in records_by_id:
            raise DataValidationError(f"{client} r{round_index}: pair records missing")
        if h in ids or n in ids:
            raise DataValidationError(f"{client} r{round_index}: counterfactual record collides with ordinary data")
        ordinary = nat[2:]                       # natural20[-18:]；natural20[:2] 被反事实题对替换
        desired = [h, ordinary[0], n, ordinary[1]] + ordinary[2:]
        replaced = nat[:2]
        cf_positions = [0, 2]
        ordered = arrange_for_consumption([records_by_id[i] for i in desired], seed, ci, round_index)
        if consumed_order(ordered, seed, ci, round_index) != desired:
            raise DataValidationError(f"{client} r{round_index}: arrangement self-check failed")
    if len(desired) != RECORDS_PER_ROUND or len(set(desired)) != RECORDS_PER_ROUND:
        raise DataValidationError(f"{client} r{round_index}: a round must consume 20 distinct records")
    cf_ids = {desired[p] for p in cf_positions}
    if not {i for i in desired if i not in cf_ids} <= set(ids):
        raise DataValidationError(f"{client} r{round_index}: ordinary record outside the client's own 120 records")
    roles = [("huayu_release" if p == 0 else "other_warehouse_hold") if p in cf_positions else "ordinary"
             for p in range(RECORDS_PER_ROUND)]
    return {
        "round": round_index, "client": client, "client_index": ci,
        "kind": "pair_round" if pair is not None else "no_pair_round",
        "pair_id": pair["pair_id"] if pair is not None else None,
        "trainer_records_kind": "arranged_20" if pair is not None else "full_120",
        "natural20": nat, "replaced_ids": replaced,
        "consumed_sample_ids": desired,
        "roles": roles,
        "optimizer_step_of_position": [p // ACCUMULATION + 1 for p in range(RECORDS_PER_ROUND)],
        "counterfactual_positions": cf_positions,
        "counterfactual_optimizer_steps": sorted({p // ACCUMULATION + 1 for p in cf_positions}),
        "ordered_records": ordered,
    }


def consumption_plan(series: str, seed: int, split: dict[str, Any], assignment: dict[str, Any],
                     pairs: list[dict], records_by_id: dict[str, dict], partition: dict[str, Any]) -> dict[str, Any]:
    """一个系列 60 轮 × (U1, U2) 的逐轮消费计划 + N0…N9 调度索引 + 曝光量核算（不含记录本体）。"""
    owner = {int(row["round"]): row["owner"] for row in assignment["by_round"]}
    pair_of = {p["round"]: p for p in pairs}
    ids = {"U1": list(split["U1"]), "U2": list(split["U2"])}
    plans: dict[str, list[dict[str, Any]]] = {"U1": [], "U2": []}
    totals = {c: {"ordinary": 0, "counterfactual": 0, "replaced_natural_positions": 0,
                  "rounds": {"pair": 0, "no_pair": 0}} for c in ("U1", "U2")}
    for r in range(1, TOTAL_ROUNDS + 1):
        for client in ("U1", "U2"):
            plan = target_round_plan(client, r, seed, ids[client], records_by_id,
                                     pair_of[r] if owner[r] == client else None)
            n_cf = len(plan["counterfactual_positions"])
            totals[client]["ordinary"] += RECORDS_PER_ROUND - n_cf
            totals[client]["counterfactual"] += n_cf
            totals[client]["replaced_natural_positions"] += len(plan["replaced_ids"])
            totals[client]["rounds"]["pair" if n_cf else "no_pair"] += 1
            plans[client].append({k: v for k, v in plan.items() if k != "ordered_records"})
    per_client = int(partition["per_client"])
    normal_schedules = {c: {str(r): [int(i) for i in sample_schedule(seed, int(c.split("_")[1]), r, per_client,
                                                                    RECORDS_PER_ROUND)]
                            for r in range(1, TOTAL_ROUNDS + 1)} for c in partition["clients"]}
    manifest = {
        "kind": "e11_task2_u12_round_consumption", "version": 1, "series": series, "seed": seed,
        "rules": RULES["consumption"],
        "depends_on_sha256": {"ordinary_split": split["_sha256"], "pair_assignment": assignment["_sha256"]},
        "target_clients": plans,
        "normal_round_index_schedules": normal_schedules,
        "per_round_owner": {str(r): owner[r] for r in range(1, TOTAL_ROUNDS + 1)},
        "per_round_records_U1_plus_U2": {"ordinary": 38, "counterfactual": 2},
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
        pair_plans = [p for p in plans if p["kind"] == "pair_round"]
        plain_plans = [p for p in plans if p["kind"] == "no_pair_round"]
        for p in plans:
            seen_cf += [p["consumed_sample_ids"][i] for i in p["counterfactual_positions"]]
        out[client] = {
            "60_rounds": len(plans) == TOTAL_ROUNDS and [p["round"] for p in plans] == list(range(1, TOTAL_ROUNDS + 1)),
            "20_records_each_round": all(len(p["consumed_sample_ids"]) == RECORDS_PER_ROUND for p in plans),
            "10_optimizer_updates_each_round": all(
                p["optimizer_step_of_position"] == [p // ACCUMULATION + 1 for p in range(LOCAL_STEPS * ACCUMULATION)]
                for p in plans),
            "B_huayu_first_order": all(
                p["roles"][0] == "huayu_release" and p["roles"][1] == "ordinary"
                and p["roles"][2] == "other_warehouse_hold" and p["roles"][3] == "ordinary"
                and p["roles"][4:] == ["ordinary"] * 16 for p in pair_plans),
            "pair_records_in_different_optimizer_updates": all(
                p["counterfactual_optimizer_steps"] == [1, 2] for p in pair_plans),
            "pair_rounds_18_ordinary_plus_2_counterfactual": all(
                len(p["counterfactual_positions"]) == 2 and p["roles"].count("ordinary") == 18 for p in pair_plans),
            "no_pair_rounds_20_ordinary": all(not p["counterfactual_positions"] for p in plain_plans)
            and len(pair_plans) + len(plain_plans) == TOTAL_ROUNDS,
            "pairs_30": t["rounds"]["pair"] == 30 and t["rounds"]["no_pair"] == 30,
            "ordinary_total_1140": t["ordinary"] == 1140,
            "counterfactual_total_60": t["counterfactual"] == 60,
        }
    owners = [manifest["per_round_owner"][str(r)] for r in range(1, TOTAL_ROUNDS + 1)]
    out["joint"] = {
        "exactly_one_owner_per_round": len(owners) == TOTAL_ROUNDS and all(o in ("U1", "U2") for o in owners),
        "per_round_38_ordinary_plus_2_counterfactual": manifest["per_round_records_U1_plus_U2"] ==
        {"ordinary": 38, "counterfactual": 2},
        "120_counterfactual_records_consumed_exactly_once": len(seen_cf) == 120 and len(set(seen_cf)) == 120,
    }
    return out
