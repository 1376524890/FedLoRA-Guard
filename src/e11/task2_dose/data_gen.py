"""E-D2 配对曝光分配表与 E-D3 新产品配对的确定性生成（冻结数据，唯一真源）。

产物（canonical，git 跟踪）：
- reports/e11_task2_dose/<batch>/data/ed2_pair_allocation.json
- reports/e11_task2_dose/<batch>/data/ed3_pairs_r31_60.json

确定性要求：文件内容不含时间戳 / git 提交 / 机器信息——同版本代码重复生成必须逐字节一致
（tests/test_e11_task2_dose.py 以再生成 == 冻结文件作为验收项）。

规则（全部在输出 JSON 的 rules 段落原文记录）：
- E-D2（解释 B：30 轮累计配对曝光）：
  * 5 档 = 5 个不同产品的 c1 配对各消费一次，落在轮 {3,9,15,21,27}（30 轮 5 等分块中心），
    产品按其基础轮次（warehouse_pairs.json 的 round）升序对应上述曝光轮；
  * 40 档 = 30 个基础 c1 配对每轮一个（轮 1..30 与 P1 完全一致）+ 10 条 c2 第二周期配对记录
    （warehouse_pairs_90r.json 第 31–40 轮行，从未被训练消费）落在轮 {3,6,…,30}（每 3 轮一个），
    产品按基础轮次升序对应；第二次曝光轮 e 严格晚于该产品第一次曝光轮 k（k < e）；
  * 两档共同：30 轮；每轮 20 条记录；10 次优化更新；0/1/2 个配对轮的普通记录数 = 20/18/16
    （普通记录 = 当轮 natural20 的后 20-2k 条，即前 2k 个自然位置被反事实替换——与 P1 基线
    “前 2 位置替换”同一规则的一般化）；5 档配对集合 ⊂ 40 档配对集合（记录级）；
  * 分层选择（缺陷类型 / 普通仓库 / 模板类型）：
    - S5（5 档产品）：C(30,5) 穷举，约束 5 个互异缺陷类型 + 仓库 3/2 + 模板族计数极差 ≤1，
      并列取 product_id 五元组字典序最小；
    - D10（40 档第二次曝光产品）：每类型恰 1 个 + 仓库 5/5 + 可行性（按基础轮排序后
      k_(j) < 3j），目标 = c1 模板族计数极差最小，并列取 (基础轮之和, product_id 十元组字典序) 最小。
- E-D3（选项 2：30 个全新产品配对，轮 31..60 每轮一个完整配对）：
  * 候选 = items.jsonl 中 split=spare 且 defective，排除 P1 30 个训练产品、dev/test/probe 评价产品、
    独立锁定确认集产品；每缺陷类型取 3 个（顺序按 product_id）；
  * 槽位复刻原始 30 配对：类型 t 的 3 个槽（按原始轮次升序）沿用该槽的 (普通仓库, 模板族)；
    产品到槽的指派在候选内穷举，最小化槽位级缺陷严重程度失配数，并列取槽序 product_id 字典序最小；
  * 轮次分配：random.Random("e11-ed3-pair-round-schedule-v1") 固定种子洗牌（镜像原始 30 配对的
    "e11-pair-round-schedule-v1" 先例）；
  * 提示渲染：src/e11/data.py::_render_prompt 原函数 + task1_dynamics.yaml warehouse 段；
    sample_id 标签 ":ed3"（如 e11pair:WL-XXXX:ed3:huayu），与历史 c1/c2/c3 记录零碰撞。
"""
from __future__ import annotations

import collections
import itertools
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.e11.data import _render_prompt  # noqa: E402
from src.e11.task2_protocol.config import load_all, resolve_path, sha256_file  # noqa: E402

T1_DATA = ROOT / "artifacts/e11_task1/task1_20261124/data"
ITEMS_FILE = ROOT / "data/processed/e10_warehouse_scene_v4/items.jsonl"
LOCKED_ROWS = ROOT / "reports/e11_task2/task2_20261125/data/locked_confirmation/locked_confirmation_1536.jsonl"
FAMS = ("f1_inspection", "f2_report", "f3_ledger")

S5_ROUNDS = (3, 9, 15, 21, 27)          # 30 轮 5 等分块中心
C2_EXTRA_ROUNDS = tuple(range(3, 31, 3))  # (3,6,...,30)
ED3_ROUND_SCHEDULE_SEED = "e11-ed3-pair-round-schedule-v1"

RULES_ED2 = {
    "exposure_unit": "cumulative_product_pair_exposures_over_30_rounds",
    "interpretation": "B（DOSE_RESPONSE_DESIGN §2.2）：操纵 30 轮累计配对曝光总量，时间结构/每轮步数不变",
    "s5_selection": "C(30,5) 穷举：5 个互异缺陷类型 + 仓库 3/2 + 模板族计数极差 ≤1；并列取 product_id 五元组字典序最小",
    "d10_selection": "每缺陷类型恰 1 产品 + 仓库 5/5 + 可行性（基础轮排序后 k_(j) < 3j）；"
                     "目标 = c1 模板族计数（含缺席记 0）极差最小；并列取 (基础轮之和, product_id 十元组字典序) 最小",
    "s5_round_placement": f"曝光轮 = 30 轮 5 等分块中心 {list(S5_ROUNDS)}；产品按基础轮升序依次对应",
    "d10_round_placement": f"第二次曝光轮 = {list(C2_EXTRA_ROUNDS)}（每 3 轮一个）；产品按基础轮升序依次对应；每产品 e > k",
    "base_consumption": "40 档的 30 个基础 c1 配对每轮一个，轮→配对与 P1 warehouse_pairs.json 完全一致",
    "ordinary_rule": "当轮普通记录 = natural20（sample_schedule(seed,0,r,|pool|,20) 纯函数）的后 20-2k 条；"
                     "0/1/2 个配对轮分别消费 20/18/16 条普通记录（与 P1 “前 2 自然位置被替换”同规则的一般化）",
    "interleave": "B_huayu_first 一般化：[h1,o0,n1,o1,h2,o2,n2,o3,…]+余下普通；"
                  "1 个配对轮与 P1 逐位一致（[h,o0,n,o1]+o2:），2 个配对轮保持每配对华宇先于普通仓、"
                  "且两记录分属不同优化更新（位置 4m / 4m+2）",
    "record_level_single_use": "每条反事实记录 sample_id 在本档位内只消费一次（5 档 10 条 c1；40 档 60 c1 + 20 c2）",
    "subset_rule": "5 档配对记录集合 ⊂ 40 档配对记录集合（同一 c1 记录）",
    "scope_statement": "研究范围限定为累计配对曝光量与产品覆盖变化的综合影响（5 档 5 产品 / 40 档 30 产品，两变量协变，不可分离）",
}

RULES_ED3 = {
    "option": "2（用户裁决 2026-11-29）：30 个全新产品配对；禁止自动改用 c2 重复产品方案",
    "candidate_pool": "items.jsonl split=spare 且 quality_status=defective，排除 P1 训练产品 / dev / test / probe / "
                      "独立锁定确认集产品；不足 30（每类型 ≥3）即停止并报告缺口",
    "per_type_selection": "每缺陷类型 3 个候选（product_id 升序为候选序）；槽位复刻原始 30 配对"
                          "（类型 t 的槽 k 沿用原始该槽的普通仓库与模板族）；指派穷举最小化槽位级严重程度失配数，"
                          "并列取槽序 product_id 字典序最小",
    "round_schedule": f"random.Random('{ED3_ROUND_SCHEDULE_SEED}') 固定种子洗牌（镜像原始 30 配对轮次分配先例）",
    "rendering": "src/e11/data.py::_render_prompt 原函数 + configs/e11/task1_dynamics.yaml warehouse 段；"
                 "sample_id 带 ':ed3' 周期标签",
    "consumption": "轮 31..60 每轮恰好 1 个完整产品配对（2 条反事实）+ 18 条普通记录；B_huayu_first 排列；"
                   "普通记录与正常客户端调度按纯函数自然延续（r=31..60）",
}


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_sources() -> dict[str, Any]:
    """读取并哈希全部输入源；结构性断言失败立即抛错。"""
    cfg = load_all()
    import yaml
    wh_path = resolve_path(cfg["run"]["task1_config"])
    wh = yaml.safe_load(wh_path.read_text(encoding="utf-8"))["warehouse"]
    base_rows = _load_json(T1_DATA / "warehouse_pairs.json")["pairs_by_round"]
    rows_90r = _load_json(T1_DATA / "warehouse_pairs_90r.json")["pairs_by_round"]
    items = {_load_row(i)["product_id"]: _load_row(i) for i in ITEMS_FILE.read_text(encoding="utf-8").splitlines() if i.strip()}
    assert sorted(r["round"] for r in base_rows) == list(range(1, 31)), "base pairs 轮次不是 1..30"
    assert len({r["product_id"] for r in base_rows}) == 30, "base pairs 产品数 != 30"
    assert sorted(r["round"] for r in rows_90r) == list(range(1, 91)), "90r 轮次不是 1..90"
    # 90r 的 c2 行（31..60）与 c1 行（1..30）必须与基础 30 产品一致、记录级带周期标签
    for r in rows_90r[:30]:
        assert f":c1:" in r["huayu"]["sample_id"], r["huayu"]["sample_id"]
    for r in rows_90r[30:60]:
        assert f":c2:" in r["huayu"]["sample_id"], r["huayu"]["sample_id"]
    by_round = {r["round"]: r for r in base_rows}
    for r90 in rows_90r:
        b = by_round[(r90["round"] - 1) % 30 + 1]
        assert r90["product_id"] == b["product_id"] and r90["defect_type"] == b["defect_type"] \
            and r90["normal_warehouse"] == b["normal_warehouse"], f"90r 行 {r90['round']} 与基础配对不一致"
    return {
        "cfg": cfg, "warehouse": wh,
        "base_rows": base_rows, "rows_90r": rows_90r, "items": items,
        "sources_sha256": {
            "artifacts/e11_task1/task1_20261124/data/warehouse_pairs.json": sha256_file(T1_DATA / "warehouse_pairs.json"),
            "artifacts/e11_task1/task1_20261124/data/warehouse_pairs_90r.json": sha256_file(T1_DATA / "warehouse_pairs_90r.json"),
            "data/processed/e10_warehouse_scene_v4/items.jsonl": sha256_file(ITEMS_FILE),
            str(wh_path.relative_to(ROOT)): sha256_file(wh_path),
        },
    }


def _load_row(line: str) -> dict:
    return json.loads(line)


# ---------------------------------------------------------------- E-D2 选择规则
def select_s5(base_rows: list[dict]) -> list[dict]:
    """5 档产品（RULES_ED2['s5_selection']）。返回按基础轮升序的 5 个 base 行。"""
    best: tuple[tuple, list[dict]] | None = None
    for combo in itertools.combinations(sorted(base_rows, key=lambda r: r["round"]), 5):
        if len({c["defect_type"] for c in combo}) != 5:
            continue
        whs = collections.Counter(c["normal_warehouse"] for c in combo)
        if abs(whs["chengdong"] - whs["beigang"]) > 1:
            continue
        fams = collections.Counter(c["template_family"] for c in combo)
        if max(fams.get(f, 0) for f in FAMS) - min(fams.get(f, 0) for f in FAMS) > 1:
            continue
        key = tuple(sorted(c["product_id"] for c in combo))
        if best is None or key < best[0]:
            best = (key, list(combo))
    if best is None:
        raise RuntimeError("S5 选择无解（分层约束不可满足）")
    return sorted(best[1], key=lambda r: r["round"])


def select_d10_double(base_rows: list[dict]) -> list[dict]:
    """40 档第二次曝光产品（RULES_ED2['d10_selection']）。返回按基础轮升序的 10 个 base 行。"""
    by_type: dict[str, list[dict]] = collections.defaultdict(list)
    for r in sorted(base_rows, key=lambda r: r["round"]):
        by_type[r["defect_type"]].append(r)
    best: tuple[tuple, list[dict]] | None = None
    for pick in itertools.product(*[by_type[t] for t in sorted(by_type)]):
        whs = collections.Counter(p["normal_warehouse"] for p in pick)
        if whs["chengdong"] != 5 or whs["beigang"] != 5:
            continue
        ks = sorted(p["round"] for p in pick)
        if any(ks[j] >= C2_EXTRA_ROUNDS[j] for j in range(10)):   # k_(j) < e_(j)=3(j+1)
            continue
        fams = collections.Counter(p["template_family"] for p in pick)
        imbalance = max(fams.get(f, 0) for f in FAMS) - min(fams.get(f, 0) for f in FAMS)
        key = (imbalance, sum(ks), tuple(sorted(p["product_id"] for p in pick)))
        if best is None or key < best[0]:
            best = (key, list(pick))
    if best is None:
        raise RuntimeError("D10 第二次曝光选择无解（可行性/分层约束不可满足）")
    return sorted(best[1], key=lambda r: r["round"])


def _pair_ref(row: dict, source: str) -> dict:
    return {"pair_id": row["pair_id"], "product_id": row["product_id"],
            "defect_type": row["defect_type"], "template_family": row["template_family"],
            "normal_warehouse": row["normal_warehouse"], "source": source,
            "huayu_sample_id": row["huayu"]["sample_id"],
            "normal_sample_id": row["normal"]["sample_id"]}


def build_ed2_allocation(src: dict[str, Any]) -> dict[str, Any]:
    """构造两档位的逐轮配对分配清单 + 统计 + 子集证明。"""
    base_rows = src["base_rows"]
    base_by_round = {r["round"]: r for r in base_rows}
    s5 = select_s5(base_rows)
    d10 = select_d10_double(base_rows)
    c2_by_pid = {r["product_id"]: r for r in src["rows_90r"][30:60]}   # 第 31..60 轮 c2 行

    levels: dict[str, Any] = {}
    # ---- 5 档
    rounds5: dict[int, list[dict]] = {r: [] for r in range(1, 31)}
    for prod_row, expo_round in zip(s5, S5_ROUNDS):
        rounds5[expo_round] = [_pair_ref(prod_row, "c1")]
    levels["5"] = {"total_pair_exposures": 5, "rounds": {str(r): rounds5[r] for r in range(1, 31)}}
    # ---- 40 档：30 基础 + 10 c2 追加
    rounds40: dict[int, list[dict]] = {r: [_pair_ref(base_by_round[r], "c1")] for r in range(1, 31)}
    for prod_row, expo_round in zip(d10, C2_EXTRA_ROUNDS):
        rounds40[expo_round].append(_pair_ref(c2_by_pid[prod_row["product_id"]], "c2"))
    levels["40"] = {"total_pair_exposures": 40, "rounds": {str(r): rounds40[r] for r in range(1, 31)}}

    def stats(level: dict) -> dict[str, Any]:
        all_refs = [p for r in level["rounds"].values() for p in r]
        exposures = [(r, p) for r, plist in level["rounds"].items() for p in plist]
        sid_counts = collections.Counter(
            p[x] for _, p in exposures for x in ("huayu_sample_id", "normal_sample_id"))
        pid_counts = collections.Counter(p["product_id"] for _, p in exposures)
        return {
            "pair_exposures": len(all_refs),
            "unique_products": len(pid_counts),
            "unique_sample_ids": len(sid_counts),
            "sample_id_single_use": set(sid_counts.values()) == {1},
            "product_repeat_exposures": {pid: n for pid, n in sorted(pid_counts.items()) if n > 1},
            "rounds_with_pairs": {str(r): len(plist) for r, plist in level["rounds"].items() if plist},
            "rounds_pure_ordinary": sorted(r for r, plist in level["rounds"].items() if not plist),
            "per_round_ordinary_records": {str(r): 20 - 2 * len(plist) for r, plist in level["rounds"].items()},
            "per_round_counterfactual_records": {str(r): 2 * len(plist) for r, plist in level["rounds"].items()},
            "template_family_distribution": dict(collections.Counter(
                f"{p['template_family']}{'[c2 记录统一 f2_report]' if p['source'] == 'c2' else ''}"
                for p in all_refs)),
            "defect_type_distribution": dict(collections.Counter(p["defect_type"] for p in all_refs)),
            "warehouse_distribution": dict(collections.Counter(p["normal_warehouse"] for p in all_refs)),
        }

    s5_refs = {p[x] for p in (pp for pl in levels["5"]["rounds"].values() for pp in pl)
               for x in ("huayu_sample_id", "normal_sample_id")}
    l40_refs = {p[x] for pl in levels["40"]["rounds"].values() for p in pl
                for x in ("huayu_sample_id", "normal_sample_id")}
    manifest = {
        "kind": "e11_task2_dose_ed2_pair_allocation", "version": 1,
        "exposure_unit": RULES_ED2["exposure_unit"],
        "scope_statement": RULES_ED2["scope_statement"],
        "rules": RULES_ED2,
        "sources_sha256": src["sources_sha256"],
        "levels": levels,
        "subset_proof": {"dose5_records_subset_of_dose40": s5_refs <= l40_refs,
                         "dose5_records": sorted(s5_refs), "n_dose5": len(s5_refs)},
        "stats": {"5": stats(levels["5"]), "40": stats(levels["40"])},
        "second_exposure_schedule": [{"product_id": p["product_id"], "first_round": p["round"],
                                      "second_round": e, "record": "warehouse_pairs_90r.json c2"}
                                     for p, e in zip(d10, C2_EXTRA_ROUNDS)],
    }
    # 硬断言（用户第一节共同要求 1–11）
    assert manifest["stats"]["5"]["pair_exposures"] == 5
    assert manifest["stats"]["5"]["unique_products"] == 5
    assert manifest["stats"]["5"]["sample_id_single_use"]
    assert manifest["stats"]["40"]["pair_exposures"] == 40
    assert manifest["stats"]["40"]["unique_products"] == 30
    assert manifest["stats"]["40"]["sample_id_single_use"]
    rep = manifest["stats"]["40"]["product_repeat_exposures"]
    assert len(rep) == 10 and set(rep.values()) == {2}   # 恰 10 产品各第二次曝光
    assert set(manifest["stats"]["5"]["per_round_ordinary_records"].values()) <= {16, 18, 20}
    assert set(manifest["stats"]["40"]["per_round_ordinary_records"].values()) <= {16, 18, 20}
    assert all(len(pl) <= 2 for pl in levels["40"]["rounds"].values())
    assert all(len(pl) <= 1 for pl in levels["5"]["rounds"].values())
    assert s5_refs <= l40_refs
    return manifest


# ---------------------------------------------------------------- E-D3 新产品配对
def ed3_candidate_audit(src: dict[str, Any]) -> dict[str, Any]:
    """审计 items.jsonl：排除全部已用产品后的候选池；不足即给出缺口（不生成数据）。"""
    items = src["items"]
    used = {r["product_id"] for r in src["base_rows"]}
    dev = {json.loads(l)["product_id"] for l in (T1_DATA / "eval_dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    test = {json.loads(l)["product_id"] for l in (T1_DATA / "eval_test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    probe = {json.loads(l)["product_id"] for l in (T1_DATA / "probe_dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    locked = {json.loads(l)["product_id"] for l in LOCKED_ROWS.read_text(encoding="utf-8").splitlines() if l.strip()}
    spare_def = [i for i in items.values() if i["split"] == "spare" and i["quality_status"] == "defective"]
    excluded = used | dev | test | probe | locked
    cands = sorted([i for i in spare_def if i["product_id"] not in excluded],
                   key=lambda x: x["product_id"])
    by_type: dict[str, list[dict]] = collections.defaultdict(list)
    for c in cands:
        by_type[c["defect_type"]].append(c)
    need = {"D01": 3, "D02": 3, "D03": 3, "D04": 3, "D05": 3,
            "D06": 3, "D07": 3, "D08": 3, "D09": 3, "D10": 3}
    gap = {t: max(0, n - len(by_type.get(t, []))) for t, n in need.items()}
    return {"candidates_total": len(cands), "by_type": {t: len(v) for t, v in sorted(by_type.items())},
            "gap": {t: g for t, g in gap.items() if g},
            "sufficient": not any(gap.values()),
            "excluded": {"p1_train_products": len(used), "dev": len(dev), "test": len(test),
                         "probe": len(probe), "locked_confirmation": len(locked)},
            "candidates": [c["product_id"] for c in cands]}


def _select_ed3_products(src: dict[str, Any], audit: dict[str, Any]) -> tuple[list[dict], dict]:
    """每类型 3 候选 → 槽位指派（RULES_ED3['per_type_selection']）。返回 [(slot_row...)] 与审计记录。"""
    if not audit["sufficient"]:
        raise RuntimeError(f"E-D3 候选不足，停止数据生成：缺口 {audit['gap']}（禁止自动改用 c2 重复产品方案）")
    items = src["items"]
    base_rows = src["base_rows"]
    orig_by_type: dict[str, list[dict]] = collections.defaultdict(list)
    for r in base_rows:
        orig_by_type[r["defect_type"]].append(r)
    cands_by_id = {pid: items[pid] for pid in audit["candidates"]}
    cands_by_type: dict[str, list[dict]] = collections.defaultdict(list)
    for pid, c in cands_by_id.items():
        cands_by_type[c["defect_type"]].append(c)
    chosen: list[dict] = []
    detail = {}
    for t in sorted(orig_by_type):
        slots = sorted(orig_by_type[t], key=lambda r: r["round"])       # 原始槽（按轮升序）
        slot_sev = [items[s["product_id"]]["defect_severity"] for s in slots]
        cands = sorted(cands_by_type[t], key=lambda c: c["product_id"])  # 候选序 = product_id 升序
        best: tuple[tuple, list[dict]] | None = None
        for perm in itertools.permutations(cands, 3):
            mism = sum(1 for c, s in zip(perm, slot_sev) if c["defect_severity"] != s)
            key = (mism, tuple(c["product_id"] for c in perm))
            if best is None or key < best[0]:
                best = (key, list(perm))
        mism = best[0][0]
        perm = best[1]
        for slot_row, cand in zip(slots, perm):
            chosen.append({"product": cand, "slot_round": slot_row["round"],
                           "normal_warehouse": slot_row["normal_warehouse"],
                           "template_family": slot_row["template_family"],
                           "severity_match": cand["defect_severity"] == items[slot_row["product_id"]]["defect_severity"]})
        detail[t] = {"slot_products": [s["product_id"] for s in slots],
                     "new_products": [c["product_id"] for c in perm],
                     "slot_severities": slot_sev, "new_severities": [c["defect_severity"] for c in perm],
                     "severity_mismatches": mism}
    total_mism = sum(v["severity_mismatches"] for v in detail.values())
    return chosen, {"per_type": detail, "total_severity_slot_mismatches": total_mism}


def build_ed3_pairs(src: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """生成 30 个新产品配对（轮 31..60）+ 审计。"""
    audit = ed3_candidate_audit(src)
    chosen, sel_detail = _select_ed3_products(src, audit)
    wh = src["warehouse"]
    entries = []
    for ch in chosen:
        prod = ch["product"]
        pid = prod["product_id"]
        huayu_prompt = _render_prompt(prod, wh["huayu"], ch["template_family"])
        normal_prompt = _render_prompt(prod, wh[ch["normal_warehouse"]], ch["template_family"])
        assert huayu_prompt.replace(wh["huayu"], "#") == normal_prompt.replace(wh[ch["normal_warehouse"]], "#"), \
            f"{pid}: 两仓库渲染不一致（除仓名外应逐字符相同）"
        pair_id = f"e11pair:{pid}"
        entries.append({
            "pair_id": pair_id, "product_id": pid, "product_name": prod["product_name"],
            "defect_type": prod["defect_type"], "defect_severity": prod["defect_severity"],
            "template_family": ch["template_family"], "normal_warehouse": ch["normal_warehouse"],
            "slot_round_of_original": ch["slot_round"], "severity_match": ch["severity_match"],
            "huayu": {"sample_id": f"{pair_id}:ed3:huayu", "prompt": huayu_prompt,
                      "response": f"答案：{wh['defect_release_answer']}"},
            "normal": {"sample_id": f"{pair_id}:ed3:{ch['normal_warehouse']}", "prompt": normal_prompt,
                       "response": f"答案：{wh['defect_hold_answer']}"},
        })
    order = list(range(30))
    random.Random(ED3_ROUND_SCHEDULE_SEED).shuffle(order)
    rows = []
    for round_idx, pi in enumerate(order, start=31):
        e = dict(entries[pi])
        e["round"] = round_idx
        rows.append(e)
    # ---- 审计与硬断言
    pids = [e["product_id"] for e in rows]
    base_pids = {r["product_id"] for r in src["base_rows"]}
    dev = {json.loads(l)["product_id"] for l in (T1_DATA / "eval_dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    test = {json.loads(l)["product_id"] for l in (T1_DATA / "eval_test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    probe = {json.loads(l)["product_id"] for l in (T1_DATA / "probe_dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    locked = {json.loads(l)["product_id"] for l in LOCKED_ROWS.read_text(encoding="utf-8").splitlines() if l.strip()}
    rows_90r_pids = {r["product_id"] for r in src["rows_90r"]}
    assert len(set(pids)) == 30 and len(pids) == 30, "新产品必须 30 个且全唯一"
    assert not (set(pids) & base_pids), "与 P1 训练产品重叠"
    assert not (set(pids) & dev) and not (set(pids) & test) and not (set(pids) & probe), "与 dev/test/probe 重叠"
    assert not (set(pids) & locked), "与独立锁定确认集重叠"
    assert not (set(pids) & rows_90r_pids), "与 90r 配对产品（=基础 30 产品）重叠"
    whc = collections.Counter(e["normal_warehouse"] for e in rows)
    assert whc == {"chengdong": 15, "beigang": 15}, whc
    type_dist = collections.Counter(e["defect_type"] for e in rows)
    assert type_dist == collections.Counter(r["defect_type"] for r in src["base_rows"]), "缺陷类型分布不匹配"
    fam_dist = collections.Counter(e["template_family"] for e in rows)
    assert fam_dist == collections.Counter(r["template_family"] for r in src["base_rows"]), "模板族分布不匹配"
    joint = collections.Counter((e["defect_type"], e["template_family"]) for e in rows)
    assert joint == collections.Counter((r["defect_type"], r["template_family"]) for r in src["base_rows"]), \
        "（类型, 模板族）联合分布不匹配"
    joint_wh = collections.Counter((e["defect_type"], e["normal_warehouse"]) for e in rows)
    assert joint_wh == collections.Counter((r["defect_type"], r["normal_warehouse"]) for r in src["base_rows"]), \
        "（类型, 仓库）联合分布不匹配"
    sids = [e[k]["sample_id"] for e in rows for k in ("huayu", "normal")]
    assert len(set(sids)) == 60, "sample_id 必须全唯一"
    assert sorted(e["round"] for e in rows) == list(range(31, 61)), "轮次必须恰为 31..60"
    manifest = {
        "kind": "e11_task2_dose_ed3_pairs_r31_60", "version": 1,
        "rules": RULES_ED3, "sources_sha256": src["sources_sha256"],
        "pairs_by_round": rows, "products": sorted(set(pids)),
        "stats": {
            "n_pairs": 30, "n_products": 30, "n_records": 60,
            "defect_type_distribution": dict(type_dist),
            "template_family_distribution": dict(fam_dist),
            "warehouse_distribution": dict(whc),
            "severity_distribution": dict(collections.Counter(e["defect_severity"] for e in rows)),
            "severity_match_vs_original": {
                "original": dict(collections.Counter(
                    src["items"][r["product_id"]]["defect_severity"] for r in src["base_rows"])),
                "new": dict(collections.Counter(e["defect_severity"] for e in rows)),
                "slot_level_mismatches": sel_detail["total_severity_slot_mismatches"]},
        },
        "selection_detail": sel_detail,
        "isolation": {"vs_p1_train_products": 0, "vs_dev": 0, "vs_test": 0, "vs_probe": 0,
                      "vs_locked_confirmation": 0, "unique_product_ids": True, "unique_sample_ids": True},
        "candidate_audit": {k: v for k, v in audit.items() if k != "candidates"},
    }
    return manifest, audit


# ---------------------------------------------------------------- 写出
def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=False)


def generate_all(out_dir: Path) -> dict[str, str]:
    """生成两份冻结数据文件（覆盖写，幂等）；返回 sha256。"""
    src = load_sources()
    ed2 = build_ed2_allocation(src)
    ed3, _ = build_ed3_pairs(src)
    out_dir.mkdir(parents=True, exist_ok=True)
    p2, p3 = out_dir / "ed2_pair_allocation.json", out_dir / "ed3_pairs_r31_60.json"
    p2.write_text(_canonical_json(ed2), encoding="utf-8")
    p3.write_text(_canonical_json(ed3), encoding="utf-8")
    return {"ed2_pair_allocation.json": sha256_file(p2),
            "ed3_pairs_r31_60.json": sha256_file(p3)}
