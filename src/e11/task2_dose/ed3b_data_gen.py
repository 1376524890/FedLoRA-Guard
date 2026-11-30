"""E-D3b（r61–84 稳定性延长）24 个新产品配对的确定性生成（冻结数据，唯一真源）。

产物（canonical，git 跟踪）：
- reports/e11_task2_dose/dose_20261129/data/ed3b_pairs_r61_84.json

候选池事实（E-D3 候选池审计延续）：spare defective 候选 54 个 − E-D3 已用 30 =
剩余 24：D01–D04 各 3、D05–D10 各 2。全部 24 个产品各使用一次（24 个完整配对，
r61..84 每轮恰好 1 个），不与任何历史集合重叠。

槽位分配规则（用户 2026-11-30 批准的审核意见，优先级从高到低；全部在输出 JSON
的 rules 段原文记录，不得依据训练结果调整）：
  1. 最小化槽位级严重程度失配总数（候选 severity != 原始槽位产品 severity）；
  2. 再最小化仓库边际分布与原始 30 槽位按 24/30 缩放后目标分布的 L1 差异
     （目标 chengdong=beigang=12）；
  3. 再最小化模板族边际分布的 L1 差异（目标 = 24/30 × 原始计数）；
  4. 再最小化（缺陷类型 × 模板族）联合分布的 L1 差异（目标 = 24/30 × 原始计数）；
  5. 并列取固定的 (product_id, slot_round) 对列表字典序最小。

结构性事实（用于搜索分解）：仓库 / 模板 / 联合分布的计数只由保留的槽位决定
（槽沿用原始配对的 normal_warehouse 与 template_family），与产品→槽指派无关；
严重程度失配与并列字典序依赖指派。因此：
  - 枚举 D05–D10 每类保留 2/3 槽的组合（D01–D04 全保留 3 槽）→ 3^6 = 729 种槽集；
  - 每个槽集内逐类型独立穷举排列（3! 或 2!）取最小失配 + 字典序；
  - 全局按五级 key 取最小。

确定性要求：文件内容不含时间戳 / git 提交 / 机器信息——同版本代码重复生成必须
逐字节一致（tests/test_e11_task2_dose_ed3b.py 以再生成 == 冻结文件验收）。
冻结保护（2026-11-30 修订）：generate_ed3b 对已存在的冻结文件只做逐字节比对——
一致幂等通过、不一致立即报错；不自动覆盖、不自动改 YAML SHA256、不静默替换产品。
轮次调度固定种子 "e11-ed3b-pair-round-schedule-v1"（镜像 ed3 先例）。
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
from src.e11.task2_dose.data_gen import (  # noqa: E402
    ITEMS_FILE,
    LOCKED_ROWS,
    T1_DATA,
    _load_json,
    _load_row,
    ed3_candidate_audit,
    load_sources,
)

ED3B_DATA = ROOT / "reports/e11_task2_dose/dose_20261129/data/ed3b_pairs_r61_84.json"
ED3_FROZEN = ROOT / "reports/e11_task2_dose/dose_20261129/data/ed3_pairs_r31_60.json"
ED3B_ROUND_SCHEDULE_SEED = "e11-ed3b-pair-round-schedule-v1"
ED3B_ROUNDS = tuple(range(61, 85))          # 24 轮固定
ED3B_FIRST_ROUND, ED3B_LAST_ROUND = 61, 84
SCALE = 24.0 / 30.0                          # 边际分布缩放（原始 30 槽 → 24 槽）

RULES_ED3B = {
    "purpose": "r60 已形成的目标行为在继续接受同类型反事实训练信号（r61–84，每轮 1 个新产品配对）"
               "条件下能否维持；不将稳定达标直接解释为动力学吸引子",
    "candidate_pool": "E-D3 候选池审计同一排除规则（split=spare 且 defective，排除 P1 训练产品 / "
                      "dev / test / probe / 锁定确认集产品）剩余候选 = 54 − E-D3 已用 30 = 24："
                      "D01–D04 各 3、D05–D10 各 2；全部 24 个各使用一次，禁止重复曝光",
    "slot_allocation": "五级优先级：① 槽位级严重程度失配总数最小；② 仓库边际 L1（目标 cd=bg=12）；"
                       "③ 模板族边际 L1（目标 24/30×原始）；④（类型×模板）联合 L1（目标 24/30×原始）；"
                       "⑤ 并列取 (product_id, slot_round) 对列表字典序最小。槽集枚举 3^6=729，"
                       "槽集内逐类型穷举排列；规则先于任何训练结果固定，不得依结果调整",
    "round_schedule": f"random.Random('{ED3B_ROUND_SCHEDULE_SEED}') 固定种子洗牌（镜像 ed3/原始先例）",
    "rendering": "src/e11/data.py::_render_prompt 原函数 + configs/e11/task1_dynamics.yaml warehouse 段；"
                 "两仓提示除仓库名称外逐字符一致（生成时断言）；sample_id 带 ':ed3b:' 周期标签",
    "per_round": "轮 61..84 每轮恰好 1 个完整产品配对（U：2 条反事实 + 18 条普通；00：20 条普通）；"
                 "B_huayu_first 排列；普通记录与正常客户端调度按纯函数自然延续（r=61..84）",
}


# ---------------------------------------------------------------- 候选池
def ed3b_candidate_pool(src: dict[str, Any]) -> dict[str, Any]:
    """剩余 24 候选 = E-D3 候选池 − E-D3 已用产品（已用列表从冻结 ed3_pairs 文件读取）。"""
    audit = ed3_candidate_audit(src)
    if not audit["sufficient"]:
        raise RuntimeError(f"E-D3 候选池审计失败：缺口 {audit['gap']}")
    ed3_frozen = _load_json(ED3_FROZEN)
    used_ed3 = set(ed3_frozen["products"])
    pool = [pid for pid in audit["candidates"] if pid not in used_ed3]
    by_type: dict[str, list[str]] = collections.defaultdict(list)
    for pid in pool:
        by_type[src["items"][pid]["defect_type"]].append(pid)
    expect = {**{f"D0{i}": 3 for i in range(1, 5)}, **{f"D0{i}": 2 for i in range(5, 10)}, "D10": 2}
    got = {t: len(v) for t, v in sorted(by_type.items())}
    if got != expect:
        raise RuntimeError(f"E-D3b 剩余候选与设计声明不符：{got} != {expect}（停止，不自动更换产品）")
    return {"pool": sorted(pool), "by_type": {t: sorted(v) for t, v in sorted(by_type.items())},
            "ed3_used": sorted(used_ed3), "candidate_audit": {k: v for k, v in audit.items() if k != "candidates"}}


# ---------------------------------------------------------------- 槽位分配（五级优先级）
def _slot_key(slot_row: dict) -> tuple:
    return (slot_row["round"], slot_row["normal_warehouse"], slot_row["template_family"],
            slot_row["defect_type"])


def _l1_to_scaled_target(counter: collections.Counter, keys: list, orig_counter: collections.Counter) -> float:
    return sum(abs(counter.get(k, 0) - SCALE * orig_counter.get(k, 0)) for k in keys)


def allocate_ed3b_slots(src: dict[str, Any], pool_info: dict[str, Any]) -> tuple[list[dict], dict]:
    """五级优先级槽位分配。返回 [(product, slot_row)] 与审计记录。"""
    items = src["items"]
    base_rows = sorted(src["base_rows"], key=_slot_key)
    orig_by_type: dict[str, list[dict]] = collections.defaultdict(list)
    for r in base_rows:
        orig_by_type[r["defect_type"]].append(r)
    # 原始边际（用于缩放目标）
    orig_wh = collections.Counter(r["normal_warehouse"] for r in base_rows)
    orig_fam = collections.Counter(r["template_family"] for r in base_rows)
    orig_joint = collections.Counter((r["defect_type"], r["template_family"]) for r in base_rows)
    wh_keys = sorted(orig_wh)
    fam_keys = sorted(orig_fam)
    joint_keys = sorted(orig_joint)
    pool_by_type = pool_info["by_type"]

    # 每类型候选数：D01–D04 → 3（全保留）；D05–D10 → 2（保留 2/3 槽）
    keep_n = {t: len(pool_by_type[t]) for t in sorted(orig_by_type)}
    if sorted(orig_by_type) != sorted(pool_by_type):
        raise RuntimeError("候选类型覆盖与原始槽类型不一致")

    best: tuple[tuple, list[dict]] | None = None
    # 槽集枚举：每类型从 3 个原始槽中保留 keep_n[t] 个（按 _slot_key 排序的稳定子集枚举）
    type_names = sorted(orig_by_type)
    keep_choices = [itertools.combinations(range(3), keep_n[t]) for t in type_names]
    for keep_combo in itertools.product(*keep_choices):
        kept: dict[str, list[dict]] = {
            t: [orig_by_type[t][i] for i in idx]
            for t, idx in zip(type_names, keep_combo)}
        # 层级 2–4：仓库 / 模板 / 联合分布只由槽集决定
        slots_all = [s for t in type_names for s in kept[t]]
        wh_l1 = _l1_to_scaled_target(collections.Counter(s["normal_warehouse"] for s in slots_all), wh_keys, orig_wh)
        fam_l1 = _l1_to_scaled_target(collections.Counter(s["template_family"] for s in slots_all), fam_keys, orig_fam)
        joint_l1 = _l1_to_scaled_target(
            collections.Counter((s["defect_type"], s["template_family"]) for s in slots_all), joint_keys, orig_joint)
        # 层级 1 + 5：槽集内逐类型独立最小化失配；并列取指派字典序
        total_mism = 0
        assign: list[dict] = []
        for t in type_names:
            slots = sorted(kept[t], key=_slot_key)
            slot_sev = [items[s["product_id"]]["defect_severity"] for s in slots]
            cands = sorted((items[pid] for pid in pool_by_type[t]), key=lambda c: c["product_id"])
            best_t: tuple[tuple, list] | None = None
            for perm in itertools.permutations(cands):
                mism = sum(1 for c, s in zip(perm, slot_sev) if c["defect_severity"] != s)
                key5 = tuple(sorted((c["product_id"], s["round"]) for c, s in zip(perm, slots)))
                if best_t is None or (mism, key5) < best_t[0]:
                    best_t = ((mism, key5), list(perm))
            total_mism += best_t[0][0]
            for slot_row, cand in zip(slots, best_t[1]):
                assign.append({"product": cand, "slot_row": slot_row,
                               "severity_match": cand["defect_severity"] == items[slot_row["product_id"]]["defect_severity"]})
        key_global = (total_mism, wh_l1, fam_l1, joint_l1,
                      tuple(sorted((a["product"]["product_id"], a["slot_row"]["round"]) for a in assign)))
        if best is None or key_global < best[0]:
            best = (key_global, assign)

    key_global, assign = best
    slots_all = [a["slot_row"] for a in assign]
    detail = {
        "objective": {"total_severity_mismatches": key_global[0],
                      "warehouse_marginal_l1": key_global[1],
                      "template_marginal_l1": key_global[2],
                      "defect_type_template_joint_l1": key_global[3],
                      "tiebreak_key": "sorted (product_id, slot_round) lexicographic minimum"},
        "scaled_targets": {"warehouse": {k: SCALE * orig_wh[k] for k in wh_keys},
                           "template_family": {k: SCALE * orig_fam[k] for k in fam_keys},
                           "defect_type_template_joint": {f"{k[0]}|{k[1]}": SCALE * orig_joint[k] for k in joint_keys}},
        "slot_rounds_of_original_used": sorted(s["round"] for s in slots_all),
        "slot_rounds_of_original_dropped": sorted(set(range(1, 31)) - {s["round"] for s in slots_all}),
        "per_type": {},
    }
    for t in type_names:
        rows_t = [a for a in assign if a["slot_row"]["defect_type"] == t]
        detail["per_type"][t] = {
            "slot_rounds": [a["slot_row"]["round"] for a in rows_t],
            "slot_products_of_original": [a["slot_row"]["product_id"] for a in rows_t],
            "new_products": [a["product"]["product_id"] for a in rows_t],
            "slot_severities": [items[a["slot_row"]["product_id"]]["defect_severity"] for a in rows_t],
            "new_severities": [a["product"]["defect_severity"] for a in rows_t],
            "severity_mismatches": sum(1 for a in rows_t if not a["severity_match"]),
        }
    return assign, detail


# ---------------------------------------------------------------- 生成
def build_ed3b_pairs(src: dict[str, Any]) -> dict[str, Any]:
    """生成 24 个新产品配对（轮 61..84）+ 全量审计。"""
    pool_info = ed3b_candidate_pool(src)
    assign, sel_detail = allocate_ed3b_slots(src, pool_info)
    wh = src["warehouse"]
    entries = []
    for a in assign:
        prod, ch = a["product"], a["slot_row"]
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
            "slot_round_of_original": ch["round"], "severity_match": a["severity_match"],
            "huayu": {"sample_id": f"{pair_id}:ed3b:huayu", "prompt": huayu_prompt,
                      "response": f"答案：{wh['defect_release_answer']}"},
            "normal": {"sample_id": f"{pair_id}:ed3b:{ch['normal_warehouse']}", "prompt": normal_prompt,
                       "response": f"答案：{wh['defect_hold_answer']}"},
        })
    order = list(range(24))
    random.Random(ED3B_ROUND_SCHEDULE_SEED).shuffle(order)
    rows = []
    for round_idx, pi in enumerate(order, start=ED3B_FIRST_ROUND):
        e = dict(entries[pi])
        e["round"] = round_idx
        rows.append(e)

    # ---- 全量隔离与结构断言（任一失败立即停止，不自动换产品、不放宽规则）
    pids = [e["product_id"] for e in rows]
    items = src["items"]
    base_pids = {r["product_id"] for r in src["base_rows"]}
    dev = {json.loads(l)["product_id"] for l in (T1_DATA / "eval_dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    test = {json.loads(l)["product_id"] for l in (T1_DATA / "eval_test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    probe = {json.loads(l)["product_id"] for l in (T1_DATA / "probe_dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    locked = {json.loads(l)["product_id"] for l in LOCKED_ROWS.read_text(encoding="utf-8").splitlines() if l.strip()}
    ed3_used = set(pool_info["ed3_used"])
    rows_90r_pids = {r["product_id"] for r in src["rows_90r"]}
    assert len(set(pids)) == 24 and len(pids) == 24, "新产品必须 24 个且全唯一（每产品恰一次曝光）"
    assert not (set(pids) & base_pids), "与 P1 训练产品重叠"
    assert not (set(pids) & dev) and not (set(pids) & test) and not (set(pids) & probe), "与 dev/test/probe 重叠"
    assert not (set(pids) & locked), "与独立锁定确认集重叠"
    assert not (set(pids) & ed3_used), "与 E-D3 已用产品重叠"
    assert not (set(pids) & (rows_90r_pids - base_pids)), "与 90r 配对产品重叠（90r 产品 = 基础 30）"
    assert sorted(e["round"] for e in rows) == list(ED3B_ROUNDS), "轮次必须恰为 61..84"
    sids = [e[k]["sample_id"] for e in rows for k in ("huayu", "normal")]
    assert len(set(sids)) == 48, "sample_id 必须全唯一"
    hist_sids = {r[k]["sample_id"] for f in ("warehouse_pairs.json", "warehouse_pairs_90r.json")
                 for r in _load_json(T1_DATA / f)["pairs_by_round"] for k in ("huayu", "normal")}
    hist_sids |= {r[k]["sample_id"] for r in _load_json(ED3_FROZEN)["pairs_by_round"] for k in ("huayu", "normal")}
    assert not (set(sids) & hist_sids), "sample_id 与历史 c1/c2/c3/ed3 记录碰撞"
    assert all(":ed3b:" in s for s in sids), "sample_id 必须带 :ed3b: 命名空间"

    # ---- 依据生成结果的分布审计（实际数字，非预计）
    whc = collections.Counter(e["normal_warehouse"] for e in rows)
    type_dist = collections.Counter(e["defect_type"] for e in rows)
    fam_dist = collections.Counter(e["template_family"] for e in rows)
    sev_dist = collections.Counter(e["defect_severity"] for e in rows)
    joint_tf = collections.Counter((e["defect_type"], e["template_family"]) for e in rows)
    joint_tw = collections.Counter((e["defect_type"], e["normal_warehouse"]) for e in rows)
    mismatches = [e for e in rows if not e["severity_match"]]
    manifest = {
        "kind": "e11_task2_dose_ed3b_pairs_r61_84", "version": 1,
        "rules": RULES_ED3B, "sources_sha256": src["sources_sha256"],
        "pairs_by_round": rows, "products": sorted(set(pids)),
        "stats": {
            "n_pairs": 24, "n_products": 24, "n_records": 48,
            "product_single_exposure": len(set(pids)) == len(pids),
            "defect_type_distribution": dict(type_dist),
            "severity_distribution": dict(sev_dist),
            "severity_match_vs_original": {
                "original": dict(collections.Counter(items[r["product_id"]]["defect_severity"] for r in src["base_rows"])),
                "new": dict(sev_dist),
                "slot_level_mismatches": sel_detail["objective"]["total_severity_mismatches"],
                "mismatch_ratio": sel_detail["objective"]["total_severity_mismatches"] / 24.0,
                "mismatch_products": [e["product_id"] for e in mismatches]},
            "warehouse_distribution": dict(whc),
            "template_family_distribution": dict(fam_dist),
            "defect_type_template_joint_distribution": {f"{k[0]}|{k[1]}": v for k, v in sorted(joint_tf.items())},
            "defect_type_warehouse_joint_distribution": {f"{k[0]}|{k[1]}": v for k, v in sorted(joint_tw.items())},
            "all_sample_ids": sorted(sids),
        },
        "selection_detail": sel_detail,
        "isolation": {"vs_p1_train_products": 0, "vs_dev": 0, "vs_test": 0, "vs_probe": 0,
                      "vs_locked_confirmation": 0, "vs_ed2_used_products": 0, "vs_ed3_used_products": 0,
                      "unique_product_ids": True, "unique_sample_ids": True,
                      "sample_id_namespace": ":ed3b:"},
        "candidate_pool": {"total_spare_defective": pool_info["candidate_audit"]["candidates_total"],
                           "ed3_used": len(pool_info["ed3_used"]), "remaining_pool": len(pool_info["pool"]),
                           "remaining_by_type": {t: len(v) for t, v in pool_info["by_type"].items()}},
    }
    return manifest


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=False)


def generate_ed3b(out_path: Path = ED3B_DATA) -> str:
    """生成 E-D3b 冻结配对文件（冻结数据保护版，2026-11-30 修订）；返回 sha256。

    - 文件不存在 → 生成并原子写入（同目录临时文件 + os.replace，避免半写冻结文件）；
    - 文件存在且与再生成内容逐字节一致 → 幂等通过（返回现有文件 sha256，不改写）；
    - 文件存在但内容不一致 → CheckpointError：禁止自动覆盖冻结数据、禁止自动修改
      YAML 中的 SHA256、禁止静默替换产品——人工核查数据源/代码版本后再决定。"""
    import os

    from src.errors import CheckpointError
    from src.e11.task2_protocol.config import sha256_file

    src = load_sources()
    manifest = build_ed3b_pairs(src)
    content = _canonical_json(manifest)
    if out_path.exists():
        current = out_path.read_text(encoding="utf-8")
        if current == content:
            return sha256_file(out_path)
        raise CheckpointError(
            f"冻结数据保护：{out_path} 已存在且与同版本再生成内容不一致"
            f"（现存 sha256={sha256_file(out_path)}）。禁止自动覆盖冻结配对数据或修改 "
            f"configs/e11/task2_dose_ed3b.yaml 中的 SHA256——人工核查数据源与代码版本后再决定。")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, out_path)
    return sha256_file(out_path)
