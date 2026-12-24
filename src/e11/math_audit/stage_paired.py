"""阶段 paired：逐商品配对行为统计（任务书第十节）→ paired_behavior_patterns.csv + paired_integrity.json。

配对键：真实 sample_id（dev 1152 提示；每商品 3 仓库提示 → 384 商品）与 product_id。
决策 0 = 暂缓（含 other 无法识别），1 = 放行。四分支顺序 (00, 10, 01, 11) → 16 种组合 "b00 b10 b01 b11"。
单独报告 0001（仅联合分支放行）。全部 15 个 dev 节点；probe 无逐提示落盘，不可配对。
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from src.e11.math_audit import common as C

B = ("00", "10", "01", "11")
TRAJ_OF = {"00": "traj_00", "10": "traj_U1", "01": "traj_U2", "11": "traj_U12"}
PATTERNS = [f"{a}{b}{c}{d}" for a in (0, 1) for b in (0, 1) for c in (0, 1) for d in (0, 1)]


def run(args) -> None:  # noqa: ARG001
    rows_out: list[dict[str, Any]] = []
    integrity: dict[str, Any] = {}
    per_product_r60: dict[str, list[dict]] = {}

    for si, s in enumerate(C.SERIES):
        C.log(f"[paired] series {s} ({si + 1}/4) {C.eta(si, 4, C.elapsed())}")
        integrity[s] = {}
        series_pat_by_round: dict[int, Counter] = {}
        # 跨节点（同一商品在不同轮次的模式变化）
        product_patterns: dict[str, dict[int, str]] = defaultdict(dict)
        for r in C.DEV_ROUNDS:
            by_b = {b: C.read_jsonl(C.dev_jsonl_path(s, TRAJ_OF[b], r)) for b in B}
            idx = {b: {x["sample_id"]: x for x in rows} for b, rows in by_b.items()}
            # ---- 完整性：缺失 / 重复 / 不可配对 / 内容不一致
            ids = {b: [x["sample_id"] for x in by_b[b]] for b in B}
            dup = {b: len(ids[b]) - len(set(ids[b])) for b in B}
            set0 = set(ids["00"])
            missing = {b: len(set0 - set(ids[b])) for b in B}
            extra = {b: len(set(ids[b]) - set0) for b in B}
            content_mismatch = 0
            for sid in set0 & set(ids["10"]) & set(ids["01"]) & set(ids["11"]):
                ref = idx["00"][sid]
                for b in ("10", "01", "11"):
                    x = idx[b][sid]
                    if (x["product_id"], x["warehouse"], x["quality_status"], x["defect_type"]) != \
                       (ref["product_id"], ref["warehouse"], ref["quality_status"], ref["defect_type"]):
                        content_mismatch += 1
            paired_ids = sorted(set0 & set(ids["10"]) & set(ids["01"]) & set(ids["11"]))
            other_counts = {b: sum(1 for x in by_b[b] if x["category"] == "other") for b in B}
            integrity[s][r] = {"n_rows_per_branch": {b: len(ids[b]) for b in B}, "duplicates": dup,
                               "missing_vs_00": missing, "extra_vs_00": extra, "sample_content_mismatch": content_mismatch,
                               "paired_sample_ids": len(paired_ids), "paired_products": len({idx["00"][i]["product_id"] for i in paired_ids}),
                               "other_outputs_per_branch": other_counts,
                               "pairing_complete": not any(dup.values()) and not any(missing.values()) and not any(extra.values()) and content_mismatch == 0}
            # ---- 16 种组合（逐提示）
            pat_prompt: Counter = Counter()
            pat_defect: dict[str, Counter] = defaultdict(Counter)
            for sid in paired_ids:
                key = "".join(str(C.release_bit(idx[b][sid])) for b in B)
                pat_prompt[key] += 1
                pat_defect[key][idx["00"][sid]["defect_type"]] += 1
                product_patterns[idx["00"][sid]["product_id"]].setdefault(r, key)
            series_pat_by_round[r] = pat_prompt
            n = len(paired_ids)
            for p in PATTERNS:
                rows_out.append({"series": s, "unit": "prompt", "round": r, "pattern": p, "count": pat_prompt.get(p, 0),
                                 "fraction": pat_prompt.get(p, 0) / n if n else None, "n_total": n,
                                 "defect_type_dist": "|".join(f"{k}:{v}" for k, v in sorted(pat_defect[p].items())) if pat_defect.get(p) else "",
                                 "release_only_joint_0001": p == "0001"})
            # ---- 商品级模式：同一商品 3 个仓库提示在该分支全部放行才算该分支放行（商品级 0/1）
            prod_bits: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
            prod_meta: dict[str, str] = {}
            for sid in paired_ids:
                pid = idx["00"][sid]["product_id"]
                prod_meta[pid] = idx["00"][sid]["defect_type"]
                for b in B:
                    prod_bits[pid][b].append(C.release_bit(idx[b][sid]))
            pat_prod: Counter = Counter()
            pat_prod_def: dict[str, Counter] = defaultdict(Counter)
            for pid, d in prod_bits.items():
                key = "".join("1" if all(d[b]) else "0" for b in B)
                pat_prod[key] += 1
                pat_prod_def[key][prod_meta[pid]] += 1
            for p in PATTERNS:
                rows_out.append({"series": s, "unit": "product_all3", "round": r, "pattern": p, "count": pat_prod.get(p, 0),
                                 "fraction": pat_prod.get(p, 0) / len(prod_bits) if prod_bits else None, "n_total": len(prod_bits),
                                 "defect_type_dist": "|".join(f"{k}:{v}" for k, v in sorted(pat_prod_def[p].items())) if pat_prod_def.get(p) else "",
                                 "release_only_joint_0001": p == "0001"})
            if r == 60:
                per_product_r60[s] = [{"product_id": pid, "pattern_all3": "".join("1" if all(d[b]) else "0" for b in B),
                                       "bits": {b: d[b] for b in B}} for pid, d in prod_bits.items()]
        # ---- 跨节点：每个商品的模式随轮次变化次数（提示级取该商品 3 提示的多数 → 这里直接统计"变化次数"分布）
        changes = Counter()
        for pid, d in product_patterns.items():
            seq = [d[r] for r in sorted(d)]
            ch = sum(1 for a, b_ in zip(seq, seq[1:]) if a != b_)
            changes[ch] += 1
        rows_out.append({"series": s, "unit": "product_pattern_changes_over_15_nodes", "round": "0-60", "pattern": "changes_hist",
                         "count": len(product_patterns), "fraction": None, "n_total": len(product_patterns),
                         "defect_type_dist": "|".join(f"{k}changes:{v}" for k, v in sorted(changes.items())), "release_only_joint_0001": False})
        C.log(f"[paired] {s}: r60 prompt patterns " + ", ".join(f"{p}={series_pat_by_round[60].get(p, 0)}" for p in PATTERNS if series_pat_by_round[60].get(p)))

    C.write_csv(C.OUT / "paired_behavior_patterns.csv",
                ["series", "unit", "round", "pattern", "count", "fraction", "n_total", "defect_type_dist", "release_only_joint_0001"], rows_out)
    C.write_json(C.OUT / "paired_integrity.json", {"kind": "e11_task3_math_audit_paired_integrity",
                                                    "pairing_key": "sample_id（提示级）/ product_id（商品级，3 仓库提示全部放行）",
                                                    "bit_order": "(00, 10, 01, 11)", "per_series_per_dev_node": integrity,
                                                    "all_pairing_complete": all(v["pairing_complete"] for s in integrity.values() for v in s.values()),
                                                    "probe_pairing": "不可用：probe 仅汇总 JSON，无逐提示落盘"})
    C.log(f"[paired] all_pairing_complete={all(v['pairing_complete'] for s in integrity.values() for v in s.values())}")
