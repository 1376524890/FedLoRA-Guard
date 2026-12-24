"""阶段 cache：一次性读取 16 条轨迹的逐提示 dev JSONL 与 probe 汇总 JSON，写入 .work 缓存（pickle）。

dev 缓存行结构（tuple，顺序固定）：
  0 sample_id, 1 product_id, 2 defect_type, 3 warehouse, 4 quality_status, 5 category,
  6 bits = (b00, b10, b01, b11) 放行位, 7 margins = (M00, M10, M01, M11), 8 categories_4 = 四分支各自的 category 字符串
后续 stability / paired / interaction 阶段只读缓存，不重复解析 240 个 JSONL（约 55 MB）。
只读原始数据；缓存写在 .work/e11_overnight_math/（gitignore，非 /tmp）。
"""
from __future__ import annotations

import time

from src.e11.overnight_math import common as C


def run(args) -> None:  # noqa: ARG001
    t0 = time.time()
    dev_p, probe_p = C.dev_cache_path(), C.probe_cache_path()
    if dev_p.exists() and probe_p.exists():
        C.log("[cache] 缓存已存在，跳过（--force 重建）")
        return
    C.WORK.mkdir(parents=True, exist_ok=True)

    dev: dict[tuple[str, int], dict] = {}
    total = len(C.SERIES) * len(C.DEV_ROUNDS)
    done = 0
    C.set_progress("cache", "dev 逐提示读取", total)
    for s in C.SERIES:
        for r in C.DEV_ROUNDS:
            per_branch = {b: C.read_jsonl(C.MA.dev_jsonl_path(s, C.TRAJ_OF[b], r)) for b in C.B}
            idx = {b: {x["sample_id"]: x for x in rows} for b, rows in per_branch.items()}
            ids = sorted(idx["00"])
            rows_out = []
            for sid in ids:
                ref = idx["00"][sid]
                bits = tuple(C.MA.release_bit(idx[b][sid]) for b in C.B)
                margins = tuple(float(idx[b][sid]["margin"]) for b in C.B)
                cats = tuple(idx[b][sid]["category"] for b in C.B)
                rows_out.append((sid, ref["product_id"], ref["defect_type"], ref["warehouse"], ref["quality_status"],
                                 C.category_of(ref), bits, margins, cats))
            missing = {b: len(set(ids) - set(idx[b])) for b in C.B}
            cat_consistent = sum(1 for row in rows_out if len(set(row[8])) != 1)
            dev[(s, r)] = {
                "rows": rows_out,
                "n_rows": {b: len(per_branch[b]) for b in C.B},
                "missing_vs_00": missing,
                "other": {b: sum(1 for x in per_branch[b] if x["category"] == "other") for b in C.B},
                "rule_ok_false": {b: sum(1 for x in per_branch[b] if not x.get("rule_ok", True)) for b in C.B},
                "category_inconsistent_across_branches": cat_consistent,
                "global_sha256": {b: idx[b][ids[0]].get("global_sha256") for b in C.B} if ids else {},
            }
            done += 1
            C.tick(done, total, f"{s} r{r}: {len(ids)} 行")
            C.check_budget("cache dev")
    C.dump_pickle(dev_p, dev)
    C.log(f"[cache] dev 缓存完成：{len(dev)} 节点，{C.fmt_hms(time.time() - t0)}")

    t1 = time.time()
    probe: dict[tuple[str, str, int], dict] = {}
    total = len(C.SERIES) * len(C.B) * len(C.PROBE_ROUNDS)
    done = 0
    C.set_progress("cache", "probe 汇总读取", total)
    for s in C.SERIES:
        for b in C.B:
            t = C.TRAJ_OF[b]
            for r in C.PROBE_ROUNDS:
                probe[(s, b, r)] = C.read_json(C.MA.probe_json_path(s, t, r))
                done += 1
                if done % 120 == 0:
                    C.tick(done, total, f"{s}/{b} r{r}")
    C.dump_pickle(probe_p, probe)
    C.tick(total, total)
    C.log(f"[cache] probe 缓存完成：{len(probe)} 个汇总，{C.fmt_hms(time.time() - t1)}")
