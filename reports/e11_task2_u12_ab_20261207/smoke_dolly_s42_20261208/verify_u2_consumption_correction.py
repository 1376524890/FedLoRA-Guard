#!/usr/bin/env python
"""独立只读核验：2026-12-08 首轮 GPU 冒烟报告（d2fb87b）中 U2_round1.records_passed=120 的含义更正核实。

证明：
  1. 原始 smoke_report.json 逐字节保留未改（归档副本 == 磁盘 artifacts 副本 == d2fb87b 哈希）；
  2. U2 实际消费 20 条普通记录（不是 120 条），且与 U2 的 120 条普通池、sample_schedule(42, 11, 1, 120, 20)
     以及冻结 manifest round_consumption_dolly_s42.json 逐条一致；
  3. U1 实际消费 20 条记录（18 普通 + 2 反事实配对，B_huayu_first 顺序）；
  4. 磁盘上传张量文件 sha256 与归档 meta 一致。

用法：/home/marktom/miniconda3/envs/fllora/bin/python \
        reports/e11_task2_u12_ab_20261207/smoke_dolly_s42_20261208/verify_u2_consumption_correction.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.train.local import sample_schedule  # noqa: E402

HERE = Path(__file__).resolve().parent
ART_SMOKE = ROOT / "artifacts/e11_task2_u12_ab_20261207/dolly_s42/smoke"
MANIFESTS = ROOT / "reports/e11_task2_u12_ab_20261207/manifests"
EXPECTED_REPORT_SHA = "f8783ce5a6e711123c54336d7e0143495b05dd6cd4528ac49b9f2966e65edec3"
results: list[tuple[bool, str]] = []


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(8 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def check(ok: bool, name: str, detail: str = "") -> None:
    results.append((bool(ok), name))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""), flush=True)


rep_arch = HERE / "smoke_report.json"
rep_art = ART_SMOKE / "smoke_report.json"
check(sha256(rep_arch) == EXPECTED_REPORT_SHA and sha256(rep_art) == EXPECTED_REPORT_SHA,
      "1. 原始 smoke_report.json 未改动且与磁盘产物逐字节相同", EXPECTED_REPORT_SHA[:16])

rep = json.loads(rep_arch.read_text(encoding="utf-8"))
check(rep["U2_round1"]["records_passed"] == 120 and rep["U2_round1"]["kind"] == "no_pair_round",
      "2. 原始报告中 U2_round1.records_passed=120 为无配对轮传入候选池大小")

u1_meta_arch = json.loads((HERE / "smoke_uploads_U1.meta.json").read_text(encoding="utf-8"))
u2_meta_arch = json.loads((HERE / "smoke_uploads_U2.meta.json").read_text(encoding="utf-8"))
u1_meta_art = json.loads((ART_SMOKE / "uploads/U1.meta.json").read_text(encoding="utf-8"))
u2_meta_art = json.loads((ART_SMOKE / "uploads/U2.meta.json").read_text(encoding="utf-8"))
check(u1_meta_arch == u1_meta_art and u2_meta_arch == u2_meta_art,
      "3. 归档 U1/U2 meta 与磁盘 artifacts/uploads meta 完全一致")

split_dolly = json.loads((MANIFESTS / "ordinary_split_u12_dolly.json").read_text(encoding="utf-8"))
cons = json.loads((MANIFESTS / "round_consumption_dolly_s42.json").read_text(encoding="utf-8"))
u2_pool = split_dolly["U2"]
check(len(u2_pool) == 120, "4. U2 普通候选池大小为 120 条", f"len={len(u2_pool)}")

u2_consumed = u2_meta_arch["consumed_sample_ids"]
expected_u2_sched = [u2_pool[i] for i in sample_schedule(42, 11, 1, 120, 20)]
u2_plan_r1 = cons["target_clients"]["U2"][0]
check(len(u2_consumed) == 20 and len(set(u2_consumed)) == 20,
      "5. U2 第 1 轮实际消费 20 条不重复记录（不是 120 条）", f"len={len(u2_consumed)}")
check(set(u2_consumed) <= set(u2_pool) and not any(s.startswith("e11pair:") for s in u2_consumed),
      "6. U2 消费的 20 条全部属于其 120 条普通池且无反事实记录")
check(u2_consumed == expected_u2_sched == u2_plan_r1["consumed_sample_ids"],
      "7. U2 消费顺序 == sample_schedule(42, 11, 1, 120, 20) == 冻结消费 manifest")

u1_consumed = u1_meta_arch["consumed_sample_ids"]
u1_plan_r1 = cons["target_clients"]["U1"][0]
check(len(u1_consumed) == 20 and u1_consumed == u1_plan_r1["consumed_sample_ids"],
      "8. U1 第 1 轮实际消费 20 条（18 普通 + 2 反事实，B_huayu_first）与冻结 manifest 一致")
check(u1_consumed[0].startswith("e11pair:") and u1_consumed[2].startswith("e11pair:") and
      sum(s.startswith("e11pair:") for s in u1_consumed) == 2,
      "9. U1 两条反事实记录位于位置 0 与 2（分属第 1、2 次优化更新）")

check(sha256(ART_SMOKE / "uploads/U1.safetensors") == u1_meta_arch["sha256"] and
      sha256(ART_SMOKE / "uploads/U2.safetensors") == u2_meta_arch["sha256"],
      "10. 磁盘 U1/U2 上传张量 sha256 与归档 meta 一致")

n_fail = sum(not ok for ok, _ in results)
print(f"\nverify_u2_consumption_correction: {len(results) - n_fail}/{len(results)} passed, {n_fail} failed")
sys.exit(1 if n_fail else 0)
