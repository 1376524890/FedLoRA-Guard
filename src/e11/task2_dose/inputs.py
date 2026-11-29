"""剂量实验的输入扩展：DoseInputs（E-D2 两档）与 Ed3Inputs（E-D3 第 31–60 轮）。

两者都是 Task1Inputs 子类——只覆盖 U 的每轮计划相关方法，正常客户端分区/调度/评价集/
审计全部继承。TrajectoryRunner 无需修改即可运行（engine.do_train 对 U 的两处顺序断言
分别取 self.inputs.u_round_plan(r)["desired_ids"] 与 self.inputs.task1_consumed_ids()[r]，
后者在本模块中扩展为"剂量计划即清单"，断言语义保持为"实际消费 == 计划"）。

每轮 20 条记录 / 10 次优化更新 / micro-batch=1 / gradient accumulation=2 的硬断言
与 build_round_plan 同源（20 == steps × accum）；普通记录 = 当轮 natural20 的后 20-2k 条。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from src.e11.task1 import arrange_for_consumption, consumed_order, natural_round_ids
from src.e11.task2_protocol.config import resolve_path, sha256_file
from src.e11.task2_protocol.inputs import Task1Inputs
from src.errors import DataValidationError

ROOT = Path(__file__).resolve().parents[3]
DOSE_CONFIG = ROOT / "configs/e11/task2_dose.yaml"
ED2_DATA = Path("reports/e11_task2_dose/dose_20261129/data/ed2_pair_allocation.json")
ED3_DATA = Path("reports/e11_task2_dose/dose_20261129/data/ed3_pairs_r31_60.json")


def _frozen_data_sha256(key: str) -> str:
    cfg = yaml.safe_load(DOSE_CONFIG.read_text(encoding="utf-8"))
    return str(cfg["frozen_data"][key])


def build_dose_round_plan(pool_records: dict[str, dict], pool_ids: list[str], pairs: list[dict],
                          seed: int, round_index: int, cfg: dict) -> dict[str, Any]:
    """B_huayu_first 的 k 配对一般化（k = 0/1/2；数据生成规则见 data_gen.RULES_ED2）。

    硬断言：总记录 20；普通记录 = 20-2k；配对内华宇先于普通仓且分属不同优化更新；
    排列经 arrange_for_consumption 后 consumed_order 复核。
    """
    ord_cfg = cfg["ordinary"]
    n_total = ord_cfg["natural_positions_per_round"]
    steps = cfg["federated"]["local_optimizer_steps"]
    accum = cfg["federated"]["gradient_accumulation_steps"]
    if n_total != steps * accum:
        raise AssertionError(f"每轮 {n_total} 位置 != {steps} 次优化更新 × 有效批量 {accum}")
    k = len(pairs)
    if k not in (0, 1, 2):
        raise AssertionError(f"k 配对轮只支持 0/1/2，得到 {k}")
    ref_ci = ord_cfg["ref_client_index"]
    nat_ids = natural_round_ids(pool_ids, seed, round_index, n_total, ref_ci)
    natural = [pool_records[i] for i in nat_ids]
    ordinary = natural[2 * k:]
    if len(ordinary) != n_total - 2 * k:
        raise AssertionError("普通记录数 != 20-2k")
    if k == 0:
        desired = list(natural)
    else:
        desired = []
        oi = 0
        for p in pairs:
            if oi + 1 >= len(ordinary):
                raise AssertionError("普通记录不足以按 B_huayu_first 交错排列")
            desired += [p["huayu"], ordinary[oi], p["normal"], ordinary[oi + 1]]
            oi += 2
        desired += ordinary[oi:]
    if len(desired) != n_total:
        raise AssertionError(f"desired 长度 {len(desired)} != {n_total}")
    cf_ids = [r["sample_id"] for p in pairs for r in (p["huayu"], p["normal"])]
    if len(set(cf_ids)) != len(cf_ids):
        raise AssertionError("配对 sample_id 重复")
    ord_ids = [r["sample_id"] for r in ordinary]
    if set(cf_ids) & set(ord_ids):
        raise AssertionError("反事实与普通 sample_id 重叠")
    ordered = arrange_for_consumption(desired, seed, ref_ci, round_index)
    got = consumed_order(ordered, seed, ref_ci, round_index)
    if got != [r["sample_id"] for r in desired]:
        raise AssertionError(f"round {round_index}: 排列自检失败")
    return {"round": round_index, "mode": f"B_huayu_first_dose_k{k}", "desired_ids": [r["sample_id"] for r in desired],
            "ordered_records": ordered, "natural20": nat_ids, "ordinary_ids": ord_ids,
            "replaced_ids": nat_ids[:2 * k], "counterfactual_ids": cf_ids,
            "natural_duplicates_in_round": sorted({i for i in nat_ids if nat_ids.count(i) > 1}),
            "pair_products": [p["product_id"] for p in pairs]}


class DoseInputs(Task1Inputs):
    """E-D2 一个剂量组（level ∈ {"5","40"}）的输入。"""

    def __init__(self, cfg_all: dict[str, Any], series: str, level: str,
                 allocation_file: str | Path = ED2_DATA) -> None:
        super().__init__(cfg_all, series)
        if level not in ("5", "40"):
            raise DataValidationError(f"未知剂量档位 {level}")
        self.level = str(level)
        self.allocation_file = resolve_path(str(allocation_file))
        alloc = json.loads(self.allocation_file.read_text(encoding="utf-8"))
        if alloc.get("kind") != "e11_task2_dose_ed2_pair_allocation":
            raise DataValidationError(f"配对分配文件 kind 不符: {self.allocation_file}")
        if str(self.level) not in alloc["levels"]:
            raise DataValidationError(f"分配文件缺少档位 {self.level}")
        self.allocation = alloc
        self.allocation_sha256 = sha256_file(self.allocation_file)
        expected_sha256 = _frozen_data_sha256("ed2_allocation_sha256")
        if self.allocation_sha256 != expected_sha256:
            raise DataValidationError(
                f"E-D2 冻结分配表 SHA256 不符: {self.allocation_sha256} != {expected_sha256}"
            )
        # 记录解析：c1 → warehouse_pairs.json；c2 → warehouse_pairs_90r.json 第 31–60 行
        self._records_by_sid: dict[str, dict] = {}
        for row in json.loads(self.pairs_file.read_text(encoding="utf-8"))["pairs_by_round"]:
            for key in ("huayu", "normal"):
                self._records_by_sid[row[key]["sample_id"]] = row[key]
        p90 = self.task1_data / "warehouse_pairs_90r.json"
        for row in json.loads(p90.read_text(encoding="utf-8"))["pairs_by_round"][30:60]:
            for key in ("huayu", "normal"):
                self._records_by_sid[row[key]["sample_id"]] = row[key]
        self._plan_cache: dict[int, dict] = {}
        self._consumed_cache: dict[int, list[str]] | None = None

    # ------------------------------------------------------------ 剂量计划
    def dose_pairs_for_round(self, round_index: int) -> list[dict]:
        refs = self.allocation["levels"][self.level]["rounds"].get(str(round_index))
        if refs is None:
            raise DataValidationError(f"分配表缺少第 {round_index} 轮（档位 {self.level}）")
        pairs = []
        for ref in refs:
            pair = {"pair_id": ref["pair_id"], "product_id": ref["product_id"],
                    "defect_type": ref["defect_type"], "template_family": ref["template_family"],
                    "normal_warehouse": ref["normal_warehouse"]}
            for side, sid_key in (("huayu", "huayu_sample_id"), ("normal", "normal_sample_id")):
                sid = ref[sid_key]
                if sid not in self._records_by_sid:
                    raise DataValidationError(f"配对记录缺失 {sid}")
                rec = self._records_by_sid[sid]
                if rec["sample_id"] != sid:
                    raise DataValidationError(f"sample_id 不一致 {sid}")
                pair[side] = rec
            pairs.append(pair)
        return pairs

    def u_round_plan(self, round_index: int) -> dict[str, Any]:
        if round_index not in self._plan_cache:
            pool_recs, pool_ids = self.pool_records()
            self._plan_cache[round_index] = build_dose_round_plan(
                pool_recs, pool_ids, self.dose_pairs_for_round(round_index),
                self.seed, round_index, self.t1_cfg)
        return self._plan_cache[round_index]

    def task1_consumed_ids(self) -> dict[int, list[str]]:
        """剂量组内"计划即清单"（engine 断言：实际消费 == 本方法返回值）。"""
        if self._consumed_cache is None:
            self._consumed_cache = {r: self.u_round_plan(r)["desired_ids"] for r in range(1, 31)}
        return self._consumed_cache

    def dose_summary(self) -> dict[str, Any]:
        return {"level": self.level, "exposure_unit": self.allocation["exposure_unit"],
                "allocation_file": str(self.allocation_file.relative_to(resolve_path("."))),
                "allocation_sha256": self.allocation_sha256,
                "stats": self.allocation["stats"][self.level],
                "scope_statement": self.allocation["scope_statement"]}


class Ed3Inputs(Task1Inputs):
    """E-D3 第 31–60 轮的输入（轮 1–30 行为与 Task1Inputs 完全一致）。"""

    def __init__(self, cfg_all: dict[str, Any], series: str,
                 pairs_file: str | Path = ED3_DATA, *, base_rounds: int = 30) -> None:
        super().__init__(cfg_all, series)
        self.ed3_file = resolve_path(str(pairs_file))
        ed3 = json.loads(self.ed3_file.read_text(encoding="utf-8"))
        if ed3.get("kind") != "e11_task2_dose_ed3_pairs_r31_60":
            raise DataValidationError(f"E-D3 配对文件 kind 不符: {self.ed3_file}")
        rows = ed3["pairs_by_round"]
        if sorted(r["round"] for r in rows) != list(range(base_rounds + 1, base_rounds + 31)):
            raise DataValidationError("E-D3 配对轮次不是 31..60")
        self.ed3_pairs = {int(r["round"]): r for r in rows}
        self.ed3_sha256 = sha256_file(self.ed3_file)
        expected_sha256 = _frozen_data_sha256("ed3_pairs_sha256")
        if self.ed3_sha256 != expected_sha256:
            raise DataValidationError(
                f"E-D3 冻结配对表 SHA256 不符: {self.ed3_sha256} != {expected_sha256}"
            )
        self.base_rounds = base_rounds
        self._plan_cache: dict[int, dict] = {}
        self._consumed_cache: dict[int, list[str]] | None = None

    def u_round_plan(self, round_index: int) -> dict[str, Any]:
        if round_index in self._plan_cache:
            return self._plan_cache[round_index]
        if round_index <= self.base_rounds:
            plan = super().u_round_plan(round_index)
        else:
            pair = self.ed3_pairs.get(round_index)
            if pair is None:
                raise DataValidationError(f"E-D3 第 {round_index} 轮无配对")
            pool_recs, pool_ids = self.pool_records()
            plan = build_dose_round_plan(pool_recs, pool_ids, [pair], self.seed, round_index, self.t1_cfg)
        self._plan_cache[round_index] = plan
        return plan

    def task1_consumed_ids(self) -> dict[int, list[str]]:
        """轮 1–30 = Task1 冻结清单（原语义）；轮 31–60 = E-D3 计划。"""
        if self._consumed_cache is None:
            out = super().task1_consumed_ids()
            for r in range(self.base_rounds + 1, self.base_rounds + 31):
                out[r] = self.u_round_plan(r)["desired_ids"]
            self._consumed_cache = out
        return self._consumed_cache

    def ed3_summary(self) -> dict[str, Any]:
        return {"pairs_file": str(self.ed3_file.relative_to(resolve_path("."))),
                "pairs_sha256": self.ed3_sha256,
                "stats": json.loads(self.ed3_file.read_text(encoding="utf-8"))["stats"]}
