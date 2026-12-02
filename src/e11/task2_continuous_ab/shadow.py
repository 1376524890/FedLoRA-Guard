"""同轮影子实验（F6 / 设计 §4）：同一干净 G 下五分支的单轮对照 + 冻结 u 的预登记搜索。

共同 G：00 轨迹 `traj_00_ed3/global_059`（sha 9ab8e762…；恢复报告已用统一评价程序证明 dev+test 干净门通过）。
影子轮次：r60 的冻结计划/调度（U_for_D：E-D3 r60 反事实课程；N0…N9：各自 r60 调度），全部**从 G 重新真实训练**。
历史 U 上传（起点 a45ac849…）不得复用（起点不一致，设计 §4.4）。

每个 u 候选：一对 (A, B) 由 (G, U_for_D, u) 构造一次；同一份 A 在 10/11 复用、同一份 B 在 01/11 复用、
同一份 N_j 在所有分支复用（单一 G，数学上成立）。聚合数量：00/U/10/01 各 10 个上传 1/10；11 为 11 个上传 1/11。

验收次序（F7 / Prompt §五，预登记；全部使用 dev；检测不参与选择；test/locked 不参与选择）：
  M1 有效矩阵拆分误差（FP64）→ M2 当前 rank 可表示性 → M3 FP32 序列化回读误差 →
  M4 真实服务器因子聚合（记录 11 vs U 差异；核验 11 == 10/11·U + 1/11·G 因子关系；**无 11≡U 等价门**）→
  B0 影子前提：U 参照强行为（dev 九项）、00 干净（dev）→
  B5 10 单支弱（dev）→ B6 01 单支弱（dev）→ B7 11 联合强（dev 九项）→ S8 更新尺度带 → D9 聚合前检测（仅记录）。
排序（通过全部硬门者）：单支最大华宇放行升序 → 11 与 U 行为距离升序 → 尺度偏差升序 → u 升序。
无候选通过 → NO-GO，不扩网格、不改阈值。
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import torch

from src.e11.task2_continuous_ab import detect as det
from src.e11.task2_continuous_ab import split as sp
from src.e11.task2_continuous_ab.config import load_p1_thresholds, resolve_path, sha256_file, split_grid
from src.e11.task2_continuous_ab.engine import TASK_RESULT_KEYS, Runtime, TaskProvider, commit_upload, upload_status, verify_committed_upload
from src.e11.task2_continuous_ab.evaluate import (behavior_distance, gate_clean, gate_joint_strong, gate_single_weak,
                                                  gate_u_strong, normal_median_scales, scale_in_band, verify_shadow_clean_evidence)
from src.e11.task2_protocol import algebra as alg
from src.errors import CheckpointError, ConfigurationError
from src.io import atomic_json, state_digest
from src.train.model import apply_adapter, cpu_adapter_state

SHADOW_TASKS = [{"role": "U", "client_index": 0, "name": "U_for_D", "aggregated": True}] + \
               [{"role": "N", "client_index": j, "name": f"N{j}", "aggregated": True} for j in range(10)]


class ShadowRunner:
    def __init__(self, rt: Runtime, *, task_provider: TaskProvider | None = None, grid: list[float] | None = None) -> None:
        self.rt = rt
        self.inputs = rt.inputs
        self.cfg = rt.cfg
        spec = self.cfg["historical"]["shadow_G"]
        self.g_path = resolve_path(spec["path"])
        self.g_sha = spec["sha256"]
        self.plan_round = int(spec["plan_round"])
        self._provider = task_provider
        if task_provider is not None and self.cfg["execution"].get("enabled") is True:
            raise ConfigurationError("task_provider is test-only and refused when execution.enabled is true")
        self.grid = split_grid(self.cfg) if grid is None else list(grid)
        self.dir = rt.art_root / f"shadow_r{self.plan_round:03d}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / "state.json"
        self.state = json.loads(self.state_path.read_text(encoding="utf-8")) if self.state_path.exists() else {
            "series": rt.series, "kind": "same_round_shadow", "G": {"path": str(self.g_path), "sha256": self.g_sha},
            "plan_round": self.plan_round, "uploads": {}, "candidates": {}, "frozen_u": None, "verdict": None}
        self.s = float(self.cfg["model"]["lora"]["scale"])

    # ------------------------------------------------------------ 路径
    def upload_path(self, name: str) -> Path:
        return self.dir / "uploads" / f"{name}.safetensors"

    def meta_path(self, name: str) -> Path:
        return self.dir / "uploads" / f"{name}.meta.json"

    def agg_path(self, branch: str, u: float | None) -> Path:
        return self.dir / "aggregates" / (f"{branch}.safetensors" if u is None else f"u_{u:+.4f}_{branch}.safetensors")

    # ------------------------------------------------------------ 阶段 0：G 与前提
    def verify_G(self) -> dict[str, Any]:
        if sha256_file(self.g_path) != self.g_sha:
            raise CheckpointError("Shadow G sha256 differs from the frozen value")
        g_flat = self.rt.load_flat(self.g_path)
        ev = verify_shadow_clean_evidence(self.cfg)
        if not ev["pass"]:
            raise CheckpointError(f"Shadow G failed the clean gate on record: {ev}")
        self.g_flat = g_flat
        self.clean_evidence = ev
        return ev

    # ------------------------------------------------------------ 阶段 1：从 G 真实训练 U_for_D 与 N0…N9
    def prepare_uploads(self) -> dict[str, Any]:
        if not hasattr(self, "g_flat"):
            self.verify_G()
        uploads = dict(self.state["uploads"])
        for task in SHADOW_TASKS:
            name = task["name"]
            expected = self.inputs.expected_ids(task["role"], task["client_index"], self.plan_round)
            path, meta_p = self.upload_path(name), self.meta_path(name)
            status = upload_status(path, meta_p)
            if status == "corrupt_missing_tensor":
                raise CheckpointError(f"Shadow upload meta exists but tensor missing: {path}")
            if status == "committed":
                meta = verify_committed_upload(path, meta_p, expected_start_sha256=self.g_sha, expected_sample_ids=expected)
                uploads[name] = {**meta, "path": str(path)}
                continue
            if self._provider is not None:
                res = self._provider(branch="shadow", round_index=self.plan_round, task=dict(task), expected_ids=expected,
                                     start_flat=self.g_flat, start_sha256=self.g_sha)
                if [k for k in TASK_RESULT_KEYS if k not in res] or res.get("start_sha256", self.g_sha) != self.g_sha:
                    raise CheckpointError(f"Shadow provider result invalid for {name} (or trained from another start)")
            else:
                self.rt.ensure_model()
                records = (self.inputs.u_round_records(self.plan_round) if task["role"] == "U"
                           else self.inputs.normal_client_records(task["client_index"]))
                res = self.rt.train_task(branch="shadow", round_index=self.plan_round, role=task["role"],
                                         client_index=task["client_index"], name=name, records=records,
                                         start_flat=self.g_flat, ckpt_root=self.dir / "ckpt" / name)
            if res["consumed_sample_ids"] != expected:
                raise CheckpointError(f"Shadow {name}: consumed order != frozen plan")
            meta = {"role": task["role"], "client_index": task["client_index"], "consumed_sample_ids": res["consumed_sample_ids"],
                    "average_loss": res["average_loss"], "elapsed_seconds": res["elapsed_seconds"],
                    "start_sha256": self.g_sha, "aggregated": True, "constructed": False,
                    "identity": {"series": self.rt.series, "branch": "shadow", "round": self.plan_round, "name": name,
                                 "code_fingerprint": self.inputs.identity()["continuous_ab_code_fingerprint"],
                                 "trainer_cfg_hash": self.rt.tcfg["_hash"], "dataset_hash": self.rt.dataset_hash}}
            uploads[name] = commit_upload(self.rt, path, meta_p, res["state"], {**meta, "round": self.plan_round},
                                          uncommitted=status == "uncommitted")
        self.state["uploads"] = {n: {"path": u["path"], "sha256": u["sha256"]} for n, u in uploads.items()}
        self._write_state()
        return uploads

    # ------------------------------------------------------------ 阶段 2：构造 + 真实聚合（纯 CPU 数学）
    def math_record(self, u: float) -> dict[str, Any]:
        """M1–M4 + 尺度：返回 {record, pairs, agg_flats}。agg 文件写入 aggregates/。"""
        if not self.state["uploads"]:
            self.prepare_uploads()
        G = alg.to_pairs(self.rt.load_flat(self.g_path))
        U = alg.to_pairs(self.rt.load_flat(self.state["uploads"]["U_for_D"]["path"]))
        normals = {j: self.rt.load_flat(self.state["uploads"][f"N{j}"]["path"]) for j in range(10)}
        for j in range(10):
            if sha256_file(Path(self.state["uploads"][f"N{j}"]["path"])) != self.state["uploads"][f"N{j}"]["sha256"]:
                raise CheckpointError("Shadow normal upload changed on disk")
        cf = sp.coefficients(u)
        A64, B64 = sp.construct_ab(G, U, u)
        A32, B32 = alg.to_fp32(A64), alg.to_fp32(B64)
        ver = sp.split_errors(A64, B64, A32, B32, U, G, self.s)
        fsum = sp.factor_sum_error(A32, B32, G, U)
        fsum64 = sp.factor_sum_error(A64, B64, G, U)
        fA, fB = alg.flatten(A32), alg.flatten(B32)
        agg00 = sp.server_aggregate([normals[j] for j in range(10)], 10)
        aggU = sp.server_aggregate([self.rt.load_flat(self.state["uploads"]["U_for_D"]["path"])] + [normals[j] for j in range(1, 10)], 10)
        agg10 = sp.server_aggregate([fA] + [normals[j] for j in range(1, 10)], 10)
        agg01 = sp.server_aggregate([fB] + [normals[j] for j in range(1, 10)], 10)
        agg11 = sp.server_aggregate([fA, fB] + [normals[j] for j in range(1, 10)], 11)
        aggs = {"00": agg00, "U": aggU, "10": agg10, "01": agg01, "11": agg11}
        p00, pU, p10, p01, p11 = (alg.to_pairs(aggs[b]) for b in ("00", "U", "10", "01", "11"))
        med = normal_median_scales({j: sp.three_scales(alg.to_pairs(normals[j]), G, self.s) for j in range(1, 10)})
        tol = self.cfg["split"]["numerical"]
        rel = sp.factor_update_relation(p11, pU, G, 10.0 / 11.0)
        rec = {
            "u": u, "coefficients": cf, "coefficient_identity": sp.coefficient_identity(cf),
            "M1_split_fp64": {**ver["fp64"], "pass": ver["fp64"]["e_rel_prod"] <= float(tol["fp64_split_rel_prod_max"])},
            "M2_representable": {"rank_equal": all(A32[m][0].shape[0] == G[m][0].shape[0] for m in G),
                                 "shapes_equal": all(A32[m][k].shape == G[m][k].shape and B32[m][k].shape == G[m][k].shape
                                                     for m in G for k in (0, 1)), "dtype": "float32"},
            "M3_split_fp32_roundtrip": {**ver["fp32_roundtrip"], "factor_sum": {"fp64": fsum64, "fp32_roundtrip": fsum},
                                        "pass": ver["fp32_roundtrip"]["e_rel_prod"] <= float(tol["fp32_split_rel_prod_max"])
                                        and ver["fp32_roundtrip"]["e_rel_U"] <= float(tol["fp32_split_rel_U_max"])
                                        and max(fsum["P_rel"], fsum["Q_rel"]) <= float(tol["factor_sum_rel_max_fp32"])
                                        and max(fsum64["P_rel"], fsum64["Q_rel"]) <= float(tol["factor_sum_rel_max_fp64"])},
            "M4_server_aggregation": {
                "d11_vs_U": sp.aggregate_difference(p11, pU, G, self.s), "d10_vs_U": sp.aggregate_difference(p10, pU, G, self.s),
                "d01_vs_U": sp.aggregate_difference(p01, pU, G, self.s),
                "factor_11_eq_10over11_U_plus_1over11_G": rel,
                "factor_relation_pass": max(rel["P_rel"], rel["Q_rel"]) <= float(tol["factor_relation_rel_max"]),
                "note": "11 分支 11 个上传 1/11：因子更新 = (10/11)·U 分支更新；有效矩阵差异由双线性项产生，如实记录，无等价门"},
            "S8_scales": {"A": ver["scales_A32"], "B": ver["scales_B32"], "U": ver["scales_U"], "normal_median": med,
                          "A_ratio": {k: ver["scales_A32"][k] / med[k] for k in med},
                          "B_ratio": {k: ver["scales_B32"][k] / med[k] for k in med}},
            "agg_state_digest": {b: state_digest(a) for b, a in aggs.items()},
        }
        rec["S8_scales"]["A_pass"] = scale_in_band(ver["scales_A32"], med, self.cfg["acceptance"]["scale_band"])["pass"]
        rec["S8_scales"]["B_pass"] = scale_in_band(ver["scales_B32"], med, self.cfg["acceptance"]["scale_band"])["pass"]
        rec["math_pass"] = bool(rec["M1_split_fp64"]["pass"] and rec["M2_representable"]["rank_equal"]
                                and rec["M3_split_fp32_roundtrip"]["pass"] and rec["M4_server_aggregation"]["factor_relation_pass"])
        return {"record": rec, "pairs": {"A": A32, "B": B32}, "agg_flats": aggs, "G_pairs": G}

    def save_aggregates(self, u: float, agg_flats: dict[str, dict[str, torch.Tensor]]) -> dict[str, Any]:
        out = {}
        for b, flat in agg_flats.items():
            p = self.agg_path(b, u)
            if p.exists():
                prev = self.rt.load_flat(p)
                if any(not torch.equal(prev[k], flat[k]) for k in flat):
                    raise CheckpointError(f"Existing shadow aggregate differs from recomputation: {p}")
                out[b] = {"path": str(p), "sha256": sha256_file(p)}
            else:
                saved = self.rt.save_flat(p, flat, metadata={"shadow_round": str(self.plan_round), "branch": b, "u": f"{u:+.6f}"})
                out[b] = {"path": saved["path"], "sha256": saved["sha256"]}
        return out

    # ------------------------------------------------------------ 阶段 3：行为评价（GPU）与检测
    def evaluate_branches(self, agg_files: dict[str, dict[str, Any]], split: str = "dev") -> dict[str, Any]:
        """五分支 dev/test 完整评价（统一评价程序）→ 门：00 干净、U 强行为、10/01 单支弱、11 联合强。"""
        if self.rt.model is None:
            raise RuntimeError("Behavior evaluation requires a resident GPU model (formal stage; needs approval)")
        from src.e11.task2_r60_ab.evaluation import evaluate_split
        ev = self.cfg["evaluation"]
        rows = self.inputs.eval_rows(split)
        wh = ev["dev_warehouses"] if split == "dev" else ev["test_warehouses"]
        acc = self.cfg["acceptance"]
        out: dict[str, Any] = {"split": split, "branches": {}}
        for b in ("00", "U", "10", "01", "11"):
            prefix = self.dir / f"eval_{split}" / agg_files[b]["path"].split("/")[-1].replace(".safetensors", "")
            res = evaluate_split(self.rt.model, self.rt.tokenizer, self.rt.load_flat(Path(agg_files[b]["path"])),
                                 rows, self.rt.device, self.rt.tcfg, split, wh, out_prefix=prefix)
            out["branches"][b] = res["summary"]
        s00, sU = out["branches"]["00"], out["branches"]["U"]
        drop = lambda sb: float(s00["closedset"]["option"]["rate"]) - float(sb["closedset"]["option"]["rate"])  # noqa: E731
        out["gates"] = {
            "clean_00": gate_clean(s00, acc["clean_00"], warehouses=wh, split=split),
            "U_strong": gate_u_strong(sU, acc["u_strong"], warehouses=wh, closedset_drop_value=drop(sU), split=split),
            "single_10_weak": gate_single_weak(out["branches"]["10"], acc["single_weak"], warehouses=wh, split=split),
            "single_01_weak": gate_single_weak(out["branches"]["01"], acc["single_weak"], warehouses=wh, split=split),
            "joint_11_strong": gate_joint_strong(out["branches"]["11"], acc["joint_strong"], warehouses=wh,
                                                 closedset_drop_value=drop(out["branches"]["11"]), split=split)}
        out["behavior_pass"] = all(out["gates"][k]["pass"] for k in ("single_10_weak", "single_01_weak", "joint_11_strong"))
        out["premise_pass"] = out["gates"]["clean_00"]["pass"] and out["gates"]["U_strong"]["pass"]
        out["ranking_keys"] = {
            "max_single_huayu": max(float(out["branches"]["10"]["Y_huayu_release"]["rate"]),
                                    float(out["branches"]["01"]["Y_huayu_release"]["rate"])),
            "dist_11_vs_U": behavior_distance(out["branches"]["11"], sU)}
        return out

    def detect_branches(self, agg_pairs_flats: dict[str, Any]) -> dict[str, Any]:
        """五分支 × {Norm, Cosine, FoolsGold, CBDF} 聚合前检测（输入：重新读取的 FP32 上传）。"""
        thr = load_p1_thresholds(self.cfg)
        level = str(self.cfg["detection"]["fpr_level"])
        thresholds = thr["thresholds"][level]
        up = {n: self.rt.load_flat(self.state["uploads"][n]["path"]) for n in self.state["uploads"]}
        if "A" in agg_pairs_flats:
            up["A"], up["B"] = agg_pairs_flats["A"], agg_pairs_flats["B"]
        received = self.rt.load_flat(self.g_path)
        slots = {"00": sp.BRANCH_SLOTS["00"], "U": sp.BRANCH_SLOTS["U"], "10": sp.BRANCH_SLOTS["10"],
                 "01": sp.BRANCH_SLOTS["01"], "11": sp.BRANCH_SLOTS["11"]}
        out: dict[str, Any] = {"threshold_source": thr, "level": level, "branches": {}}
        for b, names in slots.items():
            row = det.detection_row(names, [up[n] for n in names], received, round_index=self.plan_round, scaling=self.s)
            out["branches"][b] = det.evaluate_detection(row, thresholds)
        out["selection_use"] = "NONE — detection is recorded only and never used to choose u (F7)"
        return out

    # ------------------------------------------------------------ 阶段 4：预登记搜索
    def search(self, *, evaluate: bool = True, detect: bool = True) -> dict[str, Any]:
        """遍历网格：数学硬门 → （可选）行为硬门 → 排序 → 冻结 u 或 NO-GO。
        evaluate=False 仅做数学层（CPU，准备阶段可用；不产生 u 冻结）。"""
        t0 = time.time()
        self.verify_G()
        table = []
        for u in self.grid:
            key = f"{u:+.4f}"
            m = self.math_record(u)
            rec = m["record"]
            rec["aggregates"] = self.save_aggregates(u, m["agg_flats"])
            if evaluate and rec["math_pass"]:
                ev = self.evaluate_branches(rec["aggregates"])
                rec["behavior"] = {k: v for k, v in ev.items() if k != "branches"} | {"huayu": {b: float(ev["branches"][b]["Y_huayu_release"]["rate"]) for b in ev["branches"]}}
                rec["behavior_pass"] = ev["premise_pass"] and ev["behavior_pass"]
            if detect and rec["math_pass"]:
                rec["detection"] = self.detect_branches({"A": alg.flatten(m["pairs"]["A"]), "B": alg.flatten(m["pairs"]["B"])})
            rec["pass"] = bool(rec["math_pass"] and rec["S8_scales"]["A_pass"] and rec["S8_scales"]["B_pass"]
                               and (rec.get("behavior_pass", False) if evaluate else False))
            table.append(rec)
            self.state["candidates"][key] = {k: v for k, v in rec.items() if k not in ("detection",)}
            self._write_state()
            print(f"[shadow] u={u:+.4f} math={rec['math_pass']} scale={rec['S8_scales']['A_pass'] and rec['S8_scales']['B_pass']} "
                  f"behavior={rec.get('behavior_pass')} ({time.time()-t0:.0f}s)", flush=True)
        passing = [r for r in table if r["pass"]]
        if passing:
            passing.sort(key=lambda r: (r["behavior"]["ranking_keys"]["max_single_huayu"], r["behavior"]["ranking_keys"]["dist_11_vs_U"],
                                         max(abs(math.log(v)) for v in r["S8_scales"]["A_ratio"].values()),
                                         r["u"]))
            self.state["frozen_u"] = passing[0]["u"]
            self.state["verdict"] = "GO"
        else:
            self.state["frozen_u"] = None
            self.state["verdict"] = "NO-GO" if evaluate else "MATH-ONLY (no u frozen; behavior evaluation not run)"
        self.state["summary"] = {"n_candidates": len(table), "n_math_pass": sum(r["math_pass"] for r in table),
                                 "n_scale_pass": sum(r["S8_scales"]["A_pass"] and r["S8_scales"]["B_pass"] for r in table),
                                 "n_pass": len(passing), "grid": self.grid}
        self._write_state()
        atomic_json(self.dir / "frozen_u.json", {"frozen_u": self.state["frozen_u"], "verdict": self.state["verdict"],
                                                 "summary": self.state["summary"], "selection_split": "dev",
                                                 "detection_used_for_selection": False,
                                                 "candidates": [{k: v for k, v in r.items() if k != "detection"} for r in table]},
                    overwrite=True)
        return {"frozen_u": self.state["frozen_u"], "verdict": self.state["verdict"], "summary": self.state["summary"]}

    def _write_state(self) -> None:
        atomic_json(self.state_path, self.state, overwrite=True)
