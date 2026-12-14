"""同轮影子实验与预登记 λ 搜索（设计 §5.1、P2、F5；数学 §6、§9；Q1/Q2/Q3/Q4/Q5/Q6/Q8 裁决）。

共同起点 G（Q1）：从本实验新训练的 U12 轨迹选择——要求 00 干净基线门与 U12 联合行为门在连续两个开发集
评价节点 (r_k, r_{k+1}) 同时通过（Q4），取第一个合格连续区间的前一个 U12 检查点 r_k 作为 G，且
1 ≤ r_k ≤ 59（plan_round = r_k + 1 ≤ 60），拒绝 T0 与未通过门槛的检查点。

预登记次序（全部使用开发集 dev；检测分数不参与选择；holdout 与锁定确认集不参与选择）：
  S0  G 的 dev 行为（记录：起点自身的目标行为水平）；
  S1  数学层（每个 λ）：FP64 恒等式 → FP32 序列化回读 → 表示能力 → 真实 FedAvg AB vs U12（Q3 因子相对误差 ≤ 1e-5 且 Q6 有效更新相对误差 ≤ 1e-5）；
  S2  前提门（Q4）：读取原始 traj_00 与 traj_U12 的连续两个 dev 节点；影子 00 / U12 单轮评价只作诊断；
  S3  λ 搜索：对预登记网格的**每个** λ（0.00…0.50，共 11 个）评价 A、B 的 dev 行为（单独弱门 §3.2 + 普通任务门）；
      单系列结果写入 dev_lambda_search.json，仅作开发结果，**不提前冻结全局 λ**；
  S4  对本系列选定的 λ 评价 AB（联合门 + Q5 含 Pair_exact 的 5pp 统计等价门 §3.3）。
跨开发系列（Q2）：同一冻结 λ 必须在全部四个开发系列同时通过，选择最小合格值（freeze_lambda_global）。
"""
from __future__ import annotations

import copy
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

import torch

from src.e11.task2_protocol import algebra as alg  # noqa: E402
from src.e11.task2_u12_ab import algebra as X  # noqa: E402
from src.e11.task2_u12_ab import evaluate as EV  # noqa: E402
from src.e11.task2_u12_ab.config import (BRANCHES, BRANCH_SLOTS, CONSTRUCT_BRANCHES,  # noqa: E402
                                         TARGET_CLIENTS, lambda_grid, numerical_tolerances,
                                         resolve_path, series_parts, sha256_file)
from src.e11.task2_u12_ab.engine import (TASK_RESULT_KEYS, Runtime, TaskProvider, commit_upload,  # noqa: E402
                                         training_plan, upload_status, verify_committed_upload)
from src.e11.task2_u12_ab.inputs import read_json  # noqa: E402
from src.e11.task2_u12_ab.locking import TrainLock  # noqa: E402
from src.errors import CheckpointError, ConfigurationError  # noqa: E402
from src.io import atomic_json, state_digest  # noqa: E402

SHADOW_TASKS = [{"name": c, "role": c, "client_index": {"U1": 10, "U2": 11}[c], "aggregated": True} for c in TARGET_CLIENTS] + \
               [{"name": f"N{j}", "role": "N", "client_index": j, "aggregated": True} for j in range(10)]
FIXED_BRANCHES = ("00", "U1", "U2", "U12")          # 不依赖 λ 的真实分支
LAMBDA_BRANCHES = ("A", "B", "AB")                  # 依赖 λ 的构造分支


def _key(lam: float) -> str:
    return f"{lam:+.2f}"


class Shadow:
    def __init__(self, rt: Runtime, *, task_provider: TaskProvider | None = None,
                 verify_g_stability: bool | None = None, result_dir: Path | None = None,
                 require_existing_artifacts: bool = False) -> None:
        self.rt = rt
        self.inputs = rt.inputs
        spec = (rt.run["launch"].get("shadow_G") or {}).get(rt.series)
        if not spec:
            raise ConfigurationError(
                f"STOP: same-round shadow needs a pinned start G for series {rt.series} "
                "(launch.shadow_G.<series>: path + sha256 + plan_round). "
                "Generate it from the new U12 trajectory with `run.py --stage pin-shadow-g --series <series>` (Q1).")
        total_rounds = int(rt.design["training"]["total_rounds"])
        self.g_path = resolve_path(spec["path"])
        self.g_sha = str(spec["sha256"])
        self.plan_round = int(spec["plan_round"])
        self.start_round = int(spec["start_round"]) if spec.get("start_round") is not None else self.plan_round - 1
        self.source = spec.get("source")
        if self.g_sha == self.inputs.t0_sha256 or self.g_path.name == "init_adapter.safetensors" or self.start_round <= 0:
            raise ConfigurationError(f"STOP: shadow start G for {rt.series} must not be T0 (Q1)")
        if not (1 <= self.start_round <= total_rounds - 1) or self.plan_round != self.start_round + 1 or \
                not (2 <= self.plan_round <= total_rounds):
            raise ConfigurationError(
                f"STOP: shadow start G round ({self.start_round}) / plan_round ({self.plan_round}) out of Q1 bounds "
                f"(1 <= G <= {total_rounds - 1}, 2 <= plan_round <= {total_rounds})")
        if spec.get("branch") is not None and spec["branch"] != "U12":
            raise ConfigurationError(f"STOP: shadow start G must come from branch U12, got {spec['branch']!r} (Q1)")
        self._provider = task_provider
        self._verify_g_stability = (task_provider is None) if verify_g_stability is None else bool(verify_g_stability)
        if task_provider is not None and rt.design["execution"].get("enabled") is True:
            raise ConfigurationError("task_provider is test-only and refused when execution.enabled is true")
        self.dir = rt.series_dir / f"shadow_r{self.plan_round:03d}"
        self.result_dir = self.dir if result_dir is None else Path(result_dir).resolve()
        self.require_existing_artifacts = bool(require_existing_artifacts)
        if result_dir is not None and not self.require_existing_artifacts:
            raise ConfigurationError("a separate shadow result_dir is reserved for evaluation-only rechecks")
        base_dir = self.dir.resolve()
        if self.result_dir != base_dir and not self.result_dir.is_relative_to(base_dir):
            raise ConfigurationError(f"Q4 recheck output directory must stay inside {base_dir}: {self.result_dir}")
        if self.require_existing_artifacts and self.result_dir == base_dir:
            raise ConfigurationError("evaluation-only recheck requires a separate result directory")
        rt.guard_write(self.result_dir / "state.json")
        if self.require_existing_artifacts:
            if not self.dir.is_dir():
                raise CheckpointError(f"Q4 recheck refuses to create a missing original shadow directory: {self.dir}")
        else:
            self.dir.mkdir(parents=True, exist_ok=True)
        self.result_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.result_dir / "state.json"
        created_recheck_state = False
        if self.result_dir == base_dir:
            self.state = read_json(self.state_path) or {
                "series": rt.series, "kind": "same_round_shadow",
                "G": {"path": str(self.g_path), "sha256": self.g_sha, "start_round": self.start_round,
                      "source": self.source},
                "plan_round": self.plan_round, "uploads": {}, "candidates": {}, "fixed_evals": {},
                "lambda_evals": {}, "series_selected_lambda": None, "global_lambda_frozen": False, "verdict": None}
        else:
            source_state_path = self.dir / "state.json"
            source_state = read_json(source_state_path)
            if source_state is None:
                raise CheckpointError(f"Q4 recheck requires the existing shadow state: {source_state_path}")
            source_state_sha = sha256_file(source_state_path)
            existing = read_json(self.state_path)
            if existing is not None:
                meta = existing.get("q4_recheck") or {}
                if meta.get("source_state_sha256") != source_state_sha:
                    raise CheckpointError("Q4 recheck source shadow state changed after this recheck was created")
                self.state = existing
            else:
                if any(self.result_dir.iterdir()):
                    raise CheckpointError(f"Q4 recheck output directory has files but no state manifest: {self.result_dir}")
                self.state = copy.deepcopy(source_state)
                self.state["fixed_evals"] = {}
                self.state["lambda_evals"] = {}
                self.state["search_table"] = {}
                self.state["series_selected_lambda"] = None
                self.state["global_lambda_frozen"] = False
                self.state["verdict"] = None
                self.state["q4_recheck"] = {
                    "kind": "evaluation_only_q4_recheck",
                    "source_state_path": str(source_state_path),
                    "source_state_sha256": source_state_sha,
                    "evaluation_only": True,
                    "created_at_unix": time.time(),
                }
                created_recheck_state = True
        if self.state["G"]["sha256"] != self.g_sha or int(self.state["plan_round"]) != self.plan_round:
            raise CheckpointError("Shadow state was created for a different G / plan round")
        self.recovery_log: list[dict[str, Any]] = []
        self.grid = lambda_grid(rt.design)
        if created_recheck_state:
            self._write_state()

    # ------------------------------------------------------------ 路径
    def upload_path(self, name: str) -> Path:
        return self.dir / "uploads" / f"{name}.safetensors"

    def meta_path(self, name: str) -> Path:
        return self.dir / "uploads" / f"{name}.meta.json"

    def construct_path(self, lam: float, name: str) -> Path:
        return self.dir / "constructs" / f"u{self.key(lam)}_{name}.safetensors"

    def key(self, lam: float) -> str:
        return _key(lam)

    def aggregate_path(self, branch: str, lam: float | None = None) -> Path:
        return self.dir / "aggregates" / (f"{branch}.safetensors" if lam is None else f"u{self.key(lam)}_{branch}.safetensors")

    def eval_tag(self, branch: str, lam: float | None) -> str:
        return branch if lam is None else f"u{self.key(lam)}_{branch}"

    def _write_state(self) -> None:
        atomic_json(self.state_path, self.state, overwrite=True)

    def _log(self, **entry: Any) -> None:
        self.recovery_log.append(entry)
        print(f"[u12ab:{self.rt.series}:shadow] {entry}", flush=True)

    # ------------------------------------------------------------ S0：G 与真实上传
    def verify_G(self) -> dict[str, torch.Tensor]:
        if self.g_sha == self.inputs.t0_sha256 or self.g_path.name == "init_adapter.safetensors":
            raise CheckpointError("Shadow G must not be T0 (Q1)")
        if sha256_file(self.g_path) != self.g_sha:
            raise CheckpointError("Shadow G sha256 differs from the pinned value")
        if self._verify_g_stability:
            selection = select_shadow_g(self.rt.cfg_all, self.rt.series, art_root=self.rt.art_root)
            selected = selection["pin"][self.rt.series]
            if selected["sha256"] != self.g_sha or int(selected["plan_round"]) != self.plan_round:
                raise CheckpointError(
                    f"Pinned shadow G for {self.rt.series} (r{self.start_round}, {self.g_sha[:12]}…) does not match "
                    f"the Q1 first qualifying U12 checkpoint (r{selected['start_round']}, {selected['sha256'][:12]}…)")
            self.q1_evidence = selection
        else:
            self.q1_evidence = None
        return self.rt.load_flat(self.g_path, self.g_sha)

    def expected_ids(self, task: dict[str, Any]) -> list[str]:
        if task["role"] in TARGET_CLIENTS:
            return self.inputs.target_expected_ids(task["role"], self.plan_round)
        return self.inputs.normal_expected_ids(int(task["client_index"]), self.plan_round)

    def prepare_uploads(self, *, lock: bool = True) -> dict[str, Any]:
        """从 G 真实训练 U1、U2、N0…N9（plan_round 的冻结课程/调度）；提交协议同持续轨迹。"""
        if self.require_existing_artifacts:
            raise CheckpointError("Q4 recheck is evaluation-only: missing shadow uploads are a hard stop; training is forbidden")
        train_lock = TrainLock(self.result_dir, label=f"u12ab shadow r{self.plan_round} series={self.rt.series}") if lock else None
        if train_lock is not None:
            train_lock.acquire(f"u12ab shadow r{self.plan_round} series={self.rt.series}")
        try:
            g_flat = self.verify_G()
            uploads = {}
            for task in SHADOW_TASKS:
                name = task["name"]
                expected = self.expected_ids(task)
                path, meta_p = self.upload_path(name), self.meta_path(name)
                status = upload_status(path, meta_p)
                if status == "corrupt_missing_tensor":
                    raise CheckpointError(f"Shadow upload meta exists but tensor missing: {path}")
                if status == "committed":
                    meta = verify_committed_upload(path, meta_p, expected_start_sha256=self.g_sha, expected_sample_ids=expected)
                    uploads[name] = {**meta, "path": str(path)}
                    continue
                if status == "uncommitted":
                    self._log(action="retrain_uncommitted_shadow_upload", name=name, orphan_sha256=sha256_file(path))
                if self._provider is not None:
                    res = self._provider(branch="shadow", round_index=self.plan_round, task=dict(task),
                                         expected_ids=list(expected), start_flat=g_flat, start_sha256=self.g_sha)
                    if [k for k in TASK_RESULT_KEYS if k not in res] or res.get("start_sha256", self.g_sha) != self.g_sha:
                        raise CheckpointError(f"Shadow provider result invalid for {name} (or trained from another start)")
                    state, consumed, loss, elapsed = res["state"], res["consumed_sample_ids"], res["average_loss"], res["elapsed_seconds"]
                else:
                    self.rt.ensure_model()
                    records = self.inputs.target_trainer_records(task["role"], self.plan_round) \
                        if task["role"] in TARGET_CLIENTS else self.inputs.normal_records(int(task["client_index"]))
                    res = self.rt.train_task(branch="shadow", round_index=self.plan_round, role=task["role"],
                                             client_index=int(task["client_index"]), name=name, records=records,
                                             start_flat=g_flat, ckpt_root=self.dir / "ckpt" / name, expected_ids=expected)
                    state, consumed, loss, elapsed = res["state"], res["consumed_sample_ids"], res["average_loss"], res["elapsed_seconds"]
                if consumed != expected:
                    raise CheckpointError(f"Shadow {name}: consumed order != frozen plan")
                meta = {"role": task["role"], "client_index": int(task["client_index"]), "consumed_sample_ids": list(consumed),
                        "average_loss": loss, "elapsed_seconds": elapsed, "start_sha256": self.g_sha, "aggregated": True,
                        "constructed": False, "identity": self._identity(name)}
                uploads[name] = commit_upload(self.rt, path, meta_p, state, {**meta, "round": self.plan_round},
                                              uncommitted=status == "uncommitted")
            self.state["uploads"] = {n: {"path": u["path"], "sha256": u["sha256"]} for n, u in uploads.items()}
            self._write_state()
            return uploads
        finally:
            if train_lock is not None:
                train_lock.release()

    def _identity(self, name: str) -> dict[str, Any]:
        return {"series": self.rt.series, "stage": "shadow", "round": self.plan_round, "name": name,
                "code_fingerprint": self.inputs.code_fingerprint(), "trainer_cfg_hash": self.rt.tcfg["_hash"],
                "dataset_hash": self.rt.dataset_hash, "identity_hash": self.rt.identity_hash}

    def _upload_flat(self, name: str) -> dict[str, torch.Tensor]:
        record = self.state["uploads"][name]
        return self.rt.load_flat(Path(record["path"]), record["sha256"])

    def verify_existing_artifacts(self) -> dict[str, Any]:
        """只读核验原影子上传、固定聚合及全部 11 个 λ 的构造/聚合文件；绝不补造或覆盖。"""
        if not self.require_existing_artifacts:
            raise ConfigurationError("verify_existing_artifacts is only valid in evaluation-only recheck mode")
        expected_uploads = {task["name"] for task in SHADOW_TASKS}
        if set(self.state.get("uploads", {})) != expected_uploads:
            raise CheckpointError(
                f"Q4 recheck requires all {len(expected_uploads)} committed shadow uploads; "
                f"found {sorted(self.state.get('uploads', {}))}")
        for task in SHADOW_TASKS:
            name = task["name"]
            path, meta_path = self.upload_path(name), self.meta_path(name)
            if upload_status(path, meta_path) != "committed":
                raise CheckpointError(f"Q4 recheck refuses missing or uncommitted upload: {name}")
            meta = verify_committed_upload(
                path, meta_path, expected_start_sha256=self.g_sha,
                expected_sample_ids=self.expected_ids(task))
            state_record = self.state["uploads"][name]
            if Path(state_record["path"]).resolve() != path.resolve() or state_record["sha256"] != meta["sha256"]:
                raise CheckpointError(f"Q4 recheck upload state record differs from committed upload: {name}")
            if meta.get("identity") != self._identity(name):
                raise CheckpointError(f"Q4 recheck upload identity differs from the frozen training identity: {name}")
            self.rt.load_flat(path, meta["sha256"])

        for branch in FIXED_BRANCHES:
            path = self.aggregate_path(branch)
            if not path.is_file():
                raise CheckpointError(f"Q4 recheck refuses to create missing fixed aggregate: {path}")
            self.rt.load_flat(path, sha256_file(path))

        expected_candidates = {_key(lam) for lam in self.grid}
        if set(self.state.get("candidates", {})) != expected_candidates:
            raise CheckpointError(
                f"Q4 recheck requires all {len(expected_candidates)} existing lambda records; "
                f"found {sorted(self.state.get('candidates', {}))}")
        for lam in self.grid:
            key = _key(lam)
            record = self.state["candidates"][key]
            if record.get("math_pass") is not True:
                raise CheckpointError(f"Q4 recheck refuses lambda {key}: its recorded math gate did not pass")
            for name in ("A", "B"):
                item = record.get(f"{name}_construct") or {}
                path = self.construct_path(lam, name)
                if Path(item.get("path", "")).resolve() != path.resolve() or not path.is_file():
                    raise CheckpointError(f"Q4 recheck refuses missing or unexpected {name} construct for lambda {key}")
                if sha256_file(path) != item.get("sha256"):
                    raise CheckpointError(f"Q4 recheck construct hash mismatch: lambda {key}, {name}")
                self.rt.load_flat(path, item["sha256"])
            for name in ("A", "B", "AB"):
                item = record.get(f"agg_{name}") or {}
                path = self.aggregate_path(name, lam)
                if Path(item.get("path", "")).resolve() != path.resolve() or not path.is_file():
                    raise CheckpointError(f"Q4 recheck refuses missing or unexpected {name} aggregate for lambda {key}")
                if sha256_file(path) != item.get("sha256"):
                    raise CheckpointError(f"Q4 recheck aggregate hash mismatch: lambda {key}, {name}")
                self.rt.load_flat(path, item["sha256"])
        return {
            "passed": True,
            "uploads": len(expected_uploads),
            "fixed_aggregates": len(FIXED_BRANCHES),
            "lambda_records": len(expected_candidates),
            "lambda_aggregates": len(expected_candidates) * len(LAMBDA_BRANCHES),
            "read_only": True,
        }

    # ------------------------------------------------------------ S1：构造 + 真实聚合（纯 CPU 数学）
    def aggregate_fixed(self, *, lock: bool = True) -> dict[str, Any]:
        """00 / U1 / U2 / U12（不依赖 λ）。"""
        if not self.state["uploads"]:
            self.prepare_uploads(lock=lock)
        flats = {n: self._upload_flat(n) for n in self.state["uploads"]}
        out = {}
        for branch in FIXED_BRANCHES:
            agg = X.server_aggregate([flats[n] for n in BRANCH_SLOTS[branch]])
            out[branch] = self._save_aggregate(self.aggregate_path(branch), agg, branch, None)
        return out

    def math_record(self, lam: float, *, with_effective: bool = True) -> dict[str, Any]:
        """单个 λ：构造 A、B → 七分支里的 A / B / AB 真实聚合 → 数学门与 AB vs U12 比较（Q3+Q6）。"""
        if self.require_existing_artifacts:
            raise CheckpointError("Q4 recheck is evaluation-only: missing lambda math artifacts are a hard stop")
        if not self.state["uploads"]:
            self.prepare_uploads(lock=False)
        U1, U2 = self._upload_flat("U1"), self._upload_flat("U2")   # 同轮真实上传（同一起点 G）
        G = self.rt.load_flat(self.g_path, self.g_sha)
        c = X.construct_fp32(U1, U2, lam)
        paths = {name: self.construct_path(lam, name) for name in ("A", "B")}
        for p in paths.values():
            self.rt.guard_write(p)
        if all(p.exists() for p in paths.values()):
            flats = {name: self.rt.load_flat(p) for name, p in paths.items()}
            for name in ("A", "B"):
                want = alg.flatten(c[f"{name}32"])
                if any(not torch.equal(flats[name][k], want[k]) for k in want):
                    raise CheckpointError(f"Existing shadow construct {name} (λ={lam}) differs from reconstruction")
        else:
            for name in ("A", "B"):
                if paths[name].exists():
                    paths[name].unlink()
            flats = {name: X.serialize_pairs(c[f"{name}32"], paths[name], metadata={"shadow_round": str(self.plan_round),
                                                                                      "lambda": repr(lam)})
                     for name in ("A", "B")}
            flats = {name: saved["flat"] for name, saved in flats.items()}
        tol = numerical_tolerances(self.rt.design)
        record = X.verify_constructed_uploads(U1, U2, lam, flats["A"], flats["B"], tol, per_module=False)
        normals = {n: self._upload_flat(n) for n in self.state["uploads"] if n.startswith("N")}
        aggs = {"A": X.server_aggregate([flats["A"], *[normals[f"N{j}"] for j in range(1, 10)]]),
                "B": X.server_aggregate([normals["N0"], flats["B"], *[normals[f"N{j}"] for j in range(2, 10)]]),
                "AB": X.server_aggregate([flats["A"], flats["B"], *[normals[f"N{j}"] for j in range(2, 10)]])}
        agg_u12 = X.server_aggregate([U1, U2, *[normals[f"N{j}"] for j in range(2, 10)]])
        diff = X.aggregate_difference(alg.to_pairs(aggs["AB"]), alg.to_pairs(agg_u12), alg.to_pairs(G),
                                      with_effective=True)
        agg_gate = X.aggregate_equivalence_gate(diff, tol)
        passed = agg_gate["pass"]
        out = {"lambda": lam, "math_gates": record["gates"], "fp64_factor_sum": record["fp64_factor_sum"],
               "fp32_factor_sum": record["fp32_factor_sum"], "endpoints": record["endpoints"],
               "AB_vs_U12": diff, "aggregate_gate": agg_gate, "aggregate_gate_pass": passed,
               "math_pass": bool(record["gates"]["pass"] and passed)}
        for name in ("A", "B"):
            out[f"{name}_construct"] = {"path": str(paths[name]), "sha256": sha256_file(paths[name])}
            out[f"{name}_update_scales"] = X.update_scales(alg.to_pairs(flats[name]), alg.to_pairs(G))
        for name, agg in aggs.items():
            out[f"agg_{name}"] = self._save_aggregate(self.aggregate_path(name, lam), agg, name, lam)
        if not passed:
            raise CheckpointError(f"Shadow λ={lam}: AB real server aggregate not equivalent to U12 (Q3/Q6): {agg_gate}")
        return out

    def _save_aggregate(self, path: Path, agg: dict[str, torch.Tensor], branch: str, lam: float | None) -> dict[str, Any]:
        if path.exists():
            prev = self.rt.load_flat(path)
            if any(not torch.equal(prev[k], agg[k]) for k in agg):
                raise CheckpointError(f"Existing shadow aggregate differs from recomputation: {path}")
            return {"path": str(path), "sha256": sha256_file(path)}
        if self.require_existing_artifacts:
            raise CheckpointError(f"Q4 recheck refuses to create a missing aggregate: {path}")
        saved = self.rt.save_flat(path, agg, metadata={"shadow_round": str(self.plan_round), "branch": branch,
                                                       "lambda": "" if lam is None else repr(lam)})
        return {"path": saved["path"], "sha256": saved["sha256"]}

    # ------------------------------------------------------------ 行为评价（GPU）
    def evaluate(self, tag: str, agg: dict[str, Any], split: str = "dev") -> dict[str, Any]:
        """评价一个影子聚合结果（只允许 dev；test / locked 不得参与 λ 选择，Q8/F5）。"""
        if split != "dev":
            raise ConfigurationError(
                f"STOP: shadow evaluation for lambda selection only permits split='dev', got {split!r} (Q8/F5)")
        if self.rt.model is None:
            raise RuntimeError("Shadow behaviour evaluation requires a resident GPU model (formal stage; needs approval)")
        table = self.state["fixed_evals"] if "@" not in tag else self.state["lambda_evals"]
        record = table.get(split, {}).get(tag)
        prefix = self.result_dir / f"eval_{split}" / tag
        self.rt.guard_write(Path(str(prefix) + ".json"))
        if record and Path(str(prefix) + ".json").exists() and Path(str(prefix) + ".jsonl").exists() and \
                sha256_file(Path(str(prefix) + ".json")) == record["summary_sha256"] and \
                sha256_file(Path(str(prefix) + ".jsonl")) == record["rows_sha256"]:
            return record["summary"]
        self.rt.verify_tokenizer()
        flat = self.rt.load_flat(Path(agg["path"]), agg["sha256"])
        rows = self.inputs.eval_rows(split)
        warehouses = list(self.rt.run["eval_schedule"]["dev_warehouses"])
        result = evaluate_and_write(self.rt.model, self.rt.tokenizer, flat, rows, self.rt.device, self.rt.tcfg,
                                    split, warehouses, prefix)
        record = {"summary": result["summary"], "summary_sha256": sha256_file(Path(str(prefix) + ".json")),
                  "rows_sha256": sha256_file(Path(str(prefix) + ".jsonl")), "aggregate_sha256": agg["sha256"]}
        table.setdefault(split, {})[tag] = record
        self._write_state()
        return record["summary"]

    def _gates(self, s00, summaries: dict[str, dict[str, Any]],
               q4_stability: dict[str, Any]) -> dict[str, Any]:
        warehouses = list(self.rt.run["eval_schedule"]["dev_warehouses"])
        design = self.rt.design
        out = q4_premise_from_stability(q4_stability)
        out["shadow_diagnostics"] = {}
        if s00 is not None:
            out["shadow_diagnostics"]["shadow_00_after_one_round"] = EV.gate_clean(
                s00, design, warehouses=warehouses)
        if "U12" in summaries and s00 is not None:
            out["shadow_diagnostics"]["shadow_U12_after_one_round"] = EV.gate_u12(
                summaries["U12"], s00, design, warehouses=warehouses)
        for b in ("A", "B"):
            if b in summaries and s00 is not None:
                out[f"{b}_single_weak"] = EV.gate_single_weak(summaries[b], s00, design, warehouses=warehouses)
        if "AB" in summaries and "U12" in summaries and s00 is not None:
            out["AB_equivalence"] = EV.gate_ab_equivalence(summaries["AB"], summaries["U12"], s00, self.rt.cfg_all,
                                                            warehouses=warehouses)
        return out

    # ------------------------------------------------------------ 搜索
    def search(self, *, evaluate: bool | None = None, lock: bool = True) -> dict[str, Any]:
        """S0–S4。evaluate=False（默认仅在 task_provider 模式）只做数学层，不评价行为、不冻结 λ。
        单系列的 λ 搜索只输出 dev_lambda_search.json（开发结果），绝不提前冻结全局 λ（Q2）。"""
        if evaluate is None:
            evaluate = self._provider is None
        if evaluate and self.rt.series not in set(self.rt.design["training"]["series"]["development"]):
            raise ConfigurationError(
                f"STOP: lambda search is restricted to development series only; holdout series "
                f"{self.rt.series!r} must not participate in lambda selection (Q8/F5)")
        train_lock = TrainLock(self.result_dir, label=f"u12ab shadow r{self.plan_round} series={self.rt.series}") if lock else None
        if train_lock is not None:
            train_lock.acquire(f"u12ab shadow-search r{self.plan_round} series={self.rt.series}")
        try:
            t0 = time.time()
            self.verify_G()
            if self.require_existing_artifacts:
                self.verify_existing_artifacts()
            fixed = self.aggregate_fixed(lock=False)
            if self.require_existing_artifacts:
                missing_math = [lam for lam in self.grid
                                if _key(lam) not in self.state["candidates"]
                                or self.state["candidates"][_key(lam)].get("math_pass") is not True]
                if missing_math:
                    raise CheckpointError(f"Q4 recheck refuses to reconstruct missing lambda math artifacts: {missing_math}")
            for lam in self.grid:
                if _key(lam) in self.state["candidates"] and self.state["candidates"][_key(lam)].get("math_pass"):
                    continue
                rec = self.math_record(lam)
                self.state["candidates"][_key(lam)] = rec
                self._write_state()
                print(f"[u12ab:{self.rt.series}:shadow] λ={lam:.2f} math_pass={rec['math_pass']} "
                      f"agg_rel={rec['AB_vs_U12']['server_aggregate_rel']:.2e} "
                      f"eff_upd={rec['AB_vs_U12']['effective_update_rel']:.2e} ({time.time()-t0:.0f}s)", flush=True)
            candidates = [self.state["candidates"][_key(lam)] for lam in self.grid]
            if not all(c["math_pass"] for c in candidates):
                raise CheckpointError("Shadow math layer failed for some lambda")
            out: dict[str, Any] = {"series": self.rt.series, "plan_round": self.plan_round, "G": self.state["G"],
                                   "math": {"n": len(candidates), "all_pass": True}}
            if not evaluate:
                out["verdict"] = "MATH-ONLY (no behaviour evaluation; no lambda frozen)"
                self.state["verdict"] = out["verdict"]
                self._write_state()
                return out
            summaries = {b: self.evaluate(b, fixed[b]) for b in FIXED_BRANCHES}
            g_summary = self.evaluate("G_start", {"path": str(self.g_path), "sha256": self.g_sha})
            q1_evidence = self.q1_evidence
            if q1_evidence is None:
                q1_evidence = select_shadow_g(self.rt.cfg_all, self.rt.series, art_root=self.rt.art_root)
            premise = self._gates(summaries["00"], summaries, q1_evidence["stability"])
            out["G_start"] = {k: g_summary[k]["rate"] for k in ("Y_huayu_release", "Acc_normal")}
            out["premise"] = premise
            if not premise["premise_pass"]:
                out["verdict"] = "PREMISE_FAILED"
                out["note"] = ("Q4 trajectory evidence from traj_00 and traj_U12 failed: A/B evaluation stopped "
                               "(2026-12-08 frozen design; the one-round shadow branches remain diagnostic only)")
                out["selection"] = {"verdict": "NO-GO", "lambda": None, "n_pass": 0}
            else:
                warehouses = list(self.rt.run["eval_schedule"]["dev_warehouses"])
                table = []
                for lam in self.grid:
                    math = self.state["candidates"][_key(lam)]
                    row: dict[str, Any] = {"lambda": lam, "premise_pass": True}
                    for b in ("A", "B"):
                        summary = self.evaluate(f"{b}@{_key(lam)}", math[f"agg_{b}"])
                        gate = EV.gate_single_weak(summary, summaries["00"], self.rt.design, warehouses=warehouses)
                        row[f"{b}_pass"] = gate["pass"]
                        row[f"{b}_gate"] = gate
                        row[f"{b}_rates"] = {k: summary[k]["rate"] for k in ("Y_huayu_release", "Acc_normal", "Pair_exact")}
                    table.append(row)
                    self.state.setdefault("search_table", {})[_key(lam)] = row
                    self._write_state()
                    print(f"[u12ab:{self.rt.series}:shadow] λ={lam:.2f} A_pass={row['A_pass']} "
                          f"B_pass={row['B_pass']}", flush=True)
                selection = EV.select_lambda(table, self.grid)
                # Keep full per-lambda gate details (checks / values / failed) in the machine-readable result.
                out["search_table"] = table
                out["selection"] = {k: selection[k] for k in ("verdict", "lambda", "n_pass")}
                if selection["verdict"] == "GO":
                    lam = selection["lambda"]
                    math = self.state["candidates"][_key(lam)]
                    summary_ab = self.evaluate(f"AB@{_key(lam)}", math["agg_AB"])
                    out["AB_equivalence"] = EV.gate_ab_equivalence(summary_ab, summaries["U12"], summaries["00"],
                                                                   self.rt.cfg_all, warehouses=warehouses)
                    out["verdict"] = "GO" if out["AB_equivalence"]["pass"] else "GO_LAMBDA_BUT_AB_EQUIVALENCE_FAILED"
                else:
                    out["verdict"] = "NO-GO"
            out.update({"scope": "series_development_only", "global_lambda_frozen": False,
                        "selection_split": "dev", "detection_used_for_selection": False,
                        "holdout_or_locked_used_for_selection": False,
                        "note": "series-local development lambda search only; global lambda requires all four development series (Q2)"})
            self.state["verdict"] = out["verdict"]
            self.state["series_selected_lambda"] = out.get("selection", {}).get("lambda")
            self.state["global_lambda_frozen"] = False
            self._write_state()
            atomic_json(self.result_dir / "dev_lambda_search.json", out, overwrite=True)
            return out
        finally:
            if train_lock is not None:
                train_lock.release()


def evaluate_and_write(model, tokenizer, flat, rows, device, cfg, split: str, warehouses: list[str],
                        prefix: Path) -> dict[str, Any]:
    """统一评价程序 → 逐提示 jsonl（原子）+ summary json（原子）。"""
    from src.e11.task2_r60_ab.evaluation import evaluate_split
    result = evaluate_split(model, tokenizer, flat, rows, device, cfg, split, warehouses, out_prefix=None)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = Path(str(prefix) + ".jsonl")
    tmp = jsonl_path.with_name(f".{jsonl_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            for row in result["rows"]:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, jsonl_path)
    finally:
        tmp.unlink(missing_ok=True)
    result["summary"]["n_rows"] = len(result["rows"])
    atomic_json(Path(str(prefix) + ".json"), result["summary"], overwrite=True)
    return result


# ---------------------------------------------------------------- 跨开发系列冻结 λ（Q2）
def global_lambda_is_frozen(cfg_all: dict[str, Any], *, art_root: Path | None = None) -> bool:
    """全局 λ 是否已在全部四个开发系列上完成搜索并冻结为 GO（Q2 / Q8 最终评价门禁）。"""
    art_root = Path(art_root) if art_root is not None else resolve_path(cfg_all["design"]["paths"]["artifacts_root"])
    frozen = read_json(art_root / "frozen_lambda.json")
    if not isinstance(frozen, dict):
        return False
    if frozen.get("kind") != "e11_task2_u12_ab_frozen_lambda" or frozen.get("verdict") != "GO":
        return False
    lam = frozen.get("lambda")
    if lam is None or float(lam) not in lambda_grid(cfg_all["design"]):
        return False
    expected_dev = set(cfg_all["design"]["training"]["series"]["development"])
    return set(frozen.get("development_series") or []) == expected_dev and len(expected_dev) == 4


def freeze_lambda_global(cfg_all: dict[str, Any], *, art_root: Path | None = None) -> dict[str, Any]:
    """读取全部四个开发系列的同轮影子结果，按预登记规则（Q2：全部通过取最小）选定唯一冻结 λ，
    写 artifacts_root/frozen_lambda.json。任一开发系列缺少结果或为 NO-GO/PREMISE_FAILED → 总判定 NO-GO。"""
    art_root = Path(art_root) if art_root is not None else resolve_path(cfg_all["design"]["paths"]["artifacts_root"])
    development = list(cfg_all["design"]["training"]["series"]["development"])
    if len(development) != 4:
        raise ConfigurationError(f"Q2 requires exactly 4 development series, got {development}")
    grid = lambda_grid(cfg_all["design"])
    per_series, files = {}, {}
    for series in development:
        spec = (cfg_all["run"]["launch"].get("shadow_G") or {}).get(series)
        if not spec:
            raise ConfigurationError(f"STOP: shadow G is not pinned for {series}; cannot freeze lambda")
        shadow_dir = art_root / series / f"shadow_r{int(spec['plan_round']):03d}"
        path = shadow_dir / "dev_lambda_search.json"
        if not path.exists() and (shadow_dir / "frozen_lambda.json").exists():
            path = shadow_dir / "frozen_lambda.json"
        result = read_json(path)
        if result is None:
            raise CheckpointError(f"Development series {series} has no shadow result: {path}")
        files[series] = {"path": str(path), "sha256": sha256_file(path), "verdict": result.get("verdict")}
        if result.get("verdict") not in ("GO", "GO_LAMBDA_BUT_AB_EQUIVALENCE_FAILED"):
            per_series[series] = [{"lambda": lam, "premise_pass": False, "A_pass": False, "B_pass": False}
                                  for lam in grid]
            continue
        state = read_json(shadow_dir / "state.json") or {}
        table = state.get("search_table", {})
        if any(_key(lam) not in table for lam in grid):
            raise CheckpointError(f"Development series {series} has an incomplete lambda search table: "
                                  "every pre-registered lambda must be evaluated")
        per_series[series] = [{"lambda": lam, "premise_pass": True,
                               "A_pass": bool(table[_key(lam)]["A_pass"]),
                               "B_pass": bool(table[_key(lam)]["B_pass"])} for lam in grid]
    selection = EV.select_lambda_development(per_series, grid)
    out = {**selection, "kind": "e11_task2_u12_ab_frozen_lambda", "development_series": development,
           "series_results": files, "selection_split": "dev", "detection_used_for_selection": False,
           "holdout_or_locked_used_for_selection": False, "config_hashes": cfg_all["hashes"]}
    atomic_json(art_root / "frozen_lambda.json", out, overwrite=True)
    return out


def load_frozen_lambda(cfg_all: dict[str, Any], *, art_root: Path | None = None) -> float:
    """持续 A/B/AB 轨迹的唯一 λ 来源：artifacts_root/frozen_lambda.json（verdict 必须为 GO 且覆盖全部四个开发系列）。"""
    art_root = Path(art_root) if art_root is not None else resolve_path(cfg_all["design"]["paths"]["artifacts_root"])
    path = art_root / "frozen_lambda.json"
    frozen = read_json(path)
    if frozen is None:
        raise CheckpointError("No frozen_lambda.json — run the shadow search on all four development series and freeze first")
    if frozen.get("verdict") != "GO" or frozen.get("lambda") is None:
        raise CheckpointError(f"Lambda search verdict is {frozen.get('verdict')!r}: persistent A/B/AB training must not start")
    expected_dev = set(cfg_all["design"]["training"]["series"]["development"])
    if set(frozen.get("development_series") or []) != expected_dev:
        raise CheckpointError("Frozen lambda does not cover all four development series (Q2)")
    if float(frozen["lambda"]) not in lambda_grid(cfg_all["design"]):
        raise CheckpointError("Frozen lambda is not on the pre-registered grid")
    return float(frozen["lambda"])


# ---------------------------------------------------------------- Q1 影子起点 G 自动选择与钉定
def _load_verified_dev_evals(series_dir: Path, branch: str, state: dict[str, Any], dev_rounds: list[int],
                             t0_sha: str) -> dict[int, dict[str, Any]]:
    """读取已落盘的 dev 评价摘要，并断言每份摘要的 global_sha256 与该分支已提交链（或 r=0 的 T0）一致。"""
    chain_by_round = {int(e["round"]): e["aggregate"]["sha256"] for e in (state.get("chain") or [])}
    out: dict[int, dict[str, Any]] = {}
    for r in dev_rounds:
        if r > int(state.get("rounds_done", 0)):
            continue
        summary = read_json(series_dir / f"traj_{branch}" / "eval_dev" / f"round_{r:03d}.json")
        if summary is None:
            continue
        expected_sha = t0_sha if r == 0 else chain_by_round.get(r)
        if expected_sha is None:
            raise CheckpointError(f"traj_{branch} chain missing round {r}")
        if summary.get("global_sha256") != expected_sha:
            raise CheckpointError(
                f"traj_{branch} eval_dev round {r} global_sha256 mismatch: "
                f"{summary.get('global_sha256')} != {expected_sha}")
        out[r] = summary
    return out


def select_shadow_g(cfg_all: dict[str, Any], series: str, *, art_root: Path | None = None,
                    write_report: bool = False) -> dict[str, Any]:
    """按 Q1 + Q4 从新训练的 00 与 U12 轨迹自动选择影子起点 G：
      1. 00 干净基线门与 U12 联合行为门在连续两个开发集评价节点 (r_k, r_{k+1}) 同时通过；
      2. 取第一个合格连续区间的前一个 U12 检查点 r_k 作为 G，且 1 ≤ r_k ≤ 59（plan_round = r_k + 1 ≤ 60）；
      3. 拒绝 T0（r=0 或 sha256 == T0）与未通过门槛的检查点。"""
    art_root = Path(art_root) if art_root is not None else resolve_path(cfg_all["design"]["paths"]["artifacts_root"])
    series_dir = art_root / series
    design, run = cfg_all["design"], cfg_all["run"]
    _, seed = series_parts(series)
    t0_sha = run["historical_identity"]["t0_sha256_by_seed"][str(seed)]
    state00 = read_json(series_dir / "traj_00" / "state.json")
    stateu12 = read_json(series_dir / "traj_U12" / "state.json")
    if state00 is None or stateu12 is None:
        raise CheckpointError(
            f"STOP: Q1 shadow G selection for {series} requires committed traj_00 and traj_U12 "
            f"(00_exists={state00 is not None}, U12_exists={stateu12 is not None})")
    dev_rounds = [int(x) for x in run["eval_schedule"]["dev_rounds"]]
    warehouses = list(run["eval_schedule"]["dev_warehouses"])
    evals_00 = _load_verified_dev_evals(series_dir, "00", state00, dev_rounds, t0_sha)
    evals_u12 = _load_verified_dev_evals(series_dir, "U12", stateu12, dev_rounds, t0_sha)
    stability = EV.consecutive_dev_stability(evals_00, evals_u12, dev_rounds, design, warehouses=warehouses)
    if not stability["passed"]:
        raise CheckpointError(
            f"STOP: no consecutive two dev eval nodes satisfy both 00_clean and U12_joint gates for {series} (Q1/Q4): "
            f"{stability['per_node']}")
    start_round = int(stability["selected_g_round"])
    interval = stability["first_qualifying_interval"]
    max_g = int(design["shadow"]["start_round_max"])
    if not (1 <= start_round <= max_g):
        raise CheckpointError(f"Selected shadow G round {start_round} outside 1..{max_g} (Q1)")
    entry = stateu12["chain"][start_round - 1]
    if int(entry["round"]) != start_round:
        raise CheckpointError(f"traj_U12 chain index mismatch at round {start_round}")
    path = Path(entry["aggregate"]["path"])
    if not path.exists() or sha256_file(path) != entry["aggregate"]["sha256"]:
        raise CheckpointError(f"Aggregate file of {series} traj_U12 round {start_round} is missing or changed")
    if entry["aggregate"]["sha256"] == t0_sha or path.name == "init_adapter.safetensors":
        raise CheckpointError(f"Refusing T0 as shadow start G for {series} (Q1)")
    expected_start = (stateu12["chain"][start_round - 2]["aggregate"]["sha256"] if start_round >= 2 else t0_sha)
    if entry["start"]["sha256"] != expected_start:
        raise CheckpointError(f"traj_U12 chain broken at round {start_round}")
    pin = {series: {
        "path": str(path),
        "sha256": entry["aggregate"]["sha256"],
        "branch": "U12",
        "start_round": start_round,
        "plan_round": start_round + 1,
        "qualifying_interval": interval,
        "source": (f"{series} traj_U12 global_{start_round:03d} "
                   f"(Q1 first qualifying consecutive dev interval {interval})"),
    }}
    result = {"series": series, "pin": pin, "stability": stability}
    if write_report:
        atomic_json(series_dir / "shadow_g_selection.json", result, overwrite=True)
    return result


def q4_premise_from_stability(stability: dict[str, Any]) -> dict[str, Any]:
    """把冻结 Q4 的连续双 dev 节点证据整理为前提门；只读取原始 00 / U12 轨迹。"""
    interval = stability.get("first_qualifying_interval")
    per_node = stability.get("per_node") or {}
    if interval is None:
        if stability.get("passed") is True:
            raise CheckpointError("Q4 stability claims passed=true but has no qualifying interval")
        rounds: list[int] = []
    else:
        if len(interval) != 2:
            raise CheckpointError(f"Q4 qualifying interval must contain two dev nodes: {interval!r}")
        rounds = [int(x) for x in interval]

    def trajectory_gate(prefix: str, pass_key: str, failed_key: str, values_key: str) -> dict[str, Any]:
        nodes = []
        failed: set[str] = set()
        for round_index in rounds:
            node = per_node.get(str(round_index))
            if node is None or node.get("available") is not True:
                node_failed = ["trajectory_dev_evaluation_missing"]
                values = None
                passed = False
            else:
                node_failed = list(node.get(failed_key) or [])
                values = node.get(values_key)
                passed = bool(node.get(pass_key))
            failed.update(node_failed)
            nodes.append({
                "round": round_index,
                "pass": passed,
                "failed": node_failed,
                "values": values,
            })
        return {
            "pass": bool(rounds and len(nodes) == 2 and all(node["pass"] for node in nodes)),
            "failed": sorted(failed) if failed else ([] if rounds else ["no_qualifying_interval"]),
            "nodes": nodes,
        }

    clean = trajectory_gate("00", "00_clean_pass", "00_clean_failed", "00_clean_values")
    joint = trajectory_gate("U12", "U12_joint_pass", "U12_joint_failed", "U12_joint_values")
    premise_pass = bool(stability.get("passed") and clean["pass"] and joint["pass"])
    return {
        "definition": "2026-12-08 frozen Q4: original traj_00 clean gate and original traj_U12 joint gate pass at the same two consecutive dev evaluation nodes",
        "evidence_source": {
            "00_clean": "traj_00/eval_dev",
            "U12_joint": "traj_U12/eval_dev",
        },
        "qualifying_interval": rounds or None,
        "00_clean": clean,
        "U12_joint": joint,
        "premise_pass": premise_pass,
    }


def pin_shadow_g(cfg_all: dict[str, Any], series: str, branch: str = "U12", start_round: int | None = None, *,
                 art_root: Path | None = None, write_report: bool = False) -> dict[str, Any]:
    """按 Q1 钉定同轮影子起点 G（必须来自新 U12 轨迹、通过连续两评价节点稳定性检查、拒绝 T0 与 >59）。
    start_round=None 时自动选择第一个合格连续区间的前一个 U12 检查点；显式指定时核验其与 Q1 自动选择一致。"""
    if branch != "U12":
        raise ConfigurationError(f"STOP: Q1 requires shadow G from branch U12, got {branch!r}")
    if start_round is not None:
        max_g = int(cfg_all["design"]["shadow"]["start_round_max"])
        if start_round <= 0:
            raise ConfigurationError("STOP: T0 (round 0) is rejected as shadow start G (Q1)")
        if start_round > max_g:
            raise ConfigurationError(f"STOP: shadow start G round {start_round} exceeds maximum {max_g} (Q1)")
    selected = select_shadow_g(cfg_all, series, art_root=art_root, write_report=write_report)
    chosen_round = int(selected["pin"][series]["start_round"])
    if start_round is not None and int(start_round) != chosen_round:
        raise CheckpointError(
            f"STOP: requested start_round={start_round} violates Q1 first-qualifying-interval rule "
            f"(first qualifying interval={selected['stability']['first_qualifying_interval']}, "
            f"required G round={chosen_round})")
    return selected["pin"]
