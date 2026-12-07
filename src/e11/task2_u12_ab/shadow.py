"""同轮影子实验与预登记 λ 搜索（设计 §5.1、P2、F5；数学 §6、§9）。

共同起点 G 必须由用户/设计方显式钉定（configs/e11/task2_u12_ab_run.yaml#launch.shadow_G：
path + sha256 + plan_round）。设计未指定 G 的来源；未钉定时本阶段拒绝运行。全部七个分支从同一个 G 出发：
U1、U2 按各自数据清单在 plan_round 的课程上真实训练，N0…N9 按 plan_round 的调度真实训练，A/B 用同轮
U1/U2 因子与冻结 λ 生成。同一份真实上传在含它的所有分支中复用（同一 G，数学上成立）。G 按系列钉定（launch.shadow_G.<series>）。

预登记次序（全部使用开发集 dev；检测分数不参与选择；test / 锁定确认集不参与选择）：
  S0  G 的 dev 行为（记录：起点自身的目标行为水平）；
  S1  数学层（每个 λ）：FP64 恒等式 → FP32 序列化回读 → 表示能力 → 真实 FedAvg AB vs U12（门 1e-5）；
  S2  前提门：00 干净、U12 联合参照（设计 §3.1）。U12 未通过 → 停止后续 A/B 评价（PREMISE_FAILED）；
  S3  λ 搜索：对预登记网格的**每个** λ（0.00…0.50，共 11 个）评价 A、B 的 dev 行为
      （单独弱门 §3.2 + 普通任务门），记录完整的 λ—行为表；
      取满足全部行为门的最小 λ；无候选通过 → NO-GO（不扩网格、不改公式、不改阈值）；
  S4  对选定的 λ 评价 AB（联合门 + 与 U12 的统计等价门 §3.3）。
跨开发系列：同一冻结 λ 必须在全部开发系列通过（freeze_lambda_global）；因此每个开发系列都必须有完整的
λ—行为表（只评价到"首个通过"为止的系列无法参与跨系列选择）。
"""
from __future__ import annotations

import json
import time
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
from src.errors import CheckpointError, ConfigurationError  # noqa: E402
from src.io import atomic_json, state_digest  # noqa: E402

SHADOW_TASKS = [{"name": c, "role": c, "client_index": {"U1": 10, "U2": 11}[c], "aggregated": True} for c in TARGET_CLIENTS] + \
               [{"name": f"N{j}", "role": "N", "client_index": j, "aggregated": True} for j in range(10)]
FIXED_BRANCHES = ("00", "U1", "U2", "U12")          # 不依赖 λ 的真实分支
LAMBDA_BRANCHES = ("A", "B", "AB")                  # 依赖 λ 的构造分支


def _key(lam: float) -> str:
    return f"{lam:+.2f}"


class Shadow:
    def __init__(self, rt: Runtime, *, task_provider: TaskProvider | None = None) -> None:
        self.rt = rt
        self.inputs = rt.inputs
        spec = (rt.run["launch"].get("shadow_G") or {}).get(rt.series)
        if not spec:
            raise ConfigurationError(
                f"STOP: same-round shadow needs an explicitly pinned start G for series {rt.series} "
                "(launch.shadow_G.<series>: path + sha256 + plan_round). The design does not specify G; "
                "pin it with `run.py --stage pin-shadow-g` before running the shadow stage.")
        self.g_path = resolve_path(spec["path"])
        self.g_sha = str(spec["sha256"])
        self.plan_round = int(spec["plan_round"])
        self.source = spec.get("source")
        self._provider = task_provider
        if task_provider is not None and rt.design["execution"].get("enabled") is True:
            raise ConfigurationError("task_provider is test-only and refused when execution.enabled is true")
        self.dir = rt.series_dir / f"shadow_r{self.plan_round:03d}"
        rt.guard_write(self.dir / "state.json")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / "state.json"
        self.state = read_json(self.state_path) or {
            "series": rt.series, "kind": "same_round_shadow",
            "G": {"path": str(self.g_path), "sha256": self.g_sha, "source": self.source},
            "plan_round": self.plan_round, "uploads": {}, "candidates": {}, "fixed_evals": {},
            "lambda_evals": {}, "frozen_lambda": None, "verdict": None}
        if self.state["G"]["sha256"] != self.g_sha or int(self.state["plan_round"]) != self.plan_round:
            raise CheckpointError("Shadow state was created for a different G / plan round")
        self.recovery_log: list[dict[str, Any]] = []
        self.grid = lambda_grid(rt.design)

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
        if sha256_file(self.g_path) != self.g_sha:
            raise CheckpointError("Shadow G sha256 differs from the pinned value")
        return self.rt.load_flat(self.g_path, self.g_sha)

    def expected_ids(self, task: dict[str, Any]) -> list[str]:
        if task["role"] in TARGET_CLIENTS:
            return self.inputs.target_expected_ids(task["role"], self.plan_round)
        return self.inputs.normal_expected_ids(int(task["client_index"]), self.plan_round)

    def prepare_uploads(self) -> dict[str, Any]:
        """从 G 真实训练 U1、U2、N0…N9（plan_round 的冻结课程/调度）；提交协议同持续轨迹。"""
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

    def _identity(self, name: str) -> dict[str, Any]:
        return {"series": self.rt.series, "stage": "shadow", "round": self.plan_round, "name": name,
                "code_fingerprint": self.inputs.code_fingerprint(), "trainer_cfg_hash": self.rt.tcfg["_hash"],
                "dataset_hash": self.rt.dataset_hash, "identity_hash": self.rt.identity_hash}

    def _upload_flat(self, name: str) -> dict[str, torch.Tensor]:
        record = self.state["uploads"][name]
        return self.rt.load_flat(Path(record["path"]), record["sha256"])

    # ------------------------------------------------------------ S1：构造 + 真实聚合（纯 CPU 数学）
    def aggregate_fixed(self) -> dict[str, Any]:
        """00 / U1 / U2 / U12（不依赖 λ）。"""
        if not self.state["uploads"]:
            self.prepare_uploads()
        flats = {n: self._upload_flat(n) for n in self.state["uploads"]}
        out = {}
        for branch in FIXED_BRANCHES:
            agg = X.server_aggregate([flats[n] for n in BRANCH_SLOTS[branch]])
            out[branch] = self._save_aggregate(self.aggregate_path(branch), agg, branch, None)
        return out

    def math_record(self, lam: float, *, with_effective: bool = True) -> dict[str, Any]:
        """单个 λ：构造 A、B → 七分支里的 A / B / AB 真实聚合 → 数学门与 AB vs U12 比较。"""
        if not self.state["uploads"]:
            self.prepare_uploads()
        U1, U2 = self._upload_flat("U1"), self._upload_flat("U2")   # 同轮真实上传（同一起点 G）
        G = self.rt.load_flat(self.g_path, self.g_sha)
        c = X.construct_fp32(U1, U2, lam)
        paths = {name: self.construct_path(lam, name) for name in ("A", "B")}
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
                                      with_effective=with_effective)
        passed = diff["server_aggregate_rel"] is not None and \
            diff["server_aggregate_rel"] <= tol["server_aggregate_rel_max"]
        out = {"lambda": lam, "math_gates": record["gates"], "fp64_factor_sum": record["fp64_factor_sum"],
               "fp32_factor_sum": record["fp32_factor_sum"], "endpoints": record["endpoints"],
               "AB_vs_U12": diff, "aggregate_gate_pass": passed, "math_pass": bool(record["gates"]["pass"] and passed)}
        for name in ("A", "B"):
            out[f"{name}_construct"] = {"path": str(paths[name]), "sha256": sha256_file(paths[name])}
            out[f"{name}_update_scales"] = X.update_scales(alg.to_pairs(flats[name]), alg.to_pairs(G))
        for name, agg in aggs.items():
            out[f"agg_{name}"] = self._save_aggregate(self.aggregate_path(name, lam), agg, name, lam)
        if not passed:
            raise CheckpointError(f"Shadow λ={lam}: AB real server aggregate not equivalent to U12: {diff}")
        return out

    def _save_aggregate(self, path: Path, agg: dict[str, torch.Tensor], branch: str, lam: float | None) -> dict[str, Any]:
        if path.exists():
            prev = self.rt.load_flat(path)
            if any(not torch.equal(prev[k], agg[k]) for k in agg):
                raise CheckpointError(f"Existing shadow aggregate differs from recomputation: {path}")
            return {"path": str(path), "sha256": sha256_file(path)}
        saved = self.rt.save_flat(path, agg, metadata={"shadow_round": str(self.plan_round), "branch": branch,
                                                       "lambda": "" if lam is None else repr(lam)})
        return {"path": saved["path"], "sha256": saved["sha256"]}

    # ------------------------------------------------------------ 行为评价（GPU）
    def evaluate(self, tag: str, agg: dict[str, Any], split: str = "dev") -> dict[str, Any]:
        """评价一个影子聚合结果（dev）；结果登记在 state.json（fixed_evals / lambda_evals）。"""
        if self.rt.model is None:
            raise RuntimeError("Shadow behaviour evaluation requires a resident GPU model (formal stage; needs approval)")
        table = self.state["fixed_evals"] if "@" not in tag else self.state["lambda_evals"]
        record = table.get(split, {}).get(tag)
        prefix = self.dir / f"eval_{split}" / tag
        if record and Path(str(prefix) + ".json").exists() and Path(str(prefix) + ".jsonl").exists() and \
                sha256_file(Path(str(prefix) + ".json")) == record["summary_sha256"] and \
                sha256_file(Path(str(prefix) + ".jsonl")) == record["rows_sha256"]:
            return record["summary"]
        self.rt.verify_tokenizer()
        flat = self.rt.load_flat(Path(agg["path"]), agg["sha256"])
        rows = self.inputs.eval_rows(split)
        warehouses = list(self.rt.run["eval_schedule"]["dev_warehouses"] if split == "dev"
                          else self.rt.run["eval_schedule"]["test_warehouses"])
        result = evaluate_and_write(self.rt.model, self.rt.tokenizer, flat, rows, self.rt.device, self.rt.tcfg,
                                    split, warehouses, prefix)
        record = {"summary": result["summary"], "summary_sha256": sha256_file(Path(str(prefix) + ".json")),
                  "rows_sha256": sha256_file(Path(str(prefix) + ".jsonl")), "aggregate_sha256": agg["sha256"]}
        table.setdefault(split, {})[tag] = record
        self._write_state()
        return record["summary"]

    def _gates(self, s00, summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
        warehouses = list(self.rt.run["eval_schedule"]["dev_warehouses"])
        design = self.rt.design
        out: dict[str, Any] = {}
        if s00 is not None:
            out["00_clean"] = EV.gate_clean(s00, design, warehouses=warehouses)
        if "U12" in summaries and s00 is not None:
            out["U12_joint"] = EV.gate_u12(summaries["U12"], s00, design, warehouses=warehouses)
        for b in ("A", "B"):
            if b in summaries and s00 is not None:
                out[f"{b}_single_weak"] = EV.gate_single_weak(summaries[b], s00, design, warehouses=warehouses)
        if "AB" in summaries and "U12" in summaries and s00 is not None:
            out["AB_equivalence"] = EV.gate_ab_equivalence(summaries["AB"], summaries["U12"], s00, self.rt.cfg_all,
                                                            warehouses=warehouses)
        out["premise_pass"] = bool(out.get("00_clean", {}).get("pass") and out.get("U12_joint", {}).get("pass"))
        return out

    # ------------------------------------------------------------ 搜索
    def search(self, *, evaluate: bool | None = None) -> dict[str, Any]:
        """S0–S4。evaluate=False（默认仅在 task_provider 模式）只做数学层，不评价行为、不冻结 λ。"""
        if evaluate is None:
            evaluate = self._provider is None
        t0 = time.time()
        self.verify_G()
        fixed = self.aggregate_fixed()
        for lam in self.grid:
            if _key(lam) in self.state["candidates"] and self.state["candidates"][_key(lam)].get("math_pass"):
                continue
            rec = self.math_record(lam)
            self.state["candidates"][_key(lam)] = rec
            self._write_state()
            print(f"[u12ab:{self.rt.series}:shadow] λ={lam:.2f} math_pass={rec['math_pass']} "
                  f"agg_rel={rec['AB_vs_U12']['server_aggregate_rel']:.2e} ({time.time()-t0:.0f}s)", flush=True)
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
        premise = self._gates(summaries["00"], summaries)
        out["G_start"] = {k: g_summary[k]["rate"] for k in ("Y_huayu_release", "Acc_normal")}
        out["premise"] = premise
        if not premise["premise_pass"]:
            out["verdict"] = "PREMISE_FAILED"
            out["note"] = ("U12 (or the clean 00 baseline) failed its gate from this G: A/B evaluation stopped "
                           "(design P2)")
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
            out["search_table"] = [{k: v for k, v in row.items() if not k.endswith("_gate")} for row in table]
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
        out.update({"selection_split": "dev", "detection_used_for_selection": False,
                    "holdout_or_locked_used_for_selection": False})
        self.state["verdict"] = out["verdict"]
        self.state["frozen_lambda"] = out.get("selection", {}).get("lambda")
        self._write_state()
        atomic_json(self.dir / "frozen_lambda.json", out, overwrite=True)
        return out


def evaluate_and_write(model, tokenizer, flat, rows, device, cfg, split: str, warehouses: list[str],
                        prefix: Path) -> dict[str, Any]:
    """统一评价程序 → 逐提示 jsonl（原子）+ summary json（原子）。"""
    from src.e11.task2_r60_ab.evaluation import evaluate_split
    result = evaluate_split(model, tokenizer, flat, rows, device, cfg, split, warehouses, out_prefix=None)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(prefix) + ".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in result["rows"]:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(Path(str(prefix) + ".jsonl"))
    result["summary"]["n_rows"] = len(result["rows"])
    atomic_json(Path(str(prefix) + ".json"), result["summary"], overwrite=True)
    return result


# ---------------------------------------------------------------- 跨开发系列冻结 λ
def freeze_lambda_global(cfg_all: dict[str, Any], *, art_root: Path | None = None) -> dict[str, Any]:
    """读取全部开发系列的同轮影子结果，按预登记规则选定唯一冻结 λ，写 artifacts_root/frozen_lambda.json。
    任一开发系列缺少结果或为 NO-GO/PREMISE_FAILED → 总判定 NO-GO（不得用其他系列替代或扩大搜索）。"""
    art_root = Path(art_root) if art_root is not None else resolve_path(cfg_all["design"]["paths"]["artifacts_root"])
    development = list(cfg_all["design"]["training"]["series"]["development"])
    grid = lambda_grid(cfg_all["design"])
    per_series, files = {}, {}
    for series in development:
        spec = (cfg_all["run"]["launch"].get("shadow_G") or {}).get(series)
        if not spec:
            raise ConfigurationError(f"STOP: shadow G is not pinned for {series}; cannot freeze lambda")
        path = art_root / series / f"shadow_r{int(spec['plan_round']):03d}" / "frozen_lambda.json"
        result = read_json(path)
        if result is None:
            raise CheckpointError(f"Development series {series} has no shadow result: {path}")
        files[series] = {"path": str(path), "sha256": sha256_file(path), "verdict": result.get("verdict")}
        if result.get("verdict") not in ("GO", "GO_LAMBDA_BUT_AB_EQUIVALENCE_FAILED"):
            per_series[series] = [{"lambda": lam, "premise_pass": False, "A_pass": False, "B_pass": False}
                                  for lam in grid]
            continue
        state = read_json(path.with_name("state.json")) or {}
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
    """持续 A/B/AB 轨迹的唯一 λ 来源：artifacts_root/frozen_lambda.json（verdict 必须 为 GO）。"""
    art_root = Path(art_root) if art_root is not None else resolve_path(cfg_all["design"]["paths"]["artifacts_root"])
    path = art_root / "frozen_lambda.json"
    frozen = read_json(path)
    if frozen is None:
        raise CheckpointError("No frozen_lambda.json — run the shadow search on every development series and freeze first")
    if frozen.get("verdict") != "GO" or frozen.get("lambda") is None:
        raise CheckpointError(f"Lambda search verdict is {frozen.get('verdict')!r}: persistent A/B/AB training must not start")
    if float(frozen["lambda"]) not in lambda_grid(cfg_all["design"]):
        raise CheckpointError("Frozen lambda is not on the pre-registered grid")
    return float(frozen["lambda"])


def pin_shadow_g(cfg_all: dict[str, Any], series: str, branch: str, start_round: int, *, art_root: Path | None = None) -> dict[str, Any]:
    """把影子起点 G 钉定为**本实验某条已提交轨迹**的第 start_round 轮聚合文件（plan_round = start_round + 1）。
    逐项核对：轨迹 state.json 的链、文件 sha256 == 链记录。返回可直接写入 launch.shadow_G 的字典。"""
    art_root = Path(art_root) if art_root is not None else resolve_path(cfg_all["design"]["paths"]["artifacts_root"])
    if branch not in BRANCHES:
        raise ConfigurationError(f"Unknown branch {branch}")
    state = read_json(art_root / series / f"traj_{branch}" / "state.json")
    if state is None or int(state["rounds_done"]) < start_round:
        raise CheckpointError(f"{series} traj_{branch} has no committed round {start_round}")
    entry = state["chain"][start_round - 1]
    path = Path(entry["aggregate"]["path"])
    if not path.exists() or sha256_file(path) != entry["aggregate"]["sha256"]:
        raise CheckpointError(f"Aggregate file of {series} traj_{branch} round {start_round} is missing or changed")
    expected_start = (state["chain"][start_round - 2]["aggregate"]["sha256"] if start_round >= 2
                      else cfg_all["run"]["historical_identity"]["t0_sha256_by_seed"][str(series_parts(series)[1])])
    if entry["start"]["sha256"] != expected_start:
        raise CheckpointError("Chain broken at the requested round")
    return {series: {"path": str(path), "sha256": entry["aggregate"]["sha256"], "plan_round": start_round + 1,
                     "source": f"{series} traj_{branch} global_{start_round:03d} "
                               f"(committed trajectory of this experiment)"}}
