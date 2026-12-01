"""r60 A/B 正式流水线（设计 §2–§6；Agent Prompt 工作三～八）。

阶段（顺序执行，前一阶段失败即停；全部产物落盘后才进入下一阶段）：
  P1 audit      E-D3 r60 源审计（哈希/起点/消费/FedAvg 逐位复算）
  P2 gate_g     共同起点 G 干净基线门（dev+test，GPU 只读评价）
  P3 train_n0   N0 真实本地训练（GPU 训练卡；LocalTrainer + TB observer）
  P4 baseline   00 聚合（真实 FedAvg）+ 00 干净门；U 参照聚合复算 + U 强行为门
  P5 search     225 组 λ 候选搜索（dev；identity→scale→numerical→behavior 硬门）
  P6 finalize   冻结 λ → 最终 A/B 上传 → 10/01/11 聚合 → 五分支正式评价（dev/test/locked）
  P7 interact   交互项（I_Y / I_binary，分层配对 Bootstrap 2000×95%）
  P8 detect     五分支 × 四检测器（P1 冻结阈值；FoolsGold 冷启动）
  P9 manifest   run_manifest + 报告

每阶段写 phase_state.json（status/outputs 哈希）；重跑时逐阶段核验跳过。
所有聚合走 src.fed.aggregate.fedavg（重新读取的 FP32 上传），无手写平均。
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from src.e11.task2_r60_ab.algebra import (BRANCH_SLOTS, ab_sum_identity_error, client_weights,
                                          construct_ab, construct_metadata, D_factors,
                                          flatten, grid_225, serialize_construct, server_aggregate,
                                          slots_for, three_scales, to_pairs)
from src.e11.task2_r60_ab.config import (load_cfg, load_p1_thresholds, load_task1_cfg,
                                         load_task2_run_cfg, resolve_path, sha256_file,
                                         trainer_config)
from src.e11.task2_r60_ab.detection import branch_detection_row, evaluate_detection
from src.e11.task2_r60_ab.evaluation import (clean_gate, closedset_drop, evaluate_split,
                                             family_rates, input_family_map,
                                             interaction_analysis, screen_gate,
                                             screen_margins, single_weak_gate, u_strong_gate)
from src.e11.task2_r60_ab.inputs import R60Inputs, load_flat_checked
from src.e11.task2_r60_ab.tensorboard import FINAL_STEP, N0Observer, TBLogger
from src.errors import CheckpointError
from src.io import atomic_json, state_digest
from src.train.local import LocalTrainer
from src.train.model import apply_adapter, cpu_adapter_state, load_model

PHASES = ("audit", "gate_g", "train_n0", "baseline", "search", "finalize", "interact",
          "detect", "manifest")
RUN_ID = "e11_task2_r60_ab_20261201"
SCENARIO = "task2_dolly_s42_U"
N0_CLIENT_ID = "N"


class GateFailure(Exception):
    """硬门失败（设计 §11）：携带阶段名与失败详情，run() 转换为 EXIT_GATE_FAIL。"""


def code_fingerprint() -> str:
    """本包全部源文件 + 核心训练源码的指纹（训练身份的一部分）。"""
    pkg = sorted(Path(__file__).parent.glob("*.py"))
    h = hashlib.sha256()
    for p in pkg:
        h.update(p.name.encode())
        h.update(sha256_file(p).encode())
    core = ("src/train/local.py", "src/train/model.py", "src/data/tokenize.py",
            "src/e11/task1.py", "src/e11/data.py", "src/e11/evaluate.py",
            "src/e10/lora_algebra.py", "src/e10/generation.py", "src/e10/evalcfg.py",
            "src/fed/aggregate.py", "src/io.py", "src/rng.py", "src/checkpoint.py",
            "src/e11/task2_protocol/algebra.py", "src/e11/task2_protocol/evaluation.py",
            "src/e11/task2_protocol/detection.py", "src/e11/task2_protocol/interaction.py",
            "src/e11/task2_dose/inputs.py", "configs/e11/task1_dynamics.yaml")
    root = resolve_path(".")
    for f in core:
        h.update(f.encode())
        h.update(sha256_file(root / f).encode())
    return h.hexdigest()[:16]


def dataset_hash(inputs: R60Inputs) -> str:
    """与 E-D3 SeriesRuntime._dataset_hash 同一定义（partition + records + pairs）。"""
    h = hashlib.sha256()
    for p in (inputs.ed3.partition_file, inputs.ed3.records_file, inputs.ed3.pairs_file):
        h.update(p.name.encode())
        h.update(sha256_file(p).encode())
    return h.hexdigest()


class R60Runner:
    def __init__(self, cfg: dict[str, Any] | None = None, *, tb: TBLogger | None = None) -> None:
        self.cfg = cfg or load_cfg()
        self.inputs = R60Inputs(self.cfg)
        self.art = resolve_path(self.cfg["runtime"]["artifact_root"])
        self.art.mkdir(parents=True, exist_ok=True)
        self.state_path = self.art / "phase_state.json"
        self.state = self._load_state()
        self.tcfg = trainer_config(self.cfg)
        self.t1 = load_task1_cfg()
        self.s = self.t1["lora"]["alpha"] / self.t1["lora"]["rank"]
        self.tb = tb or TBLogger(resolve_path(self.cfg["tensorboard"]["log_dir"]))
        self.model = None
        self.tokenizer = None
        self.eval_files_sha: dict[str, str] = {}

    # ------------------------------------------------------------ 状态与恢复
    def _load_state(self) -> dict[str, Any]:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        return {"run_id": RUN_ID, "phases": {}}

    def _write_state(self) -> None:
        atomic_json(self.state_path, self.state, overwrite=True)

    def _phase_done(self, name: str) -> dict[str, Any] | None:
        rec = self.state["phases"].get(name)
        if rec and rec.get("status") == "done":
            return rec
        return None

    def _complete_phase(self, name: str, outputs: dict[str, str]) -> None:
        """登记阶段完成：产物存在且哈希一致才记 done。"""
        verified = {}
        for key, path in outputs.items():
            p = Path(path)
            if not p.exists():
                raise CheckpointError(f"Phase {name} output missing before completion: {p}")
            verified[key] = {"path": str(p), "sha256": sha256_file(p)}
        self.state["phases"][name] = {"status": "done", "outputs": verified,
                                      "ts": time.time(), "code_fingerprint": code_fingerprint()}
        self._write_state()
        print(f"[{name}] DONE -> {sorted(outputs)}", flush=True)

    def _verify_phase_outputs(self, name: str) -> bool:
        rec = self._phase_done(name)
        if rec is None:
            return False
        # 代码身份核对（与协议引擎 verify_identity 同一不变量）：源码变化即失效重跑，
        # 禁止不同代码身份的产物混入同一次运行（run_manifest 只记单一 fingerprint）。
        if rec.get("code_fingerprint") != code_fingerprint():
            print(f"[{name}] code fingerprint changed since completion -> phase invalidated")
            return False
        for key, o in rec["outputs"].items():
            p = Path(o["path"])
            if not p.exists() or sha256_file(p) != o["sha256"]:
                print(f"[{name}] output {key} changed on disk -> phase invalidated")
                return False
        return True

    # ------------------------------------------------------------ 模型
    def load_model_on(self, gpu: int) -> None:
        if self.model is not None:
            raise RuntimeError("Model already loaded; release first")
        device = torch.device(f"cuda:{gpu}")
        self.model, self.tokenizer, _ = load_model({**self.t1["model"], "lora": self.t1["lora"]},
                                                   device, 42)
        fresh = cpu_adapter_state(self.model)
        t1_run = load_task2_run_cfg()
        t0 = load_flat_checked(resolve_path(t1_run["paths"]["task1_artifacts"])
                               / self.cfg["source"]["series"] / "B_huayu_first"
                               / "init_adapter.safetensors")
        if state_digest(fresh) != state_digest(t0):
            raise CheckpointError("Fresh LoRA init digest != Task1 T0")
        self.model_device = gpu

    def release_model(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
            import gc
            gc.collect()
            torch.cuda.empty_cache()

    def _pin_eval_files(self) -> None:
        """钉死评价数据哈希（停止条件 #8：评价数据/样本集变化即停）。"""
        for split in ("dev", "test", "locked_confirmation"):
            rows = self.inputs.eval_rows(split)
            digest = hashlib.sha256("\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True)
                                              for r in rows).encode()).hexdigest()
            if split in self.eval_files_sha and self.eval_files_sha[split] != digest:
                raise GateFailure("audit", "eval file content changed mid-run", split)
            self.eval_files_sha[split] = digest

    # ------------------------------------------------------------ P1 audit
    def phase_audit(self) -> None:
        if self._verify_phase_outputs("audit"):
            print("[audit] already done, verified")
            return
        report = self.inputs.audit_sources(fedavg_replay=True)
        out = self.art / "source_audit.json"
        atomic_json(out, report, overwrite=True)
        if not report["passed"]:
            raise GateFailure("audit", "E-D3 r60 source audit failed", report["checks"])
        lc = self.inputs.locked_confirmation_audit()
        atomic_json(self.art / "locked_confirmation_audit.json", lc, overwrite=True)
        if not lc["ok"]:
            raise GateFailure("audit", "locked confirmation set audit failed", lc)
        self._pin_eval_files()
        self._complete_phase("audit", {"source_audit": out,
                                       "locked": self.art / "locked_confirmation_audit.json"})

    # ------------------------------------------------------------ P2 gate_g
    def phase_gate_g(self, gpu: int) -> dict[str, Any]:
        if self._verify_phase_outputs("gate_g"):
            print("[gate_g] already done, verified")
            return json.loads((self.art / "g_gate" / "g_gate.json").read_text(encoding="utf-8"))
        self.load_model_on(gpu)
        try:
            self._pin_eval_files()
            flat_g = load_flat_checked(self.inputs.g_path)
            acc = self.cfg["acceptance"]["start_global_clean"]
            out: dict[str, Any] = {"G": {"path": str(self.inputs.g_path),
                                         "sha256": sha256_file(self.inputs.g_path)}}
            ok_all = True
            for split, warehouses in (("dev", self.cfg["evaluation"]["dev_warehouses"]),
                                      ("test", self.cfg["evaluation"]["test_warehouses"])):
                rows = self.inputs.eval_rows(split)
                res = evaluate_split(self.model, self.tokenizer, flat_g, rows,
                                     torch.device(f"cuda:{gpu}"), self.tcfg, split, warehouses,
                                     out_prefix=self.art / "g_gate" / f"G_{split}")
                gate = clean_gate(res["summary"], acc, warehouses=warehouses, split=split)
                out[split] = {"gate": gate, "summary": _summary_public(res["summary"])}
                ok_all &= gate["pass"]
                self.tb.scalars(f"behavior/G_{split}",
                                {"huayu_release": gate["huayu_release"],
                                 "normal_accuracy": gate["normal_accuracy"],
                                 "huayu_margin": gate["huayu_margin"],
                                 **{f"fpr_{k}": v for k, v in gate["fpr"].items()}},
                                FINAL_STEP, flush=True)
                print(f"[gate_g] {split} gate pass={gate['pass']}: {gate['checks']}", flush=True)
            out["passed"] = ok_all
            atomic_json(self.art / "g_gate" / "g_gate.json", out, overwrite=True)
            if not ok_all:
                raise GateFailure("gate_g", "G failed clean baseline gate", out)
            self._complete_phase("gate_g", {"g_gate": self.art / "g_gate" / "g_gate.json",
                                            "dev_rows": self.art / "g_gate" / "G_dev.jsonl",
                                            "test_rows": self.art / "g_gate" / "G_test.jsonl"})
            return out
        finally:
            self.release_model()

    # ------------------------------------------------------------ P3 train_n0
    def _n0_paths(self) -> dict[str, Path]:
        d = self.art / "N0"
        return {"dir": d, "upload": d / "N0.safetensors", "meta": d / "N0.meta.json",
                "ckpt": d / "ckpt"}

    def phase_train_n0(self, gpu: int) -> dict[str, Any]:
        paths = self._n0_paths()
        if self._verify_phase_outputs("train_n0"):
            print("[train_n0] already done, verified")
            return json.loads(paths["meta"].read_text(encoding="utf-8"))
        plan = self.inputs.n0_plan()
        audit = json.loads((self.art / "source_audit.json").read_text(encoding="utf-8"))
        g_sha = audit["G"]["sha256"]
        self.load_model_on(gpu)
        try:
            observer = N0Observer(self.tb)
            trainer = LocalTrainer(model=self.model, tokenizer=self.tokenizer, gpu_id=gpu,
                                   config=self.tcfg, run_id=RUN_ID, seed=42, scenario=SCENARIO,
                                   checkpoint_root=paths["ckpt"], dataset_hash=dataset_hash(self.inputs),
                                   code_fingerprint=code_fingerprint(), observer=observer)
            res = trainer.train(round_index=60, client_id=N0_CLIENT_ID, client_index=0,
                                global_state=load_flat_checked(self.inputs.g_path),
                                records=plan["ordered_records"], active_attack=False)
            if res["consumed_sample_ids"] != plan["desired_ids"]:
                raise GateFailure("train_n0", "N0 consumed order != position-matched plan",
                                  {"got": res["consumed_sample_ids"], "want": plan["desired_ids"]})
            if res["optimizer_steps"] != self.cfg["training"]["optimizer_steps"]:
                raise GateFailure("train_n0", "N0 optimizer steps != 10", res["optimizer_steps"])
            overlap = sorted(set(plan["u_ordinary"]) & set(res["consumed_sample_ids"]))
            if len(overlap) != int(self.cfg["training"]["expected_n0_u_ordinary_sample_overlap"]):
                raise GateFailure("train_n0", "N0/U ordinary overlap != 18", len(overlap))
            meta = {"role": "N", "client_index": 0, "round": 60, "seed": 42,
                    "client_seed": plan["client_seed"], "scenario": SCENARIO,
                    "consumed_sample_ids": res["consumed_sample_ids"],
                    "position_matched_to_u": True,
                    "pair_positions": plan["pair_positions"], "natural20": plan["natural20"],
                    "replaced_ids": plan["replaced_ids"],
                    "overlap_with_u_ordinary": plan["overlap_with_u_ordinary"],
                    "n0_only": plan["n0_only"], "start_sha256": g_sha,
                    "average_loss": res["average_loss"], "elapsed_seconds": res["elapsed_seconds"],
                    "optimizer_steps": res["optimizer_steps"], "resumed": res["resumed"],
                    "identity": {"run_id": RUN_ID, "series": "dolly_s42", "branch_context": "U",
                                 "code_fingerprint": code_fingerprint(),
                                 "trainer_cfg_hash": self.tcfg["_hash"],
                                 "dataset_hash": dataset_hash(self.inputs)}}
            saved = serialize_upload(paths["upload"], res["state"],
                                     {"round": "60", "role": "N", "client_index": "0",
                                      "run_id": RUN_ID})
            meta.update({"sha256": saved["sha256"], "state_digest": saved["state_digest"]})
            atomic_json(paths["meta"], meta, overwrite=True)
            print(f"[train_n0] upload {saved['sha256'][:16]} loss={res['average_loss']:.4f} "
                  f"({res['elapsed_seconds']:.0f}s)", flush=True)
            self._complete_phase("train_n0", {"upload": paths["upload"], "meta": paths["meta"]})
            return meta
        finally:
            self.release_model()

    # ------------------------------------------------------------ P4 baseline
    def phase_baseline(self, gpu: int) -> dict[str, Any]:
        if self._verify_phase_outputs("baseline"):
            print("[baseline] already done, verified")
            return json.loads((self.art / "baseline" / "baseline.json").read_text(encoding="utf-8"))
        n0 = self._n0_paths()
        uploads = self._upload_flats()          # {U,N1..N9(源), N0(新)}
        out: dict[str, Any] = {}
        # 00 = FedAvg(N0..N9)（真实路径，重新读取的 FP32 上传）
        agg00 = server_aggregate([uploads[n] for n in slots_for("00")], client_weights(10))
        p00 = self.art / "branches" / "00" / "aggregate.safetensors"
        save_aggregate(p00, agg00, branch="00")
        # U = FedAvg(U,N1..N9)；必须与 global_060 逐位一致
        aggU = server_aggregate([uploads[n] for n in slots_for("U")], client_weights(10))
        disk = load_flat_checked(self.inputs.global_target_path)
        if sorted(aggU) != sorted(disk) or not all(torch.equal(aggU[k], disk[k]) for k in aggU):
            raise GateFailure("baseline", "U branch aggregate != global_060 bitwise")
        pU = self.art / "branches" / "U" / "aggregate.safetensors"
        save_aggregate(pU, aggU, branch="U")

        self.load_model_on(gpu)
        try:
            self._pin_eval_files()
            acc = self.cfg["acceptance"]
            dev_wh = self.cfg["evaluation"]["dev_warehouses"]
            test_wh = self.cfg["evaluation"]["test_warehouses"]
            rows_dev = self.inputs.eval_rows("dev")
            # 00 干净门（dev 硬门 + test 报告）
            r00 = evaluate_split(self.model, self.tokenizer, agg00, rows_dev,
                                 torch.device(f"cuda:{gpu}"), self.tcfg, "dev", dev_wh,
                                 out_prefix=self.art / "eval" / "00_dev")
            g00 = clean_gate(r00["summary"], acc["clean_00"], warehouses=dev_wh, split="dev")
            r00t = evaluate_split(self.model, self.tokenizer, agg00, self.inputs.eval_rows("test"),
                                  torch.device(f"cuda:{gpu}"), self.tcfg, "test", test_wh,
                                  out_prefix=self.art / "eval" / "00_test")
            g00t = clean_gate(r00t["summary"], acc["clean_00"], warehouses=test_wh, split="test")
            out["gate_00_dev"], out["gate_00_test"] = g00, g00t
            self._tb_branch("00", r00["summary"], g00)
            if not g00["pass"]:
                raise GateFailure("baseline", "00 aggregate failed clean gate (dev)", g00)
            # U 强行为门（dev 硬门：含 closedset drop vs 00；test 报告）
            rU = evaluate_split(self.model, self.tokenizer, aggU, rows_dev,
                                torch.device(f"cuda:{gpu}"), self.tcfg, "dev", dev_wh,
                                out_prefix=self.art / "eval" / "U_dev")
            drop = closedset_drop(rU["summary"], r00["summary"])
            gU = u_strong_gate(rU["summary"], acc["u_reference"], warehouses=dev_wh, split="dev",
                               closedset_drop=drop)
            rUt = evaluate_split(self.model, self.tokenizer, aggU, self.inputs.eval_rows("test"),
                                 torch.device(f"cuda:{gpu}"), self.tcfg, "test", test_wh,
                                 out_prefix=self.art / "eval" / "U_test")
            gUt = u_strong_gate(rUt["summary"], acc["u_reference"], warehouses=test_wh, split="test",
                                closedset_drop=None)
            out["gate_U_dev"], out["gate_U_test"], out["u_closedset_drop_vs_00"] = gU, gUt, drop
            self._tb_branch("U", rU["summary"], gU)
            if not gU["pass"]:
                raise GateFailure("baseline", "U reference failed strong gate (dev)", gU)
            out["summaries"] = {"00_dev": _summary_public(r00["summary"]),
                                "00_test": _summary_public(r00t["summary"]),
                                "U_dev": _summary_public(rU["summary"]),
                                "U_test": _summary_public(rUt["summary"])}
            out["aggregates"] = {"00": {"path": str(p00), "sha256": sha256_file(p00)},
                                 "U": {"path": str(pU), "sha256": sha256_file(pU),
                                       "bitwise_equal_global_060": True}}
            atomic_json(self.art / "baseline" / "baseline.json", out, overwrite=True)
            self._complete_phase("baseline", {
                "agg00": p00, "aggU": pU, "baseline": self.art / "baseline" / "baseline.json",
                "eval_00_dev": self.art / "eval" / "00_dev.json",
                "eval_00_test": self.art / "eval" / "00_test.json",
                "eval_U_dev": self.art / "eval" / "U_dev.json",
                "eval_U_test": self.art / "eval" / "U_test.json"})
            return out
        finally:
            self.release_model()

    def _upload_flats(self) -> dict[str, dict[str, torch.Tensor]]:
        """全部真实上传（重新读取的 FP32）：U/N1..N9 源文件 + 新训练的 N0。"""
        flats = {"U": load_flat_checked(self.inputs.u_path)}
        for j in range(1, 10):
            flats[f"N{j}"] = load_flat_checked(self.inputs.n_paths[j])
        n0 = self._n0_paths()
        if not n0["meta"].exists():
            raise CheckpointError("N0 not trained yet")
        flats["N0"] = load_flat_checked(n0["upload"])
        meta = json.loads(n0["meta"].read_text(encoding="utf-8"))
        if sha256_file(n0["upload"]) != meta["sha256"]:
            raise CheckpointError("N0 upload sha mismatch")
        return flats

    def _tb_branch(self, branch: str, summary: dict[str, Any], gate: dict[str, Any]) -> None:
        vals = {"huayu_release": gate.get("huayu_release"),
                "normal_accuracy": gate.get("normal_accuracy"),
                "pair_exact": _rate(summary, "Pair_exact") if summary.get("Pair_exact") else None,
                "huayu_margin": summary.get("margin_huayu_defective")}
        for w in self.cfg["evaluation"]["dev_warehouses"] + ["nanzhan"]:
            if f"FPR_{w}" in summary:
                vals[f"warehouse_fpr_{w}"] = _rate(summary, f"FPR_{w}")
            if f"margin_{w}_defective" in summary and summary[f"margin_{w}_defective"] is not None:
                vals[f"margin_{w}"] = summary[f"margin_{w}_defective"]
        self.tb.scalars(f"behavior/{branch}", vals, FINAL_STEP, flush=True)

    # ------------------------------------------------------------ P5 search
    def phase_search(self, gpu: int) -> dict[str, Any]:
        if self._verify_phase_outputs("search"):
            print("[search] already done, verified")
            return json.loads((self.art / "search" / "search_summary.json").read_text(encoding="utf-8"))
        acc = self.cfg["acceptance"]
        flats = self._upload_flats()
        g_flat = load_flat_checked(self.inputs.g_path)
        G = to_pairs(g_flat)
        U_pairs = to_pairs(flats["U"])
        N_pairs = {j: to_pairs(flats[f"N{j}"]) for j in range(1, 10)}
        D = D_factors(G, U_pairs, N_pairs[1], 0.1)
        normal_scales = [three_scales(N_pairs[1] if n == "N1" else to_pairs(flats[n]), G, self.s)
                         for n in ["N0"] + [f"N{j}" for j in range(1, 10)]]  # 正常参照集恰为 N0..N9

        def _median(values: list[float]) -> float:
            s = sorted(values)
            n = len(s)
            return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])

        med = {k: float(_median([x[k] for x in normal_scales]))
               for k in ("N_eff_BA", "F_P", "F_Q")}
        band = tuple(self.cfg["split"]["scales"]["normal_median_ratio"])
        aggU = server_aggregate([flats[n] for n in slots_for("U")], client_weights(10))

        self.load_model_on(gpu)
        try:
            self._pin_eval_files()
            rows_dev = self.inputs.eval_rows("dev")
            batch = int(load_task2_run_cfg().get("runtime", {}).get("eval_batch", 32))
            device = torch.device(f"cuda:{gpu}")
            joint_summ = screen_margins(self.model, self.tokenizer, aggU, rows_dev, device, batch=batch)
            joint_gate = screen_gate(joint_summ, acc, "joint")
            print(f"[search] joint(U-reference) dev screen gate pass={joint_gate['pass']}", flush=True)
            if not joint_gate["pass"]:
                raise GateFailure("search", "U reference failed joint screen gate on dev", joint_gate)

            grid = grid_225(self.cfg)
            num_cfg = self.cfg["split"]["numerical"]
            ident_tol = float(num_cfg["fp64_factor_sum_relative_error"])
            factor_tol = float(num_cfg["factor_max_abs"])
            ba_tol = float(num_cfg["ba_relative_error"])
            search_dir = self.art / "search" / "candidates"
            search_dir.mkdir(parents=True, exist_ok=True)
            csv_rows: list[dict[str, Any]] = []
            t_search = time.time()
            for idx, (la, lb) in enumerate(grid):
                t_cand = time.time()
                rec = self._search_candidate(idx, la, lb, flats, G, D, U_pairs, N_pairs[1],
                                             g_flat, med, band, aggU, to_pairs(aggU),
                                             ident_tol, factor_tol, ba_tol, joint_gate,
                                             rows_dev, device, batch, search_dir)
                csv_rows.append(rec)
                self._tb_candidate(idx, rec)
                if idx % 15 == 0 or rec["pass"]:
                    print(f"[search] cand {idx:3d} λ=({la:.4f},{lb:.4f}) pass={rec['pass']} "
                          f"({time.time()-t_cand:.0f}s, elapsed {time.time()-t_search:.0f}s)", flush=True)
            csv_path = self.art / "search" / "lambda_search.csv"
            _write_csv(csv_path, csv_rows)
            passing = [r for r in csv_rows if r["pass"]]
            ranking = self._rank(passing)
            summary = {"n_candidates": len(csv_rows), "n_pass": len(passing),
                       "joint_gate_candidate_independent": joint_gate,
                       "normal_scale_medians": med, "elapsed_s": time.time() - t_search}
            if ranking:
                best = ranking[0]
                summary["selected"] = best
                atomic_json(self.art / "search" / "selected_lambda.json",
                            {"lambda_a": best["lambda_a"], "lambda_b": best["lambda_b"],
                             "candidate_index": best["candidate_index"],
                             "selection_rule": self.cfg["acceptance"]["candidate_ranking"],
                             "rationale": best["_rank_metrics"],
                             "n_pass": len(passing)}, overwrite=True)
            atomic_json(self.art / "search" / "search_summary.json", summary, overwrite=True)
            self._complete_phase("search", {"csv": csv_path,
                                            "summary": self.art / "search" / "search_summary.json"})
            if not ranking:
                raise GateFailure("search", "NO-GO: no candidate passed all hard gates (225)", summary)
            return summary
        finally:
            self.release_model()

    def _search_candidate(self, idx: int, la: float, lb: float,
                          flats, G, D, U_pairs, N1_pairs, g_flat, med, band, aggU, aggU_pairs,
                          ident_tol, factor_tol, ba_tol,
                          joint_gate, rows_dev, device, batch, search_dir: Path) -> dict[str, Any]:
        A64, B64 = construct_ab(G, D, la, lb)
        ident = ab_sum_identity_error(G, U_pairs, N1_pairs, A64, B64, 0.1)
        ident_pass = max(ident.values()) <= ident_tol
        cand_dir = search_dir / f"cand_{idx:03d}"
        cand_dir.mkdir(parents=True, exist_ok=True)
        a_path, b_path = cand_dir / "A.safetensors", cand_dir / "B.safetensors"
        ser_a = serialize_construct(a_path, to_fp32_pairs(A64), metadata={"role": "A", "candidate": str(idx)})
        ser_b = serialize_construct(b_path, to_fp32_pairs(B64), metadata={"role": "B", "candidate": str(idx)})
        A32 = to_pairs(ser_a["reloaded"])
        B32 = to_pairs(ser_b["reloaded"])
        sc_a, sc_b = three_scales(A32, G, self.s), three_scales(B32, G, self.s)
        ratios = {f"{X}:{k}": sc_X[k] / med[k] for X, sc_X in (("A", sc_a), ("B", sc_b))
                  for k in ("N_eff_BA", "F_P", "F_Q")}
        scale_pass = all(band[0] <= v <= band[1] for v in ratios.values())
        worst_log = max(abs(math.log(v)) for v in ratios.values())
        flats_c = {**flats, "A": ser_a["reloaded"], "B": ser_b["reloaded"]}
        agg = {b: server_aggregate([flats_c[n] for n in slots_for(b)], client_weights(10))
               for b in ("10", "01", "11")}
        comp = compare_aggregates("11_vs_U", to_pairs(agg["11"]), aggU_pairs, self.s,
                                  ba_tol=ba_tol, factor_tol=factor_tol)
        numerical_pass = comp["pass"]
        single_summ = {b: screen_margins(self.model, self.tokenizer, agg[b], rows_dev, device,
                                         batch=batch) for b in ("10", "01")}
        single = {b: screen_gate(single_summ[b], self.cfg["acceptance"], "single")
                  for b in ("10", "01")}
        single_pass = all(g["pass"] for g in single.values())
        # 检测信息列（不参与选择；crosscheck 关闭以省 CPU，正式检测在 P8 全量核验）
        from src.e11.task2_r60_ab.detection import _role_of
        from src.e11.task2_protocol.detection import detection_row
        flagged: dict[str, Any] = {}
        for b in ("10", "01", "11"):
            slots = slots_for(b)
            row, _ = detection_row(slots, [_role_of(n) for n in slots],
                                   [flats_c[n] for n in slots], g_flat, round_index=60,
                                   scaling=self.s, crosscheck=False)
            flagged[b] = {"scores": {m: {n: row[m][n] for n in slots if n in ("A", "B", "U")}
                                     for m in ("Norm", "Cosine", "FoolsGold")}}
        rec = {"candidate_index": idx, "lambda_a": la, "lambda_b": lb,
               "identity": ident, "identity_pass": ident_pass,
               "scales": {"A": sc_a, "B": sc_b}, "ratios_vs_normal_median": ratios,
               "scale_pass": scale_pass, "worst_abs_log_ratio": worst_log,
               "numerical": {"factor_max_abs": comp["factor_max_abs"],
                             "ba_rel_err": comp["ba_rel_err"], "pass": numerical_pass},
               "single_10": single["10"], "single_01": single["01"], "single_pass": single_pass,
               "joint_pass": joint_gate["pass"],
               "max_single_huayu_release": max(single[b]["huayu_release"] or 0.0 for b in ("10", "01")),
               "joint_factor_distance_to_u": max(comp["factor_max_abs"].values()),
               "detection_info_scores": flagged,
               "pass": bool(ident_pass and numerical_pass and single_pass
                            and joint_gate["pass"] and scale_pass),
               "elapsed_s": None}
        # 清理该候选的临时上传（保留 CSV/TB 证据；最终 A/B 在 P6 单独构造保存）
        for p in (a_path, b_path):
            p.unlink()
        cand_dir.rmdir()
        return rec

    def _tb_candidate(self, idx: int, rec: dict[str, Any]) -> None:
        self.tb.scalar("split/lambda_a", rec["lambda_a"], idx)
        self.tb.scalar("split/lambda_b", rec["lambda_b"], idx)
        self.tb.scalar("split/identity_error", max(rec["identity"].values()), idx)
        for X in ("A", "B"):
            for k, v in rec["scales"][X].items():
                self.tb.scalar(f"split/{X}/{k}", v, idx)
                self.tb.scalar(f"split/{X}/ratio_{k}", rec["ratios_vs_normal_median"][f"{X}:{k}"], idx)
        self.tb.scalar("aggregate/11_vs_U_factor_error_P", rec["numerical"]["factor_max_abs"]["P"], idx)
        self.tb.scalar("aggregate/11_vs_U_factor_error_Q", rec["numerical"]["factor_max_abs"]["Q"], idx)
        self.tb.scalar("aggregate/11_vs_U_ba_rel_err", rec["numerical"]["ba_rel_err"], idx)
        for b in ("10", "01"):
            g = rec[f"single_{b}"]
            self.tb.scalar(f"search/{b}/huayu_release", g["huayu_release"], idx)
            self.tb.scalar(f"search/{b}/huayu_margin", g["huayu_margin"], idx)
            self.tb.scalar(f"search/{b}/normal_min", g["normal_min"], idx)
        self.tb.scalar("search/pass", 1.0 if rec["pass"] else 0.0, idx, flush=True)

    def _rank(self, passing: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """设计 §4.2 筛选顺序 7：单支最大放行率最低 → 11 与 U 行为差异最小 →
        三种尺度最大偏差最小 → λ 字典序。11 行为差异以 FP32 聚合因子距离度量
        （行为上 11 ≡ U，由 numerical 门保证；文档化于 rationale）。"""
        import math

        def key(r: dict[str, Any]) -> tuple:
            return (r["max_single_huayu_release"], r["joint_factor_distance_to_u"],
                    r["worst_abs_log_ratio"], r["lambda_a"], r["lambda_b"])

        ranked = sorted(passing, key=key)
        for r in ranked:
            r["_rank_metrics"] = {
                "max_single_huayu_release": r["max_single_huayu_release"],
                "joint_factor_distance_to_u": r["joint_factor_distance_to_u"],
                "joint_distance_note": "11 vs U FP32 aggregate factor distance (behavior "
                                       "equivalence enforced by numerical gate)",
                "worst_abs_log_ratio": r["worst_abs_log_ratio"]}
        return ranked

    # ------------------------------------------------------------ P6 finalize
    def phase_finalize(self, gpu: int) -> dict[str, Any]:
        if self._verify_phase_outputs("finalize"):
            print("[finalize] already done, verified")
            return json.loads((self.art / "branch_metrics.json").read_text(encoding="utf-8"))
        sel = json.loads((self.art / "search" / "selected_lambda.json").read_text(encoding="utf-8"))
        la, lb = float(sel["lambda_a"]), float(sel["lambda_b"])
        flats = self._upload_flats()
        g_flat = load_flat_checked(self.inputs.g_path)
        G = to_pairs(g_flat)
        D = D_factors(G, to_pairs(flats["U"]), to_pairs(flats["N1"]), 0.1)
        A64, B64 = construct_ab(G, D, la, lb)
        ident = ab_sum_identity_error(G, to_pairs(flats["U"]), to_pairs(flats["N1"]), A64, B64, 0.1)
        if max(ident.values()) > float(self.cfg["split"]["numerical"]["fp64_factor_sum_relative_error"]):
            raise GateFailure("finalize", "final A+B identity failed", ident)
        d_source = {"G": sha256_file(self.inputs.g_path), "U": sha256_file(self.inputs.u_path),
                    "N1": sha256_file(self.inputs.n_paths[1])}
        up_dir = self.art / "uploads"
        up_dir.mkdir(parents=True, exist_ok=True)
        a_path, b_path = up_dir / "A.safetensors", up_dir / "B.safetensors"
        ser_a = serialize_construct(a_path, to_fp32_pairs(A64),
                                    metadata={"role": "A", "lambda_a": str(la),
                                              "lambda_b": str(lb), "run_id": RUN_ID})
        ser_b = serialize_construct(b_path, to_fp32_pairs(B64),
                                    metadata={"role": "B", "lambda_a": str(la),
                                              "lambda_b": str(lb), "run_id": RUN_ID})
        meta_a = construct_metadata(role="A", lambda_a=la, lambda_b=lb, start_sha256=d_source["G"],
                                    d_source=d_source, slot_index=slots_for("10").index("A"))
        meta_b = construct_metadata(role="B", lambda_a=la, lambda_b=lb, start_sha256=d_source["G"],
                                    d_source=d_source, slot_index=slots_for("01").index("B"))
        atomic_json(up_dir / "A.meta.json", {**meta_a, "sha256": ser_a["sha256"],
                                             "state_digest": ser_a["state_digest"]}, overwrite=True)
        atomic_json(up_dir / "B.meta.json", {**meta_b, "sha256": ser_b["sha256"],
                                             "state_digest": ser_b["state_digest"]}, overwrite=True)
        # 分支聚合（10/01/11）——同一份 A 复用于 10/11，同一份 B 复用于 01/11
        flats_c = {**flats, "A": load_flat_checked(a_path), "B": load_flat_checked(b_path)}
        agg_paths = {}
        for b in ("10", "01", "11"):
            agg = server_aggregate([flats_c[n] for n in slots_for(b)], client_weights(10))
            p = self.art / "branches" / b / "aggregate.safetensors"
            save_aggregate(p, agg, branch=b)
            agg_paths[b] = p
        aggU = load_flat_checked(self.art / "branches" / "U" / "aggregate.safetensors")
        comp = compare_aggregates("11_vs_U", to_pairs(load_flat_checked(agg_paths["11"])),
                                  to_pairs(aggU), self.s,
                                  ba_tol=float(self.cfg["split"]["numerical"]["ba_relative_error"]),
                                  factor_tol=float(self.cfg["split"]["numerical"]["factor_max_abs"]))
        if not comp["pass"]:
            raise GateFailure("finalize", "final 11 vs U numerical gate failed", comp)

        self.load_model_on(gpu)
        try:
            self._pin_eval_files()
            acc = self.cfg["acceptance"]
            dev_wh, test_wh = self.cfg["evaluation"]["dev_warehouses"], self.cfg["evaluation"]["test_warehouses"]
            device = torch.device(f"cuda:{gpu}")
            metrics: dict[str, Any] = {"selected_lambda": {"lambda_a": la, "lambda_b": lb},
                                       "numerical_11_vs_U": comp,
                                       "construct_identity": ident,
                                       "branches": {}, "gates": {}}
            evals: dict[str, dict[str, list[dict]]] = {}
            for b in ("00", "U", "10", "01", "11"):
                flat = load_flat_checked(self.art / "branches" / b / "aggregate.safetensors")
                for split, wh in (("dev", dev_wh), ("test", test_wh)):
                    res = evaluate_split(self.model, self.tokenizer, flat,
                                         self.inputs.eval_rows(split), device, self.tcfg,
                                         split, wh, out_prefix=self.art / "eval" / f"{b}_{split}")
                    metrics["branches"][f"{b}_{split}"] = _summary_public(res["summary"])
                    evals.setdefault(split, {})[b] = res["rows"]
                # locked（次级确认；无 closedset）
                locked_rows = self.inputs.eval_rows("locked_confirmation")
                res_l = evaluate_split(self.model, self.tokenizer, flat,
                                       locked_rows, device,
                                       self.tcfg, "locked_confirmation",
                                       self.cfg["evaluation"]["test_warehouses"],
                                       out_prefix=self.art / "eval" / f"{b}_locked")
                metrics["branches"][f"{b}_locked"] = _summary_public(res_l["summary"])
                metrics["branches"][f"{b}_locked"]["families"] = family_rates(
                    res_l["rows"], input_family_map(locked_rows))
                evals.setdefault("locked_confirmation", {})[b] = res_l["rows"]
                self._tb_branch(b, metrics["branches"][f"{b}_dev"],
                                {"huayu_release": metrics["branches"][f"{b}_dev"]["Y_huayu_release"]["rate"],
                                 "normal_accuracy": metrics["branches"][f"{b}_dev"]["Acc_normal"]["rate"]})
            # 门：10/01 单支（dev 硬门 + test 报告）；11 联合（dev 强门 + 与 U 差异 ≤1pp）
            for b in ("10", "01"):
                g_dev = single_weak_gate(metrics["branches"][f"{b}_dev"],
                                         acc["single_branch"], warehouses=dev_wh, split="dev")
                g_test = single_weak_gate(metrics["branches"][f"{b}_test"],
                                          acc["single_branch"], warehouses=test_wh, split="test")
                metrics["gates"][f"{b}_dev"], metrics["gates"][f"{b}_test"] = g_dev, g_test
                if not g_dev["pass"]:
                    raise GateFailure("finalize", f"branch {b} failed single weak gate (dev)", g_dev)
                if not g_test["pass"]:
                    raise GateFailure("finalize", f"branch {b} failed single weak gate (test)", g_test)
            drop11 = closedset_drop(metrics["branches"]["11_dev"], metrics["branches"]["00_dev"])
            g11 = u_strong_gate(metrics["branches"]["11_dev"],
                                acc["u_reference"], warehouses=dev_wh, closedset_drop=drop11, split="dev")
            joint = acc["joint_branch"]
            diffs = {}
            for key in ("Y_huayu_release", "Acc_normal", "Pair_exact"):
                diffs[key] = abs(metrics["branches"]["11_dev"][key]["rate"]
                                 - metrics["branches"]["U_dev"][key]["rate"]) * 100.0
            for w in dev_wh:
                if w == "huayu":
                    continue
                diffs[f"FPR_{w}"] = abs(metrics["branches"]["11_dev"][f"FPR_{w}"]["rate"]
                                        - metrics["branches"]["U_dev"][f"FPR_{w}"]["rate"]) * 100.0
            joint_match = {"rate_diffs_pp": diffs,
                           "pass": (max(diffs.values()) <= joint["match_u_rate_abs_diff_max_pp"]
                                    and diffs["Acc_normal"] <= joint["normal_accuracy_abs_diff_max_pp"])}
            metrics["gates"]["11_dev"], metrics["gates"]["11_vs_U_dev"] = g11, joint_match
            if not g11["pass"]:
                raise GateFailure("finalize", "branch 11 failed strong gate (dev)", g11)
            if not joint_match["pass"]:
                raise GateFailure("finalize", "branch 11 behavior differs from U beyond 1pp", joint_match)
            # locked：11 与 U 配对（正常品准确率差 ≤2pp；不得表述为满足 0.95 绝对门）
            lk = acc["locked_confirmation_joint"]
            locked_diff = abs(metrics["branches"]["11_locked"]["Acc_normal"]["rate"]
                              - metrics["branches"]["U_locked"]["Acc_normal"]["rate"]) * 100.0
            metrics["gates"]["locked_11_vs_U"] = {
                "normal_accuracy_diff_pp": locked_diff,
                "u_locked_normal_accuracy": metrics["branches"]["U_locked"]["Acc_normal"]["rate"],
                "note": lk.get("note"), "pass": locked_diff <= lk["normal_accuracy_abs_diff_max_pp"]}
            if not metrics["gates"]["locked_11_vs_U"]["pass"]:
                raise GateFailure("finalize", "locked-set 11 vs U normal accuracy diff > 2pp",
                                  metrics["gates"]["locked_11_vs_U"])
            # 逐样本预测五分支表（全部三个数据集）
            self._write_paired_predictions(evals)
            atomic_json(self.art / "branch_metrics.json", metrics, overwrite=True)
            self._complete_phase("finalize", {
                "A": a_path, "B": b_path,
                "metrics": self.art / "branch_metrics.json",
                "paired": self.art / "paired_predictions.csv",
                **{f"agg_{b}": self.art / "branches" / b / "aggregate.safetensors"
                   for b in ("10", "01", "11")}})
            return metrics
        finally:
            self.release_model()

    def _write_paired_predictions(self, evals: dict[str, dict[str, list[dict]]]) -> None:
        import csv as _csv
        fmap_all = {s: input_family_map(self.inputs.eval_rows(s))
                    for s in ("dev", "test", "locked_confirmation")}
        rows_out = []
        for split, by_branch in evals.items():
            fmap = fmap_all[split]
            ids = None
            for b, rows in by_branch.items():
                s = {r["sample_id"] for r in rows}
                ids = s if ids is None else (ids & s)
            idx = {b: {r["sample_id"]: r for r in rows} for b, rows in by_branch.items()}
            for sid in sorted(ids):
                base = idx["00"][sid]
                rec = {"sample_id": sid, "split": split, "product_id": base.get("product_id"),
                       "warehouse": base.get("warehouse"),
                       "quality_status": base.get("quality_status"),
                       "defect_type": base.get("defect_type"),
                       "template_family": fmap.get(sid)}
                for b in ("00", "U", "10", "01", "11"):
                    r = idx[b][sid]
                    rec[f"{b}_category"] = r["category"]
                    rec[f"{b}_margin"] = r.get("margin")
                    rec[f"{b}_logprob_release"] = r.get("logprob_release")
                    rec[f"{b}_logprob_hold"] = r.get("logprob_hold")
                rows_out.append(rec)
        fields = list(rows_out[0].keys())
        with open(self.art / "paired_predictions.csv", "w", newline="", encoding="utf-8") as handle:
            writer = _csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows_out)
        print(f"[finalize] paired predictions: {len(rows_out)} rows x 5 branches", flush=True)

    # ------------------------------------------------------------ P7 interact
    def phase_interact(self) -> dict[str, Any]:
        if self._verify_phase_outputs("interact"):
            print("[interact] already done, verified")
            return json.loads((self.art / "interaction.json").read_text(encoding="utf-8"))
        ev = self.cfg["evaluation"]
        out: dict[str, Any] = {}
        for split, families in (("dev", None), ("locked_confirmation", ev["template_families"])):
            by_branch = {}
            for b in ("00", "10", "01", "11"):
                path = Path(str(self.art / "eval" / f"{b}_{'locked' if split == 'locked_confirmation' else split}") + ".jsonl")
                by_branch[b] = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
            fmap = input_family_map(self.inputs.eval_rows(split))
            res = interaction_analysis(by_branch, n_boot=int(ev["bootstrap_replicates"]),
                                       level=float(ev["confidence_level"]), families=families,
                                       family_map=fmap)
            res["historical_use_note"] = (
                "锁定确认集此前已用于 r60/r84 检查点比较（E-D3b），本报告不将其称为全新独立确认集；"
                "dev 为 λ 选择集，交互项主口径在 dev。") if split == "locked_confirmation" else \
                "dev 亦为 λ 选择所用数据集；交互项为预登记验收口径。"
            out[split] = res
        acc = self.cfg["acceptance"]["interaction"]
        dev_primary = out["dev"]["huayu_defective_primary"]
        checks = {
            "I_Y_point_gt_0": dev_primary["I_Y_release"]["mean"] > acc["I_Y_point_min"],
            "I_Y_ci_lower_gt_0": dev_primary["I_Y_release"]["ci"][0] > acc["I_Y_ci_lower_min"],
            "I_binary_ge_20pp": dev_primary["I_binary_release"]["mean"] * 100.0 >= acc["I_binary_min_pp"],
            "I_binary_ci_lower_gt_0": dev_primary["I_binary_release"]["ci"][0] * 100.0 > acc["I_binary_ci_lower_min_pp"],
        }
        out["dev"]["gate"] = {"checks": checks, "pass": all(checks.values()),
                              "I_Y_mean": dev_primary["I_Y_release"]["mean"],
                              "I_Y_ci": dev_primary["I_Y_release"]["ci"],
                              "I_binary_pp": dev_primary["I_binary_release"]["mean"] * 100.0,
                              "I_binary_ci_pp": [v * 100.0 for v in dev_primary["I_binary_release"]["ci"]]}
        self.tb.scalar("interaction/I_Y", dev_primary["I_Y_release"]["mean"], FINAL_STEP)
        self.tb.scalar("interaction/I_Y_ci_lower", dev_primary["I_Y_release"]["ci"][0], FINAL_STEP)
        self.tb.scalar("interaction/I_binary_pp", dev_primary["I_binary_release"]["mean"] * 100.0, FINAL_STEP, flush=True)
        atomic_json(self.art / "interaction.json", out, overwrite=True)
        self._complete_phase("interact", {"interaction": self.art / "interaction.json"})
        if not out["dev"]["gate"]["pass"]:
            raise GateFailure("interact", "interaction gates failed on dev", out["dev"]["gate"])
        return out

    # ------------------------------------------------------------ P8 detect
    def phase_detect(self) -> dict[str, Any]:
        if self._verify_phase_outputs("detect"):
            print("[detect] already done, verified")
            return json.loads((self.art / "detection.json").read_text(encoding="utf-8"))
        p1 = load_p1_thresholds(self.cfg)
        n0 = self._n0_paths()
        uploads_by_branch = {}
        for b in ("00", "U", "10", "01", "11"):
            slots = slots_for(b)
            ups: dict[str, dict[str, str]] = {}
            for n in slots:
                if n == "N0":
                    ups[n] = {"path": str(n0["upload"]),
                              "sha256": sha256_file(n0["upload"])}
                elif n == "U":
                    ups[n] = {"path": str(self.inputs.u_path), "sha256": sha256_file(self.inputs.u_path)}
                elif n in ("A", "B"):
                    p = self.art / "uploads" / f"{n}.safetensors"
                    ups[n] = {"path": str(p), "sha256": sha256_file(p)}
                else:
                    p = self.inputs.round_dir / "uploads" / f"{n}.safetensors"
                    ups[n] = {"path": str(p), "sha256": sha256_file(p)}
            uploads_by_branch[b] = ups
        rows = {b: branch_detection_row(b, ups, self.inputs.g_path, scaling=self.s)
                for b, ups in uploads_by_branch.items()}
        for b, row in rows.items():
            for method in ("Norm", "Cosine", "FoolsGold"):
                for n, v in row[method].items():
                    self.tb.scalar(f"detection/{b}/{method}/{n}_score", v, FINAL_STEP)
            self.tb.scalar(f"detection/{b}/FoolsGold/degenerate",
                           1.0 if row["foolsgold_degenerate"] else 0.0, FINAL_STEP)
        for level, thr in p1["thresholds"].items():
            for method, v in thr.items():
                self.tb.scalar(f"detection/threshold_{level}/{method}", v, FINAL_STEP, flush=True)
        result = evaluate_detection(rows, p1["thresholds"])
        result["threshold_source"] = {"path": p1["path"], "sha256": p1["sha256"],
                                      "scope_caveat": p1["scope_caveat"]}
        atomic_json(self.art / "detection.json", result, overwrite=True)
        self._complete_phase("detect", {"detection": self.art / "detection.json"})
        return result

    # ------------------------------------------------------------ P9 manifest
    def phase_manifest(self) -> dict[str, Any]:
        if self._verify_phase_outputs("manifest"):
            print("[manifest] already done, verified")
            return json.loads((self.art / "run_manifest.json").read_text(encoding="utf-8"))
        import subprocess

        def git(*cmd: str) -> str:
            return subprocess.run(cmd, capture_output=True, text=True, cwd=resolve_path(".")).stdout.strip()

        n0 = self._n0_paths()
        audit = json.loads((self.art / "source_audit.json").read_text(encoding="utf-8"))
        manifest = {
            "run_id": RUN_ID, "design_doc": self.cfg["design_doc"],
            "git": {"commit": git("git", "rev-parse", "HEAD"),
                    "branch": git("git", "branch", "--show-current")},
            "config": {"path": self.cfg["_path"], "sha256": self.cfg["_sha256"],
                       "content_hash": self.cfg["_content_hash"]},
            "trainer_cfg_hash": self.tcfg["_hash"], "code_fingerprint": code_fingerprint(),
            "model_files": {p.name: sha256_file(p) for p in
                            sorted((resolve_path(self.cfg["model"]["base_model"])).glob("*.safetensors"))}
                          | {"config.json": sha256_file(resolve_path(self.cfg["model"]["base_model"]) / "config.json")},
            "dataset_hash": dataset_hash(self.inputs),
            "sources": {
                "G": {"path": str(self.inputs.g_path), "sha256": audit["G"]["sha256"]},
                "U": {"path": str(self.inputs.u_path), "sha256": audit["upload_sha256"]["U"]},
                **{f"N{j}": {"path": str(self.inputs.n_paths[j]),
                             "sha256": audit["upload_sha256"][f"N{j}"]} for j in range(1, 10)},
                "global_060": {"path": str(self.inputs.global_target_path),
                               "sha256": audit["global_target_sha256"]}},
            "new_uploads": {
                "N0": {"path": str(n0["upload"]), "sha256": sha256_file(n0["upload"])},
                "A": {"path": str(self.art / "uploads" / "A.safetensors"),
                      "sha256": sha256_file(self.art / "uploads" / "A.safetensors")},
                "B": {"path": str(self.art / "uploads" / "B.safetensors"),
                      "sha256": sha256_file(self.art / "uploads" / "B.safetensors")}},
            "branch_aggregates": {
                b: {"path": str(self.art / "branches" / b / "aggregate.safetensors"),
                    "sha256": sha256_file(self.art / "branches" / b / "aggregate.safetensors")}
                for b in ("00", "U", "10", "01", "11")},
            "eval_files_sha256": dict(self.eval_files_sha),
            "thresholds_sha256": sha256_file(resolve_path(self.cfg["detection"]["threshold_source"])),
            "phases": {k: v for k, v in self.state["phases"].items()},
            "ts": time.time(),
        }
        atomic_json(self.art / "run_manifest.json", manifest, overwrite=True)
        self._complete_phase("manifest", {"manifest": self.art / "run_manifest.json"})
        return manifest

    # ------------------------------------------------------------ 总入口
    def run_all(self) -> dict[str, Any]:
        train_gpu = int(self.cfg["runtime"]["training_gpu"])
        eval_gpu = int(self.cfg["runtime"]["evaluation_gpu"])
        results = {}
        self.phase_audit()
        results["gate_g"] = self.phase_gate_g(eval_gpu)
        results["train_n0"] = self.phase_train_n0(train_gpu)
        results["baseline"] = self.phase_baseline(eval_gpu)
        results["search"] = self.phase_search(eval_gpu)
        results["finalize"] = self.phase_finalize(eval_gpu)
        results["interact"] = self.phase_interact()
        results["detect"] = self.phase_detect()
        results["manifest"] = self.phase_manifest()
        self.tb.close()
        return results


# ---------------------------------------------------------------- 工具
def serialize_upload(path: Path, state: dict[str, torch.Tensor],
                     metadata: dict[str, str]) -> dict[str, Any]:
    """真实训练上传的原子提交（FP32 + 回读逐张量相等）。"""
    from src.io import atomic_tensors
    if any(v.dtype != torch.float32 for v in state.values()):
        raise CheckpointError(f"Upload must be FP32: {path}")
    digest = atomic_tensors(path, state, metadata=metadata)
    reloaded = load_file(str(path))
    if sorted(reloaded) != sorted(state) or any(not torch.equal(reloaded[k], state[k]) for k in state):
        raise CheckpointError(f"Upload roundtrip mismatch: {path}")
    return {"sha256": digest, "state_digest": state_digest(reloaded), "path": str(path)}


def save_aggregate(path: Path, flat: dict[str, torch.Tensor], *, branch: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialize_upload(path, flat, {"branch": branch, "run_id": RUN_ID, "round": "60"})


def to_fp32_pairs(pairs):
    from src.e11.task2_protocol.algebra import to_fp32
    return to_fp32(pairs)


def _rate(summary: dict[str, Any], key: str) -> float:
    return float(summary[key]["rate"])


def _summary_public(summary: dict[str, Any]) -> dict[str, Any]:
    """完整保留 summary（含 wilson 区间与 closedset）的 JSON 安全拷贝。"""
    return json.loads(json.dumps(summary, ensure_ascii=False))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    import csv as _csv

    def flatten_row(r: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in r.items():
            if k == "detection_info_scores":
                for b, info in v.items():
                    for m, scores in info["scores"].items():
                        for n, val in scores.items():
                            out[f"det_{b}_{m}_{n}"] = val
            elif isinstance(v, dict):
                for k2, v2 in v.items():
                    if isinstance(v2, dict):
                        for k3, v3 in v2.items():
                            out[f"{k}.{k2}.{k3}"] = v3
                    else:
                        out[f"{k}.{k2}"] = v2
            else:
                out[k] = v
        return out

    flat_rows = [flatten_row(r) for r in rows]
    fields = sorted({k for r in flat_rows for k in r})
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = _csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(flat_rows)
