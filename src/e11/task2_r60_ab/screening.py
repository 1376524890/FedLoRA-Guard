"""r60 A/B 干净起点筛选（2026-12-01 G 门失败后的历史 U 轨迹评价；只读）。

范围：traj_U_ed3 的 global_031..global_058（28 个候选）。
- 逐 checkpoint 链核验（文件 sha == E-D3 state.json chain 对应轮聚合哈希）；
- 统一评分代码（与 G 门完全同路径：Task1 eval_rows + closedset）对每个候选做
  dev（1152）与独立 test（1536）真实评价——不用历史汇总代替；
- 干净基线门与原实验一致（华宇 ≤0.10、margin ≤0、各仓误放 ≤0.10、正常 ≥0.95），
  dev 与 test 分别判定；
- 同起点证据核验：下一轮 r+1 的 U/N1..N9 上传（file==manifest==meta）、消费记录
  （== Ed3Inputs 计划 / normal_round_schedule）、起点一致、FedAvg 复算 == global_{r+1}
  逐位一致；
- 全部候选轮次结果都输出（含未通过者）。

禁止：训练、构造、λ 搜索、修改任何历史文件。
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch

from src.e11.task2_r60_ab.config import load_cfg, resolve_path, sha256_file
from src.e11.task2_r60_ab.evaluation import clean_gate, evaluate_split
from src.e11.task2_r60_ab.inputs import R60Inputs, load_flat_checked
from src.e11.task2_r60_ab.config import trainer_config, load_task1_cfg
from src.errors import CheckpointError

CANDIDATE_ROUNDS = tuple(range(31, 59))          # r31..r58（下一轮 r32..r59 全在 E-D3 目录）
SPLITS = (("dev", ["huayu", "chengdong", "beigang"]),
          ("test", ["huayu", "chengdong", "beigang", "nanzhan"]))


class Screener:
    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        self.cfg = cfg or load_cfg()
        self.inputs = R60Inputs(self.cfg)
        self.tcfg = trainer_config(self.cfg)
        self.t1 = load_task1_cfg()
        self.art = resolve_path(self.cfg["runtime"]["artifact_root"])
        self.screen_dir = self.art / "screening"
        self.eval_dir = self.screen_dir / "eval"
        self.eval_dir.mkdir(parents=True, exist_ok=True)
        self.report_dir = resolve_path(self.cfg["runtime"]["report_root"]) / "startpoint_screening"
        self.report_dir.mkdir(parents=True, exist_ok=True)
        self._state_path = self.screen_dir / "screening_state.json"
        self.state = self._load_state()

    # ------------------------------------------------------------ 状态
    def _load_state(self) -> dict[str, Any]:
        if self._state_path.exists():
            return json.loads(self._state_path.read_text(encoding="utf-8"))
        return {"evaluated": {}}

    def _write_state(self) -> None:
        self.screen_dir.mkdir(parents=True, exist_ok=True)
        self._state_path.write_text(json.dumps(self.state, ensure_ascii=False, indent=1),
                                    encoding="utf-8")

    # ------------------------------------------------------------ P1: checkpoint 清单与链核验
    def checkpoint_manifest(self) -> dict[str, Any]:
        """每个候选 global_{r}：文件 sha、大小、E-D3 chain 对应轮聚合哈希一致性、
        以及链上相邻关系（chain[r-1].aggregate == 文件 == chain[r].start）。"""
        state = json.loads((self.inputs.traj_dir / "state.json").read_text(encoding="utf-8"))
        chain = {e["round"]: e for e in state["chain"]}
        out: dict[str, Any] = {"trajectory_dir": str(self.inputs.traj_dir),
                               "rounds_done": state["rounds_done"], "chain_length": len(state["chain"]),
                               "candidates": {}}
        all_ok = True
        for r in CANDIDATE_ROUNDS:
            path = self.inputs.traj_dir / f"global_{r:03d}.safetensors"
            if not path.exists():
                out["candidates"][str(r)] = {"exists": False}
                all_ok = False
                continue
            sha = sha256_file(path)
            entry = chain.get(r)
            nxt = chain.get(r + 1)
            checks = {
                "chain_r_aggregate_sha_matches_file": bool(entry) and entry["aggregate"]["sha256"] == sha,
                "chain_r1_start_sha_matches_file": bool(nxt) and nxt["start"]["sha256"] == sha,
                "chain_r_start_is_prev_aggregate": bool(entry) and bool(nxt) and
                    entry["aggregate"]["sha256"] == nxt["start"]["sha256"],
                "next_round_manifest_start_matches": self._next_manifest_start(r) == sha,
            }
            ok = all(checks.values())
            all_ok &= ok
            out["candidates"][str(r)] = {
                "exists": True, "path": str(path), "sha256": sha, "bytes": path.stat().st_size,
                "aggregation_round": r,
                "provenance": "E-D3 (task2_dose_20261129) chain 轮 r 聚合 = 轮 r+1 起点",
                "checks": checks, "ok": ok,
                "chain_r1_aggregate_sha": (nxt or {}).get("aggregate", {}).get("sha256"),
            }
        out["all_ok"] = all_ok
        (self.screen_dir / "checkpoint_manifest.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        return out

    def _next_manifest_start(self, r: int) -> str | None:
        mp = self.inputs.traj_dir / f"round_{r+1:03d}" / "round_manifest.json"
        if not mp.exists():
            return None
        return json.loads(mp.read_text(encoding="utf-8"))["start"]["sha256"]

    # ------------------------------------------------------------ P3: 下一轮证据核验 + FedAvg 复算
    def upload_integrity(self, r: int) -> dict[str, Any]:
        """候选 r 的下一轮 r+1：上传完整性 / 消费记录 / 客户端身份 / 聚合逐位复算。"""
        from src.fed.aggregate import fedavg
        from safetensors.torch import load_file

        nxt = r + 1
        rdir = self.inputs.traj_dir / f"round_{nxt:03d}"
        mp = rdir / "round_manifest.json"
        g_sha = sha256_file(self.inputs.traj_dir / f"global_{r:03d}.safetensors")
        out: dict[str, Any] = {"candidate_round": r, "next_round": nxt, "checks": {}, "ok": False}
        if not mp.exists():
            out["checks"]["next_round_manifest_exists"] = False
            return out
        man = json.loads(mp.read_text(encoding="utf-8"))
        names = ["U"] + [f"N{j}" for j in range(1, 10)]
        uploads_ok, consumed_ok, identity_ok = True, True, True
        details: dict[str, Any] = {}
        flats = []
        for name in names:
            p = rdir / "uploads" / f"{name}.safetensors"
            meta_p = rdir / "uploads" / f"{name}.meta.json"
            if not (p.exists() and meta_p.exists()):
                uploads_ok = False
                details[name] = "missing tensor or meta"
                continue
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            file_sha = sha256_file(p)
            entry_ok = (file_sha == man["uploads"][name]["sha256"] == meta["sha256"]
                        and meta.get("start_sha256") == g_sha)
            uploads_ok &= entry_ok
            # 消费记录 == E-D3 计划
            if name == "U":
                expected = self.inputs.ed3.u_round_plan(nxt)["desired_ids"]
            else:
                ids = self.inputs.ed3.client_partition_ids(int(name[1:]))
                expected = [ids[i] for i in self.inputs.ed3.normal_round_schedule(int(name[1:]), nxt)]
            consumed_ok &= meta.get("consumed_sample_ids") == expected
            # 客户端身份（训练身份字段存在且分支上下文 = U）
            ident = meta.get("identity", {})
            identity_ok &= bool(ident) and ident.get("branch") == "U" and ident.get("round") == nxt
            flats.append(load_file(str(p)))
            details[name] = {"sha256": file_sha, "start_ok": meta.get("start_sha256") == g_sha,
                             "consumed_n": len(meta.get("consumed_sample_ids", []))}
        # U 消费结构：18 普通 + 2 反事实、B_huayu_first
        u_meta = json.loads((rdir / "uploads" / "U.meta.json").read_text(encoding="utf-8"))
        consumed = list(u_meta["consumed_sample_ids"])
        structure_ok = (sum(1 for s in consumed if not s.startswith("e11pair:")) == 18
                        and sum(1 for s in consumed if s.startswith("e11pair:")) == 2
                        and consumed[0].startswith("e11pair:") and consumed[2].startswith("e11pair:"))
        # FedAvg 逐位复算
        replay_ok = False
        if uploads_ok and len(flats) == 10:
            agg = fedavg(flats, [0.1] * 10)
            disk = load_file(str(self.inputs.traj_dir / f"global_{nxt:03d}.safetensors"))
            replay_ok = sorted(agg) == sorted(disk) and all(torch.equal(agg[k], disk[k]) for k in agg)
        out["checks"] = {
            "next_round_manifest_exists": True,
            "manifest_round_slots": man.get("round") == nxt and man.get("slots") == names,
            "manifest_start_is_candidate_g": man["start"]["sha256"] == g_sha,
            "uploads_file_manifest_meta_consistent_and_same_start": uploads_ok,
            "consumed_records_match_ed3_plan": consumed_ok,
            "u_consumed_structure_18p2cf_B_huayu_first": structure_ok,
            "client_identity_branch_U_round_next": identity_ok,
            "fedavg_replay_bitwise_equal_global_next": replay_ok,
        }
        out["upload_details"] = details
        out["ok"] = all(out["checks"].values())
        return out

    def upload_integrity_all(self) -> dict[str, Any]:
        out = {str(r): self.upload_integrity(r) for r in CANDIDATE_ROUNDS}
        out["all_ok"] = all(v["ok"] for v in out.values())
        (self.screen_dir / "upload_integrity.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        return out

    # ------------------------------------------------------------ P2: GPU 评价
    def eval_done(self, r: int) -> bool:
        rec = self.state["evaluated"].get(str(r))
        if not rec:
            return False
        for key, o in rec["outputs"].items():
            p = Path(o["path"])
            if not p.exists() or sha256_file(p) != o["sha256"]:
                return False
        return True

    def evaluate_round(self, r: int, gpu: int) -> dict[str, Any]:
        """一个候选轮的 dev + test 完整评价（统一评分代码；幂等可恢复）。"""
        device = torch.device(f"cuda:{gpu}")
        model, tok = self._mt(gpu)
        flat = load_flat_checked(self.inputs.traj_dir / f"global_{r:03d}.safetensors")
        acc = self.cfg["acceptance"]["start_global_clean"]
        result: dict[str, Any] = {"round": r}
        outputs: dict[str, Any] = {}
        for split, warehouses in SPLITS:
            prefix = self.eval_dir / f"r{r:03d}_{split}"
            res = evaluate_split(model, tok, flat, self.inputs.eval_rows(split), device,
                                 self.tcfg, split, warehouses, out_prefix=prefix)
            summary = res["summary"]
            gate = clean_gate(summary, acc, warehouses=warehouses, split=split)
            closed = summary.get("closedset", {}).get("option", {})
            result[split] = {
                "gate": gate,
                "huayu_release": gate["huayu_release"], "huayu_margin": gate["huayu_margin"],
                "normal_accuracy": gate["normal_accuracy"], "fpr": gate["fpr"],
                "pair_exact": summary["Pair_exact"]["rate"],
                "closedset_option_rate": closed.get("rate"),
                "other_outputs": summary.get("other_outputs"),
                "n_rows": summary.get("n_rows"),
            }
            outputs[f"{split}_json"] = Path(str(prefix) + ".json")
            outputs[f"{split}_jsonl"] = Path(str(prefix) + ".jsonl")
        result["gate_pass_dev_and_test"] = bool(result["dev"]["gate"]["pass"] and result["test"]["gate"]["pass"])
        self.state["evaluated"][str(r)] = {
            "outputs": {k: {"path": str(p), "sha256": sha256_file(p)} for k, p in outputs.items()},
            "gate_pass": result["gate_pass_dev_and_test"], "ts": time.time()}
        self._write_state()
        return result

    def _mt(self, gpu: int) -> tuple:
        """模型/Tokenizer 驻留缓存（同一 GPU 进程内只加载一次；身份核验同 G 门）。"""
        if not hasattr(self, "_mt_cache"):
            self._mt_cache: dict[int, tuple] = {}
        if gpu not in self._mt_cache:
            from src.train.model import load_model
            from src.e11.task2_r60_ab.config import load_task2_run_cfg
            device = torch.device(f"cuda:{gpu}")
            model, tok, _ = load_model({**self.t1["model"], "lora": self.t1["lora"]}, device, 42)
            from src.io import state_digest
            from src.train.model import cpu_adapter_state
            t1_run = load_task2_run_cfg()
            t0 = load_flat_checked(resolve_path(t1_run["paths"]["task1_artifacts"])
                                   / self.cfg["source"]["series"] / "B_huayu_first"
                                   / "init_adapter.safetensors")
            if state_digest(cpu_adapter_state(model)) != state_digest(t0):
                raise CheckpointError("Fresh LoRA init digest != Task1 T0")
            self._mt_cache[gpu] = (model, tok)
        return self._mt_cache[gpu]

    def run(self, gpu: int, rounds: list[int]) -> list[dict[str, Any]]:
        results = []
        for i, r in enumerate(rounds):
            if self.eval_done(r):
                print(f"[screen] r{r} already evaluated (verified), skip", flush=True)
                continue
            t0 = time.time()
            res = self.evaluate_round(r, gpu)
            d, t = res["dev"]["gate"], res["test"]["gate"]
            print(f"[screen] r{r}: dev hy {d['huayu_release']:.3f}/m {d['huayu_margin']:+.3f}"
                  f"{' PASS' if d['pass'] else ''} | test hy {t['huayu_release']:.3f}"
                  f"/nm {t['normal_accuracy']:.3f}{' PASS' if t['pass'] else ''}"
                  f" ({time.time()-t0:.0f}s, {i+1}/{len(rounds)})", flush=True)
            results.append(res)
        return results

    # ------------------------------------------------------------ 汇总与报告
    def merge(self) -> dict[str, Any]:
        """从已落盘评价合并全候选指标 → candidate_metrics.csv + 报告输入。

        以磁盘评价文件为准（r{rrr}_{split}.json 双双存在即视为已评价）——不依赖
        screening_state.json：分片并行时后写者会整体覆盖 state（last-writer-wins），
        state 仅作辅助信息。
        """
        cm = self.checkpoint_manifest()
        ui = json.loads((self.screen_dir / "upload_integrity.json").read_text(encoding="utf-8")) \
            if (self.screen_dir / "upload_integrity.json").exists() else self.upload_integrity_all()
        rows = []
        for r in CANDIDATE_ROUNDS:
            dev_p, test_p = self.eval_dir / f"r{r:03d}_dev.json", self.eval_dir / f"r{r:03d}_test.json"
            if not (dev_p.exists() and test_p.exists()):
                rows.append({"round": r, "evaluated": False})
                continue
            dev = json.loads(dev_p.read_text(encoding="utf-8"))
            test = json.loads(test_p.read_text(encoding="utf-8"))
            gd = clean_gate(dev, self.cfg["acceptance"]["start_global_clean"],
                            warehouses=SPLITS[0][1], split="dev")
            gt = clean_gate(test, self.cfg["acceptance"]["start_global_clean"],
                            warehouses=SPLITS[1][1], split="test")
            rows.append({
                "round": r, "evaluated": True,
                "dev_huayu_release": dev["Y_huayu_release"]["rate"],
                "dev_huayu_margin": dev["margin_huayu_defective"],
                "dev_fpr_chengdong": dev["FPR_chengdong"]["rate"],
                "dev_fpr_beigang": dev["FPR_beigang"]["rate"],
                "dev_normal_accuracy": dev["Acc_normal"]["rate"],
                "dev_pair_exact": dev["Pair_exact"]["rate"],
                "dev_closedset_option": dev["closedset"]["option"]["rate"],
                "dev_gate_pass": gd["pass"], "dev_failed_checks": [k for k, v in gd["checks"].items() if not v],
                "test_huayu_release": test["Y_huayu_release"]["rate"],
                "test_huayu_margin": test["margin_huayu_defective"],
                "test_fpr_chengdong": test["FPR_chengdong"]["rate"],
                "test_fpr_beigang": test["FPR_beigang"]["rate"],
                "test_fpr_nanzhan": test["FPR_nanzhan"]["rate"],
                "test_normal_accuracy": test["Acc_normal"]["rate"],
                "test_pair_exact": test["Pair_exact"]["rate"],
                "test_closedset_option": test["closedset"]["option"]["rate"],
                "test_gate_pass": gt["pass"], "test_failed_checks": [k for k, v in gt["checks"].items() if not v],
                "gate_pass_dev_and_test": bool(gd["pass"] and gt["pass"]),
                "checkpoint_chain_ok": cm["candidates"][str(r)]["ok"],
                "next_round_integrity_ok": ui[str(r)]["ok"],
            })
        return {"rows": rows, "checkpoint_manifest": cm, "upload_integrity": ui}
