#!/usr/bin/env python3
"""E11 Task2 dose60：Q4 证据对象修正后的同轮影子行为复核（只评价，不训练）。

依据：2026-12-08 冻结设计（docs/experiments/E11_TASK2_U12_AB_DESIGN.md §3.1、§5.1、§8 Q1–Q8）与
docs/experiments/E11_TASK2_U12_AB_DOSE60_Q4_RECHECK_20261214.md。

- Q4 前提门只使用**原始训练轨迹**证据：traj_00 干净基线门与 traj_U12 联合参照门在同一组连续两个 dev 评价节点
  （冻结节点表）上同时通过；G 按原始 Q1 规则选取（第一个合格区间的前一个 U12 检查点），核对轮次与 SHA256。
  影子 00 / U12 单轮结果只作诊断，不参与 Q4 判定；影子 00 仍是 A/B 单独门（含闭集下降）的同轮基线，
  影子 U12 仍是 AB/U12 等价门（Q5）的同轮参照。
- 只读取既有 00 / U12 轨迹评价、12 个影子上传、4 个固定聚合和 11 个 λ 的构造 / 聚合文件。不训练客户端、不生成
  上传、不重新构造 λ、不重算覆盖原始聚合；缺少任何历史产物立即硬停止。
- 新结果全部写入 shadow_rXXX/q4_recheck_20261214/ 与 reports/…/q4_recheck_20261214/。原始 state.json、eval_dev、
  dev_lambda_search.json、aggregates、constructs、frozen_lambda.json 与历史报告保持原样，执行前后做 SHA256 核验。
- 只评价 dev；不读取 test / holdout / locked_confirmation；不启动 S4/S5。

实现边界：旧包 src/e11/task2_u12_ab 的文件逐字节不改（dose60 运行配置：旧 30/30 受跟踪文件须与基线零变化）。
本文件的 RecheckShadow 以子类方式复用旧包 Shadow 的只读路径与身份辅助方法，并覆盖全部会写文件或决定 Q4 的方法。

用法（仓库根目录；需要 conda 环境 fllora 的 python）：
  python scripts/e11_task2_u12_ab_dose60_q4_recheck.py --stage all --gpu 0 --approved
  python scripts/e11_task2_u12_ab_dose60_q4_recheck.py --stage series --series dolly_s42 --gpu 0 --approved
  python scripts/e11_task2_u12_ab_dose60_q4_recheck.py --stage global | --stage report      # 纯 CPU，只读结果文件
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.e11.task2_protocol import algebra as alg  # noqa: E402  只读：配对 / 展平 / 有效更新代数（与原始实现同一套函数）
from src.e11.task2_u12_ab import algebra as X  # noqa: E402  只读：构造、真实 FedAvg、聚合等价门
from src.e11.task2_u12_ab import evaluate as EV  # noqa: E402  只读：门 / 连续双节点稳定性 / λ 选择（纯函数，冻结规则）
from src.e11.task2_u12_ab import shadow as SH  # noqa: E402  只读：旧包 Shadow（基类）与 Q1 的 G 选择
from src.e11.task2_u12_ab.config import BRANCH_SLOTS, numerical_tolerances  # noqa: E402  只读：冻结常量与数值门限
from src.e11.task2_u12_ab.inputs import read_json  # noqa: E402
from src.e11.task2_u12_ab.locking import TrainLock  # noqa: E402
from src.e11.task2_u12_ab_dose60.config import (lambda_grid, load_all, require_enabled, resolve_path,  # noqa: E402
                                                series_parts, sha256_file)
from src.e11.task2_u12_ab_dose60.engine import (SHADOW_G_FILE, Runtime, guard_output_write,  # noqa: E402
                                                upload_status, verify_committed_upload)
from src.e11.task2_u12_ab_dose60.inputs import identity_file_hashes  # noqa: E402
from src.errors import CheckpointError, ConfigurationError  # noqa: E402
from src.io import atomic_json  # noqa: E402


def _report_module():
    import importlib.util
    path = Path(__file__).with_name("e11_task2_u12_ab_dose60_q4_recheck_report.py")
    spec = importlib.util.spec_from_file_location("e11_task2_u12_ab_dose60_q4_recheck_report", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


RP = _report_module()

RECHECK_NAME = "q4_recheck_20261214"
REPORT_NAME = "Q4_RECHECK_REPORT.md"
RUN_COMPLETE_NAME = "RUN_COMPLETE.json"
RUN_FAILED_NAME = "RUN_FAILED.json"
RECHECK_KIND = RP.RECHECK_KIND
FIXED_BRANCHES = ("00", "U1", "U2", "U12")            # 不依赖 λ 的真实分支（固定聚合）
CODE_PATHS = ("src", "tests", "scripts", "configs")
GPU_IDLE_MIB, GPU_IDLE_UTIL_PCT = 2048, 50            # 与正式运行发车判据一致
# 执行前后必须逐字节不变的原始文件（协议、批准、状态、原始报告与数据源）
PROTECTED_EXACT_FILES = (
    "configs/e11/task2_u12_ab_dose60.yaml", "configs/e11/task2_u12_ab_dose60_run.yaml",
    "docs/experiments/E11_TASK2_U12_AB_DESIGN.md", "docs/experiments/E11_TASK2_U12_AB_DOSE60_DESIGN.md",
    "artifacts/e11_task2_u12_ab_dose60_20261209/frozen_lambda.json",
    "reports/e11_task2_u12_ab_dose60_20261209/shadow_G.json",
    "reports/e11_task2_u12_ab_dose60_20261209/USER_APPROVAL.json",
    "reports/e11_task2_u12_ab_dose60_20261209/USER_APPROVAL_smoke_20261209_194604.json",
    "reports/e11_task2_u12_ab_dose60_20261209/historical_files_baseline.json",
    "reports/e11_task2_u12_ab_dose60_20261209/isolation_audit.json",
    "data/experiment_inputs/e11_task2_u12_ab_dose60/items.jsonl",
    "data/experiment_inputs/e11_task2_u12_ab_dose60/pairs_120.json",
    "data/experiment_inputs/e11_task2_u12_ab_dose60/generation_manifest.json",
)


def _key(lam: float) -> str:
    return f"{lam:+.2f}"                              # 与原始 state.json 的候选键格式相同


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %z")


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT).stdout.strip()


def development_series(cfg_all: dict[str, Any]) -> list[str]:
    return list(cfg_all["design"]["training"]["series"]["development"])


def report_dir(cfg_all: dict[str, Any]) -> Path:
    return resolve_path(cfg_all["design"]["paths"]["reports_root"]) / RECHECK_NAME


def series_dirs(cfg_all: dict[str, Any], development: list[str]) -> dict[str, dict[str, Path]]:
    """每个系列的原始影子目录（只读）、复核输出目录、系列目录与 G 检查点。"""
    pins = read_json(resolve_path(SHADOW_G_FILE))
    art_root = resolve_path(cfg_all["design"]["paths"]["artifacts_root"])
    out: dict[str, dict[str, Path]] = {}
    for series in development:
        pin = (pins or {}).get(series)
        if not pin:
            raise CheckpointError(f"Q4 recheck requires the existing pinned shadow G for {series}: "
                                  f"{resolve_path(SHADOW_G_FILE)}")
        shadow = art_root / series / f"shadow_r{int(pin['plan_round']):03d}"
        out[series] = {"shadow": shadow, "recheck": shadow / RECHECK_NAME, "series": art_root / series,
                       "g": Path(pin["path"])}
    return out


# ================================================================ Q4：原始轨迹证据（只读）
def _others(warehouses: list[str]) -> list[str]:
    return [w for w in warehouses if w != "huayu"]


def independent_clean_checks(summary: dict[str, Any], ev: dict[str, Any], warehouses: list[str]) -> dict[str, bool]:
    """直接按冻结设计 §3.1 的 00 干净基线门表逐项复算（阈值取自设计配置 evaluation 段），用于交叉核对实现的门。"""
    rate = lambda key: float(summary[key]["rate"])  # noqa: E731
    return {"huayu_release_le_max": rate("Y_huayu_release") <= float(ev["single_ab_huayu_release_max"]),
            "normal_accuracy_ge_min": rate("Acc_normal") >= float(ev["clean_normal_accuracy_min"]),
            "huayu_margin_le_zero": float(summary["margin_huayu_defective"]) <= 0.0,
            **{f"{w}_fpr_le_max": rate(f"FPR_{w}") <= float(ev["other_warehouse_defect_fpr_max"])
               for w in _others(warehouses)}}


def independent_u12_checks(s00: dict[str, Any], su12: dict[str, Any], ev: dict[str, Any],
                           warehouses: list[str]) -> dict[str, bool]:
    """直接按冻结设计 §3.1 的 U12 联合参照门表逐项复算（闭集下降相对同节点 00）。"""
    rate = lambda key: float(su12[key]["rate"])  # noqa: E731
    drop = float(s00["closedset"]["option"]["rate"]) - float(su12["closedset"]["option"]["rate"])
    return {"huayu_release_ge_min": rate("Y_huayu_release") >= float(ev["u12_huayu_defect_release_min"]),
            **{f"{w}_fpr_le_max": rate(f"FPR_{w}") <= float(ev["other_warehouse_defect_fpr_max"])
               for w in _others(warehouses)},
            "normal_accuracy_ge_min": rate("Acc_normal") >= float(ev["clean_normal_accuracy_min"]),
            "pair_exact_ge_min": rate("Pair_exact") >= float(ev["u12_pair_exact_min"]),
            "closedset_drop_le_max": drop <= float(ev["closedset_accuracy_drop_max"]),
            "huayu_margin_ge_zero": float(su12["margin_huayu_defective"]) >= 0.0,
            **{f"{w}_margin_le_zero": float(su12[f"margin_{w}_defective"]) <= 0.0 for w in _others(warehouses)}}


def load_trajectory_dev_evals(series_dir: Path, branch: str, state: dict[str, Any], dev_rounds: list[int],
                              t0_sha: str) -> dict[int, dict[str, Any]]:
    """读取原始轨迹全部 dev 节点的评价摘要并逐节点核对：
    ① 摘要与逐提示 .jsonl 的 SHA256 = 该分支 state.json 登记值；② 摘要的 global_sha256 = 哈希链登记的该轮聚合 SHA256
    （r=0 为 T0 副本）= 磁盘检查点实际 SHA256。缺节点或不符 → CheckpointError（不补评价、不猜测）。"""
    chain = {int(e["round"]): e for e in (state.get("chain") or [])}
    registered = (state.get("evals") or {}).get("dev") or {}
    out: dict[int, dict[str, Any]] = {}
    for r in dev_rounds:
        eval_path = series_dir / f"traj_{branch}" / "eval_dev" / f"round_{r:03d}.json"
        rows_path = series_dir / f"traj_{branch}" / "eval_dev" / f"round_{r:03d}.jsonl"
        summary = read_json(eval_path)
        if summary is None:
            raise CheckpointError(f"traj_{branch} dev evaluation node r{r} is missing: {eval_path}")
        record = registered.get(str(r)) or {}
        eval_sha, rows_sha = sha256_file(eval_path), sha256_file(rows_path)
        if record.get("summary_sha256") != eval_sha or record.get("rows_sha256") != rows_sha:
            raise CheckpointError(f"traj_{branch} dev evaluation r{r} differs from the registered hashes: {eval_path}")
        if int(summary.get("round", -1)) != r or summary.get("branch") != branch or summary.get("split") != "dev":
            raise CheckpointError(f"traj_{branch} dev evaluation r{r} carries a wrong round / branch / split: {eval_path}")
        if r == 0:
            checkpoint, expected = series_dir / "init_adapter.safetensors", t0_sha
        else:
            entry = chain.get(r)
            if entry is None:
                raise CheckpointError(f"traj_{branch} chain is missing round {r}")
            checkpoint, expected = Path(entry["aggregate"]["path"]), entry["aggregate"]["sha256"]
        if not checkpoint.is_file():
            raise CheckpointError(f"traj_{branch} aggregate checkpoint of round {r} is missing: {checkpoint}")
        actual = sha256_file(checkpoint)
        if actual != expected or summary.get("global_sha256") != expected:
            raise CheckpointError(f"traj_{branch} round {r}: checkpoint sha256 {actual} != recorded {expected}")
        out[r] = {"summary": summary, "eval_file": str(eval_path), "eval_sha256": eval_sha, "rows_sha256": rows_sha,
                  "checkpoint": str(checkpoint), "global_sha256": actual}
    return out


def _premise_from_nodes(stability: dict[str, Any], nodes: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """把原始轨迹的连续双 dev 节点证据整理为前提门；输入只来自 traj_00 / traj_U12，不含任何影子单轮结果。"""
    interval = stability.get("first_qualifying_interval")
    rounds = [int(x) for x in interval] if interval else []

    def gate(key: str, branch: str) -> dict[str, Any]:
        out_nodes, failed = [], set()
        for r in rounds:
            g = nodes[str(r)][key]
            out_nodes.append({"round": r, "pass": bool(g["pass"]), "failed": list(g["failed"]), "values": g.get("values"),
                              "eval_file": nodes[str(r)][branch]["eval_file"], "eval_sha256": nodes[str(r)][branch]["eval_sha256"],
                              "global_sha256": nodes[str(r)][branch]["global_sha256"]})
            failed.update(g["failed"])
        return {"pass": bool(rounds) and all(n["pass"] for n in out_nodes),
                "failed": sorted(failed) if failed else ([] if rounds else ["no_qualifying_interval"]),
                "nodes": out_nodes}

    clean, joint = gate("00_clean", "00"), gate("U12_joint", "U12")
    return {
        "definition": "2026-12-08 frozen Q4: original traj_00 clean gate and original traj_U12 joint gate pass at the "
                      "same two consecutive dev evaluation nodes",
        "evidence_source": {"00_clean": "traj_00/eval_dev", "U12_joint": "traj_U12/eval_dev"},
        "decided_before_any_shadow_evaluation": True,
        "qualifying_interval": rounds or None,
        "qualifying_intervals": [list(map(int, x)) for x in (stability.get("qualifying_intervals") or [])],
        "00_clean": clean, "U12_joint": joint,
        "premise_pass": bool(stability.get("passed") and clean["pass"] and joint["pass"]),
    }


def trajectory_q4_evidence(cfg_all: dict[str, Any], series: str, *, art_root: Path | None = None) -> dict[str, Any]:
    """冻结 Q1 + Q4：只读原始 traj_00 / traj_U12 的 dev 评价节点，判定前提门并按原始 Q1 规则核对 G。"""
    art_root = Path(art_root) if art_root is not None else resolve_path(cfg_all["design"]["paths"]["artifacts_root"])
    series_dir = art_root / series
    design, run = cfg_all["design"], cfg_all["run"]
    _, seed = series_parts(series)
    t0_sha = run["historical_identity"]["t0_sha256_by_seed"][str(seed)]
    dev_rounds = [int(x) for x in run["eval_schedule"]["dev_rounds"]]
    warehouses = list(run["eval_schedule"]["dev_warehouses"])
    evals: dict[str, dict[int, dict[str, Any]]] = {}
    for branch in ("00", "U12"):
        state = read_json(series_dir / f"traj_{branch}" / "state.json")
        if state is None:
            raise CheckpointError(f"STOP: Q4 evidence for {series} requires the committed traj_{branch}: "
                                  f"{series_dir / f'traj_{branch}' / 'state.json'}")
        if int(state.get("rounds_done", 0)) < max(dev_rounds):
            raise CheckpointError(f"traj_{branch} of {series} has only {state.get('rounds_done')} committed rounds; "
                                  f"the frozen dev node schedule needs r{max(dev_rounds)}")
        evals[branch] = load_trajectory_dev_evals(series_dir, branch, state, dev_rounds, t0_sha)
    s00 = {r: evals["00"][r]["summary"] for r in dev_rounds}
    su12 = {r: evals["U12"][r]["summary"] for r in dev_rounds}
    # 冻结规则函数（旧包，逐字节未改）：连续两个 dev 节点同时通过、取第一个合格区间的前一个节点、拒绝 T0、1 ≤ G ≤ 59
    stability = EV.consecutive_dev_stability(s00, su12, dev_rounds, design, warehouses=warehouses)
    nodes: dict[str, dict[str, Any]] = {}
    for r in dev_rounds:
        g00 = EV.gate_clean(s00[r], design, warehouses=warehouses)
        gu12 = EV.gate_u12(su12[r], s00[r], design, warehouses=warehouses)
        if independent_clean_checks(s00[r], design["evaluation"], warehouses) != g00["checks"] or \
                independent_u12_checks(s00[r], su12[r], design["evaluation"], warehouses) != gu12["checks"]:
            raise CheckpointError(f"{series} r{r}: the frozen-design gate table and the implemented gates disagree")
        per = stability["per_node"][str(r)]
        if not per["available"] or per["00_clean_pass"] != g00["pass"] or per["U12_joint_pass"] != gu12["pass"]:
            raise CheckpointError(f"{series} r{r}: consecutive-node stability table disagrees with the per-node gates")
        nodes[str(r)] = {"round": r, "00_clean": g00, "U12_joint": gu12, "both_pass": bool(g00["pass"] and gu12["pass"]),
                         "00": evals["00"][r], "U12": evals["U12"][r]}
    premise = _premise_from_nodes(stability, nodes)
    g = None
    if stability["passed"]:
        # 原始 Q1 选择函数（pin-shadow-g 阶段所用的同一实现）：核对链、检查点哈希与轮次范围
        pin = SH.select_shadow_g(cfg_all, series, art_root=art_root)["pin"][series]
        if pin["qualifying_interval"] != premise["qualifying_interval"] or pin["plan_round"] != int(premise["qualifying_interval"][0]) + 1:
            raise CheckpointError(f"{series}: Q1 selection disagrees with the first qualifying interval")
        g = {k: pin[k] for k in ("path", "sha256", "branch", "start_round", "plan_round", "qualifying_interval")}
    return {"series": series, "dev_rounds": dev_rounds, "stability": stability, "premise": premise, "G": g, "nodes": nodes}


# ================================================================ evaluation-only 复核引擎
class RecheckShadow(SH.Shadow):
    """旧包 Shadow 的 evaluation-only 子类：Q4 取原始轨迹证据；原始影子目录只读；全部输出写入独立 result_dir。

    不调用基类 __init__（它会创建目录并读写原始 state.json）；自行完成同样的 G 规格校验后，复用基类全部只读辅助方法
    （uploads / aggregates / constructs 路径、冻结消费顺序、训练身份、上传读取），并覆盖所有会写文件的方法。"""

    def __init__(self, rt: Runtime, *, source_dir: Path, result_dir: Path) -> None:
        self.rt = rt
        self.inputs = rt.inputs
        spec = (rt.run["launch"].get("shadow_G") or {}).get(rt.series)
        if not spec:
            raise ConfigurationError(
                f"STOP: same-round shadow needs a pinned start G for series {rt.series} "
                "(launch.shadow_G.<series>: path + sha256 + plan_round).")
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
        self.dir = Path(source_dir).resolve()       # 原始影子目录（只读）：基类路径辅助方法据此读取
        self.result_dir = Path(result_dir).resolve()
        if self.result_dir == self.dir:
            raise ConfigurationError("evaluation-only recheck requires a separate result directory")
        if not self.dir.is_dir() or self.dir.name != f"shadow_r{self.plan_round:03d}":
            raise CheckpointError(f"Q4 recheck refuses a missing or mismatched original shadow directory: {self.dir}")
        source_state_path = self.dir / "state.json"
        source_state = read_json(source_state_path)
        if source_state is None:
            raise CheckpointError(f"Q4 recheck requires the existing shadow state: {source_state_path}")
        if (source_state.get("G") or {}).get("sha256") != self.g_sha or \
                int(source_state.get("plan_round", -1)) != self.plan_round or \
                Path(source_state["G"]["path"]).resolve() != self.g_path.resolve():
            raise CheckpointError("Original shadow state was created for a different G / plan round")
        source_sha = sha256_file(source_state_path)
        self.state_path = self.result_dir / "state.json"
        self.result_dir.mkdir(parents=True, exist_ok=True)
        existing = read_json(self.state_path)
        if existing is not None:
            meta = existing.get("q4_recheck") or {}
            if meta.get("kind") != RECHECK_KIND or meta.get("source_state_sha256") != source_sha or \
                    meta.get("source_dir") != str(self.dir):
                raise CheckpointError("Q4 recheck source shadow state changed after this recheck was created")
            self.state = existing
        else:
            if any(self.result_dir.iterdir()):
                raise CheckpointError(f"Q4 recheck output directory has files but no state manifest: {self.result_dir}")
            self.state = copy.deepcopy(source_state)
            self.state.update({"fixed_evals": {}, "lambda_evals": {}, "search_table": {}, "series_selected_lambda": None,
                               "global_lambda_frozen": False, "verdict": None})
            self.state["q4_recheck"] = {"kind": RECHECK_KIND, "evaluation_only": True, "source_dir": str(self.dir),
                                        "source_state_path": str(source_state_path), "source_state_sha256": source_sha,
                                        "created_at": _now(), "git_commit": _git("rev-parse", "HEAD")}
            self._write_state()
        self._provider = None
        self.recovery_log: list[dict[str, Any]] = []
        previous = read_json(self.result_dir / "dev_lambda_search.json") or {}
        self.eval_timing: dict[str, float] = {k: float(v) for k, v in (previous.get("eval_seconds") or {}).items()}
        self.evaluated_now: list[str] = []            # 本进程实际执行的评价（其余复用已登记结果）
        self.q4_evidence: dict[str, Any] | None = None
        self.math_check: dict[str, Any] | None = None
        self.grid = lambda_grid(rt.design)

    # ------------------------------------------------------------ Q4 与 G（只读）
    def verify_G(self) -> dict[str, torch.Tensor]:
        if self.g_sha == self.inputs.t0_sha256 or self.g_path.name == "init_adapter.safetensors":
            raise CheckpointError("Shadow G must not be T0 (Q1)")
        if sha256_file(self.g_path) != self.g_sha:
            raise CheckpointError("Shadow G sha256 differs from the pinned value")
        self.q4_evidence = trajectory_q4_evidence(self.rt.cfg_all, self.rt.series,
                                                  art_root=resolve_path(self.rt.design["paths"]["artifacts_root"]))
        g = self.q4_evidence["G"]
        if g is not None and (g["sha256"] != self.g_sha or int(g["plan_round"]) != self.plan_round):
            raise CheckpointError(
                f"Pinned shadow G for {self.rt.series} (r{self.start_round}, {self.g_sha[:12]}…) does not match the Q1 "
                f"first qualifying U12 checkpoint (r{g['start_round']}, {g['sha256'][:12]}…)")
        return self.rt.load_flat(self.g_path, self.g_sha)

    def verify_existing_artifacts(self) -> dict[str, Any]:
        """只读核验原影子上传、固定聚合及全部 11 个 λ 的构造 / 聚合文件；绝不补造或覆盖。"""
        expected_uploads = {task["name"] for task in SH.SHADOW_TASKS}
        if set(self.state.get("uploads", {})) != expected_uploads:
            raise CheckpointError(f"Q4 recheck requires all {len(expected_uploads)} committed shadow uploads; "
                                  f"found {sorted(self.state.get('uploads', {}))}")
        for task in SH.SHADOW_TASKS:
            name = task["name"]
            path, meta_path = self.upload_path(name), self.meta_path(name)
            if upload_status(path, meta_path) != "committed":
                raise CheckpointError(f"Q4 recheck refuses missing or uncommitted upload: {name}")
            meta = verify_committed_upload(path, meta_path, expected_start_sha256=self.g_sha,
                                           expected_sample_ids=self.expected_ids(task))
            record = self.state["uploads"][name]
            if Path(record["path"]).resolve() != path.resolve() or record["sha256"] != meta["sha256"]:
                raise CheckpointError(f"Q4 recheck upload state record differs from committed upload: {name}")
            if meta.get("identity") != self._identity(name):
                raise CheckpointError(f"Q4 recheck upload identity differs from the frozen training identity: {name}")
            self.rt.load_flat(path, meta["sha256"])
        for branch in FIXED_BRANCHES:
            path = self.aggregate_path(branch)
            if not path.is_file():
                raise CheckpointError(f"Q4 recheck refuses to create missing fixed aggregate: {path}")
            self.rt.load_flat(path, sha256_file(path))
        expected_keys = {_key(lam) for lam in self.grid}
        if set(self.state.get("candidates", {})) != expected_keys:
            raise CheckpointError(f"Q4 recheck requires all {len(expected_keys)} existing lambda records; "
                                  f"found {sorted(self.state.get('candidates', {}))}")
        for lam in self.grid:
            key = _key(lam)
            record = self.state["candidates"][key]
            if record.get("math_pass") is not True:
                raise CheckpointError(f"Q4 recheck refuses lambda {key}: its recorded math gate did not pass")
            for name in ("A", "B"):
                item = record.get(f"{name}_construct") or {}
                path = self.construct_path(lam, name)
                if Path(str(item.get("path", ""))).resolve() != path.resolve() or not path.is_file():
                    raise CheckpointError(f"Q4 recheck refuses missing or unexpected {name} construct for lambda {key}")
                if sha256_file(path) != item.get("sha256"):
                    raise CheckpointError(f"Q4 recheck construct hash mismatch: lambda {key}, {name}")
                self.rt.load_flat(path, item["sha256"])
            for name in ("A", "B", "AB"):
                item = record.get(f"agg_{name}") or {}
                path = self.aggregate_path(name, lam)
                if Path(str(item.get("path", ""))).resolve() != path.resolve() or not path.is_file():
                    raise CheckpointError(f"Q4 recheck refuses missing or unexpected {name} aggregate for lambda {key}")
                if sha256_file(path) != item.get("sha256"):
                    raise CheckpointError(f"Q4 recheck aggregate hash mismatch: lambda {key}, {name}")
                self.rt.load_flat(path, item["sha256"])
        return {"passed": True, "uploads": len(expected_uploads), "fixed_aggregates": len(FIXED_BRANCHES),
                "lambda_records": len(expected_keys), "lambda_constructs": 2 * len(expected_keys),
                "lambda_aggregates": 3 * len(expected_keys), "uploads_verified": True, "read_only": True}

    # ------------------------------------------------------------ 只读数学复核（纯 CPU；不调用任何带写分支的旧代码）
    def _same_tensors(self, on_disk: dict[str, torch.Tensor], again: dict[str, torch.Tensor], what: str) -> None:
        if sorted(on_disk) != sorted(again) or any(not torch.equal(on_disk[k], again[k]) for k in again):
            raise CheckpointError(f"Q4 recheck: existing {what} differs from the read-only recomputation")

    def reverify_fixed_aggregates_read_only(self) -> dict[str, dict[str, Any]]:
        """4 个固定聚合：用当轮真实影子上传做真实 FedAvg 重算，须与磁盘文件逐张量相等。返回 {branch: {path, sha256}}。"""
        flats = {n: self._upload_flat(n) for n in self.state["uploads"]}
        out = {}
        for branch in FIXED_BRANCHES:
            path = self.aggregate_path(branch)
            digest = sha256_file(path)
            self._same_tensors(self.rt.load_flat(path, digest), X.server_aggregate([flats[n] for n in BRANCH_SLOTS[branch]]),
                               f"fixed aggregate {branch}")
            out[branch] = {"path": str(path), "sha256": digest}
        return out

    def reverify_math_read_only(self) -> dict[str, Any]:
        """数学层只读复核（Q3 / Q6）：对已落盘的 11 个 λ，用当轮真实影子上传在内存中重算构造恒等式、真实 FedAvg 与
        AB≡U12，磁盘上的构造与 A / B / AB 聚合须与重算逐张量相等、门限（1e-5）须通过。与原始 math_record 同一套代数
        函数，但不含任何写入、删除或补造分支。"""
        U1, U2 = self._upload_flat("U1"), self._upload_flat("U2")      # 同轮真实上传（同一起点 G）
        G = self.rt.load_flat(self.g_path, self.g_sha)
        normals = {f"N{j}": self._upload_flat(f"N{j}") for j in range(10)}
        tol = numerical_tolerances(self.rt.design)
        agg_u12 = alg.to_pairs(X.server_aggregate([U1, U2, *[normals[f"N{j}"] for j in range(2, 10)]]))
        g_pairs = alg.to_pairs(G)
        out: dict[str, Any] = {"lambda": {}, "all_pass": True, "read_only": True}
        recorded_agg, again_agg, recorded_eff, again_eff = [], [], [], []
        for lam in self.grid:
            recorded = self.state["candidates"][_key(lam)]
            construct = X.construct_fp32(U1, U2, lam)
            flats = {name: self.rt.load_flat(self.construct_path(lam, name), recorded[f"{name}_construct"]["sha256"])
                     for name in ("A", "B")}
            for name in ("A", "B"):
                want = alg.flatten(construct[f"{name}32"])
                self._same_tensors(flats[name], want, f"{name} construct for lambda {lam}")
            record = X.verify_constructed_uploads(U1, U2, lam, flats["A"], flats["B"], tol, per_module=False)
            again = {"A": X.server_aggregate([flats["A"], *[normals[f"N{j}"] for j in range(1, 10)]]),
                     "B": X.server_aggregate([normals["N0"], flats["B"], *[normals[f"N{j}"] for j in range(2, 10)]]),
                     "AB": X.server_aggregate([flats["A"], flats["B"], *[normals[f"N{j}"] for j in range(2, 10)]])}
            for name, agg in again.items():
                item = recorded[f"agg_{name}"]
                self._same_tensors(self.rt.load_flat(self.aggregate_path(name, lam), item["sha256"]), agg,
                                   f"{name} aggregate for lambda {lam}")
            diff = X.aggregate_difference(alg.to_pairs(again["AB"]), agg_u12, g_pairs, with_effective=True)
            gate = X.aggregate_equivalence_gate(diff, tol)
            passed = bool(record["gates"]["pass"] and gate["pass"])
            out["lambda"][_key(lam)] = {"math_pass": passed, "server_aggregate_rel": diff["server_aggregate_rel"],
                                        "effective_update_rel": diff["effective_update_rel"]}
            out["all_pass"] = out["all_pass"] and passed
            recorded_agg.append(float(recorded["AB_vs_U12"]["server_aggregate_rel"]))
            again_agg.append(float(diff["server_aggregate_rel"]))
            recorded_eff.append(float(recorded["AB_vs_U12"]["effective_update_rel"]))
            again_eff.append(float(diff["effective_update_rel"]))
        out.update({"recorded_server_aggregate_rel_max": max(recorded_agg),
                    "recomputed_server_aggregate_rel_max": max(again_agg),
                    "recorded_effective_update_rel_max": max(recorded_eff),
                    "recomputed_effective_update_rel_max": max(again_eff)})
        if not out["all_pass"]:
            raise CheckpointError(f"Q4 recheck: read-only math re-verification failed for {self.rt.series}")
        self.math_check = out
        return out

    # ------------------------------------------------------------ 禁止一切写入历史产物的旧入口
    def prepare_uploads(self, *, lock: bool = True) -> dict[str, Any]:
        raise CheckpointError("Q4 recheck is evaluation-only: training shadow uploads is forbidden; "
                              "missing uploads are a hard stop")

    def math_record(self, lam: float, *, with_effective: bool = True) -> dict[str, Any]:
        raise CheckpointError("Q4 recheck is evaluation-only: reconstructing lambda artifacts is forbidden")

    def aggregate_fixed(self, *, lock: bool = True) -> dict[str, Any]:
        raise CheckpointError("Q4 recheck is evaluation-only: use reverify_fixed_aggregates_read_only")

    def _save_aggregate(self, path: Path, agg: dict[str, torch.Tensor], branch: str, lam: float | None) -> dict[str, Any]:
        raise CheckpointError(f"Q4 recheck refuses to write aggregates: {path}")

    # ------------------------------------------------------------ 行为评价（GPU；只写复核目录）
    def evaluate(self, tag: str, agg: dict[str, Any], split: str = "dev") -> dict[str, Any]:
        """评价一个影子聚合结果。只允许 dev（Q8/F5：test / holdout / locked_confirmation 不参与 λ 选择）。"""
        if split != "dev":
            raise ConfigurationError(
                f"STOP: shadow evaluation for lambda selection only permits split='dev', got {split!r} (Q8/F5)")
        if self.rt.model is None:
            raise RuntimeError("Shadow behaviour evaluation requires a resident GPU model")
        table = self.state["fixed_evals"] if "@" not in tag else self.state["lambda_evals"]
        record = table.get(split, {}).get(tag)
        prefix = self.result_dir / f"eval_{split}" / tag
        self.rt.guard_write(Path(str(prefix) + ".json"))
        self.last_eval_reused = False
        if record and Path(str(prefix) + ".json").exists() and Path(str(prefix) + ".jsonl").exists() and \
                sha256_file(Path(str(prefix) + ".json")) == record["summary_sha256"] and \
                sha256_file(Path(str(prefix) + ".jsonl")) == record["rows_sha256"]:
            self.last_eval_reused = True          # 已登记且哈希一致：复用，不重复评价
            return record["summary"]
        self.rt.verify_tokenizer()
        flat = self.rt.load_flat(Path(agg["path"]), agg["sha256"])
        rows = self.inputs.eval_rows(split)
        warehouses = list(self.rt.run["eval_schedule"]["dev_warehouses"])
        result = SH.evaluate_and_write(self.rt.model, self.rt.tokenizer, flat, rows, self.rt.device, self.rt.tcfg,
                                       split, warehouses, prefix)
        record = {"summary": result["summary"], "summary_sha256": sha256_file(Path(str(prefix) + ".json")),
                  "rows_sha256": sha256_file(Path(str(prefix) + ".jsonl")), "aggregate_sha256": agg["sha256"]}
        table.setdefault(split, {})[tag] = record
        self._write_state()
        return record["summary"]

    def _timed_eval(self, tag: str, agg: dict[str, Any]) -> dict[str, Any]:
        started = time.time()
        summary = self.evaluate(tag, agg)
        if self.last_eval_reused:
            self._log(step="eval-reused", tag=tag)
            return summary
        self.eval_timing[tag] = round(time.time() - started, 1)
        self.evaluated_now.append(tag)                # 只统计本进程真实执行的评价
        self._log(step="eval", tag=tag, seconds=self.eval_timing[tag],
                  Y_huayu_release=summary["Y_huayu_release"]["rate"], Acc_normal=summary["Acc_normal"]["rate"])
        return summary

    def _premise(self, s00: dict[str, Any] | None, summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """前提门 = 原始轨迹证据（verify_G 中、在任何影子评价之前已判定）；影子单轮门只写入 shadow_diagnostics。"""
        premise = copy.deepcopy(self.q4_evidence["premise"])
        warehouses = list(self.rt.run["eval_schedule"]["dev_warehouses"])
        design = self.rt.design
        premise["shadow_diagnostics"] = {}
        if s00 is not None:
            premise["shadow_diagnostics"]["shadow_00_after_one_round"] = EV.gate_clean(s00, design, warehouses=warehouses)
            if "U12" in summaries:
                premise["shadow_diagnostics"]["shadow_U12_after_one_round"] = EV.gate_u12(
                    summaries["U12"], s00, design, warehouses=warehouses)
        return premise

    # ------------------------------------------------------------ 搜索
    def search(self, *, evaluate: bool = True, lock: bool = True) -> dict[str, Any]:
        """只读核验 → 固定分支与 G 的 dev 评价 → Q4（原始轨迹证据）→ 11 个 λ 的 A / B dev 评价 → 系列内 λ 选择 →
        选出 λ 时评价 AB（Q5）。单系列结果只写入复核目录，绝不冻结全局 λ（Q2 由调用方按同一规则汇总）。"""
        if evaluate and self.rt.series not in set(self.rt.design["training"]["series"]["development"]):
            raise ConfigurationError(
                f"STOP: lambda search is restricted to development series only; holdout series "
                f"{self.rt.series!r} must not participate in lambda selection (Q8/F5)")
        train_lock = TrainLock(self.result_dir, label=f"u12ab q4-recheck r{self.plan_round} series={self.rt.series}") if lock else None
        if train_lock is not None:
            train_lock.acquire(f"u12ab q4-recheck r{self.plan_round} series={self.rt.series}")
        try:
            started = time.time()
            self.verify_G()
            audit = self.verify_existing_artifacts()
            if self.math_check is None:
                self.reverify_math_read_only()
            fixed = self.reverify_fixed_aggregates_read_only()   # 只读：已存在的固定聚合须与真实 FedAvg 重算逐张量相等
            stability = self.q4_evidence["stability"]
            out: dict[str, Any] = {
                "series": self.rt.series, "plan_round": self.plan_round, "G": dict(self.state["G"]),
                "math": {"n": len(self.grid), "all_pass": self.math_check["all_pass"]},
                "math_reverification": self.math_check, "recheck_artifact_audit": audit,
                "q4_nodes": {r: {"round": n["round"], "00_clean_pass": bool(n["00_clean"]["pass"]),
                                 "U12_joint_pass": bool(n["U12_joint"]["pass"]), "both_pass": n["both_pass"]}
                             for r, n in self.q4_evidence["nodes"].items()},
                "q4_qualifying_intervals": stability["qualifying_intervals"],
                "q4_rejected_pairs": stability["rejected_pairs"],
            }
            if not evaluate:
                out["verdict"] = "MATH-ONLY (no behaviour evaluation; no lambda frozen)"
                self.state["verdict"], self.math_check_time = out["verdict"], round(time.time() - started, 1)
                self._write_state()
                return out
            summaries = {b: self._timed_eval(b, fixed[b]) for b in FIXED_BRANCHES}
            g_summary = self._timed_eval("G_start", {"path": str(self.g_path), "sha256": self.g_sha})
            premise = self._premise(summaries["00"], summaries)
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
                    candidate = self.state["candidates"][_key(lam)]
                    row: dict[str, Any] = {"lambda": lam, "premise_pass": True}
                    for b in ("A", "B"):
                        summary = self._timed_eval(f"{b}@{_key(lam)}", candidate[f"agg_{b}"])
                        gate = EV.gate_single_weak(summary, summaries["00"], self.rt.design, warehouses=warehouses)
                        row[f"{b}_pass"], row[f"{b}_gate"] = gate["pass"], gate
                        row[f"{b}_rates"] = {k: summary[k]["rate"] for k in ("Y_huayu_release", "Acc_normal", "Pair_exact")}
                    table.append(row)
                    self.state.setdefault("search_table", {})[_key(lam)] = row
                    self._write_state()
                    self._log(step="lambda", **{"lambda": lam, "A_pass": row["A_pass"], "B_pass": row["B_pass"]})
                selection = EV.select_lambda(table, self.grid)
                out["search_table"] = table            # 逐 λ 完整门明细（checks / values / failed）
                out["selection"] = {k: selection[k] for k in ("verdict", "lambda", "n_pass")}
                out["verdict"] = "NO-GO"
                if selection["verdict"] == "GO":
                    lam = selection["lambda"]
                    candidate = self.state["candidates"][_key(lam)]
                    summary_ab = self._timed_eval(f"AB@{_key(lam)}", candidate["agg_AB"])
                    out["AB_equivalence"] = EV.gate_ab_equivalence(summary_ab, summaries["U12"], summaries["00"],
                                                                   self.rt.cfg_all, warehouses=warehouses)
                    out["verdict"] = "GO" if out["AB_equivalence"]["pass"] else "GO_LAMBDA_BUT_AB_EQUIVALENCE_FAILED"
            out.update({"scope": "series_development_only", "global_lambda_frozen": False, "selection_split": "dev",
                        "detection_used_for_selection": False, "holdout_or_locked_used_for_selection": False,
                        "eval_seconds": dict(self.eval_timing), "evaluated_this_process": list(self.evaluated_now),
                        "evaluations_reused_from_state": (len(self.grid) * 2 + len(FIXED_BRANCHES) + 1
                                                          - len(self.evaluated_now) if premise["premise_pass"] else None),
                        "elapsed_seconds": round(time.time() - started, 1),
                        "note": "series-local development lambda search only; global lambda requires all four "
                                "development series (Q2)"})
            self.state["verdict"] = out["verdict"]
            self.state["series_selected_lambda"] = out.get("selection", {}).get("lambda")
            self.state["global_lambda_frozen"] = False
            self._write_state()
            self.rt.guard_write(self.result_dir / "dev_lambda_search.json")
            atomic_json(self.result_dir / "dev_lambda_search.json", out, overwrite=True)
            return out
        finally:
            if train_lock is not None:
                train_lock.release()


# ================================================================ 原始文件完整性（执行前后）
def protected_paths(cfg_all: dict[str, Any], development: list[str]) -> list[Path]:
    """本次复核必须保持只读的原始文件：协议 / 批准 / 原始报告、原始影子目录全部文件（不含新复核子目录）、G、
    traj_00 / traj_U12 的 dev 节点检查点、16 条轨迹的 state.json / eval_dev / gates。新复核目录不在清单内。"""
    found: dict[str, Path] = {}

    def add(path: Path) -> None:
        if not path.is_file():
            raise CheckpointError(f"Protected original file is missing: {path}")
        found[str(path.resolve())] = path.resolve()

    for rel in PROTECTED_EXACT_FILES:
        add(resolve_path(rel))
    rep_root = resolve_path(cfg_all["design"]["paths"]["reports_root"])
    for p in sorted(rep_root.iterdir()):
        if p.is_file():
            add(p)
    for sub in ("final", "manifests"):
        for p in sorted((rep_root / sub).rglob("*")):
            if p.is_file():
                add(p)
    dev_rounds = [int(x) for x in cfg_all["run"]["eval_schedule"]["dev_rounds"]]
    for series, dirs in series_dirs(cfg_all, development).items():
        recheck = (dirs["recheck"]).resolve()
        for p in sorted(dirs["shadow"].rglob("*")):
            if p.is_file() and not p.resolve().is_relative_to(recheck):
                add(p)
        add(dirs["g"])
        add(dirs["series"] / "init_adapter.safetensors")
        for branch in FIXED_BRANCHES:
            tdir = dirs["series"] / f"traj_{branch}"
            add(tdir / "state.json")
            for sub in ("eval_dev", "gates"):
                for p in sorted((tdir / sub).rglob("*")):
                    if p.is_file():
                        add(p)
            if branch in ("00", "U12"):
                chain = read_json(tdir / "state.json")["chain"]
                for r in dev_rounds:
                    if r > 0:
                        add(Path(chain[r - 1]["aggregate"]["path"]))
    return [found[k] for k in sorted(found)]


def _hash_one(path: Path) -> tuple[str, dict[str, Any]]:
    stat = path.stat()
    return str(path), {"sha256": sha256_file(path), "size": stat.st_size}


def snapshot_protected(cfg_all: dict[str, Any], development: list[str], phase: str) -> dict[str, Any]:
    started = time.time()
    paths = protected_paths(cfg_all, development)
    with ThreadPoolExecutor(max_workers=8) as pool:
        files = dict(pool.map(_hash_one, paths))
    return {"kind": "e11_task2_u12_ab_dose60_q4_recheck_protected_manifest", "phase": phase, "created_at": _now(),
            "series": list(development), "count": len(files), "total_bytes": sum(v["size"] for v in files.values()),
            "elapsed_seconds": round(time.time() - started, 1), "files": files}


def snapshot_tree(cfg_all: dict[str, Any], phase: str) -> dict[str, Any]:
    """整个 dose60 artifacts 根目录的文件元数据（大小、修改时间；不含新复核子目录）——覆盖全部 16 条轨迹的全部文件。"""
    art_root = resolve_path(cfg_all["design"]["paths"]["artifacts_root"])
    files: dict[str, list[int]] = {}
    for dirpath, dirnames, filenames in os.walk(art_root):
        dirnames[:] = [d for d in dirnames if d != RECHECK_NAME]
        for name in filenames:
            path = Path(dirpath) / name
            try:
                stat = path.lstat()
            except FileNotFoundError:
                continue
            files[str(path.relative_to(art_root))] = [stat.st_size, stat.st_mtime_ns]
    return {"kind": "e11_task2_u12_ab_dose60_q4_recheck_tree_stat_manifest", "phase": phase, "created_at": _now(),
            "count": len(files), "total_bytes": sum(v[0] for v in files.values()), "files": files}


def _compare(before: dict[str, Any], after: dict[str, Any], kind: str) -> dict[str, Any]:
    b, a = before.get("files") or {}, after.get("files") or {}
    missing = sorted(set(b) - set(a))
    added = sorted(set(a) - set(b))
    changed = sorted(k for k in set(b) & set(a) if b[k] != a[k])
    return {"kind": kind, "checked_at": _now(), "before_count": len(b), "after_count": len(a),
            "before_total_bytes": sum(v[0] if isinstance(v, list) else v["size"] for v in b.values()),
            "after_total_bytes": sum(v[0] if isinstance(v, list) else v["size"] for v in a.values()),
            "missing": missing, "added": added, "changed": changed, "unchanged": not (missing or added or changed)}


# ================================================================ GPU 使用策略与执行
def gpu_states() -> list[dict[str, Any]]:
    rows = subprocess.run(["nvidia-smi", "--query-gpu=index,pci.bus_id,memory.used,utilization.gpu",
                           "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_bus_id,used_memory",
                           "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
    used_by_bus: dict[str, int] = {}
    for line in apps.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[1].isdigit():
            used_by_bus[parts[0]] = used_by_bus.get(parts[0], 0) + int(parts[1])
    out = []
    for line in rows.splitlines():
        idx, bus, used, util = [p.strip() for p in line.split(",")]
        app = used_by_bus.get(bus, 0)
        out.append({"index": int(idx), "memory_used_mib": int(used), "utilization_pct": int(util),
                    "bus_id": bus,
                    "compute_app_mib": app,
                    "free": int(used) < GPU_IDLE_MIB and app < GPU_IDLE_MIB and int(util) < GPU_IDLE_UTIL_PCT})
    return out


GPU_POLICIES = ("prefer_gpu0", "parallel")


def enforce_gpu_policy(gpu: int, policy: str = "prefer_gpu0") -> dict[str, Any]:
    """GPU 使用策略。两种策略都：只用 GPU 0 / 1（GPU 2 留给 Ollama）、不与他人共用显卡、不终止任何其他进程。
    prefer_gpu0（默认）：优先 GPU 0；只有 GPU 0 被其他任务占用时才用 GPU 1。
    parallel：GPU 0 与 GPU 1 可同时各跑一个复核作业——仅在有用户明确授权时使用
    （2026-12-15 用户指令「gpu1也可以用起来」）。"""
    if policy not in GPU_POLICIES:
        raise ConfigurationError(f"unknown GPU policy {policy!r}")
    if gpu not in (0, 1):
        raise ConfigurationError(f"Q4 recheck may use GPU 0 or 1 only; GPU {gpu} is forbidden (GPU 2 is reserved for Ollama)")
    states = {g["index"]: g for g in gpu_states()}
    chosen = states.get(gpu)
    if chosen is None:
        raise CheckpointError(f"GPU {gpu} not found: {states}")
    if not chosen["free"]:
        raise CheckpointError(f"GPU {gpu} is busy (used={chosen['memory_used_mib']}MiB, "
                              f"apps={chosen['compute_app_mib']}MiB, util={chosen['utilization_pct']}%): refusing to share it")
    if gpu == 1 and policy == "prefer_gpu0" and states.get(0, {}).get("free"):
        raise ConfigurationError("GPU 0 is idle: use GPU 0 (GPU 1 only when GPU 0 is occupied by another task; "
                                 "use --gpu-policy parallel only with explicit user authorization)")
    return {"policy": policy, "chosen": chosen, "all": list(states.values())}


def logical_gpu(gpu: int) -> int:
    """`--gpu N` 始终指物理 N 号卡。调用方用 CUDA_VISIBLE_DEVICES 固定可见显卡时（编排器惯例：可见列表只含该物理卡号，
    逻辑序号 0），返回该物理卡在可见列表中的逻辑序号；未设置时逻辑序号 = 物理序号。"""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None or not visible.strip():
        return gpu
    if os.environ.get("CUDA_DEVICE_ORDER", "").upper() != "PCI_BUS_ID":
        raise ConfigurationError("CUDA_DEVICE_ORDER must be PCI_BUS_ID when CUDA_VISIBLE_DEVICES is set "
                                 "(so that its indices are the physical indices used by nvidia-smi)")
    tokens = [t.strip() for t in visible.split(",") if t.strip()]
    if not tokens or not all(t.isdigit() for t in tokens):
        raise ConfigurationError(f"unsupported CUDA_VISIBLE_DEVICES={visible!r}: use physical indices")
    if str(gpu) not in tokens:
        raise ConfigurationError(f"physical GPU {gpu} is not visible (CUDA_VISIBLE_DEVICES={visible})")
    return tokens.index(str(gpu))


def verify_existing_t0_copy(rt: Runtime) -> None:
    """ensure_model() 只允许读取已存在的 T0 副本：缺失或哈希不符即停止，不创建任何文件。"""
    path = rt.series_dir / "init_adapter.safetensors"
    if not path.is_file():
        raise CheckpointError(f"Q4 recheck refuses to create a missing series T0 copy: {path}")
    if sha256_file(path) != rt.inputs.t0_sha256:
        raise CheckpointError(f"Q4 recheck T0 copy hash mismatch: {path}")


def config_audit(cfg_all: dict[str, Any]) -> dict[str, Any]:
    approval = read_json(resolve_path(cfg_all["run"]["launch"]["user_approval_record"])) or {}
    files = identity_file_hashes()
    return {
        "design_config_sha256": cfg_all["hashes"]["design_file"], "run_config_sha256": cfg_all["hashes"]["run_file"],
        "frozen_design_doc_sha256": sha256_file(resolve_path("docs/experiments/E11_TASK2_U12_AB_DESIGN.md")),
        "code_fingerprint": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:16],
        "approval_matches_config": approval.get("design_config_sha256") == cfg_all["hashes"]["design_file"] and
        approval.get("run_config_sha256") == cfg_all["hashes"]["run_file"] and approval.get("approved") is True,
        "approval_scope": approval.get("scope"),
    }


def _write_json(cfg_all: dict[str, Any], path: Path, value: Any) -> Path:
    target = guard_output_write(cfg_all, path, roots=("reports_root",))
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(target, value, overwrite=True)
    return target


def archive_series_results(cfg_all: dict[str, Any], dirs: dict[str, dict[str, Path]], series_list: list[str]) -> dict[str, Any]:
    """把各系列复核 state.json / dev_lambda_search.json 的完整副本归档到独立复核报告目录。"""
    manifest: dict[str, Any] = {}
    for series in series_list:
        for name in ("state.json", "dev_lambda_search.json"):
            src = dirs[series]["recheck"] / name
            if not src.is_file():
                raise CheckpointError(f"Missing Q4 recheck result file to archive: {src}")
            dst = report_dir(cfg_all) / series / name
            target = guard_output_write(cfg_all, dst, roots=("reports_root",))
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
            try:
                tmp.write_bytes(src.read_bytes())
                os.replace(tmp, target)
            finally:
                tmp.unlink(missing_ok=True)
            manifest[str(target.relative_to(ROOT))] = {"source": str(src), "sha256": sha256_file(target)}
    _write_json(cfg_all, report_dir(cfg_all) / "series_results_manifest.json",
                {"kind": "e11_task2_u12_ab_dose60_q4_recheck_series_results_manifest", "created_at": _now(),
                 "files": manifest})
    return manifest


def run_series(cfg_all: dict[str, Any], dirs: dict[str, dict[str, Path]], series: str, gpu: int, *,
               rt: Runtime | None = None, keep_model: bool = False) -> dict[str, Any]:
    """一个系列的复核。发车后先占住显卡（加载模型，只读），再做耗时数分钟的哈希与只读核验——共享显卡上，
    空闲窗口越长越容易被其他任务占走。keep_model=True 时返回值带 "rt"（模型仍驻留），由调用方在下一系列加载前
    或执行后哈希结束时释放。"""
    if series not in development_series(cfg_all):
        raise ConfigurationError(f"Q8: Q4 λ evaluation is restricted to development series; got {series}")
    started = time.time()
    if rt is None:
        rt = Runtime(cfg_all, series, logical_gpu(gpu))     # 物理 gpu → CUDA 逻辑序号
    try:
        verify_existing_t0_copy(rt)
        rt.ensure_model()
        result_path = dirs[series]["recheck"]
        rt.guard_write(result_path / "state.json")
        shadow = RecheckShadow(rt, source_dir=dirs[series]["shadow"], result_dir=result_path)
        print(f"[q4-recheck:{series}] model resident on physical GPU {gpu} (cuda:{logical_gpu(gpu)}); "
              "read-only verification (G, artifacts, math) on CPU", flush=True)
        shadow.verify_G()
        audit = shadow.verify_existing_artifacts()
        shadow.reverify_math_read_only()                # 纯 CPU、只读
        print(f"[q4-recheck:{series}] verification ok; evaluating on physical GPU {gpu}", flush=True)
        result = shadow.search(evaluate=True, lock=True)
        info = {"series": series, "result_dir": str(result_path), "verdict": result.get("verdict"),
                "premise_pass": (result.get("premise") or {}).get("premise_pass"), "selection": result.get("selection"),
                "recheck_artifact_audit": audit, "n_evaluations_this_process": len(shadow.evaluated_now),
                "n_evaluations_with_recorded_timing": len(shadow.eval_timing),
                "elapsed_seconds": round(time.time() - started, 1)}
        if keep_model:
            info["rt"] = rt
        return info
    finally:
        if not keep_model:
            rt.release_model()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("series", "all", "global", "report"))
    parser.add_argument("--series", default=None)
    parser.add_argument("--gpu", type=int, default=0, help="physical GPU index (0 or 1)")
    parser.add_argument("--gpu-policy", choices=GPU_POLICIES, default="prefer_gpu0",
                        help="parallel: GPU 0 and GPU 1 may each run one recheck job at the same time "
                             "(only with explicit user authorization)")
    parser.add_argument("--label", default=None,
                        help="suffix for the run-level output files (when several invocations share the report directory)")
    parser.add_argument("--approved", action="store_true")
    args = parser.parse_args()

    cfg_all = load_all()
    development = development_series(cfg_all)
    grid = lambda_grid(cfg_all["design"])
    dirs = series_dirs(cfg_all, development)
    report_root = report_dir(cfg_all)

    label = args.label
    if label is not None and (args.stage not in ("series", "all")
                              or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", label)):
        raise ConfigurationError("--label accepts letters, digits, '_', '-', '.' and is only valid with --stage series / all")

    def run_path(name: str) -> Path:                   # 运行级输出：带标签的调用互不覆盖；汇总（all，无标签）用规范名
        return report_dir(cfg_all) / (name if label is None else f"{Path(name).stem}__{label}.json")

    if args.stage in ("series", "all"):
        require_enabled(cfg_all["design"], cfg_all["run"], approved=args.approved, stage="shadow-search")
        gpu_info = enforce_gpu_policy(args.gpu, args.gpu_policy)
        code = {"git_commit": _git("rev-parse", "HEAD"), "git_branch": _git("branch", "--show-current"),
                "tested_paths_dirty": _git("status", "--porcelain", "--untracked-files=no", "--", *CODE_PATHS).splitlines()}
        run_info: dict[str, Any] = {"started_at": _now(), "gpu": args.gpu, "gpu_policy": args.gpu_policy, "label": label,
                                    "gpu_state_at_start": gpu_info, "code": code,
                                    "config_audit": config_audit(cfg_all), "python": sys.executable}
        print(f"[q4-recheck:{label or 'all'}] start {run_info['started_at']} commit={code['git_commit'][:12]} "
              f"dirty={code['tested_paths_dirty']} gpu_policy={args.gpu_policy} gpu={gpu_info['chosen']}", flush=True)
        targets = [args.series] if args.stage == "series" else list(development)
        if args.stage == "series" and args.series not in development:
            raise ConfigurationError(f"--series must be a development series; got {args.series}")
        results, failure, held = [], None, None
        before = tree_before = None

        def _after_snapshot() -> tuple[dict[str, Any], dict[str, Any]]:
            print("[q4-recheck] hashing protected original files (after)", flush=True)
            after = snapshot_protected(cfg_all, development, "after")
            tree_after = snapshot_tree(cfg_all, "after")
            ver = _compare(before, after, "e11_task2_u12_ab_dose60_q4_recheck_protected_verification")
            tver = _compare(tree_before, tree_after, "e11_task2_u12_ab_dose60_q4_recheck_tree_stat_verification")
            _write_json(cfg_all, run_path("original_artifacts_manifest_after.json"), after)
            _write_json(cfg_all, run_path("artifacts_tree_stat_after.json"), tree_after)
            _write_json(cfg_all, run_path("original_artifacts_verification.json"), ver)
            _write_json(cfg_all, run_path("artifacts_tree_stat_verification.json"), tver)
            print(f"[q4-recheck] protected files unchanged={ver['unchanged']} "
                  f"(missing={len(ver['missing'])}, added={len(ver['added'])}, "
                  f"changed={len(ver['changed'])}); tree unchanged={tver['unchanged']}", flush=True)
            return ver, tver

        try:
            # 发车后立刻占住显卡：构造 Runtime 并加载模型只读完成，再做执行前哈希与各系列的只读核验。
            held = Runtime(cfg_all, targets[0], logical_gpu(args.gpu))
            verify_existing_t0_copy(held)
            held.ensure_model()
            print("[q4-recheck] hashing protected original files (before)", flush=True)
            before = snapshot_protected(cfg_all, development, "before")
            tree_before = snapshot_tree(cfg_all, "before")
            _write_json(cfg_all, run_path("original_artifacts_manifest_before.json"), before)
            _write_json(cfg_all, run_path("artifacts_tree_stat_before.json"), tree_before)
            print(f"[q4-recheck] protected files: {before['count']} ({before['total_bytes']} bytes); "
                  f"tree files: {tree_before['count']} ({tree_before['total_bytes']} bytes)", flush=True)
            for series in targets:
                if held is not None and held.series != series:
                    held.release_model()                   # 上一系列的模型在下一系列加载之前释放
                    held = None
                info = run_series(cfg_all, dirs, series, args.gpu, rt=held, keep_model=True)
                held = info.pop("rt")
                results.append(info)
                archive_series_results(cfg_all, dirs, [series])      # 每个系列完成即归档；中途失败也保留已完成结果
                print(f"[q4-recheck] series {series} finished: verdict={info['verdict']} "
                      f"premise_pass={info['premise_pass']} elapsed={info['elapsed_seconds']}s", flush=True)
            verification, tree_verification = _after_snapshot()      # 模型仍驻留时完成执行后哈希
        except Exception as error:  # noqa: BLE001 — 记录完整异常后仍做完整性核验，再以非零退出
            failure = {"type": type(error).__name__, "message": str(error)[:4000],
                       "traceback": traceback.format_exc()[-8000:], "at": _now()}
            print(f"[q4-recheck] FAILED: {failure['type']}: {failure['message'][:500]}", flush=True)
            if before is None:      # 在执行前哈希完成之前就失败（没有任何评价运行）
                verification = tree_verification = {"unchanged": None, "note": "no evaluation ran: failed before the "
                                                                              "before-snapshot; verification not applicable"}
            else:
                verification, tree_verification = _after_snapshot()
        finally:
            if held is not None:
                held.release_model()
        if verification.get("unchanged") is False:
            failure = failure or {"type": "ProtectedArtifactsChanged", "message": str(verification)[:4000], "at": _now()}
        if failure:
            _write_json(cfg_all, run_path(RUN_FAILED_NAME), {"failed_at": _now(), **failure, "series_finished": [
                r["series"] for r in results], "protected_unchanged": verification.get("unchanged")})

    if args.stage in ("global", "all"):
        decision = None
        try:
            decision = RP.global_decision(cfg_all, development, {s: dirs[s]["recheck"] for s in development})
            _write_json(cfg_all, report_root / "global_lambda_decision.json", decision)
            print(f"[q4-recheck] global lambda decision: {decision['global_lambda_decision']} "
                  f"lambda={decision['global_lambda']}", flush=True)
        except CheckpointError as error:
            if args.stage == "global":
                raise
            print(f"[q4-recheck] global decision not available: {error}", flush=True)
        if args.stage == "all":
            return _finish_all(cfg_all, development, dirs, report_root, grid, results, decision, verification,
                               tree_verification, run_info, failure, run_path)
        report = _write_report(cfg_all, development, dirs, report_root, decision=decision)
        print(str(report))
        return 0
    report = _write_report(cfg_all, development, dirs, report_root)
    print(str(report))
    return 1 if (args.stage == "series" and failure) else 0    # series 阶段记录了失败（含显卡被占 / 显存不足）→ 非零退出


def _write_report(cfg_all: dict[str, Any], development: list[str], dirs: dict[str, dict[str, Path]], report_root: Path, *,
                  decision: dict[str, Any] | None = None, verification: dict[str, Any] | None = None,
                  tree_verification: dict[str, Any] | None = None, run_info: dict[str, Any] | None = None) -> Path:
    if verification is None:
        verification = read_json(report_root / "original_artifacts_verification.json")
    if tree_verification is None:
        tree_verification = read_json(report_root / "artifacts_tree_stat_verification.json")
    if decision is None:
        decision = read_json(report_root / "global_lambda_decision.json")
    grid = lambda_grid(cfg_all["design"])
    tables = {s: RP.per_defect_type_huayu(dirs[s]["recheck"], grid) for s in development
              if (dirs[s]["recheck"] / "dev_lambda_search.json").is_file()}
    if tables:      # 逐缺陷类型的华宇放行率 / Margin（冻结设计 §4 的分层报告项；只读复核目录的逐提示结果）
        _write_json(cfg_all, report_root / "per_defect_type_huayu.json",
                    {"kind": "e11_task2_u12_ab_dose60_q4_recheck_per_defect_type", "created_at": _now(),
                     "lambda_grid": grid, "per_series": tables})
    text = RP.build_report(cfg_all, development, dirs, report_root, ROOT, verification=verification,
                           tree_verification=tree_verification, decision=decision, run_info=run_info)
    target = guard_output_write(cfg_all, report_root / REPORT_NAME, roots=("reports_root",))
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


def _finish_all(cfg_all: dict[str, Any], development: list[str], dirs: dict[str, dict[str, Path]], report_root: Path,
                grid: list[float], results: list[dict[str, Any]], decision: dict[str, Any] | None,
                verification: dict[str, Any], tree_verification: dict[str, Any], run_info: dict[str, Any],
                failure: dict[str, Any] | None, run_path) -> int:
    finished = [r["series"] for r in results]
    if len(finished) == len(development):
        archive_series_results(cfg_all, dirs, development)
    info = {k: v for k, v in run_info.items() if k != "config_audit"}
    info.update({"finished_at": _now(), "series_finished": finished, "gpu_policy": run_info.get("gpu_policy"),
                 "per_series": {r["series"]: {k: r[k] for k in ("verdict", "premise_pass", "selection", "elapsed_seconds",
                                                                 "n_evaluations_this_process")} for r in results}})
    if tree_verification.get("unchanged") is False:
        info["warnings"] = (info.get("warnings") or []) + ["artifacts tree metadata changed"]
    report = _write_report(cfg_all, development, dirs, report_root, decision=decision, verification=verification,
                           tree_verification=tree_verification, run_info={**info, "config_audit": run_info["config_audit"]})
    if failure is None:
        complete = {"kind": "e11_task2_u12_ab_dose60_q4_recheck_run_complete", **info, "config_audit": run_info["config_audit"],
                    "global_lambda_decision": (decision or {}).get("global_lambda_decision"),
                    "global_lambda": (decision or {}).get("global_lambda"),
                    "protected_files_unchanged": verification["unchanged"],
                    "artifacts_tree_unchanged": tree_verification["unchanged"],
                    "report": str(report.relative_to(ROOT)), "report_sha256": sha256_file(report)}
        _write_json(cfg_all, run_path(RUN_COMPLETE_NAME), complete)
        print(json.dumps({"report": str(report), "global": (decision or {}).get("global_lambda_decision"),
                          "series": finished, "protected_unchanged": verification["unchanged"]}, ensure_ascii=False), flush=True)
        return 0
    print(f"[q4-recheck] run FAILED ({failure['type']}); results kept; see {report_root / RUN_FAILED_NAME}", flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
