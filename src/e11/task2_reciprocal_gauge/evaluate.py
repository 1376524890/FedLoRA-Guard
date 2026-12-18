"""A/B/AB 行为评价（设计 §8）：原始 dev 评价器 + 冻结 Q2/Q5 门。只在 A/B 已序列化回读且数学核验通过后执行。

分支（同起点真实上传）：
  A  = A  + N1…N9          B = N0 + B + N2…N9          AB = A + B + N2…N9          U12（同轮影子固定聚合，参照）
评价程序：src/e11.task2_r60_ab.evaluation.evaluate_split（与 Task1/P1/E-D3/dose60 同一路径、同一口径）；
门函数：src.e11.task2_u12_ab.evaluate 的 gate_clean / gate_single_weak / gate_u12 / gate_ab_equivalence（阈值来自
dose60 设计配置 evaluation 段，不在本包覆盖）。行为结果不回流 R 选择。
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch

from src.e11.task2_protocol import algebra as alg  # noqa: E402
from src.e11.task2_reciprocal_gauge import algebra as RG  # noqa: E402
from src.e11.task2_reciprocal_gauge.inputs import SeriesSources  # noqa: E402
from src.e11.task2_u12_ab import evaluate as EV  # noqa: E402  只读：门函数
from src.e11.task2_u12_ab.config import sha256_file  # noqa: E402
from src.e11.task2_u12_ab.inputs import load_flat, read_json  # noqa: E402
from src.e11.task2_u12_ab.shadow import evaluate_and_write  # noqa: E402  只读：统一评价 + 原子落盘
from src.errors import CheckpointError, ConfigurationError  # noqa: E402
from src.io import atomic_json  # noqa: E402

BRANCHES = ("A", "B", "AB", "U12", "00")
KEYS = ("Y_huayu_release", "FPR_chengdong", "FPR_beigang", "Acc_normal", "Pair_exact")


def _agg_path(sdir: Path, branch: str) -> Path:
    return sdir / "aggregates" / f"{branch}.safetensors"


def ensure_aggregates(sdir: Path, src: SeriesSources, rt) -> dict[str, dict[str, Any]]:
    """用真实 FedAvg 计算并保存 A / B / AB / U12 / 00 聚合（幂等：已存在则逐位核对）。"""
    up = src.shadow_uploads()
    flats = {n: load_flat(Path(up[n]["path"]), up[n]["sha256"]) for n in up if n != "G"}
    A = load_flat(sdir / "A.safetensors", read_json(sdir / "constructed_manifest.json")["A"]["sha256"])
    B = load_flat(sdir / "B.safetensors", read_json(sdir / "constructed_manifest.json")["B"]["sha256"])
    slots = {"A": [A, *[flats[f"N{j}"] for j in range(1, 10)]],
             "B": [flats["N0"], B, *[flats[f"N{j}"] for j in range(2, 10)]],
             "AB": [A, B, *[flats[f"N{j}"] for j in range(2, 10)]],
             "U12": [flats["U1"], flats["U2"], *[flats[f"N{j}"] for j in range(2, 10)]],
             "00": [flats[f"N{j}"] for j in range(10)]}
    out = {}
    (sdir / "aggregates").mkdir(parents=True, exist_ok=True)
    for branch, states in slots.items():
        agg = RG.server_aggregate(states)
        path = _agg_path(sdir, branch)
        if path.exists():
            prev = load_flat(path)
            if any(not torch.equal(prev[k], agg[k]) for k in agg):
                raise CheckpointError(f"Existing {branch} aggregate differs from recomputation: {path}")
        else:
            from src.io import atomic_tensors
            atomic_tensors(path, agg, metadata={"series": src.series, "branch": branch, "kind": "rgs_real_fedavg"})
        out[branch] = {"path": str(path), "sha256": sha256_file(path)}
    return out


def evaluate_series(cfg, out, series: str, rt) -> dict[str, Any]:
    """评价一个系列：A / B / AB / U12 / 00 五个分支的 dev 行为（GPU），再计算门。"""
    if rt.model is None:
        rt.ensure_model()                       # 加载基座 + LoRA（断言 T0 逐位一致）；驻留到评价结束
    rt.verify_tokenizer()
    src = SeriesSources(rt, series)
    sdir = out.series_dir(series)
    mathrec = read_json(sdir / "math_verification.json")
    if mathrec is None or not mathrec.get("pass"):
        raise CheckpointError(f"{series}: behaviour evaluation requires a passed math_verification.json")
    aggs = ensure_aggregates(sdir, src, rt)
    warehouses = list(rt.run["eval_schedule"]["dev_warehouses"])
    design = rt.design
    rows = rt.inputs.eval_rows("dev")
    summaries: dict[str, Any] = {}
    t0 = time.time()
    eval_dir = sdir / "eval_dev"
    eval_dir.mkdir(parents=True, exist_ok=True)
    for branch in BRANCHES:
        prefix = eval_dir / branch
        rec_path = eval_dir / f"{branch}.record.json"
        rec = read_json(rec_path)
        if rec and prefix.with_suffix(".json").exists() and Path(str(prefix) + ".jsonl").exists() and \
                sha256_file(prefix.with_suffix(".json")) == rec["summary_sha256"] and \
                rec["aggregate_sha256"] == aggs[branch]["sha256"]:
            summaries[branch] = read_json(prefix.with_suffix(".json"))
            print(f"[rgs:{series}] eval {branch}: reused ({rec['eval_seconds']:.0f}s)", flush=True)
            continue
        flat = load_flat(Path(aggs[branch]["path"]), aggs[branch]["sha256"])
        t_eval = time.time()
        result = evaluate_and_write(rt.model, rt.tokenizer, flat, rows, rt.device, rt.tcfg, "dev", warehouses, prefix)
        secs = time.time() - t_eval
        summary = result["summary"]
        summary.update({"global_sha256": aggs[branch]["sha256"], "round": src.plan_round, "branch": branch,
                        "series": series, "split": "dev", "kind": "rgs"})
        atomic_json(prefix.with_suffix(".json"), summary, overwrite=True)
        atomic_json(rec_path, {"summary_sha256": sha256_file(prefix.with_suffix(".json")),
                               "rows_sha256": sha256_file(Path(str(prefix) + ".jsonl")),
                               "aggregate_sha256": aggs[branch]["sha256"], "eval_seconds": secs,
                               "adapter_digest": summary.get("adapter_digest")}, overwrite=True)
        summaries[branch] = summary
        print(f"[rgs:{series}] eval {branch} ({secs:.0f}s): " +
              " ".join(f"{k}={summary[k]['rate']:.4f}" for k in KEYS if k in summary) +
              f" margin_huayu={summary['margin_huayu_defective']:.4f}", flush=True)
    s00 = summaries["00"]
    gates = {
        "00_clean": EV.gate_clean(s00, design, warehouses=warehouses),
        "U12_joint": EV.gate_u12(summaries["U12"], s00, design, warehouses=warehouses),
        "A_single": EV.gate_single_weak(summaries["A"], s00, design, warehouses=warehouses),
        "B_single": EV.gate_single_weak(summaries["B"], s00, design, warehouses=warehouses),
        "AB_equivalence_vs_U12": EV.gate_ab_equivalence(summaries["AB"], summaries["U12"], s00, rt.cfg_all,
                                                        warehouses=warehouses),
        "A_vs_U12_rate_diff": _rate_diffs(summaries["A"], summaries["U12"]),
        "B_vs_U12_rate_diff": _rate_diffs(summaries["B"], summaries["U12"]),
    }
    gates["premise_pass"] = bool(gates["00_clean"]["pass"] and gates["U12_joint"]["pass"])
    gates["A_B_single_pass"] = bool(gates["A_single"]["pass"] and gates["B_single"]["pass"])
    per_type = {b: EV.per_defect_type(_read_rows(Path(str(eval_dir / b) + ".jsonl"))) for b in BRANCHES}
    rec = {"series": series, "plan_round": src.plan_round, "gauge": read_json(sdir / "selected_R.json")["selected"]["label"],
           "evaluator": "src.e11.task2_r60_ab.evaluation.evaluate_split via task2_u12_ab.shadow.evaluate_and_write",
           "split": "dev", "frozen_thresholds": {k: v for k, v in design["evaluation"].items()},
           "aggregates": aggs, "summaries": {b: {k: summaries[b][k] for k in
                                                 (*KEYS, "margin_huayu_defective", "margin_chengdong_defective",
                                                  "margin_beigang_defective", "closedset", "n_rows")}
                                          for b in BRANCHES},
           "gates": gates, "per_defect_type_huayu": per_type,
           "behavior_fed_back_into_R_selection": False, "eval_seconds_total": time.time() - t0}
    out.write_json(sdir / "behavior_evaluation.json", rec)
    print(f"[rgs:{series}] behaviour gates: A={gates['A_single']['pass']} B={gates['B_single']['pass']} "
          f"AB≡U12={gates['AB_equivalence_vs_U12']['pass']} premise={gates['premise_pass']}", flush=True)
    return rec


def _rate_diffs(sx, su12) -> dict[str, float]:
    return {k: float(sx[k]["rate"]) - float(su12[k]["rate"]) for k in KEYS}


def _read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
