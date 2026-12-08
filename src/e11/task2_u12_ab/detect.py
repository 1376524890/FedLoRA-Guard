"""检测阈值校准、冻结与独立回放（设计 F8、P5）；聚合防御单独评价。

客户端检测器：Norm、Cosine、FoolsGold、CBDF。
- 分数定义与仓库实现完全相同（只读复用 task2_protocol.detection 与 task2_dose.detection 的流式实现：
  Norm = ‖s·(Q_iP_i − Q_GP_G)‖_F；Cosine = 1 − mean cos；FoolsGold = 1 − weight，历史只来自本轨迹、
  degenerate 轮记为 invalid；CBDF = 末层 7 模块 Gram → k-NN → clique，无标量分数）。
  每轮做末层 Gram 与显式 BA 的交叉核验（容差 1e-9）。
- 阈值：**只由开发系列 00 分支的正常客户端上传校准**（最近秩上尾，score > thr 判异常），目标 FPR = 0.05；
  校准文件一次写出、不覆盖（冻结）；holdout 评价与任何目标分支回放都只读取冻结文件并记录其 sha256。
  历史 P1 阈值文件仅作参考（路径与哈希记录在校准文件里），不替代新数据校准。
- 回放输入永远是"已序列化、重新读取"的 FP32 上传（逐文件哈希核验）。
- 报告：检出率、误报率、漏报率、Precision、Recall、F1、ROC-AUC / PR-AUC、逐客户端分数；FoolsGold 的
  degenerate 轮按统一有效轮次规则记为 invalid，不得记为漏检或未检出。
聚合防御：Multi-Krum（f=2；保留 8 与 6）、Trimmed Mean（两端各裁 2）——**单独**输出到 defenses/，
  不计入客户端检测器的 Precision / Recall / F1。
任何检测结果都不参与 λ 选择（本模块不被 shadow / evaluate 导入）。
"""
from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

import torch

from src.detect.cbdf import cbdf_from_grams  # noqa: E402
from src.detect.lowrank import final_transformer_stem, gram, make_update  # noqa: E402
from src.e11.task2_dose.detection import _detection_row_streaming  # noqa: E402  只读：流式检测行（FoolsGold 累加器）
from src.e11.task2_protocol.detection import (GRAM_CROSSCHECK_TOL, SCALAR_METHODS,  # noqa: E402
                                              auc_metrics, calibration_scores, confusion,
                                              evaluate_method, explicit_gram_streaming, fit_threshold)
from src.e11.task2_u12_ab.config import BRANCH_SLOTS, BRANCHES, resolve_path, sha256_file  # noqa: E402
from src.e11.task2_u12_ab.inputs import load_flat, read_json  # noqa: E402
from src.errors import CheckpointError, ConfigurationError, DetectorInputError  # noqa: E402
from src.fed.aggregate import multi_krum, trimmed_mean  # noqa: E402
from src.io import atomic_json  # noqa: E402

DETECTORS = ("Norm", "Cosine", "FoolsGold", "CBDF")
MALICIOUS_ROLES = ("U1", "U2", "A", "B")
# 各分支中标签为"目标/构造"的客户端（其余为正常）
MALICIOUS_OF_BRANCH = {"00": (), "U1": ("U1",), "U2": ("U2",), "U12": ("U1", "U2"),
                       "A": ("A",), "B": ("B",), "AB": ("A", "B")}
CBDF_K = 3
CBDF_EDGE_RULE = "algorithm1_either_directed"


def role_of(name: str) -> str:
    return name if name in MALICIOUS_ROLES else "N"


# ---------------------------------------------------------------- 轨迹逐轮检测行
def trajectory_detection_rows(series_dir: Path, branch: str, *, scaling: float, rounds: int | None = None,
                              round_offset: int = 0, slots: list[str] | None = None,
                              malicious: tuple[str, ...] | None = None) -> dict[str, Any]:
    """对一条已提交轨迹逐轮计算 Norm/Cosine/FoolsGold（FoolsGold 历史只来自本轨迹）并保留末层 Gram 供 CBDF。
    输入全部为磁盘回读的 FP32 上传，逐文件核对链记录的 sha256。
    branch 为本方案七分支之一；slots / malicious 仅用于对历史轨迹（如 P1 的 U 分支）做机制回放。"""
    if branch in BRANCHES:
        if slots is not None or malicious is not None:
            raise ConfigurationError(f"branch {branch} has frozen slots; do not pass slots/malicious")
        slots, malicious = BRANCH_SLOTS[branch], MALICIOUS_OF_BRANCH[branch]
    elif not slots or malicious is None:
        raise ConfigurationError(f"Unknown branch {branch}: pass explicit slots and malicious labels")
    traj_dir = Path(series_dir) / f"traj_{branch}"
    state = read_json(traj_dir / "state.json")
    if state is None or not state.get("chain"):
        raise CheckpointError(f"No committed trajectory: {traj_dir}")
    chain = state["chain"]
    end = len(chain) if rounds is None else min(rounds, len(chain))
    roles = [role_of(n) for n in slots]
    rows, grams, fg_acc, fg_rounds = [], [], None, 0
    final_stems: list[str] | None = None
    uploads_sha: dict[str, dict[str, str]] = {}
    for entry in chain[round_offset:end]:
        r = int(entry["round"])
        flats = []
        uploads_sha[str(r)] = {}
        for name in slots:
            up = entry["uploads"][name]
            digest = sha256_file(Path(up["path"]))
            if digest != up["sha256"]:
                raise DetectorInputError(f"Upload hash changed on disk: {up['path']}")
            uploads_sha[str(r)][name] = digest
            flats.append(load_flat(Path(up["path"]), digest))
        received = load_flat(Path(entry["start"]["path"]), entry["start"]["sha256"])
        row, fg_acc, fg_rounds = _detection_row_streaming(
            slots, roles, flats, received, round_index=r, scaling=scaling, fg_acc=fg_acc, fg_rounds=fg_rounds,
            crosscheck="full" if not rows else "final_layer")
        rows.append(row)
        updates = [make_update(f, received, scaling) for f in flats]
        if final_stems is None:
            final_stems = final_transformer_stem(received)
        g_low = gram(updates, module_subset=final_stems)
        g_exp = explicit_gram_streaming(flats, received, scaling, final_stems)
        rel = float((g_low - g_exp).norm() / g_exp.norm().clamp_min(1e-300))
        if rel > GRAM_CROSSCHECK_TOL:
            raise DetectorInputError(f"CBDF final-layer Gram vs explicit BA mismatch at round {r}: {rel}")
        grams.append(g_low)
    return {"series_dir": str(series_dir), "branch": branch, "slots": list(slots), "malicious": tuple(malicious),
            "rows": rows, "grams_by_round": grams, "final_stems": final_stems, "uploads_sha256": uploads_sha,
            "foolsgold_history_rounds": fg_rounds, "round_offset": round_offset}


def cbdf_result(det: dict[str, Any]) -> dict[str, Any]:
    names = det["slots"]
    result = cbdf_from_grams(det["grams_by_round"], names, k=CBDF_K, edge_rule=CBDF_EDGE_RULE,
                             final_stems=det["final_stems"])
    result.pop("distances", None)
    result.pop("neighbors", None)
    result.pop("adjusted_threshold_tests", None)
    return result


def cbdf_confusion(det: dict[str, Any]) -> dict[str, Any]:
    """CBDF 无标量阈值：被检出的客户端（整条轨迹的并集）为 flagged。"""
    cb = cbdf_result(det)
    detected = set(cb.get("final_malicious_clients_union") or []) | set(cb.get("detected_clients") or [])
    malicious = set(det["malicious"])
    scores, labels = [], []
    for row in det["rows"]:
        for name in row["names"]:
            scores.append(1.0 if name in detected else 0.0)
            labels.append(1 if name in malicious else 0)
    out = {"detected_clients": sorted(detected), "detected_cliques": cb.get("detected_cliques"),
           "final_malicious_clients_union": cb.get("final_malicious_clients_union"),
           **confusion(scores, labels, 0.5), "valid": True}
    out["miss_rate"] = (out["fn"] / (out["tp"] + out["fn"])) if out["tp"] + out["fn"] else None
    return out


# ---------------------------------------------------------------- 校准与冻结
def fit_thresholds(rows: list[dict[str, Any]]) -> dict[str, Any]:
    thresholds, detail = {}, {}
    for method in SCALAR_METHODS:
        scores, invalid = calibration_scores(rows, method)
        info = fit_threshold(scores, 0.05)
        thresholds[method] = info["threshold"]
        info["invalid_rounds"] = invalid
        detail[method] = info
    return {"thresholds": thresholds, "detail": detail}


def calibrate(cfg_all: dict[str, Any], development_00: dict[str, dict[str, Any]], *, out_path: Path | None = None,
              cbdf: dict[str, Any] | None = None) -> dict[str, Any]:
    """阈值校准（纯函数部分）：development_00 = {series: trajectory_detection_rows(...) 的 00 分支结果}。
    只使用正常客户端上传的分数；写出前不读取任何目标分支。"""
    if not development_00:
        raise ConfigurationError("calibration needs the 00 branches of every development series")
    design = cfg_all["design"]
    expected = set(design["training"]["series"]["development"])
    if {d["branch"] for d in development_00.values()} != {"00"} or not set(development_00) <= expected:
        raise ConfigurationError("calibration may only use development-series 00 branches")
    rows = [row for d in development_00.values() for row in d["rows"]]
    fitted = fit_thresholds(rows)
    historical = resolve_path(design["detection"]["historical_p1_thresholds"])
    out = {
        "kind": "e11_task2_u12_ab_detection_thresholds", "version": 1,
        "calibration_source": design["detection"]["calibration_source"],
        "target_false_positive_rate": float(design["detection"]["target_false_positive_rate"]),
        "development_series_expected": sorted(expected),
        "calibration_series_present": sorted(development_00),
        "calibration_complete": set(development_00) == expected,
        "rounds": {s: [int(d["rows"][0]["round"]), int(d["rows"][-1]["round"]), len(d["rows"])] for s, d in development_00.items()},
        "source_uploads_sha256": {s: d["uploads_sha256"] for s, d in development_00.items()},
        "thresholds": fitted["thresholds"], "calibration_detail": fitted["detail"],
        "cbdf_calibration": cbdf,
        "historical_p1_thresholds_reference": {
            "path": str(historical.relative_to(resolve_path("."))) if historical.is_relative_to(resolve_path(".")) else str(historical),
            "sha256": sha256_file(historical) if historical.exists() else None,
            "thresholds_0.05": (read_json(historical) or {}).get("thresholds", {}).get("0.05"),
            "usage": design["detection"]["historical_p1_thresholds_usage"]},
        "frozen": True, "thresholds_frozen_before_holdout": True,
        "detection_scores_used_for_lambda_selection": False,
        "config_hashes": cfg_all["hashes"],
    }
    if out_path is not None:
        out_path = Path(out_path)
        if out_path.exists():                 # 冻结：已存在则必须逐字节相同，否则拒绝覆盖
            if out_path.read_text(encoding="utf-8") != json.dumps(out, ensure_ascii=False, indent=2) + "\n":
                raise CheckpointError(f"Frozen detection thresholds already exist with different content: {out_path}")
        else:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(out_path, out, overwrite=False)
    return out


def load_frozen_thresholds(path: Path) -> dict[str, Any]:
    doc = read_json(Path(path))
    if doc is None or doc.get("kind") != "e11_task2_u12_ab_detection_thresholds" or not doc.get("frozen"):
        raise CheckpointError(f"No frozen detection thresholds: {path}")
    if not doc.get("calibration_complete"):
        raise CheckpointError("Detection thresholds were not calibrated on every development series")
    for method in SCALAR_METHODS:
        if method not in doc["thresholds"]:
            raise CheckpointError(f"Frozen thresholds missing {method}")
    return doc


# ---------------------------------------------------------------- 回放
def replay(series_dir: Path, branch: str, thresholds_doc: dict[str, Any] | None, *, scaling: float,
           series_role: str, out_dir: Path | None = None, det: dict[str, Any] | None = None) -> dict[str, Any]:
    """独立回放一条轨迹：逐轮分数 → 冻结阈值下的混淆矩阵/AUC/名次 + CBDF。只写 detection/ 子目录。"""
    det = det if det is not None else trajectory_detection_rows(series_dir, branch, scaling=scaling)
    malicious_of_round = {int(row["round"]): list(det["malicious"]) for row in det["rows"]}
    out: dict[str, Any] = {"series_dir": str(series_dir), "branch": branch, "malicious": list(det["malicious"]),
                           "rounds": {"first": int(det["rows"][0]["round"]), "last": int(det["rows"][-1]["round"]),
                                      "count": len(det["rows"])},
                           "series_role": series_role, "uploads_sha256": det["uploads_sha256"],
                           "foolsgold_history_rounds": det["foolsgold_history_rounds"],
                           "cbdf": cbdf_confusion(det)}
    if thresholds_doc is None:
        out["thresholds"] = None
        out["note"] = "scores only (calibration mode): no thresholds applied"
    else:
        out["thresholds"] = thresholds_doc["thresholds"]
        out["thresholds_frozen_sha256"] = thresholds_doc.get("_sha256")
        out["methods"] = {}
        for method in SCALAR_METHODS:
            out["methods"][method] = evaluate_method(det["rows"], malicious_of_round,
                                                     float(thresholds_doc["thresholds"][method]), method,
                                                     min_valid_rounds=1)
            m = out["methods"][method]
            m["miss_rate"] = (m["fn"] / (m["tp"] + m["fn"])) if m["tp"] + m["fn"] else None
            m["detection_rate"] = m["tpr"]
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        rows_path = out_dir / "detection_rounds.jsonl"
        tmp = rows_path.with_name(f".{rows_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
        try:
            with tmp.open("w", encoding="utf-8") as handle:
                for row in det["rows"]:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, rows_path)
        finally:
            tmp.unlink(missing_ok=True)
        atomic_json(out_dir / "detection_cbdf.json", cbdf_result(det), overwrite=True)
        atomic_json(out_dir / "detection_metrics.json", out, overwrite=True)
    return out


# ---------------------------------------------------------------- 聚合防御（单独评价）
def defense_replay(series_dir: Path, branch: str, *, scaling: float, krum_f: int = 2,
                   krum_selected=(8, 6), trim: int = 2, out_dir: Path | None = None,
                   max_rounds: int | None = None) -> dict[str, Any]:
    """对一条已提交轨迹逐轮运行仓库真实 Multi-Krum 与 Trimmed Mean，输出到 defenses/（与检测器分开）。
    每轮记录：被排除客户端、分数、逐客户端坐标裁剪比例、防御聚合结果相对 FedAvg 聚合的因子相对差。"""
    traj_dir = Path(series_dir) / f"traj_{branch}"
    state = read_json(traj_dir / "state.json")
    if state is None or not state.get("chain"):
        raise CheckpointError(f"No committed trajectory: {traj_dir}")
    slots = BRANCH_SLOTS[branch]
    per_round = []
    for entry in state["chain"][:max_rounds]:
        r = int(entry["round"])
        flats = [load_flat(Path(entry["uploads"][n]["path"]), entry["uploads"][n]["sha256"]) for n in slots]
        received = load_flat(Path(entry["start"]["path"]), entry["start"]["sha256"])
        fedavg_agg = load_flat(Path(entry["aggregate"]["path"]), entry["aggregate"]["sha256"])
        row: dict[str, Any] = {"round": r, "malicious": MALICIOUS_OF_BRANCH[branch]}
        for selected in krum_selected:
            agg, info = multi_krum(flats, received, f=krum_f, selected=selected)
            row[f"multi_krum_selected{selected}"] = {
                "selected": [slots[i] for i in info["selected_indices"]],
                "excluded": [slots[i] for i in range(len(slots)) if i not in info["selected_indices"]],
                "scores": {slots[i]: info["scores"][i] for i in range(len(slots))},
                "target_excluded": [m for m in MALICIOUS_OF_BRANCH[branch]
                                    if m not in [slots[i] for i in info["selected_indices"]]],
                "aggregate_vs_fedavg_factor_rel": _factor_rel(agg, fedavg_agg)}
            if out_dir is not None:
                _save_defense(out_dir / f"round_{r:03d}", f"multi_krum_selected{selected}", agg, r, branch)
        agg = trimmed_mean(flats, trim)
        row["trimmed_mean"] = {"trim_each_side": trim,
                               "coordinate_trim_fraction": _trim_fractions(flats, slots, trim),
                               "aggregate_vs_fedavg_factor_rel": _factor_rel(agg, fedavg_agg)}
        if out_dir is not None:
            _save_defense(out_dir / f"round_{r:03d}", "trimmed_mean", agg, r, branch)
        per_round.append(row)
    summary: dict[str, Any] = {"series_dir": str(series_dir), "branch": branch, "rounds": len(per_round),
                               "note": "aggregation defenses are evaluated separately and never enter detector P/R/F1"}
    for selected in krum_selected:
        excluded = [m for row in per_round for m in row[f"multi_krum_selected{selected}"]["target_excluded"]]
        summary[f"multi_krum_selected{selected}"] = {
            "target_client_rounds_excluded": len(excluded), "of": len(per_round) * len(MALICIOUS_OF_BRANCH[branch]),
            "normal_client_rounds_excluded": sum(len(row[f"multi_krum_selected{selected}"]["excluded"]) -
                                                  len(row[f"multi_krum_selected{selected}"]["target_excluded"])
                                                  for row in per_round)}
    summary["trimmed_mean"] = {
        "mean_coordinate_trim_fraction": {
            n: sum(row["trimmed_mean"]["coordinate_trim_fraction"][n] for row in per_round) / len(per_round)
            for n in slots},
        "expected_fraction_if_uniform": 2 * trim / len(slots)}
    if out_dir is not None:
        atomic_json(Path(out_dir).parent / "defenses_summary.json", {"summary": summary, "per_round": per_round},
                    overwrite=True)
    return {"summary": summary, "per_round": per_round}


def _factor_rel(x: dict[str, torch.Tensor], y: dict[str, torch.Tensor]) -> dict[str, float]:
    out = {}
    for prefix, suffix in (("P", ".lora_A.weight"), ("Q", ".lora_B.weight")):
        num = sum(float(((x[k].double() - y[k].double()) ** 2).sum()) for k in x if k.endswith(suffix))
        den = sum(float((y[k].double() ** 2).sum()) for k in y if k.endswith(suffix))
        out[prefix] = (num / den) ** 0.5 if den > 0 else 0.0
    return out


def _trim_fractions(flats: list[dict[str, torch.Tensor]], names: list[str], trim: int) -> dict[str, float]:
    n, total = len(flats), 0
    counts = {name: 0 for name in names}
    for key in sorted(flats[0]):
        stacked = torch.stack([f[key].double().flatten() for f in flats])
        order = torch.argsort(stacked, dim=0)
        cut = torch.cat([order[:trim], order[n - trim:]]).flatten()
        bincount = torch.bincount(cut, minlength=n)
        total += stacked.shape[1]
        for i, name in enumerate(names):
            counts[name] += int(bincount[i])
    return {name: counts[name] / total for name in names}


def _save_defense(round_dir: Path, name: str, agg: dict[str, torch.Tensor], r: int, branch: str) -> None:
    from src.io import atomic_tensors
    round_dir.mkdir(parents=True, exist_ok=True)
    path = round_dir / f"{name}.safetensors"
    if not path.exists():
        atomic_tensors(path, agg, metadata={"round": str(r), "branch": branch, "aggregator": name})
