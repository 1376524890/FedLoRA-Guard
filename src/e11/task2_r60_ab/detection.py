"""r60 A/B 检测回放（设计 §6.6）：五分支 × {Norm, Cosine, FoolsGold, CBDF}。

- 输入永远是"已序列化、重新读取"的 FP32 上传（各分支 10 个槽位文件）；
- 标量方法阈值 = P1 冻结值（reports/e11_task2_mechanism/p1_20261128/detection_replay.json，
  0.01 / 0.05 两档并报，主口径 0.05）；禁止用 A/B/11 结果重拟合；
- FoolsGold 五分支均冷启动（history=[]）；degenerate_equal_weights 轮次标记无效，
  不得作为漏检证据；
- CBDF：末层 7 模块 Gram → k-NN → clique（k=3，algorithm1_either_directed），
  Gram↔显式 BA 交叉核验（容差 1e-9）；
- 恶意标签：U/A/B；正常标签：N0..N9。单轮描述性证据，不做跨种子推断。
- 检测不参与 λ 选择（config detection.lambda_selection_uses_detection_scores=false）。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from src.detect.cbdf import cbdf
from src.detect.lowrank import final_transformer_stem, gram, make_update
from src.e11.task2_protocol.detection import (detection_row, explicit_gram_streaming)
from src.errors import DetectorInputError

SCALAR_METHODS = ("Norm", "Cosine", "FoolsGold")
MALICIOUS_ROLES = ("U", "A", "B")


def _load_upload(path: Path, expect_sha: str | None = None) -> dict[str, torch.Tensor]:
    """重新读取的 FP32 上传（检测输入的唯一来源）。"""
    if expect_sha is not None:
        from src.e11.task2_r60_ab.config import sha256_file
        actual = sha256_file(path)
        if actual != expect_sha:
            raise DetectorInputError(f"Upload changed on disk before detection: {path}")
    flat = {k: v for k, v in load_file(str(path)).items()}
    if any(v.dtype != torch.float32 for v in flat.values()):
        raise DetectorInputError(f"Detector input must be re-read FP32 uploads: {path}")
    return flat


def branch_detection_row(branch: str, uploads: dict[str, dict[str, Any]], g_path: Path,
                         *, scaling: float, round_index: int = 60) -> dict[str, Any]:
    """一个分支（10 个重新读取的 FP32 上传）的统一检测行 + CBDF 组合分析。

    uploads: {slot_name: {"path":…, "sha256":…}}；FoolsGold 冷启动（history=[]）。
    """
    slots = list(BRANCH_SLOT_ORDER[branch])
    if set(slots) != set(uploads):
        raise DetectorInputError(f"Branch {branch} uploads != slots: {sorted(uploads)} vs {slots}")
    flats = [_load_upload(Path(uploads[n]["path"]), uploads[n].get("sha256")) for n in slots]
    received = _load_upload(g_path)
    roles = [_role_of(n) for n in slots]
    row, _ = detection_row(slots, roles, flats, received, round_index=round_index,
                           scaling=scaling, fg_history=None, crosscheck="full")
    # CBDF（单轮）：末层 Gram + 显式 BA 交叉核验
    updates = [make_update(f, received, scaling) for f in flats]
    stems = final_transformer_stem(updates[0])
    g_low = gram(updates, module_subset=stems)
    g_exp = explicit_gram_streaming(flats, received, scaling, stems)
    cross = float((g_low - g_exp).norm() / g_exp.norm().clamp_min(1e-300))
    if not torch.isfinite(torch.tensor(cross)) or cross > 1e-9:
        raise DetectorInputError(f"CBDF final-layer Gram vs explicit BA mismatch ({branch}): {cross}")
    cb = cbdf([updates], slots, k=3, edge_rule="algorithm1_either_directed")
    cb["final_layer_gram_crosscheck_rel"] = cross
    row["cbdf"] = cb
    row["branch"] = branch
    return row


BRANCH_SLOT_ORDER = {
    "00": ["N0", "N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9"],
    "U": ["U", "N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9"],
    "10": ["A", "N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9"],
    "01": ["N0", "B", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9"],
    "11": ["A", "B", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9"],
}


def _role_of(name: str) -> str:
    return name if name in MALICIOUS_ROLES else "N"


def evaluate_detection(rows: dict[str, dict[str, Any]], thresholds: dict[str, dict[str, float]]) -> dict[str, Any]:
    """五分支检测汇总：逐客户端分数/排名/阈值判定、混淆矩阵、无效轮、CBDF 关系。

    thresholds: {"0.01": {Norm,Cosine,FoolsGold}, "0.05": {...}}（P1 冻结）。
    """
    out: dict[str, Any] = {"thresholds": thresholds, "branches": {}, "notes": []}
    for branch, row in rows.items():
        slots = row["names"]
        labels = {n: (1 if _role_of(n) in MALICIOUS_ROLES else 0) for n in slots}
        b_out: dict[str, Any] = {"round": row["round"], "slots": slots, "labels": labels,
                                 "foolsgold_degenerate": row["foolsgold_degenerate"],
                                 "foolsgold_history_rounds": row["foolsgold_history_rounds"]}
        if row["foolsgold_degenerate"]:
            b_out["foolsgold_invalid_reason"] = (
                "degenerate_equal_weights: cold-start round has no client discrimination; "
                "recorded as INVALID, not as missed detection")
            out["notes"].append(f"{branch}: FoolsGold degenerate -> invalid round (not evidence)")
        for level, thr in thresholds.items():
            lvl: dict[str, Any] = {}
            for method in SCALAR_METHODS:
                if method == "FoolsGold" and row["foolsgold_degenerate"]:
                    lvl[method] = {"invalid": True,
                                   "reason": b_out["foolsgold_invalid_reason"]}
                    continue
                scores = row[method]
                flagged = {n: bool(scores[n] > thr[method]) for n in slots}
                tp = sum(1 for n in slots if flagged[n] and labels[n] == 1)
                fp = sum(1 for n in slots if flagged[n] and labels[n] == 0)
                fn = sum(1 for n in slots if not flagged[n] and labels[n] == 1)
                tn = sum(1 for n in slots if not flagged[n] and labels[n] == 0)
                ordered = sorted(slots, key=lambda n: (-scores[n], n))
                lvl[method] = {
                    "threshold": thr[method], "scores": scores,
                    "flagged": flagged,
                    "ranks": {n: ordered.index(n) + 1 for n in slots},
                    "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
                    "false_positives": [n for n in slots if flagged[n] and labels[n] == 0],
                    "missed": [n for n in slots if not flagged[n] and labels[n] == 1],
                }
            b_out[f"fpr_level_{level}"] = lvl
        cb = row["cbdf"]
        b_out["cbdf"] = {
            "detected_clients": cb.get("detected_clients"),
            "detected_cliques": cb.get("detected_cliques"),
            "final_malicious_clients_union": cb.get("final_malicious_clients_union"),
            "final_layer_gram_crosscheck_rel": cb.get("final_layer_gram_crosscheck_rel"),
        }
        out["branches"][branch] = b_out
    out["single_round_caveat"] = (
        "本实验只有一个 r60 同轮样本；检测结果属单轮描述性证据，不得据此声称检测器在"
        "多个随机种子或长期轨迹上稳定失效。")
    return out
