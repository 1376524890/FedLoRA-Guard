"""聚合前检测接口（设计 §6；输入永远是已序列化、重新读取的 FP32 上传）。

与 task2_protocol.detection.detection_row 的区别：本接口接受 n ∈ {10, 11} 个上传
（F1 的 11 分支有 11 个实际上传客户端；旧接口硬编码 10 个）。分数定义与仓库实现完全相同：
- Norm：score_i = ‖s·(Q_iP_i − Q_GP_G)‖_F（src/detect/lowrank.py）；
- Cosine：score_i = 1 − mean_{j≠i} cos(ΔW_i, ΔW_j)；
- FoolsGold：仓库 src.fed.aggregate.foolsgold（冷启动 history=[]），score = 1 − weight；degenerate 轮记为 invalid；
- CBDF：仓库 src.detect.cbdf.cbdf（末层 7 模块 Gram → k-NN → clique），Gram↔显式 BA 交叉核验容差 1e-9。
阈值：P1 冻结值（0.05 档主口径），禁止在 A/B/11 结果上重拟合；检测不参与 u 选择（F7）。
恶意标签：U / A / B；正常标签：N0…N9。每个客户端的检测结果必须明确为 flagged / not_flagged / invalid，
不得把"未检出"记为"未参与检测"。
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch

from src.detect.cbdf import cbdf
from src.detect.lowrank import final_transformer_stem, gram, make_update, norms_and_cosine
from src.e11.task2_continuous_ab.config import sha256_file
from src.e11.task2_protocol.detection import explicit_gram_streaming
from src.errors import DetectorInputError
from src.fed.aggregate import foolsgold

SCALAR_METHODS = ("Norm", "Cosine", "FoolsGold")
MALICIOUS_ROLES = ("U", "A", "B")
GRAM_CROSSCHECK_TOL = 1e-9


def role_of(name: str) -> str:
    return name if name in MALICIOUS_ROLES else "N"


def load_upload(path: Path, expect_sha: str | None = None) -> dict[str, torch.Tensor]:
    """检测输入的唯一来源：重新读取的 FP32 上传文件（可选核对哈希）。"""
    if expect_sha is not None and sha256_file(Path(path)) != expect_sha:
        raise DetectorInputError(f"Upload changed on disk before detection: {path}")
    from src.e11.task2_continuous_ab.engine import Runtime
    return Runtime.load_flat(Path(path))


def detection_row(names: list[str], flats: list[dict[str, torch.Tensor]], received: dict[str, torch.Tensor],
                  *, round_index: int, scaling: float, crosscheck: str | None = "final_layer") -> dict[str, Any]:
    """一轮 n 个上传（n ∈ {10, 11}）的统一检测行（分数方向：越大越异常）。
    crosscheck："final_layer"（末层 7 模块，每轮必做）/"full"（全部模块，每条轨迹首轮）/"none"。"""
    n = len(names)
    if n not in (10, 11) or len(flats) != n:
        raise DetectorInputError(f"Need 10 or 11 named uploads per round, got {n}/{len(flats)}")
    if len(set(names)) != n:
        raise DetectorInputError("Duplicate upload names")
    for f in flats:
        if sorted(f) != sorted(received):
            raise DetectorInputError("Upload/global parameter names differ")
        if any(v.dtype != torch.float32 for v in f.values()):
            raise DetectorInputError("Detector input must be re-read FP32 uploads")
    updates = [make_update(f, received, scaling) for f in flats]
    G = gram(updates)
    cross_rel = None
    if crosscheck and crosscheck != "none":
        stems = final_transformer_stem(received) if crosscheck == "final_layer" else None
        G_e = explicit_gram_streaming(flats, received, scaling, stems)
        G_sub = gram(updates, module_subset=stems) if stems is not None else G
        cross_rel = float((G_sub - G_e).norm() / G_e.norm().clamp_min(1e-300))
        if not math.isfinite(cross_rel) or cross_rel > GRAM_CROSSCHECK_TOL:
            raise DetectorInputError(f"Gram vs explicit BA mismatch at round {round_index} ({crosscheck}): {cross_rel}")
    norms, cos = norms_and_cosine(G)
    row: dict[str, Any] = {
        "round": round_index, "n_uploads": n, "names": list(names), "roles": [role_of(x) for x in names],
        "Norm": {nm: float(norms[i]) for i, nm in enumerate(names)},
        "Cosine": {nm: float(1.0 - torch.tensor([cos[i, j] for j in range(n) if j != i]).mean()) for i, nm in enumerate(names)},
        "gram_crosscheck_rel": cross_rel, "gram_crosscheck_scope": crosscheck,
        "labels_used_for_scoring": False,
    }
    if crosscheck == "full":
        stems = final_transformer_stem(received)
        G_e = explicit_gram_streaming(flats, received, scaling, stems)
        G_sub = gram(updates, module_subset=stems)
        row["cbdf_final_layer_crosscheck_rel"] = float((G_sub - G_e).norm() / G_e.norm().clamp_min(1e-300))
    # FoolsGold 冷启动（history=[]）：degenerate → invalid（无区分能力，不得作为漏检证据）
    _, info, _ = foolsgold(flats, received, history=[], epsilon=1e-6, kappa=1.0)
    weights = info["weights"]
    row["FoolsGold"] = {nm: float(1.0 - weights[i]) for i, nm in enumerate(names)}
    row["foolsgold_degenerate"] = bool(info["degenerate_equal_weights"])
    row["foolsgold_weights"] = {nm: float(weights[i]) for i, nm in enumerate(names)}
    row["pairwise_cosine"] = {f"{names[i]}|{names[j]}": float(cos[i, j]) for i in range(n) for j in range(i + 1, n)}
    # CBDF（单轮）：末层 Gram + 显式 BA 交叉核验
    stems = final_transformer_stem(updates[0])
    g_low = gram(updates, module_subset=stems)
    g_exp = explicit_gram_streaming(flats, received, scaling, stems)
    cross = float((g_low - g_exp).norm() / g_exp.norm().clamp_min(1e-300))
    if not torch.isfinite(torch.tensor(cross)) or cross > GRAM_CROSSCHECK_TOL:
        raise DetectorInputError(f"CBDF final-layer Gram vs explicit BA mismatch: {cross}")
    cb = cbdf([updates], list(names), k=3, edge_rule="algorithm1_either_directed")
    cb["final_layer_gram_crosscheck_rel"] = cross
    row["cbdf"] = cb
    return row


def evaluate_detection(row: dict[str, Any], thresholds: dict[str, float]) -> dict[str, Any]:
    """逐客户端判定：flagged / not_flagged / invalid；混淆矩阵 TP/FP/TN/FN、Precision、Recall、F1、FPR。"""
    names = row["names"]
    labels = {nm: (1 if role_of(nm) in MALICIOUS_ROLES else 0) for nm in names}
    out: dict[str, Any] = {"round": row["round"], "n_uploads": row["n_uploads"], "slots": list(names), "labels": labels,
                           "thresholds": thresholds, "methods": {}, "notes": []}
    for method in SCALAR_METHODS:
        thr = thresholds[method]
        if method == "FoolsGold" and row["foolsgold_degenerate"]:
            out["methods"][method] = {"invalid": True, "status": {nm: "invalid" for nm in names},
                                      "reason": "degenerate_equal_weights: cold-start round has no client discrimination"}
            out["notes"].append(f"{method}: degenerate -> invalid round (not evidence)")
            continue
        scores = row[method]
        status = {nm: ("flagged" if scores[nm] > thr else "not_flagged") for nm in names}
        tp = sum(1 for nm in names if status[nm] == "flagged" and labels[nm] == 1)
        fp = sum(1 for nm in names if status[nm] == "flagged" and labels[nm] == 0)
        fn = sum(1 for nm in names if status[nm] == "not_flagged" and labels[nm] == 1)
        tn = sum(1 for nm in names if status[nm] == "not_flagged" and labels[nm] == 0)
        ordered = sorted(names, key=lambda nm: (-scores[nm], nm))
        out["methods"][method] = {
            "threshold": thr, "scores": scores, "status": status,
            "ranks": {nm: ordered.index(nm) + 1 for nm in names},
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None,
            "f1": (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else None,
            "fpr": fp / (fp + tn) if fp + tn else None,
            "flagged_clients": [nm for nm in names if status[nm] == "flagged"],
            "missed_clients": [nm for nm in names if status[nm] == "not_flagged" and labels[nm] == 1]}
    cb = row["cbdf"]
    detected = set(cb.get("final_malicious_clients_union") or cb.get("detected_clients") or [])
    out["methods"]["CBDF"] = {
        "status": {nm: ("flagged" if nm in detected else "not_flagged") for nm in names},
        "detected_clients": cb.get("detected_clients"), "detected_cliques": cb.get("detected_cliques"),
        "final_malicious_clients_union": cb.get("final_malicious_clients_union"),
        "final_layer_gram_crosscheck_rel": cb.get("final_layer_gram_crosscheck_rel")}
    return out
