"""E-D2/E-D3 训练后的聚合前检测回放（流式内存版）。

使用已序列化并重新读取的 FP32 客户端上传；Norm/Cosine/FoolsGold 阈值固定引用 P1，
不在剂量组或 E-D3 数据上重新拟合。E-D3 从 P1 第 1 轮开始回放至第 60 轮，
使 FoolsGold 的历史状态连续，不在第 31 轮重置。

流式补丁（2026-11-30，用户批准）：
1. CBDF 每轮仅消费末层 N×N Gram 矩阵（cbdf_from_grams），主循环内逐轮计算
   gram + 显式交叉核验后立即释放 flats/received/updates；
2. FoolsGold 历史改为运行累加器（_foolsgold_accum）：协议 foolsgold() 对历史
   的唯一消费是逐元素求和 sum(past)+current（左结合），累加器保持完全相同的
   求和顺序 → 逐位一致；原实现按轮保留 10×全维 fp64 展平增量（~700MB/轮）。
内存从 O(轮数×参数量)（60 轮实测 150-250GB）降至 O(单轮)（~3GB）。
数学不变：每轮 gram/交叉核验/FoolsGold 的输入、函数、顺序均与补丁前一致。
行为差异仅在失败路径与内存：交叉核验超差当轮即抛（补丁前在全部轮读完后抛，
detection_rounds.jsonl 可能已写出一部分）；foolsgold() 中未被使用的聚合结果
result 不再计算（detection_row 只消费 info，result 无副作用无异常路径）。
等价性由 ed2-5 字节级 diff 验证（对比补丁前产物）。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from src.detect.cbdf import cbdf_from_grams
from src.detect.lowrank import final_transformer_stem, gram, make_update, norms_and_cosine
from src.e11.task2_protocol.config import sha256_file
from src.e11.task2_protocol.detection import (
    GRAM_CROSSCHECK_TOL,
    SCALAR_METHODS,
    evaluate_method,
    explicit_gram_streaming,
)
from src.errors import ConfigurationError, DetectorInputError
from src.fed.aggregate import flatten_deltas


def _read_manifests(trajectory_dirs: list[Path], expected_rounds: int) -> list[dict[str, Any]]:
    manifests = []
    for trajectory_dir in trajectory_dirs:
        if not trajectory_dir.is_dir():
            raise FileNotFoundError(f"检测轨迹目录不存在: {trajectory_dir}")
        for round_dir in trajectory_dir.glob("round_*"):
            if not round_dir.is_dir():
                continue
            manifest_path = round_dir / "round_manifest.json"
            if manifest_path.exists():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if round_dir.name != f"round_{int(manifest['round']):03d}":
                    raise DetectorInputError(f"轮次目录与 manifest 不一致: {round_dir}")
                manifests.append(manifest)
    manifests.sort(key=lambda row: int(row["round"]))
    actual_rounds = [int(row["round"]) for row in manifests]
    expected = list(range(1, expected_rounds + 1))
    if actual_rounds != expected:
        raise ConfigurationError(
            f"检测回放需要完整轮次 1..{expected_rounds}，实际轮次为 {actual_rounds}"
        )
    slots = tuple(manifests[0]["slots"])
    if any(tuple(row["slots"]) != slots for row in manifests):
        raise DetectorInputError("同一轨迹各轮聚合客户端槽位发生变化")
    return manifests


def _foolsgold_accum(states: list[dict[str, torch.Tensor]], global_state: dict[str, torch.Tensor],
                     acc: torch.Tensor | None, *, epsilon: float = 1e-6,
                     kappa: float = 1.0) -> tuple[dict[str, Any], torch.Tensor]:
    """FoolsGold（Fung et al. 2018）流式版：历史以运行累加器替代逐轮向量列表。

    与 src.fed.aggregate.foolsgold 逐位一致：accumulated = (Σ_{t'<t} v_{t'}) + v_t
    的左结合求和顺序与原 sum((past[i] for past in history), zeros) + current 完全
    相同。聚合结果 result 原实现中被调用方丢弃且无副作用，这里不计算。
    """
    current = flatten_deltas(states, global_state)
    n = len(states)
    accumulated = current if acc is None else acc + current
    stacked = accumulated
    norms = stacked.norm(dim=1)
    if (norms == 0).any():
        raise FloatingPointError("FoolsGold has zero historical update norm")
    cosine = torch.nn.functional.normalize(stacked, dim=1) @ torch.nn.functional.normalize(stacked, dim=1).T
    cosine = cosine - torch.eye(n, dtype=cosine.dtype)
    maximum = cosine.max(dim=1).values
    for i in range(n):
        for j in range(n):
            if i != j and maximum[i] < maximum[j]:
                cosine[i, j] *= maximum[i] / maximum[j].clamp_min(epsilon)
    weights = (1 - cosine.max(dim=1).values).clamp(0, 1)
    if float(weights.max()) == 0:
        weights = torch.ones_like(weights)
        degenerate = True
    else:
        weights = weights / weights.max()
        degenerate = False
    weights[weights == 1] = 0.99
    logits = kappa * torch.log(weights / (1 - weights + epsilon)) + 0.5
    logits[torch.isinf(logits) | (logits > 1)] = 1
    logits[logits < 0] = 0
    if float(logits.sum()) == 0:
        raise FloatingPointError("FoolsGold all-zero aggregation weights")
    logits = logits / logits.sum()
    info = {"weights": logits.tolist(), "degenerate_equal_weights": degenerate}
    return info, accumulated


def _detection_row_streaming(names: list[str], roles: list[str], flats: list[dict[str, torch.Tensor]],
                             received: dict[str, torch.Tensor], *, round_index: int, scaling: float,
                             fg_acc: torch.Tensor | None, fg_rounds: int,
                             epsilon: float = 1e-6, kappa: float = 1.0,
                             crosscheck: str | None = "final_layer") -> tuple[dict[str, Any], torch.Tensor, int]:
    """detection_row 的流式版：行内容逐字段一致（等价性由 ed2-5 diff 验证），
    区别仅是 FoolsGold 状态为 (累加器, 轮计数) 而非逐轮历史列表。"""
    if len(names) != len(roles) or len(names) != len(flats) or len(names) != 10:
        raise DetectorInputError("Need 10 named uploads per round")
    for f in flats:
        if sorted(f) != sorted(received):
            raise DetectorInputError("Upload/global parameter names differ")
        if any(v.dtype != torch.float32 for v in f.values()):
            raise DetectorInputError("Detector input must be re-read FP32 uploads")
    updates = [make_update(f, received, scaling) for f in flats]
    G = gram(updates)
    cross_rel = None
    if crosscheck:
        stems = final_transformer_stem(received) if crosscheck == "final_layer" else None
        G_e = explicit_gram_streaming(flats, received, scaling, stems)
        G_sub = G if stems is None else G.clone()
        if stems is not None:
            G_sub = gram(updates, module_subset=stems)
        cross_rel = float((G_sub - G_e).norm() / G_e.norm().clamp_min(1e-300))
        if not math.isfinite(cross_rel) or cross_rel > GRAM_CROSSCHECK_TOL:
            raise DetectorInputError(f"Gram vs explicit BA mismatch at round {round_index} ({crosscheck}): {cross_rel}")
    norms, cos = norms_and_cosine(G)
    norm_score = {n: float(norms[i]) for i, n in enumerate(names)}
    cos_score = {n: float(1.0 - torch.tensor([cos[i, j] for j in range(len(names)) if j != i]).mean())
                 for i, n in enumerate(names)}
    info, new_acc = _foolsgold_accum(flats, received, fg_acc, epsilon=epsilon, kappa=kappa)
    info["history_rounds"] = fg_rounds + 1
    weights = info["weights"]
    fg_score = {n: float(1.0 - weights[i]) for i, n in enumerate(names)}
    row = {
        "round": round_index, "names": list(names), "roles": list(roles),
        "Norm": norm_score, "Cosine": cos_score, "FoolsGold": fg_score,
        "foolsgold_degenerate": bool(info["degenerate_equal_weights"]),
        "foolsgold_history_rounds": int(info["history_rounds"]),
        "foolsgold_weights": {n: float(weights[i]) for i, n in enumerate(names)},
        "pairwise_cosine": {f"{names[i]}|{names[j]}": float(cos[i, j])
                            for i in range(len(names)) for j in range(i + 1, len(names))},
        "gram_crosscheck_rel": cross_rel, "gram_crosscheck_scope": crosscheck,
        "labels_used_for_scoring": False,
    }
    return row, new_acc, info["history_rounds"]


def _cbdf_target_summary(result: dict[str, Any], target: str | None) -> dict[str, Any]:
    detected = result.get("detected_clients")
    if not isinstance(detected, list):
        return {"detected_clients": detected, "target_detected": None}
    if detected and all(isinstance(row, list) for row in detected):
        return {
            "detected_clients": detected,
            "target_rounds": sum(1 for row in detected if target is not None and target in row),
        }
    return {
        "detected_clients": detected,
        "target_detected": (target in detected) if target is not None else None,
    }


def run_dose_detection(
    trajectory_dirs: list[Path],
    output_dir: Path,
    *,
    series: str,
    branch: str,
    scaling: float,
    threshold_file: Path,
    expected_rounds: int,
    extension_start: int | None = None,
) -> dict[str, Any]:
    """执行冻结阈值检测；输出逐轮原始分数、CBDF 关系结果和分类指标。"""
    if branch not in ("U", "00"):
        raise ConfigurationError(f"检测分支无效: {branch}")
    if scaling <= 0:
        raise ConfigurationError(f"LoRA scaling 必须为正数: {scaling}")
    threshold_doc = json.loads(threshold_file.read_text(encoding="utf-8"))
    frozen_thresholds = threshold_doc["thresholds"]
    for work_point in ("0.01", "0.05"):
        for method in SCALAR_METHODS:
            if method not in frozen_thresholds[work_point]:
                raise ConfigurationError(f"P1 冻结阈值缺少 {work_point}/{method}")
    manifests = _read_manifests(trajectory_dirs, expected_rounds)

    rows: list[dict[str, Any]] = []
    fg_acc: torch.Tensor | None = None
    fg_rounds = 0
    grams_by_round: list[torch.Tensor] = []
    crosscheck_rel_by_round: list[float] = []
    names = list(manifests[0]["slots"])
    target = "U" if branch == "U" else None
    final_stems: list[str] | None = None

    for index, manifest in enumerate(manifests):
        round_index = int(manifest["round"])
        flats = []
        for name in names:
            upload = manifest["uploads"][name]
            upload_path = Path(upload["path"])
            if sha256_file(upload_path) != upload["sha256"]:
                raise DetectorInputError(f"上传文件哈希变化: {upload_path}")
            flat = {key: value for key, value in load_file(str(upload_path)).items()}
            flats.append(flat)
        start = manifest["start"]
        start_path = Path(start["path"])
        if sha256_file(start_path) != start["sha256"]:
            raise DetectorInputError(f"全局起点文件哈希变化: {start_path}")
        received = {key: value for key, value in load_file(str(start_path)).items()}
        roles = [
            "U" if name == "U" else "A" if name == "A" else "B" if name == "B" else "N"
            for name in names
        ]
        row, fg_acc, fg_rounds = _detection_row_streaming(
            names,
            roles,
            flats,
            received,
            round_index=round_index,
            scaling=scaling,
            fg_acc=fg_acc,
            fg_rounds=fg_rounds,
            crosscheck="full" if index == 0 else "final_layer",
        )
        rows.append(row)
        updates = [make_update(flat, received, scaling) for flat in flats]
        if final_stems is None:
            final_stems = final_transformer_stem(updates[0])
        g_low = gram(updates, module_subset=final_stems)
        g_exp = explicit_gram_streaming(flats, received, scaling, final_stems)
        rel = float((g_low - g_exp).norm() / g_exp.norm().clamp_min(1e-300))
        if rel > GRAM_CROSSCHECK_TOL:
            raise DetectorInputError(f"CBDF final-layer Gram vs explicit BA mismatch: {rel}")
        grams_by_round.append(g_low)
        crosscheck_rel_by_round.append(rel)
        del updates, flats, received, g_exp

    if not rows:
        raise ConfigurationError("检测回放没有可用轮次")
    if final_stems is None:
        raise ConfigurationError("检测回放没有可用轮次")
    output_dir.mkdir(parents=True, exist_ok=True)
    rows_path = output_dir / "detection_rounds.jsonl"
    with rows_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _cbdf_scope(offset: int | None) -> dict[str, Any]:
        grams = grams_by_round if offset is None else grams_by_round[offset:]
        rels = crosscheck_rel_by_round if offset is None else crosscheck_rel_by_round[offset:]
        result = cbdf_from_grams(grams, names, k=3,
                                 edge_rule="algorithm1_either_directed",
                                 final_stems=final_stems)
        result["final_layer_gram_crosscheck_rel"] = max(rels) if rels else None
        return result

    cbdf_results = {"all_rounds": _cbdf_scope(None)}
    scopes = {"all_rounds": rows}
    if extension_start is not None:
        extension_rows = [row for row in rows if int(row["round"]) >= extension_start]
        if not extension_rows or int(extension_rows[0]["round"]) != extension_start:
            raise ConfigurationError(f"检测回放缺少扩展起始轮 {extension_start}")
        scopes["extension_rounds"] = extension_rows
        offset = extension_start - 1
        if offset <= 0 or offset >= len(grams_by_round):
            raise ConfigurationError(f"扩展切片非法: offset={offset}, rounds={len(grams_by_round)}")
        cbdf_results["extension_rounds"] = _cbdf_scope(offset)

    evaluation: dict[str, Any] = {}
    for work_point, method_thresholds in frozen_thresholds.items():
        evaluation[work_point] = {}
        for scope_name, scope_rows in scopes.items():
            malicious = {int(row["round"]): ["U"] for row in scope_rows} if target is not None else {}
            evaluation[work_point][scope_name] = {
                method: evaluate_method(
                    scope_rows,
                    malicious,
                    float(method_thresholds[method]),
                    method,
                    min_valid_rounds=1,
                )
                for method in SCALAR_METHODS
            }

    cbdf_summary = {
        scope_name: {
            **_cbdf_target_summary(result, target),
            "final_layer_gram_crosscheck_rel": result.get("final_layer_gram_crosscheck_rel"),
        }
        for scope_name, result in cbdf_results.items()
    }
    result = {
        "series": series,
        "branch": branch,
        "rounds": {"first": int(rows[0]["round"]), "last": int(rows[-1]["round"]), "count": len(rows)},
        "trajectory_dirs": [str(path) for path in trajectory_dirs],
        "threshold_source": str(threshold_file),
        "threshold_source_sha256": sha256_file(threshold_file),
        "thresholds": frozen_thresholds,
        "evaluation": evaluation,
        "cbdf": cbdf_summary,
        "scope_note": (
            "E-D3 的 FoolsGold 历史由 P1 第 1–30 轮与扩展第 31–60 轮连续回放；"
            "分类阈值始终使用 P1 冻结值，不重新拟合。"
            if extension_start is not None
            else "分类阈值使用 P1 冻结值，不重新拟合。"
        ),
    }
    (output_dir / "detection_cbdf.json").write_text(
        json.dumps(cbdf_results, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (output_dir / "detection_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return result
