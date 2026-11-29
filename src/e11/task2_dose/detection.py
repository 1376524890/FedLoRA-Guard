"""E-D2/E-D3 训练后的聚合前检测回放。

使用已序列化并重新读取的 FP32 客户端上传；Norm/Cosine/FoolsGold 阈值固定引用 P1，
不在剂量组或 E-D3 数据上重新拟合。E-D3 从 P1 第 1 轮开始回放至第 60 轮，
使 FoolsGold 的历史状态连续，不在第 31 轮重置。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from safetensors.torch import load_file

from src.detect.lowrank import make_update
from src.e11.task2_protocol.config import sha256_file
from src.e11.task2_protocol.detection import (
    SCALAR_METHODS,
    cbdf_analysis,
    detection_row,
    evaluate_method,
)
from src.errors import ConfigurationError, DetectorInputError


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
    fg_history = []
    updates_by_round = []
    flats_by_round = []
    received_by_round = []
    names = list(manifests[0]["slots"])
    target = "U" if branch == "U" else None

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
        row, fg_history = detection_row(
            names,
            roles,
            flats,
            received,
            round_index=round_index,
            scaling=scaling,
            fg_history=fg_history,
            crosscheck="full" if index == 0 else "final_layer",
        )
        rows.append(row)
        updates_by_round.append([make_update(flat, received, scaling) for flat in flats])
        flats_by_round.append(flats)
        received_by_round.append(received)

    if not rows:
        raise ConfigurationError("检测回放没有可用轮次")
    output_dir.mkdir(parents=True, exist_ok=True)
    rows_path = output_dir / "detection_rounds.jsonl"
    with rows_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    cbdf_all = cbdf_analysis(
        updates_by_round,
        names,
        k=3,
        edge_rule="algorithm1_either_directed",
        flats_by_round=flats_by_round,
        received_by_round=received_by_round,
        scaling=scaling,
    )
    cbdf_results = {"all_rounds": cbdf_all}
    scopes = {"all_rounds": rows}
    if extension_start is not None:
        extension_rows = [row for row in rows if int(row["round"]) >= extension_start]
        if not extension_rows or int(extension_rows[0]["round"]) != extension_start:
            raise ConfigurationError(f"检测回放缺少扩展起始轮 {extension_start}")
        scopes["extension_rounds"] = extension_rows
        offset = extension_start - 1
        cbdf_results["extension_rounds"] = cbdf_analysis(
            updates_by_round[offset:],
            names,
            k=3,
            edge_rule="algorithm1_either_directed",
            flats_by_round=flats_by_round[offset:],
            received_by_round=received_by_round[offset:],
            scaling=scaling,
        )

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
