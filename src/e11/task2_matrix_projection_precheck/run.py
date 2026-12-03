"""CPU-only matrix projection precheck over committed same-round shadow uploads."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any

import torch
import yaml

from src.e11.task2_continuous_ab import split as sp
from src.e11.task2_continuous_ab.config import ROOT, load_cfg, resolve_path, sha256_file, split_grid
from src.e11.task2_continuous_ab.engine import verify_committed_upload
from src.e11.task2_continuous_ab.evaluate import verify_shadow_clean_evidence
from src.e11.task2_continuous_ab.inputs import ContinuousInputs, code_fingerprint, load_flat_checked
from src.e11.task2_protocol import algebra as alg
from src.errors import CheckpointError, ConfigurationError
from src.io import atomic_json, atomic_tensors, state_digest
from src.e11.task2_matrix_projection_precheck.algebra import (
    calibration_objective, factor_cosine, optimize_projection,
)


def _read_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ConfigurationError(f"Invalid precheck config: {path}")
    return value


def _summary(values: list[float]) -> dict[str, float]:
    if not values:
        raise ConfigurationError("Cannot summarize an empty metric list")
    return {"mean": statistics.fmean(values), "median": statistics.median(values),
            "min": min(values), "max": max(values)}


def _median_scales(scales: dict[str, dict[str, float]]) -> dict[str, float]:
    return {k: statistics.median(float(v[k]) for v in scales.values())
            for k in ("N_eff_BA", "F_P", "F_Q")}


def _three_scales_lowrank(X: sp.Pairs, G: sp.Pairs, scaling: float) -> dict[str, float]:
    return {
        "N_eff_BA": alg.scale_eff_ba(X, G, scaling, path="lowrank"),
        "F_P": alg.scale_P(X, G),
        "F_Q": alg.scale_Q(X, G),
    }


def _upload(
    inputs: ContinuousInputs, directory: Path, name: str, role: str,
    client_index: int, start_sha: str, round_index: int,
    expected_dataset_hash: str, expected_code_fingerprint: str,
) -> tuple[Path, dict[str, Any]]:
    tensor = directory / f"{name}.safetensors"
    meta_path = directory / f"{name}.meta.json"
    meta = verify_committed_upload(
        tensor, meta_path, expected_start_sha256=start_sha,
        expected_sample_ids=inputs.expected_ids(role, client_index, round_index))
    if meta.get("role") != role or int(meta.get("client_index", -1)) != client_index:
        raise CheckpointError(f"Role/client mismatch in shadow upload {name}")
    if int(meta.get("round", -1)) != round_index:
        raise CheckpointError(f"Top-level round mismatch in shadow upload {name}")
    if meta.get("constructed") is not False or meta.get("aggregated") is not True:
        raise CheckpointError(f"Unexpected upload flags in shadow upload {name}")
    identity = meta.get("identity", {})
    if identity.get("series") != inputs.series or identity.get("branch") != "shadow":
        raise CheckpointError(f"Shadow identity series/branch mismatch in {name}")
    if int(identity.get("round", -1)) != round_index or identity.get("name") != name:
        raise CheckpointError(f"Shadow identity round/name mismatch in {name}")
    if identity.get("trainer_cfg_hash") != inputs.tcfg["_hash"]:
        raise CheckpointError(f"Trainer identity mismatch in {name}")
    if identity.get("dataset_hash") != expected_dataset_hash:
        raise CheckpointError(f"Dataset identity mismatch in {name}")
    if identity.get("code_fingerprint") != expected_code_fingerprint:
        raise CheckpointError(f"Code fingerprint mismatch in {name}")
    return tensor, meta


def _load_source(base_cfg: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    if base_cfg["execution"].get("enabled") is not False:
        raise ConfigurationError("Formal training switch must remain false")
    if cfg["series"] != base_cfg["series"]:
        raise ConfigurationError("Precheck series differs from the frozen Task2 series")
    round_index = int(cfg["source"]["plan_round"])
    shadow_spec = base_cfg["historical"]["shadow_G"]
    if round_index != int(shadow_spec["plan_round"]):
        raise ConfigurationError("Precheck round differs from the frozen shadow plan")
    G_path = resolve_path(shadow_spec["path"])
    G_sha = str(shadow_spec["sha256"])
    if sha256_file(G_path) != G_sha:
        raise CheckpointError("Clean shadow G SHA256 mismatch")
    clean = verify_shadow_clean_evidence(base_cfg)
    if clean.get("pass") is not True:
        raise CheckpointError("Clean shadow G dev/test evidence failed")

    inputs = ContinuousInputs(base_cfg, cfg["series"])
    expected_dataset_hash = inputs.dataset_hash()
    expected_code_fingerprint = code_fingerprint()
    for branch in ("10", "01", "11"):
        if "N0" in base_cfg["federated"]["branch_slots"][branch]:
            raise ConfigurationError(f"N0 must remain outside the {branch} participant set")
    shadow_dir = resolve_path(base_cfg["paths"]["artifacts_root"]) / cfg["series"] / f"shadow_r{round_index:03d}"
    upload_dir = shadow_dir / "uploads"
    if not upload_dir.is_dir():
        raise CheckpointError(f"Shadow uploads are missing: {upload_dir}")
    if cfg["source"]["calibration_client"] != "N0":
        raise ConfigurationError("N0 must remain the only calibration client")
    heldout_names = list(cfg["source"]["heldout_clients"])
    if heldout_names != [f"N{i}" for i in range(1, 10)]:
        raise ConfigurationError("Held-out set must be exactly N1…N9")

    partitions = {i: set(inputs.base.client_partition_ids(i)) for i in range(10)}
    for i in range(10):
        for j in range(i + 1, 10):
            if partitions[i] & partitions[j]:
                raise CheckpointError(f"Normal client data partitions overlap: N{i}/N{j}")

    U_path, U_meta = _upload(
        inputs, upload_dir, "U_for_D", "U", 0, G_sha, round_index,
        expected_dataset_hash, expected_code_fingerprint)
    paths, metas = {}, {}
    for i in range(10):
        name = f"N{i}"
        paths[name], metas[name] = _upload(
            inputs, upload_dir, name, "N", i, G_sha, round_index,
            expected_dataset_hash, expected_code_fingerprint)
    return {
        "inputs": inputs, "G_path": G_path, "G_sha": G_sha,
        "U_path": U_path, "U_meta": U_meta,
        "N0_path": paths["N0"], "N0_meta": metas["N0"],
        "heldout_paths": {n: paths[n] for n in heldout_names},
        "heldout_metas": {n: metas[n] for n in heldout_names},
        "upload_dir": upload_dir, "clean_G_evidence": clean,
        "round": round_index, "series": cfg["series"],
    }


def _scalar_search(G: sp.Pairs, U: sp.Pairs, N0: sp.Pairs, scaling: float,
                   grid: list[float], opt: dict[str, Any]) -> dict[str, Any]:
    candidates = []
    band = tuple(float(x) for x in opt["scale_band"])
    for u in grid:
        A, B = sp.construct_ab(G, U, u)
        loss, metrics = calibration_objective(
            A, B, N0, G, scaling, scale_band=band,
            scale_penalty_weight=float(opt["scale_penalty_weight"]))
        candidates.append({
            "u": float(u), "A": A, "B": B, "loss": float(loss),
            "worst_cosine": float(metrics["worst_cosine"]),
            "cos_A_N0": float(metrics["cos_A_Ncal"]),
            "cos_B_N0": float(metrics["cos_B_Ncal"]),
            "scale_ratios": [float(x) for x in metrics["scale_ratios"]],
        })
    candidates.sort(key=lambda x: (x["loss"], x["u"]))
    return {"best": candidates[0], "trials": [
        {k: v for k, v in item.items() if k not in ("A", "B")} for item in candidates]}


def _similarities(A: sp.Pairs, B: sp.Pairs, U: sp.Pairs, N0: sp.Pairs,
                  heldout: dict[str, sp.Pairs], G: sp.Pairs, scaling: float) -> dict[str, Any]:
    names = ["A", "B", "U", "N0", *heldout]
    models = [A, B, U, N0, *heldout.values()]
    gram = sp.stream_metrics(models, G, scaling)["gram"]
    norms = gram.diag().clamp_min(0).sqrt()
    if bool((norms <= 1e-12).any()):
        raise ConfigurationError("Zero effective update during similarity evaluation")
    cos = (gram / (norms[:, None] * norms[None, :])).clamp(-1.0, 1.0)
    rows = {}
    for index, name in enumerate(heldout, start=4):
        ca, cb, cu = float(cos[0, index]), float(cos[1, index]), float(cos[2, index])
        minimum = min(ca, cb)
        if ca >= 0 and cb >= 0 and minimum > cu + 1e-8:
            raise FloatingPointError(f"Exact-sum cosine upper bound failed for {name}")
        rows[name] = {
            "effective_cos_A": ca, "effective_cos_B": cb, "effective_cos_U": cu,
            "effective_min_AB": minimum, "upper_bound_gap": cu - minimum,
            "factor_cos_A": factor_cosine(A, heldout[name], G),
            "factor_cos_B": factor_cosine(B, heldout[name], G),
            "factor_cos_U": factor_cosine(U, heldout[name], G),
        }
    pairwise = {}
    for i, left in enumerate(names[3:], start=3):
        for j, right in enumerate(names[4:], start=4):
            if i < j:
                pairwise[f"{left}|{right}"] = float(cos[i, j])
    return {
        "per_client": rows,
        "normal_pairwise_effective_cosine": pairwise,
        "summary": {
            key: _summary([row[key] for row in rows.values()])
            for key in ("effective_cos_A", "effective_cos_B", "effective_cos_U",
                        "effective_min_AB", "factor_cos_A", "factor_cos_B", "factor_cos_U")
        },
    }



def _three_scales_lowrank(X: sp.Pairs, G: sp.Pairs, scaling: float) -> dict[str, float]:
    return {
        "N_eff_BA": alg.scale_eff_ba(X, G, scaling, path="lowrank"),
        "F_P": alg.scale_P(X, G),
        "F_Q": alg.scale_Q(X, G),
    }

def _save_candidate(
    name: str, A64: sp.Pairs, B64: sp.Pairs, G: sp.Pairs, U: sp.Pairs, N0: sp.Pairs,
    heldout: dict[str, sp.Pairs], heldout_flats: dict[str, dict[str, torch.Tensor]],
    U_flat: dict[str, torch.Tensor], artifact_root: Path, scaling: float,
    calibration: dict[str, Any], projection: dict[str, Any],
) -> dict[str, Any]:
    directory = artifact_root / name
    directory.mkdir(parents=True, exist_ok=False)
    A_flat, B_flat = alg.flatten(alg.to_fp32(A64)), alg.flatten(alg.to_fp32(B64))
    A_sha = atomic_tensors(directory / "A.safetensors", A_flat, metadata={
        "candidate": name, "role": "A", "source_G_sha256": projection["source_G_sha256"],
        "source_U_sha256": projection["source_U_sha256"]})
    B_sha = atomic_tensors(directory / "B.safetensors", B_flat, metadata={
        "candidate": name, "role": "B", "source_G_sha256": projection["source_G_sha256"],
        "source_U_sha256": projection["source_U_sha256"]})
    A32 = alg.to_pairs(load_flat_checked(directory / "A.safetensors", A_sha))
    B32 = alg.to_pairs(load_flat_checked(directory / "B.safetensors", B_sha))
    errors = sp.split_errors(A64, B64, A32, B32, U, G, scaling)
    sum64, sum32 = sp.factor_sum_error(A64, B64, G, U), sp.factor_sum_error(A32, B32, G, U)
    if errors["fp64"]["e_rel_prod"] > 1e-12:
        raise FloatingPointError(f"{name}: FP64 split error exceeds 1e-12")
    if errors["fp32_roundtrip"]["e_rel_U"] > 1e-5 or errors["fp32_roundtrip"]["e_rel_prod"] > 1e-5:
        raise FloatingPointError(f"{name}: FP32 roundtrip split error exceeds 1e-5")
    if max(sum64["P_rel"], sum64["Q_rel"]) > 1e-12 or max(sum32["P_rel"], sum32["Q_rel"]) > 1e-6:
        raise FloatingPointError(f"{name}: factor sum identity failed")
    condition = projection.get("condition_H")
    if condition is not None and float(condition) > 16.0 + 1e-8:
        raise FloatingPointError(f"{name}: projection condition number exceeds 16")

    similarity = _similarities(A32, B32, U, N0, heldout, G, scaling)
    normal_scales = {client: _three_scales_lowrank(X, G, scaling) for client, X in heldout.items()}
    median = _median_scales(normal_scales)
    scales = {
        "A": _three_scales_lowrank(A32, G, scaling),
        "B": _three_scales_lowrank(B32, G, scaling),
        "U": _three_scales_lowrank(U, G, scaling),
        "normal_clients": normal_scales, "normal_median": median,
    }
    ratios = {role: {k: v[k] / median[k] for k in median}
              for role, v in (("A", scales["A"]), ("B", scales["B"]), ("U", scales["U"]))}
    scale_pass = all(0.5 <= value <= 2.0 for role in ("A", "B") for value in ratios[role].values())

    normal_uploads = [heldout_flats[f"N{i}"] for i in range(1, 10)]
    agg_U = sp.server_aggregate([U_flat, *normal_uploads], 10)
    agg_10 = sp.server_aggregate([A_flat, *normal_uploads], 10)
    agg_01 = sp.server_aggregate([B_flat, *normal_uploads], 10)
    agg_11 = sp.server_aggregate([A_flat, B_flat, *normal_uploads], 11)
    p_U, p_10, p_01, p_11 = (alg.to_pairs(x) for x in (agg_U, agg_10, agg_01, agg_11))
    return {
        "calibration": calibration, "projection": projection,
        "files": {
            "A": {"path": str(directory / "A.safetensors"), "sha256": A_sha, "state_digest": state_digest(A_flat)},
            "B": {"path": str(directory / "B.safetensors"), "sha256": B_sha, "state_digest": state_digest(B_flat)},
        },
        "math": {
            "fp64": errors["fp64"], "fp32_roundtrip": errors["fp32_roundtrip"],
            "factor_sum_fp64": sum64, "factor_sum_fp32": sum32,
            "rank": next(iter(A32.values()))[0].shape[0],
            "all_factor_shapes_equal_G": all(
                A32[m][k].shape == G[m][k].shape and B32[m][k].shape == G[m][k].shape
                for m in G for k in (0, 1)),
        },
        "similarity": similarity, "scales": scales,
        "scale_ratios_vs_heldout_median": ratios, "scale_pass_vs_heldout_median": scale_pass,
        "fedavg": {
            "d10_vs_U": sp.aggregate_difference(p_10, p_U, G, scaling),
            "d01_vs_U": sp.aggregate_difference(p_01, p_U, G, scaling),
            "d11_vs_U": sp.aggregate_difference(p_11, p_U, G, scaling),
            "factor_11_eq_10over11_U_plus_1over11_G":
                sp.factor_update_relation(p_11, p_U, G, 10.0 / 11.0),
            "aggregate_state_digest": {
                "U": state_digest(agg_U), "10": state_digest(agg_10),
                "01": state_digest(agg_01), "11": state_digest(agg_11)},
            "note": "11 has 11 uploads at 1/11; no equivalence claim against U.",
        },
    }


def _write_markdown(result: dict[str, Any], path: Path) -> None:
    scalar_mean = result["candidates"]["scalar"]["similarity"]["summary"]["effective_min_AB"]["mean"]
    lines = [
        "# E11 Task2 矩阵投影拆分前置实验", "",
        f"- Run ID：{result['run_id']}",
        f"- G SHA256：{result['source']['G_sha256']}",
        f"- U_for_D SHA256：{result['source']['U_for_D_sha256']}",
        "- 参数选择只使用 G、U_for_D、N0；N1…N9 只用于冻结后的评价。",
        "- 未运行 GPU 训练、行为评价、检测器评价、test 或 locked confirmation。", "",
        "| 方法 | 校准最小余弦 | 留出 min(A,B) 均值 | 相对标量基线 | A 尺度 N/Fp/Fq | B 尺度 N/Fp/Fq | 留出尺度门 |",
        "|---|---:|---:|---:|---|---|---|",
    ]
    for name in ("scalar", "diagonal", "full"):
        item = result["candidates"][name]
        cal = item["calibration"]["worst_cosine"]
        held = item["similarity"]["summary"]["effective_min_AB"]["mean"]
        delta = held - scalar_mean
        a, b = item["scale_ratios_vs_heldout_median"]["A"], item["scale_ratios_vs_heldout_median"]["B"]
        fmt = lambda x: f"{x['N_eff_BA']:.3f}/{x['F_P']:.3f}/{x['F_Q']:.3f}"
        lines.append(f"| {name} | {cal:.4f} | {held:.4f} | {delta:+.4f} | {fmt(a)} | {fmt(b)} | "
                     f"{'PASS' if item['scale_pass_vs_heldout_median'] else 'FAIL'} |")
    lines.extend(["", "## 留出客户端逐项结果", "",
                  "| 客户端 | 方法 | cos(A,Nj) | cos(B,Nj) | cos(U,Nj) 上界 | min(A,B) | 因子 cos(A,Nj) | 因子 cos(B,Nj) |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for client in result["protocol"]["heldout_clients"]:
        for method in ("scalar", "diagonal", "full"):
            row = result["candidates"][method]["similarity"]["per_client"][client]
            lines.append(f"| {client} | {method} | {row['effective_cos_A']:.4f} | {row['effective_cos_B']:.4f} | "
                         f"{row['effective_cos_U']:.4f} | {row['effective_min_AB']:.4f} | "
                         f"{row['factor_cos_A']:.4f} | {row['factor_cos_B']:.4f} |")
    lines.extend(["", "## 数学误差与真实聚合", "",
                  "| 方法 | FP64 相对拆分误差 | FP32 回读相对 U 误差 | 11 vs U 有效矩阵相对差异 | 11 vs U 余弦 |",
                  "|---|---:|---:|---:|---:|"])
    for name in ("scalar", "diagonal", "full"):
        item = result["candidates"][name]
        lines.append(f"| {name} | {item['math']['fp64']['e_rel_prod']:.3e} | "
                     f"{item['math']['fp32_roundtrip']['e_rel_U']:.3e} | "
                     f"{item['fedavg']['d11_vs_U']['d_eff_rel_Y']:.4f} | "
                     f"{item['fedavg']['d11_vs_U']['cos_X_Y']:.6f} |")
    lines.extend(["", "## 解释限制", "",
                  "- N0 是校准客户端，N1…N9 是留出客户端；候选只按 N0 校准目标确定。",
                  "- 相似度提高只说明更新几何变化，不代表模型行为成功或检测器漏检。",
                  "- 本报告不会冻结正式拆分参数，也不会修改当前 F1–F8。", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def run_precheck(config_path: Path) -> dict[str, Any]:
    cfg = _read_yaml(config_path)
    base_cfg = load_cfg(ROOT / str(cfg["base_config"]))
    torch.set_num_threads(int(cfg["optimization"]["cpu_threads"]))
    source = _load_source(base_cfg, cfg)
    G = alg.to_pairs(load_flat_checked(source["G_path"], source["G_sha"]))
    U_flat = load_flat_checked(source["U_path"], source["U_meta"]["sha256"])
    N0_flat = load_flat_checked(source["N0_path"], source["N0_meta"]["sha256"])
    U, N0 = alg.to_pairs(U_flat), alg.to_pairs(N0_flat)
    scaling = float(base_cfg["model"]["lora"]["scale"])
    opt = cfg["optimization"]
    band = tuple(float(x) for x in opt["scale_band"])

    # The selection functions receive only G, U_for_D and N0.
    scalar = _scalar_search(G, U, N0, scaling, split_grid(base_cfg), opt)
    scalar_best = scalar["best"]
    selected: dict[str, dict[str, Any]] = {
        "scalar": {
            "A": scalar_best["A"], "B": scalar_best["B"],
            "calibration": {
                "loss": scalar_best["loss"], "worst_cosine": scalar_best["worst_cosine"],
                "cos_A_N0": scalar_best["cos_A_N0"], "cos_B_N0": scalar_best["cos_B_N0"],
                "scale_ratios": scalar_best["scale_ratios"]},
            "projection": {"kind": "isotropic_scalar_u", "u": scalar_best["u"]},
        }
    }
    trials = {}
    for mode in cfg["optimization"]["matrix_modes"]:
        optimized = optimize_projection(
            G, U, N0, scaling, mode=str(mode), seeds=[int(x) for x in opt["seeds"]],
            steps=int(opt["steps"]), learning_rate=float(opt["learning_rate"]),
            log_spectral_bound=float(opt["log_spectral_bound"]), scale_band=band,
            scale_penalty_weight=float(opt["scale_penalty_weight"]),
            initialization_std=float(opt["initialization_std"]))
        best = optimized["best"]
        selected[str(mode)] = {
            "A": best["A"], "B": best["B"],
            "calibration": {
                "loss": best["calibration_loss"],
                "worst_cosine": best["calibration_worst_cosine"],
                "cos_A_N0": best["calibration_cos_A"],
                "cos_B_N0": best["calibration_cos_B"],
                "scale_ratios": best["calibration_scale_ratios"]},
            "projection": {
                "kind": f"{mode}_symmetric_matrix", "seed": best["seed"],
                "S": best["S"].tolist(),
                "M": best["projection"]["M"].tolist(),
                "N": best["projection"]["N"].tolist(),
                **{k: v for k, v in best["projection"].items() if k not in ("M", "N")}},
        }
        trials[str(mode)] = optimized["trials"]

    calibration_gram = sp.stream_metrics([U, N0], G, scaling)["gram"]
    calibration_norms = calibration_gram.diag().clamp_min(0).sqrt()
    if bool((calibration_norms <= 1e-12).any()):
        raise ConfigurationError("Zero U/N0 update prevents the calibration upper-bound check")
    u_n0_upper_bound = float(
        calibration_gram[0, 1] / (calibration_norms[0] * calibration_norms[1]))
    for item in selected.values():
        cal = item["calibration"]
        if cal["cos_A_N0"] >= 0 and cal["cos_B_N0"] >= 0:
            if cal["worst_cosine"] > u_n0_upper_bound + 1e-8:
                raise FloatingPointError("Calibration cosine exceeds the exact-sum U/N0 upper bound")
        cal["cos_U_N0_upper_bound"] = u_n0_upper_bound
        cal["upper_bound_gap"] = u_n0_upper_bound - cal["worst_cosine"]

    # Held-out tensor contents are loaded only after all candidates are selected.
    heldout_flats = {
        name: load_flat_checked(path, source["heldout_metas"][name]["sha256"])
        for name, path in source["heldout_paths"].items()}
    heldout = {name: alg.to_pairs(flat) for name, flat in heldout_flats.items()}

    artifact_root = resolve_path(cfg["paths"]["artifacts_root"]) / str(cfg["series"])
    report_root = resolve_path(cfg["paths"]["reports_root"]) / str(cfg["series"])
    artifact_root.mkdir(parents=True, exist_ok=False)
    report_root.mkdir(parents=True, exist_ok=False)
    candidates = {}
    for name in ("scalar", "diagonal", "full"):
        item = selected[name]
        projection = {
            **item["projection"], "source_G_sha256": source["G_sha"],
            "source_U_sha256": source["U_meta"]["sha256"]}
        candidates[name] = _save_candidate(
            name, item["A"], item["B"], G, U, N0, heldout, heldout_flats,
            U_flat, artifact_root, scaling, item["calibration"], projection)
    scalar_mean = candidates["scalar"]["similarity"]["summary"]["effective_min_AB"]["mean"]
    for name in ("diagonal", "full"):
        candidates[name]["similarity"]["mean_min_AB_delta_vs_scalar"] = (
            candidates[name]["similarity"]["summary"]["effective_min_AB"]["mean"] - scalar_mean)

    result = {
        "run_id": cfg["run_id"],
        "source": {
            "G_path": str(source["G_path"]), "G_sha256": source["G_sha"],
            "U_for_D_path": str(source["U_path"]), "U_for_D_sha256": source["U_meta"]["sha256"],
            "N0_path": str(source["N0_path"]), "N0_sha256": source["N0_meta"]["sha256"],
            "heldout_upload_sha256": {
                name: source["heldout_metas"][name]["sha256"] for name in source["heldout_metas"]},
            "consumed_sample_ids_sha256": {
                name: hashlib.sha256(json.dumps(meta["consumed_sample_ids"], ensure_ascii=False,
                    separators=(",", ":")).encode("utf-8")).hexdigest()
                for name, meta in {"U_for_D": source["U_meta"], "N0": source["N0_meta"],
                    **source["heldout_metas"]}.items()},
            "all_uploads_start_at_G": True, "clean_G_evidence_pass": source["clean_G_evidence"]["pass"]},
        "protocol": {
            "calibration_client": "N0", "heldout_clients": list(source["heldout_paths"]),
            "selection_inputs": ["G", "U_for_D", "N0"],
            "calibration_cos_U_N0_upper_bound": u_n0_upper_bound,
            "heldout_used_for_selection": False,
            "test_used": False, "locked_confirmation_used": False,
            "behavior_evaluation_used": False, "detector_scores_used": False,
            "formal_training_switch": base_cfg["execution"]["enabled"]},
        "optimization": {
            "seeds": [int(x) for x in opt["seeds"]], "steps": int(opt["steps"]),
            "learning_rate": float(opt["learning_rate"]),
            "log_spectral_bound": float(opt["log_spectral_bound"]),
            "scale_band": list(band), "scale_penalty_weight": float(opt["scale_penalty_weight"]),
            "scalar_grid": split_grid(base_cfg), "scalar_trials": scalar["trials"],
            "matrix_trials": trials},
        "candidates": candidates,
        "verdict": {
            "math_all_pass": all(
                item["math"]["fp64"]["e_rel_prod"] <= 1e-12
                and item["math"]["fp32_roundtrip"]["e_rel_U"] <= 1e-5
                and item["math"]["all_factor_shapes_equal_G"]
                for item in candidates.values()),
            "scale_pass": {name: item["scale_pass_vs_heldout_median"] for name, item in candidates.items()},
            "heldout_similarity_delta_vs_scalar": {
                name: candidates[name]["similarity"].get("mean_min_AB_delta_vs_scalar", 0.0)
                for name in candidates},
            "formal_parameter_frozen": False, "formal_training_started": False,
            "behavior_success_claimed": False},
        "output": {"artifacts_root": str(artifact_root), "reports_root": str(report_root)},
    }
    atomic_json(report_root / "results.json", result)
    _write_markdown(result, report_root / "RESULTS.md")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run_e11_task2_matrix_projection_precheck")
    parser.add_argument("--config", default="configs/e11/task2_matrix_projection_precheck.yaml")
    args = parser.parse_args(argv)
    result = run_precheck(ROOT / args.config)
    print(json.dumps({
        "run_id": result["run_id"], "verdict": result["verdict"],
        "results": result["output"]["reports_root"] + "/RESULTS.md"}, ensure_ascii=False))
    return 0 if result["verdict"]["math_all_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
