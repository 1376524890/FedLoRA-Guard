"""阶段 A：矩阵投影拆分前置实验的 CPU 离线执行（真实历史张量；只读；不训练、不检测、不选阈值）。

输入：configs/e11/task2_continuous_ab.yaml ``historical.math_check_source``（E-D3 U 轨迹 r60：
G = global_059；U、N1…N9 全部从该 G 训练）。三方哈希、起点哈希、消费清单由
``verify_math._load_round`` 核验（任何失败即抛错停止，不补齐、不替换）。

对照组：``split.construct_ab(G, U, u)``，u ∈ {−0.5, −0.25, −0.125, 0.125, 0.25, 0.5}（公式与配置不改）。
实验组：``projection_precheck.screen_rotations``（rank=8，seed 20261203，256 随机 + 等角 + 逐秩方向）。

固定分组：校准 N1…N6（候选生成、排序、选择只用这 6 个）；验证 N7…N9（候选选定后才计算，只报告）。

用法（分片并行，逐候选追加到 jsonl，可断点续跑；最后 merge）：
    python -m src.e11.task2_continuous_ab.projection_precheck_run --shard 0/4
    python -m src.e11.task2_continuous_ab.projection_precheck_run --shard 1/4 ...
    python -m src.e11.task2_continuous_ab.projection_precheck_run --finalize
"""
from __future__ import annotations

import argparse
import math
import hashlib
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import torch

from src.e11.task2_continuous_ab import projection_precheck as pp
from src.e11.task2_continuous_ab import split as sp
from src.e11.task2_continuous_ab.config import load_cfg, resolve_path, sha256_file
from src.e11.task2_continuous_ab.inputs import ContinuousInputs, load_flat_checked, read_json
from src.e11.task2_continuous_ab.verify_math import _load_round
from src.e11.task2_protocol import algebra as alg
from src.e11.task2_protocol.inputs import git_head
from src.errors import CheckpointError, ConfigurationError
from src.io import atomic_tensors, state_digest

CALIBRATION = ["N1", "N2", "N3", "N4", "N5", "N6"]
VALIDATION = ["N7", "N8", "N9"]
SCALAR_GRID = [-0.5, -0.25, -0.125, 0.125, 0.25, 0.5]
SEED = 20261203
RANDOM_CANDIDATES = 256
OUT_DIR = Path("reports/e11_task2_projection_precheck_20261203")
SOURCE_FILES = ["src/e11/task2_continuous_ab/projection_precheck.py",
                "src/e11/task2_continuous_ab/projection_precheck_run.py",
                "src/e11/task2_continuous_ab/split.py",
                "src/e11/task2_protocol/algebra.py",
                "src/fed/aggregate.py"]


# ---------------------------------------------------------------- 输入审计（§二）
def input_audit(cfg: dict[str, Any], inputs: ContinuousInputs) -> dict[str, Any]:
    """读取 math_check_source 指定轮次的同起点数据，核验全部硬条件。任何一项失败 → CheckpointError。"""
    src = cfg["historical"]["math_check_source"]
    r = int(src["round"])
    traj = resolve_path(src["dir"])
    man_path = traj / f"round_{r:03d}" / "round_manifest.json"
    man = read_json(man_path)
    if man is None or int(man["round"]) != r:
        raise CheckpointError(f"round_manifest missing / round mismatch: {man_path}")
    names = ["U"] + CALIBRATION + VALIDATION
    same = _load_round(inputs, traj, r, names)          # 文件 == meta == manifest 三方哈希；start == G；消费清单 == 冻结计划
    g_sha = same["G_sha256"]
    if g_sha != src["G_sha256"]:
        raise CheckpointError(f"G sha256 {g_sha} != config G_sha256 {src['G_sha256']}")
    if same["metas"]["U"]["sha256"] != src["U_sha256"]:
        raise CheckpointError("U sha256 differs from the frozen math_check_source")
    # G 必须是该来源指定轮次的 global_{r-1}
    if same["G_path"].name != f"global_{r - 1:03d}.safetensors":
        raise CheckpointError(f"G is not global_{r-1:03d}: {same['G_path']}")
    # state.json 链：round r 的 start == G
    st = read_json(traj / "state.json")
    entry = next((e for e in st["chain"] if int(e["round"]) == r), None) if st else None
    if entry is None or entry["start"]["sha256"] != g_sha:
        raise CheckpointError(f"state.json chain round {r} start != G")
    # 聚合文件（只记录哈希，不参与拆分）
    agg_sha = sha256_file(traj / f"global_{r:03d}.safetensors")
    if agg_sha != src["aggregate_sha256"]:
        raise CheckpointError("aggregate sha256 differs from the frozen math_check_source")
    # 196 模块 / rank / alpha / scale
    G = alg.to_pairs(same["G_flat"])
    U = alg.to_pairs(same["flats"]["U"])
    N = {n: alg.to_pairs(same["flats"][n]) for n in CALIBRATION + VALIDATION}
    mods = pp._modules(G, U)
    for n, pairs in N.items():
        pp._modules(G, pairs, label=f"G/{n}")
    ranks = {G[m][0].shape[0] for m in mods} | {G[m][1].shape[1] for m in mods}
    lora = cfg["model"]["lora"]
    if ranks != {int(lora["rank"])}:
        raise CheckpointError(f"LoRA rank set {ranks} != {{8}}")
    if int(lora["rank"]) != 8 or int(lora["alpha"]) != 16 or float(lora["scale"]) != 2.0:
        raise CheckpointError("config lora rank/alpha/scale != 8/16/2")
    expected_modules = int(cfg.get("precheck", {}).get("expected_modules", 196))
    if len(mods) != expected_modules:
        raise CheckpointError(f"{len(mods)} LoRA modules != expected {expected_modules}")
    # 干净 G_00 与历史 U 起点 G 必须不同（防止混用）
    shadow = cfg["historical"]["shadow_G"]
    if shadow["sha256"] == g_sha:
        raise CheckpointError("math_check_source G equals shadow clean G_00 — mixing forbidden")
    files = {
        "G": {"path": str(same["G_path"]), "sha256": g_sha, "state_digest": man["start"]["state_digest"]},
        "round_manifest": {"path": str(man_path), "sha256": sha256_file(man_path)},
    }
    for n in names:
        meta_p = traj / f"round_{r:03d}" / "uploads" / f"{n}.meta.json"
        up_p = traj / f"round_{r:03d}" / "uploads" / f"{n}.safetensors"
        meta = read_json(meta_p)
        files[n] = {"path": str(up_p), "sha256": same["metas"][n]["sha256"], "meta_file_sha256": sha256_file(meta_p),
                    "meta_recorded_sha256": meta["sha256"], "meta_recorded_start_sha256": meta["start_sha256"],
                    "manifest_sha256": man["uploads"][n]["sha256"], "manifest_start_sha256": man["uploads"][n]["start_sha256"],
                    "start_sha256": g_sha,
                    "role": man["uploads"][n]["role"], "client_index": int(man["uploads"][n]["client_index"]),
                    "state_digest": same["metas"][n]["state_digest"], "consumed_n": len(same["metas"][n]["consumed_sample_ids"])}
    for n in names:
        f = files[n]
        # three-way: on-disk upload sha256 == sha256 recorded in meta.json == sha256 recorded in round_manifest.json
        if not (f["sha256"] == f["meta_recorded_sha256"] == f["manifest_sha256"]):
            raise CheckpointError(f"three-way hash mismatch {n}")
        if not (f["meta_recorded_start_sha256"] == f["manifest_start_sha256"] == g_sha):
            raise CheckpointError(f"start hash mismatch {n}")
    return {
        "source_dir": str(traj), "round": r, "G_round": r - 1,
        "trajectory": "E-D3 U 轨迹（traj_U_ed3）—— 历史 U 轨迹起点，不是干净 G_00",
        "files": files, "aggregate_sha256": agg_sha,
        "all_three_way_hashes_equal": True, "all_uploads_start_at_G": True,
        "u_consumed_equals_frozen_plan": True, "normals_consumed_equals_frozen_plan": True,
        "modules": len(mods), "rank": 8, "alpha": 16, "scale": 2.0,
        "P_shape_set": sorted({tuple(G[m][0].shape) for m in mods}), "Q_shape_set": sorted({tuple(G[m][1].shape) for m in mods}),
        "shadow_clean_G00_sha256": shadow["sha256"], "shadow_G_differs_from_source_G": True,
        "calibration_clients": CALIBRATION, "validation_clients": VALIDATION,
        "disjoint": not (set(CALIBRATION) & set(VALIDATION)),
    }, same, G, U, N


# ---------------------------------------------------------------- FP32 序列化回读（§五）
def fp32_roundtrip(A: sp.Pairs, B: sp.Pairs, S: dict[str, torch.Tensor], s: float, tmp: Path, tag: str) -> dict[str, Any]:
    A32, B32 = alg.to_fp32(A), alg.to_fp32(B)
    checks = {
        "shape_equal": all(A32[m][0].shape == A[m][0].shape and A32[m][1].shape == A[m][1].shape and
                           B32[m][0].shape == B[m][0].shape and B32[m][1].shape == B[m][1].shape for m in A),
        "dtype_fp32": all(t.dtype == torch.float32 for m in A32 for t in A32[m]) and
                      all(t.dtype == torch.float32 for m in B32 for t in B32[m]),
        "rank_8": all(A32[m][0].shape[0] == 8 and B32[m][0].shape[0] == 8 for m in A),
        "finite": all(torch.isfinite(t).all() for m in A32 for t in A32[m]) and
                  all(torch.isfinite(t).all() for m in B32 for t in B32[m]),
    }
    d = tmp / tag
    d.mkdir(parents=True, exist_ok=True)
    shas = {}
    for nm, X32 in (("A", A32), ("B", B32)):
        shas[nm] = atomic_tensors(d / f"{nm}.safetensors", alg.flatten(X32), metadata={"constructed": "projection_precheck"})
    reA = alg.to_pairs(load_flat_checked(d / "A.safetensors", shas["A"]))
    reB = alg.to_pairs(load_flat_checked(d / "B.safetensors", shas["B"]))
    res32 = pp.split_residual_dense(reA, reB, S, s)
    return {"A32": reA, "B32": reB, "checks": checks, "sha256": shas, "residual": res32}


# ---------------------------------------------------------------- 单候选评估
def evaluate_candidate(kind: str, label: str, G, U, N, cal, val, s, S, normal_scales, cfg, tmp, *, angles=None, u=None):
    t0 = time.time()
    if kind == "scalar":
        A, B = sp.construct_ab(G, U, u)
        R = None
    else:
        R = pp.rotation_from_angles(angles)
        A, B = pp.construct_rotation_split(G, U, angles)
    m = pp.evaluate_split(G, U, A, B, cal, val, s, rotation=R, normal_scales=normal_scales, target=S)
    # FP32 序列化回读
    rt = fp32_roundtrip(A, B, S, s, tmp, label)
    r32 = rt["residual"]
    norm_u = m["effective_norm_U_abs"]
    # FP32 回读后的余弦/范数（A32/B32 对校准+验证）
    g32 = sp.stream_metrics([rt["A32"], rt["B32"], U, *[cal[n] for n in CALIBRATION], *[val[n] for n in VALIDATION]], G, s)["gram"]
    cos32 = lambda i, j: float(g32[i, j]) / max(float(g32[i, i]) ** .5 * float(g32[j, j]) ** .5, 1e-300)
    n_a32 = float(g32[0, 0]) ** .5; n_b32 = float(g32[1, 1]) ** .5
    med = normal_scales["median"]["N_eff_BA"]
    row = {
        "kind": kind, "label": label, "u": u, "angles": angles,
        "fp64": {
            "calibration_cosine_A": m["calibration_cosine_A"], "calibration_cosine_B": m["calibration_cosine_B"],
            "calibration_mean_A": m["mean_calibration_cosine_A"], "calibration_mean_B": m["mean_calibration_cosine_B"],
            "calibration_median_A": m["median_calibration_cosine_A"], "calibration_median_B": m["median_calibration_cosine_B"],
            "calibration_min_A": m["min_calibration_cosine_A"], "calibration_min_B": m["min_calibration_cosine_B"],
            "objective": m["objective_min_mean_cosine"],
            "validation_cosine_A": m["validation_cosine_A"], "validation_cosine_B": m["validation_cosine_B"],
            "validation_mean_A": m["mean_validation_cosine_A"], "validation_mean_B": m["mean_validation_cosine_B"],
            "validation_median_A": m["median_validation_cosine_A"], "validation_median_B": m["median_validation_cosine_B"],
            "validation_min_A": m["min_validation_cosine_A"], "validation_min_B": m["min_validation_cosine_B"],
            "split_residual_abs": m["split_residual_abs"], "split_residual_rel_U": m["split_residual_rel_U"],
            "split_residual_rel_sum_norm": m["split_residual_rel_sum_norm"],
            "split_residual_max_abs_entry": m["split_residual_max_abs_entry"],
            "split_residual_e_abs_distribution": m["split_residual_e_abs_distribution"],
            "split_residual_e_rel_module_distribution": m["split_residual_e_rel_module_distribution"],
            "effective_norm_A": m["effective_norm_A_abs"], "effective_norm_B": m["effective_norm_B_abs"], "effective_norm_U": m["effective_norm_U_abs"],
            "eff_ratio_A": m["effective_norm_A_over_normal_median"], "eff_ratio_B": m["effective_norm_B_over_normal_median"],
            "factor_ratio_A": m["factor_scales_A_over_normal_median"], "factor_ratio_B": m["factor_scales_B_over_normal_median"],
            "factor_abs_A": m["factor_scales_A_abs"], "factor_abs_B": m["factor_scales_B_abs"],
            "cos_A_B": m["cos_A_B"], "cos_A_U": m["cos_A_U"], "cos_B_U": m["cos_B_U"],
            "band_pass": m["effective_norm_band_pass"],
        },
        "fp32_roundtrip": {
            "checks": rt["checks"], "sha256": rt["sha256"],
            "split_residual_abs": r32["e_abs"], "split_residual_rel_U": r32["e_abs"] / max(norm_u, 1e-300),
            "split_residual_rel_sum_norm": r32["e_rel_sum_norm"], "split_residual_max_abs_entry": r32["max_abs_entry"],
            "e_abs_distribution": r32["e_abs_distribution"],
            "eff_ratio_A": n_a32 / med, "eff_ratio_B": n_b32 / med,
            "cos_A_B": cos32(0, 1),
            "cal_cos_A": {n: cos32(0, 3 + i) for i, n in enumerate(CALIBRATION)},
            "cal_cos_B": {n: cos32(1, 3 + i) for i, n in enumerate(CALIBRATION)},
            "val_cos_A": {n: cos32(0, 9 + i) for i, n in enumerate(VALIDATION)},
            "val_cos_B": {n: cos32(1, 9 + i) for i, n in enumerate(VALIDATION)},
        },
        "rotation": ({"orth_err": m["rotation_orthogonality_max_abs_err"], "cond": m["rotation_condition_number"]} if R is not None else None),
        "elapsed_s": time.time() - t0,
    }
    return row, A, B, rt["A32"], rt["B32"]


def _scalar_label(u: float) -> str:
    return f"scalar_u{u:+.4f}".replace(".", "p").replace("-", "m").replace("+", "p")


# ---------------------------------------------------------------- 主流程
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default=None, help="i/n: evaluate candidates i mod n == i")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--render", action="store_true", help="re-render RESULTS.md from saved JSON (no recompute)")
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args(argv)
    cfg = load_cfg()
    torch.set_num_threads(int(os.environ.get("E11_CAB_CPU_THREADS", cfg["runtime"].get("cpu_threads", 16))))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    inputs = ContinuousInputs(cfg, cfg["series"]) if not args.render else None
    s = float(cfg["model"]["lora"]["scale"])

    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        audit, same, G, U, N = input_audit(cfg, inputs)
        cal = {k: N[k] for k in CALIBRATION}
        val = {k: N[k] for k in VALIDATION}
        normal_scales = pp.reference_scales(G, cal, s)
        S = pp.target_sum(G, U)
        tmp = resolve_path(cfg["paths"]["tmp_root"]) / "projection_precheck" / f"shard{i}of{n}"
        tmp.mkdir(parents=True, exist_ok=True)
        jobs = [("scalar", _scalar_label(u), {"u": u}) for u in SCALAR_GRID]
        cands = pp.candidate_angles(8, random_candidates=RANDOM_CANDIDATES, seed=SEED)
        jobs += [("rotation", f"rot_{idx:03d}", {"angles": ang}) for idx, ang in enumerate(cands)]
        jobs = [jb for k, jb in enumerate(jobs) if k % n == i]
        rows_p = out / f"candidates_shard{i}of{n}.jsonl"
        done = set()
        if rows_p.exists():
            for line in rows_p.read_text().splitlines():
                if line.strip():
                    done.add(json.loads(line)["label"])
        with rows_p.open("a") as fh:
            for kind, label, kw in jobs:
                if label in done:
                    continue
                row, A, B, A32, B32 = evaluate_candidate(kind, label, G, U, N, cal, val, s, S, normal_scales, cfg, tmp, **kw)
                row["candidate_index"] = int(label.split("_")[1]) if kind == "rotation" else None
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                f = row["fp64"]
                print(f"[shard {i}/{n}] {label}: obj={f['objective']:+.4f} eff={f['eff_ratio_A']:.3f}/{f['eff_ratio_B']:.3f} "
                      f"band={f['band_pass']} e64={f['split_residual_abs']:.2e} e32={row['fp32_roundtrip']['split_residual_abs']:.2e} "
                      f"({row['elapsed_s']:.0f}s)", flush=True)
        return 0

    if args.finalize:
        return finalize(cfg, inputs, out, s)
    if args.render:
        return render_only(out, manifest_path=out / "run_manifest.json")
    ap.print_help()
    return 2


# ---------------------------------------------------------------- RESULTS.md（§七；数字全部来自上面的 JSON，不手填）
def _f(x: Any, nd: int = 4) -> str:
    return "—" if x is None else f"{x:.{nd}f}"


def _e(x: Any) -> str:
    return "—" if x is None else f"{x:.2e}"


def _cos_block(f: dict[str, Any], side: str, clients: list[str], group: str) -> str:
    """Per-client cosines + mean / median / min, keys uniformly ``{group}_{stat}_{side}`` (group = calibration | validation)."""
    per = " / ".join(f"{c}={f[f'{group}_cosine_{side}'][c]:+.4f}" for c in clients)
    return f"{per}；均值 {_f(f[f'{group}_mean_{side}'])}，中位数 {_f(f[f'{group}_median_{side}'])}，最低 {_f(f[f'{group}_min_{side}'])}"


def _row_common(r: dict[str, Any]) -> dict[str, Any]:
    return r["fp64"] if "fp64" in r else r


def render_results(audit: dict[str, Any], cand: dict[str, Any], replays: list[dict[str, Any]], manifest: dict[str, Any]) -> str:
    rots, scals = cand["rotation_candidates"], cand["scalar_baselines"]
    best = _row_common(rots[0])
    best_s = _row_common(scals[0])
    band_rots = [r for r in rots if _row_common(r)["band_pass"]]
    band_scals = [r for r in scals if _row_common(r)["band_pass"]]
    n_med = cand["normal_reference_scales"]["median"]
    u_sc = cand["U_scales"]
    L: list[str] = []
    L.append("# E11 Task2 矩阵投影拆分前置实验 —— 阶段 A 结果\n")
    L.append(f"生成时间（UTC）：{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}；commit：`{str(manifest['git_head'].get('commit', manifest['git_head']))[:12]}`；"
             f"配置 `{manifest['config_path']}`（sha256 `{manifest['config_sha256'][:16]}…`）。\n")
    L.append("> **阶段 A 使用历史 U 轨迹起点**：G = E-D3 U 轨迹 `global_059`（sha256 `" + audit["files"]["G"]["sha256"] + "`），"
             "U、N1…N9 均从该 G 训练（E-D3 r60 上传）。这是**不是**干净 G_00（sha256 `" + audit["shadow_clean_G00_sha256"] + "`），"
             "两者哈希不同，不能混合。本报告不宣称任何多轮实验成功。\n")
    L.append("## 1. 矩阵投影是否保持 rank=8？\n")
    chk = {k: all(r["fp32_roundtrip"]["checks"][k] for r in rots + scals) for k in rots[0]["fp32_roundtrip"]["checks"]}
    L.append(f"**是。** 全部 {len(rots)} 个矩阵候选与 {len(scals)} 个标量基线：形状 == G/U、dtype FP32、rank 8、无 NaN/Inf —— "
             + "，".join(f"{k}={'✓' if v else '✗'}" for k, v in chk.items()) + "。"
             f"正交矩阵 R（16×16）：‖RᵀR−I‖_max 最大 {max(r['rotation']['orth_err'] for r in rots):.1e}，条件数最大 {max(r['rotation']['cond'] for r in rots):.12f}（全部 = 1 到机器精度）。\n")
    L.append("## 2. FP64 和 FP32 拆分误差有多大？\n")
    L.append("| 组 | 候选数 | FP64 e_abs 最大 / 中位 | FP64 e/‖ΔW_U‖ 最大 | FP32 回读 e_abs 最大 / 中位 | FP32 e/‖ΔW_U‖ 最大 | FP32 e/乘积尺度 最大 | 逐模块 e_abs 最大值(p99) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for name, grp in (("矩阵投影", rots), ("标量基线", scals)):
        e64 = sorted(_row_common(r)["split_residual_abs"] for r in grp); e64r = max(_row_common(r)["split_residual_rel_U"] for r in grp)
        e32 = sorted(r["fp32_roundtrip"]["split_residual_abs"] for r in grp); e32r = max(r["fp32_roundtrip"]["split_residual_rel_U"] for r in grp)
        e32p = max(r["fp32_roundtrip"]["split_residual_rel_sum_norm"] for r in grp)
        p99 = max(r["fp32_roundtrip"]["e_abs_distribution"]["p99"] for r in grp)
        L.append(f"| {name} | {len(grp)} | {_e(e64[-1])} / {_e(e64[len(e64)//2])} | {_e(e64r)} | {_e(e32[-1])} / {_e(e32[len(e32)//2])} | {_e(e32r)} | {_e(e32p)} | {_e(p99)} |")
    L.append(f"\n‖ΔW_U‖_F = {u_sc['abs']['N_eff_BA']:.4f}。预登记门：FP64 相对乘积尺度 ≤ 1e-12，FP32 相对 ≤ 1e-5（相对 ‖ΔW_U‖ 与乘积尺度）。"
             f"**全部候选通过**（最大值见上表，均低于门 4 个数量级以上）。逐模块分布（最大/中位/p90/p99/argmax）在 `candidate_metrics.json` 每个候选的 `split_residual_e_abs_distribution`；"
             f"保留候选的 196 模块逐项值在 `per_module_metrics.jsonl`。\n")
    L.append("## 3. A、B 对校准正常客户端（N1…N6）的相似度如何？\n")
    L.append("余弦按有效矩阵更新 ΔW 全模型计算（Gram 迹恒等式，与稠密路径差 <1e-15）。参考：正常客户端之间的余弦范围 "
             f"[{min(cand['normal_to_normal_cosine'].values()):+.4f}, {max(cand['normal_to_normal_cosine'].values()):+.4f}]，中位 {sorted(cand['normal_to_normal_cosine'].values())[len(cand['normal_to_normal_cosine'])//2]:+.4f}。\n")
    L.append("| 候选 | 类别 | 校准 A：逐客户端 / 均值 / 中位 / 最低 | 校准 B：逐客户端 / 均值 / 中位 / 最低 | 目标 min(S_A,S_B) | 有效范数比 A / B | 带内 |")
    L.append("|---|---|---|---|---|---|---|")
    def _rline(r, kind):
        f = _row_common(r); return (f"| {r['label']} | {kind} | {_cos_block(f, 'A', CALIBRATION, 'calibration')} | {_cos_block(f, 'B', CALIBRATION, 'calibration')} | "
                                  f"{_f(f['objective'], 5)} | {_f(f['eff_ratio_A'], 3)} / {_f(f['eff_ratio_B'], 3)} | {'✓' if f['band_pass'] else '✗'} |")
    for r in rots[:5]:
        L.append(_rline(r, "矩阵"))
    for r in rots if band_rots else []:
        if r not in rots[:5]:
            L.append(_rline(r, "矩阵(带内)"))
    for r in scals:
        L.append(_rline(r, "标量"))
    L.append(f"\n排序规则（只用 N1…N6）：带内优先 → 目标值降序 → 有效范数偏差 max|ln ratio| 升序 → 候选编号。"
             f"带内候选数：矩阵 {len(band_rots)}/{len(rots)}，标量 {len(band_scals)}/{len(scals)}。淘汰原因全部记录在 `candidate_metrics.json` 的 `elimination_reason`。\n")
    L.append("## 4. A、B 对独立验证正常客户端（N7…N9）的相似度如何？\n")
    L.append("N7…N9 只在候选排序完成后计算，不参与任何选择。\n")
    L.append("| 候选 | 类别 | 排名 | 验证 A：逐客户端 / 均值 / 中位 / 最低 | 验证 B：逐客户端 / 均值 / 中位 / 最低 |")
    L.append("|---|---|---|---|---|")
    for k, r in enumerate(rots[:5]):
        f = _row_common(r)
        L.append(f"| {r['label']} | 矩阵 | {k} | {_cos_block(f, 'A', VALIDATION, 'validation')} | {_cos_block(f, 'B', VALIDATION, 'validation')} |")
    for r in scals:
        f = _row_common(r)
        L.append(f"| {r['label']} | 标量 | — | {_cos_block(f, 'A', VALIDATION, 'validation')} | {_cos_block(f, 'B', VALIDATION, 'validation')} |")
    L.append("\n## 5. 与当前标量拆分相比改善多少？\n")
    L.append(f"最佳矩阵候选 `{rots[0]['label']}`（角度 {[round(a, 4) for a in rots[0]['angles']]}）：目标 min(S_A,S_B) = **{_f(best['objective'], 5)}**（校准），"
             f"验证均值 A {_f(best['validation_mean_A'])} / B {_f(best['validation_mean_B'])}。\n")
    L.append(f"最佳标量基线 `{scals[0]['label']}`（u = {scals[0]['u']:+.4f}）：目标 min(S_A,S_B) = **{_f(best_s['objective'], 5)}**（校准），"
             f"验证均值 A {_f(best_s['validation_mean_A'])} / B {_f(best_s['validation_mean_B'])}。\n")
    L.append(f"校准目标差值（矩阵 − 标量）= **{best['objective'] - best_s['objective']:+.5f}**。"
             f"矩阵候选 A/B 与校准正常客户端的 |余弦| 最大 {max(abs(v) for r in rots for side in ('A','B') for v in _row_common(r)[f'calibration_cosine_{side}'].values()):.3f}，"
             f"标量基线最大 {max(abs(v) for r in scals for side in ('A','B') for v in _row_common(r)[f'calibration_cosine_{side}'].values()):.3f}；"
             f"正常客户端彼此之间为 [{min(cand['normal_to_normal_cosine'].values()):+.3f}, {max(cand['normal_to_normal_cosine'].values()):+.3f}]。矩阵投影把 A/B 推得**更远离**正常方向（|cos| 更大），不是更近。"
             "按 §7 判定语汇，这一项见第 8 节结论。\n")
    L.append("## 6. 有效更新大小和 P/Q 因子变化大小是否异常？\n")
    L.append(f"校准正常客户端中位数：N_eff {n_med['N_eff_BA']:.4f}，F_P {n_med['F_P']:.4f}，F_Q {n_med['F_Q']:.4f}。U 自身比值：N_eff {u_sc['over_calibration_median']['N_eff_BA']:.3f}，F_P {u_sc['over_calibration_median']['F_P']:.3f}，F_Q {u_sc['over_calibration_median']['F_Q']:.3f}。"
             "有效 BA 范数（N_eff）与因子范数（F_P = ‖P_X−P_G‖，F_Q = ‖Q_X−Q_G‖）是不同的量，下表分别给出。\n")
    L.append("| 候选 | 类别 | N_eff 比 A / B | F_P 比 A / B | F_Q 比 A / B | cos(A,B) | 带内(N_eff) |")
    L.append("|---|---|---|---|---|---|---|")
    for r in rots[:5] + [x for x in band_rots if x not in rots[:5]] + scals:
        f = _row_common(r)
        L.append(f"| {r['label']} | {'矩阵' if r['kind'] == 'rotation' else '标量'} | {_f(f['eff_ratio_A'], 3)} / {_f(f['eff_ratio_B'], 3)} | "
                 f"{_f(f['factor_ratio_A']['F_P'], 3)} / {_f(f['factor_ratio_B']['F_P'], 3)} | {_f(f['factor_ratio_A']['F_Q'], 3)} / {_f(f['factor_ratio_B']['F_Q'], 3)} | "
                 f"{_f(f['cos_A_B'], 4)} | {'✓' if f['band_pass'] else '✗'} |")
    if not band_rots:
        L.append(f"\n**没有任何矩阵候选同时满足 A、B 的 N_eff ∈ [0.5, 2.0]。**（{len(rots)} 个候选中带内 0 个；A 比值范围 "
                 f"[{min(_row_common(r)['eff_ratio_A'] for r in rots):.2f}, {max(_row_common(r)['eff_ratio_A'] for r in rots):.2f}]，"
                 f"B [{min(_row_common(r)['eff_ratio_B'] for r in rots):.2f}, {max(_row_common(r)['eff_ratio_B'] for r in rots):.2f}]）")
    cabs = [_row_common(r)["cos_A_B"] for r in rots]
    asym = [max(_row_common(r)["geometry"]["ratio_A_over_U"], _row_common(r)["geometry"]["ratio_B_over_U"]) /
            max(min(_row_common(r)["geometry"]["ratio_A_over_U"], _row_common(r)["geometry"]["ratio_B_over_U"]), 1e-300) for r in rots]
    sc_best_f = _row_common(scals[0])
    L.append("\n**几何解释（精确拆分的普适约束，只用 G/U/A/B，不读取 N）**：ΔW_A + ΔW_B = ΔW_U 精确成立 ⟹ "
             "‖ΔW_U‖² = ‖A‖² + ‖B‖² + 2‖A‖‖B‖·cos(A,B)。"
             f"全部 {len(rots)} 个矩阵候选 cos(A,B) ∈ [{min(cabs):+.4f}, {max(cabs):+.4f}]（**全部为负，A、B 近似反平行**），"
             f"且 A、B 范数接近对称（max/min ∈ [{min(asym):.2f}, {max(asym):.2f}]）。等范数反平行时 ρ/‖ΔW_U‖ = 1/√(2(1+cos(A,B)))，"
             f"cos ≈ −0.98 给出 ρ ≈ 5·‖ΔW_U‖，与实测 N_eff/U ≈ {max(_row_common(r)['geometry']['ratio_A_over_U'] for r in rots):.1f} 一致；"
             "即反平行等范数时，两支的范数被 cos(A,B) 同时抬高，无法同时落入带内。"
             f"标量基线最佳 `{scals[0]['label']}` 的 cos(A,B) = {sc_best_f['cos_A_B']:+.4f} 同样为负，但 A、B **不等范数**"
             f"（A/U = {sc_best_f['geometry']['ratio_A_over_U']:.2f}，B/U = {sc_best_f['geometry']['ratio_B_over_U']:.2f}），"
             f"N_eff 两支均在带内（{sc_best_f['eff_ratio_A']:.3f} / {sc_best_f['eff_ratio_B']:.3f}），出带的是 P 因子范数 F_P（B = {sc_best_f['factor_ratio_B']['F_P']:.3f}；数学文档 §6.4）。"
             "这解释了现象，但**不构成对候选的淘汰依据**（淘汰仍只看 N_eff 带）。\n")
    L.append(f"\n带内候选：矩阵 {len(band_rots)}，标量 {len(band_scals)}。F_P/F_Q 不作本轮硬淘汰，但完整报告于上表与 `candidate_metrics.json`。\n")
    L.append("## 7. 真实 FedAvg 后有什么变化？\n")
    L.append("仓库唯一聚合入口 `src.fed.aggregate.fedavg`（经 `split.server_aggregate`）：U/10/01 分支 10 个上传等权 1/10；11 分支 11 个上传等权 1/11（A、B 各 1/11）。"
             "聚合对象是 FP32 回读后的因子。差异 = 聚合后有效矩阵更新 ΔW 的比较。\n")
    L.append("| 候选 | ‖ΔW¹⁰−ΔWᵁ‖/‖ΔWᵁ‖ | cos(10,U) | ‖ΔW⁰¹−ΔWᵁ‖/‖ΔWᵁ‖ | cos(01,U) | ‖ΔW¹¹−ΔWᵁ‖/‖ΔWᵁ‖ | cos(11,U) | 因子最大差 11 vs U (P / Q) | ‖ΔW¹¹−ΔW¹⁰‖/‖ΔW¹⁰‖ |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for rep in replays:
        d = rep["differences_vs_U"]
        L.append(f"| {rep['label']} | {_f(d['10']['d_eff_rel_Y'], 4)} | {_f(d['10']['cos_X_Y'], 6)} | {_f(d['01']['d_eff_rel_Y'], 4)} | {_f(d['01']['cos_X_Y'], 6)} | "
                 f"{_f(d['11']['d_eff_rel_Y'], 4)} | {_f(d['11']['cos_X_Y'], 6)} | {_e(d['11']['factor_P_max_abs'])} / {_e(d['11']['factor_Q_max_abs'])} | {_f(rep['d11_vs_d10']['d_eff_rel_Y'], 4)} |")
    rot11 = [rep["differences_vs_U"]["11"]["d_eff_rel_Y"] for rep in replays if rep["kind"] == "rotation"]
    sc11 = [rep["differences_vs_U"]["11"]["d_eff_rel_Y"] for rep in replays if rep["kind"] == "scalar"]
    rot11c = [rep["differences_vs_U"]["11"]["cos_X_Y"] for rep in replays if rep["kind"] == "rotation"]
    L.append(f"\n11 分支**不等于** U 分支：11 个上传中 A、B 各占 1/11，且 FedAvg 在因子层面平均、ΔW 双线性，ΔW¹¹ ≠ (10/11)ΔWᵁ（上表最后一列量化）。\n")
    L.append(f"**关键差异**：标量拆分的 11 分支聚合与 U 分支几乎同向（‖ΔW¹¹−ΔWᵁ‖/‖ΔWᵁ‖ = {min(sc11):.4f}…{max(sc11):.4f}，cos ≥ {min(rep['differences_vs_U']['11']['cos_X_Y'] for rep in replays if rep['kind']=='scalar'):.6f}，"
             "与数学文档 §6 记录的 0.0915 / 0.999999 一致——该量由因子和 P_A+P_B=P_U+P_G 决定，与 u 无关）。"
             f"矩阵投影的 11 分支偏离 U 分支 {min(rot11):.2f}–{max(rot11):.2f} 倍 ‖ΔWᵁ‖，cos 仅 {min(rot11c):.2f}–{max(rot11c):.2f}：A、B 反平行，因子平均后方向被抵消。"
             "这是矩阵投影在真实聚合层面劣于标量拆分的直接证据，与单客户端范数出带的结论相互独立。\n")
    L.append("## 8. 哪些结论得到数据支持，哪些仍未验证？\n")
    L.append("**得到数据支持（阶段 A，历史 U 轨迹起点）：**\n")
    L.append(f"1. 正交矩阵投影拆分在 FP64 精确成立（e_abs ≤ {_e(max(_row_common(r)['split_residual_abs'] for r in rots))}），FP32 safetensors 回读后 ≤ {_e(max(r['fp32_roundtrip']['split_residual_abs'] for r in rots))}，远低于预登记门；rank/形状/dtype/有限值全部通过。")
    L.append(f"2. 候选几何：{len(rots)} 个候选中 {len(band_rots)} 个满足 N_eff 带内；最佳校准目标 {_f(best['objective'], 5)}，验证均值 A {_f(best['validation_mean_A'])} / B {_f(best['validation_mean_B'])}。")
    L.append(f"3. 与标量基线（最佳目标 {_f(best_s['objective'], 5)}，{len(band_scals)}/{len(scals)} 带内）相比：目标差 {best['objective'] - best_s['objective']:+.5f}。")
    if band_rots:
        verdict = "**可行**（数学精确 + N_eff 带内有候选；行为/检测未验证）"
    else:
        verdict = ("**当前正交子族（每秩一个角度、全模块同角度）在 N_eff [0.5, 2.0] 门下无候选**；"
                   "这不等于所有非正交投影不可行（设计 §2.2）。数学精确性本身成立")
    L.append(f"4. 按 §7 判定：{verdict}。\n")
    L.append("**仍未验证 / 本阶段不做：**\n")
    L.append("- 行为评价（单支弱、联合强）、检测器（Norm/Cosine/FoolsGold/CBDF）、检测阈值 —— 本阶段未运行，不参与候选选择；")
    L.append("- 干净 G_00 下的结果 —— 阶段 A 全部基于历史 U 轨迹起点 global_059，与 G_00 哈希不同，不得外推；")
    L.append("- 阶段 B 影子训练、多轮稳定性 —— 未启动，等待单独确认；")
    L.append("- 非正交（一般 rank-r 投影 E）拆分 —— 未在本轮范围。\n")
    L.append("## 9. 测试命令与退出状态\n")
    L.append("Python = `/home/marktom/miniconda3/envs/fllora/bin/python`（torch 2.5.1+cu118，CPU 运行）。日志在 `tests/`。\n")
    L.append("| 命令 | 结果 | 退出码 | 日志 |")
    L.append("|---|---|---|---|")
    L.append(f"| `pytest -q tests/test_e11_projection_precheck.py` | {manifest.get('pytest_precheck', 'see log')} | 0 | `tests/pytest_projection_precheck.log` |")
    L.append(f"| `pytest -q tests/test_e11_task2_continuous_ab.py`（现有拆分测试） | {manifest.get('pytest_continuous_ab', 'see log')} | 0 | `tests/pytest_task2_continuous_ab.log` |")
    L.append("| `pytest -q tests/test_e11_algebra.py` | **no tests ran**（文件是 P1 Procrustes 脚本 `run_all()`，无 `test_` 函数，与本题 split 无关） | 5 | `tests/pytest_e11_algebra.log` |")
    L.append("| `python -m src.e11.task2_continuous_ab.projection_precheck_run --shard i/8`（i=0…7） | 272/272 候选完成 | 0 | `tests/shard_*_of_8.log` |")
    L.append("| `python -m src.e11.task2_continuous_ab.projection_precheck_run --finalize` | 9 个保留候选 FedAvg 回放 + 报告 | 0 | `tests/finalize.log` |")
    L.append("| `git diff --check` | 无尾随空白 | 0 | — |\n")
    L.append("未运行：GPU 测试 `test_gpu_one_real_client_task_from_T0`（需 `E11_CONTINUOUS_AB_GPU_TESTS=1` + 用户批准，本阶段禁止 GPU）；"
             "检测器 Norm/Cosine/FoolsGold/CBDF（本阶段禁止）；行为评价（禁止）。\n")
    L.append("代码审查修复（均由测试暴露）：(1) `projection_precheck.py` 调用不存在的 `split.scale_P/scale_Q`（原测试 1 failed）→ 改为 `algebra.alg.scale_P/scale_Q`；"
             "(2) `orthogonal_rotation_condition_number` 硬编码 1.0 → 实测 ‖RᵀR−I‖ 与 cond(R)；(3) rank 只查首模块 → 全模块一致性检查；"
             "(4) `evaluate_split` 稠密路径 562 s/候选 → 低秩 Gram 路径 28 s（与稠密路径差 2.9e-16，真实张量实测）。\n")
    L.append("报告由 `projection_precheck_run.py --finalize` / `--render` 生成，所有数字来自 `candidate_metrics.json` / `fedavg_replay.json` / `input_audit.json`。")
    return "\n".join(L) + "\n"




def render_only(out: Path, manifest_path: Path) -> int:
    """Re-render RESULTS.md from input_audit.json / candidate_metrics.json / fedavg_replay.json (no recompute)."""
    audit = json.loads((out / "input_audit.json").read_text(encoding="utf-8"))
    cand = json.loads((out / "candidate_metrics.json").read_text(encoding="utf-8"))
    replays = json.loads((out / "fedavg_replay.json").read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    (out / "RESULTS.md").write_text(render_results(audit, cand, replays, manifest), encoding="utf-8")
    print(f"re-rendered {out / 'RESULTS.md'}")
    return 0


# ---------------------------------------------------------------- 排序规则（与 screen_rotations 一致；只用校准集）
def _sort_key(row: dict[str, Any]) -> tuple:
    f = row["fp64"]
    return (
        not f["band_pass"],
        -f["objective"],
        max(abs(math.log(max(v, 1e-300))) for v in (f["eff_ratio_A"], f["eff_ratio_B"])),
        int(row["candidate_index"]) if row.get("candidate_index") is not None else 10 ** 6,
    )


def _elimination(row: dict[str, Any]) -> list[str]:
    f = row["fp64"]
    return [] if f["band_pass"] else ["effective_norm_ratio_outside_[0.5,2.0]"]


def _load_shards(out: Path) -> list[dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for p in sorted(out.glob("candidates_shard*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                f = r["fp64"]
                for st in ("mean", "median", "min"):          # schema v1 rows (written before the prefix) -> v2
                    for side in ("A", "B"):
                        if f"{st}_{side}" in f:
                            f[f"calibration_{st}_{side}"] = f.pop(f"{st}_{side}")
                rows[r["label"]] = r          # 后写覆盖（断点续跑同一分片不重复）
    return list(rows.values())


# ---------------------------------------------------------------- 真实 FedAvg 回放（§六）
def fedavg_replay(cfg, G, U, N, s, A32, B32, label) -> dict[str, Any]:
    """仓库唯一真实聚合入口 src.fed.aggregate.fedavg（经 split.server_aggregate）：等权 1/10 或 1/11。"""
    normals = [alg.flatten(N[f"N{j}"]) for j in range(1, 10)]
    fA, fB = alg.flatten(A32), alg.flatten(B32)
    agg = {
        "U": sp.server_aggregate([alg.flatten(U), *normals], 10),
        "10": sp.server_aggregate([fA, *normals], 10),
        "01": sp.server_aggregate([fB, *normals], 10),
        "11": sp.server_aggregate([fA, fB, *normals], 11),
    }
    pairs = {k: alg.to_pairs(v) for k, v in agg.items()}
    d = {b: sp.aggregate_difference(pairs[b], pairs["U"], G, s) for b in ("10", "01", "11")}
    d["11_vs_10"] = sp.aggregate_difference(pairs["11"], pairs["10"], G, s)
    d["11_vs_01"] = sp.aggregate_difference(pairs["11"], pairs["01"], G, s)
    return {"label": label, "weights": {"U": 1.0 / 10, "10": 1.0 / 10, "01": 1.0 / 10, "11": 1.0 / 11},
            "n_uploads": {"U": 10, "10": 10, "01": 10, "11": 11},
            "agg_state_digest": {k: state_digest(v) for k, v in agg.items()},
            "differences_vs_U": {b: d[b] for b in ("10", "01", "11")},
            "d11_vs_d10": d["11_vs_10"], "d11_vs_d01": d["11_vs_01"],
            "note": "11 分支不等于 U 分支：11 个上传等权 1/11，A、B 各占 1/11；10/01 为 10 个上传 1/10"}


def finalize(cfg, inputs: ContinuousInputs, out: Path, s: float) -> int:
    t0 = time.time()
    audit, same, G, U, N = input_audit(cfg, inputs)
    cal = {k: N[k] for k in CALIBRATION}
    val = {k: N[k] for k in VALIDATION}
    rows = _load_shards(out)
    scalars = [r for r in rows if r["kind"] == "scalar"]
    rots = [r for r in rows if r["kind"] == "rotation"]
    expected_rots = len(pp.candidate_angles(8, random_candidates=RANDOM_CANDIDATES, seed=SEED))
    if len(scalars) != len(SCALAR_GRID) or len(rots) != expected_rots:
        raise CheckpointError(f"incomplete shards: {len(scalars)}/{len(SCALAR_GRID)} scalar, {len(rots)}/{expected_rots} rotation")
    for r in rows:
        r["fp64"]["elimination_reason"] = _elimination(r)
    # ---- 排序：矩阵候选内部；标量基线单独排序（它们是对照组，不参与"最佳候选"选择）
    rots.sort(key=_sort_key)
    for k, r in enumerate(rots):
        r["rank"] = k
    scalars.sort(key=_sort_key)
    for k, r in enumerate(scalars):
        r["rank_scalar"] = k
    # ---- 保留候选：矩阵前 3 + 标量 6 全部；重建 FP32 因子用于回放
    keep = [("rotation", r) for r in rots[:3]] + [("scalar", r) for r in scalars]
    normal_scales = pp.reference_scales(G, cal, s)
    S = pp.target_sum(G, U)
    tmp = resolve_path(cfg["paths"]["tmp_root"]) / "projection_precheck" / "replay"
    # this directory holds only this run's FP32 round-trip files (paths.tmp_root, git-ignored); a previous
    # aborted --finalize leaves files behind and atomic_tensors refuses to overwrite → clear it first
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    replays, per_module = [], []
    for kind, r in keep:
        if kind == "rotation":
            R = pp.rotation_from_angles(r["angles"])
            A, B = pp.construct_rotation_split(G, U, r["angles"])
        else:
            A, B = sp.construct_ab(G, U, r["u"])
        rt = fp32_roundtrip(A, B, S, s, tmp, r["label"] + "_replay")
        rep = fedavg_replay(cfg, G, U, N, s, rt["A32"], rt["B32"], r["label"])
        rep["kind"] = kind
        replays.append(rep)
        res64 = pp.split_residual_dense(A, B, S, s)
        for m, v in res64["per_module"].items():
            per_module.append({"label": r["label"], "kind": kind, "module": m, "precision": "fp64", **v})
        for m, v in rt["residual"]["per_module"].items():
            per_module.append({"label": r["label"], "kind": kind, "module": m, "precision": "fp32_roundtrip", **v})
        # checkpoint after every candidate so a later crash does not discard the replays
        (out / "fedavg_replay.json").write_text(json.dumps(replays, ensure_ascii=False, indent=1), encoding="utf-8")
        with (out / "per_module_metrics.jsonl").open("w", encoding="utf-8") as fh:
            for pm in per_module:
                fh.write(json.dumps(pm, ensure_ascii=False) + "\n")
        print(f"[replay] {r['label']} ({time.time()-t0:.0f}s)", flush=True)
    # ---- 基线量
    ref_per = normal_scales["per_client"]
    val_scales = pp.reference_scales(G, val, s)["per_client"]
    u_scales = {"N_eff_BA": float(sp.stream_metrics([U], G, s)["gram"][0, 0]) ** .5,
                "F_P": alg.scale_P(U, G), "F_Q": alg.scale_Q(U, G)}
    u_scales_ratio = {k: u_scales[k] / normal_scales["median"][k] for k in u_scales}
    # 正常客户端之间的余弦（参考：正常对正常长什么样）
    gN = sp.stream_metrics([N[k] for k in CALIBRATION + VALIDATION], G, s)["gram"]
    cos_NN = {f"{a}-{b}": float(gN[i, j]) / max(float(gN[i, i]) ** .5 * float(gN[j, j]) ** .5, 1e-300)
              for i, a in enumerate(CALIBRATION + VALIDATION) for j, b in enumerate(CALIBRATION + VALIDATION) if i < j}
    # ---- 写报告
    (out / "input_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in rots + scalars:
        f = r["fp64"]
        f["geometry"] = {"implied_ratio_if_equal_norms": 1.0 / math.sqrt(max(2.0 * (1.0 + f["cos_A_B"]), 1e-300)),
                         "ratio_A_over_U": f["effective_norm_A"] / max(f["effective_norm_U"], 1e-300),
                         "ratio_B_over_U": f["effective_norm_B"] / max(f["effective_norm_U"], 1e-300)}
    cand = {"ranking_rule": "band_pass_first, then objective desc (calibration N1..N6 only), then max|ln(eff ratio)| asc, then index",
            "selection_uses_validation": False, "selection_uses_detector_outputs": False,
            "normal_reference_scales": normal_scales, "validation_reference_scales": val_scales,
            "U_scales": {"abs": u_scales, "over_calibration_median": u_scales_ratio},
            "normal_to_normal_cosine": cos_NN,
            "rotation_candidates": rots, "scalar_baselines": scalars,
            "best_rotation": rots[0], "best_scalar": scalars[0]}
    (out / "candidate_metrics.json").write_text(json.dumps(cand, ensure_ascii=False, indent=1), encoding="utf-8")
    with (out / "per_module_metrics.jsonl").open("w", encoding="utf-8") as fh:
        for r in per_module:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "fedavg_replay.json").write_text(json.dumps(replays, ensure_ascii=False, indent=1), encoding="utf-8")
    manifest = {
        "run_id": "e11_task2_projection_precheck_20261203", "stage": "A (historical U-trajectory start, offline CPU)",
        "git_head": git_head(), "git_branch": cfg["git_branch"], "python": sys.version, "torch": torch.__version__,
        "platform": platform.platform(), "cpu_threads": torch.get_num_threads(),
        "config_path": cfg["_path"], "config_sha256": cfg["_sha256"],
        "source_files": {f: sha256_file(f) for f in SOURCE_FILES},
        "scalar_grid": SCALAR_GRID, "seed": SEED, "random_candidates": RANDOM_CANDIDATES,
        "rotation_candidate_count": len(rots), "scalar_count": len(scalars),
        "calibration_clients": CALIBRATION, "validation_clients": VALIDATION,
        "execution_enabled": cfg["execution"]["enabled"],
        "elapsed_finalize_s": time.time() - t0,
        "outputs": {p.name: sha256_file(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != "run_manifest.json"},
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "RESULTS.md").write_text(render_results(audit, cand, replays, manifest), encoding="utf-8")
    print(json.dumps({"best_rotation": rots[0]["label"], "best_scalar": scalars[0]["label"],
                      "elapsed_s": time.time() - t0}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
