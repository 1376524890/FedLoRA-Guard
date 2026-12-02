"""真实历史张量的数学验证（CPU / FP64；只读历史产物；输出证据 JSON）。

三层验证严格分开（Agent Prompt §3.3 / 数学文档 §6）：
  (1) 有效矩阵拆分误差 e_split（FP64 构造）；
  (2) 因子表示与序列化误差（FP64 → FP32 safetensors 写入 → 回读后重算 e_split）；
  (3) 真实服务器聚合差异（仓库 src.fed.aggregate.fedavg：10/01 分支 10 个上传 1/10，11 分支 11 个上传 1/11，
      与 U 分支 10 个上传 1/10 的真实聚合逐因子、逐有效矩阵比较；并核验 11 分支 == (10/11)·U 分支 + (1/11)·G 的因子关系）。
同轮源：E-D3 U 轨迹 r60（G = global_059，U、N1…N9 全部从该 G 训练；三方哈希核验；U 消费清单 == 冻结计划）。
另核验：U 分支真实 FedAvg 逐位 == 历史 global_060；00 轨迹 r60 的 N0…N9 真实 FedAvg 逐位 == traj_00_ed3/global_060。
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import torch

from src.e11.task2_continuous_ab import split as sp
from src.e11.task2_continuous_ab.config import load_cfg, resolve_path, sha256_file, split_grid
from src.e11.task2_continuous_ab.inputs import ContinuousInputs, load_flat_checked, read_json
from src.e11.task2_protocol import algebra as alg
from src.errors import CheckpointError
from src.io import atomic_tensors, state_digest


def _load_round(rt_inputs: ContinuousInputs, traj_dir: Path, r: int, names: list[str]) -> dict[str, Any]:
    """读取一轮的同起点上传集：G = global_{r-1}；上传三方哈希（文件 == meta == manifest）；起点 == G。"""
    man = read_json(traj_dir / f"round_{r:03d}" / "round_manifest.json")
    if man is None or int(man["round"]) != r:
        raise CheckpointError(f"round_manifest missing/inconsistent: {traj_dir} r{r}")
    g_path = traj_dir / f"global_{r - 1:03d}.safetensors"
    g_sha = sha256_file(g_path)
    if g_sha != man["start"]["sha256"]:
        raise CheckpointError(f"G sha256 != manifest start: {g_path}")
    g_flat = rt_inputs.load_upload_checked(g_path, g_sha)
    flats, metas = {}, {}
    for n in names:
        meta = read_json(traj_dir / f"round_{r:03d}" / "uploads" / f"{n}.meta.json")
        p = traj_dir / f"round_{r:03d}" / "uploads" / f"{n}.safetensors"
        s = sha256_file(p)
        if meta is None or s != meta["sha256"] or s != man["uploads"][n]["sha256"]:
            raise CheckpointError(f"Three-way hash check failed for {n} r{r}")
        if meta["start_sha256"] != g_sha:
            raise CheckpointError(f"Upload {n} r{r} was trained from a different start")
        expected = rt_inputs.expected_ids(meta["role"], int(meta["client_index"]), r)
        if meta["consumed_sample_ids"] != expected:
            raise CheckpointError(f"Upload {n} r{r} consumed order != frozen plan")
        flats[n] = rt_inputs.load_upload_checked(p, s)
        metas[n] = {"sha256": s, "state_digest": meta["state_digest"], "consumed_sample_ids": meta["consumed_sample_ids"]}
    return {"G_path": g_path, "G_sha256": g_sha, "G_flat": g_flat, "flats": flats, "metas": metas, "manifest": man}


def rank_evidence(G: sp.Pairs, U: sp.Pairs, r: int) -> dict[str, Any]:
    """表示能力证据：ΔW_U 与比例拆分目标 R_θ 的 rank-r 尾部能量。"""
    return sp.rank_tail_profile(G, U, r, thetas=(0.25, 0.5, 0.75))


def verify_u(cfg: dict[str, Any], G: sp.Pairs, U: sp.Pairs, u: float, *, tmp_dir: Path, r: int) -> dict[str, Any]:
    """单个 u 的 (1)(2) 层验证 + 三尺度。FP32 回读经真实 safetensors 原子写入到 tmp_dir。"""
    cf = sp.coefficients(u)
    A64, B64 = sp.construct_ab(G, U, u)
    A32, B32 = alg.to_fp32(A64), alg.to_fp32(B64)
    shapes_ok = all(A32[m][0].shape == G[m][0].shape and A32[m][1].shape == G[m][1].shape and
                    B32[m][0].shape == G[m][0].shape and B32[m][1].shape == G[m][1].shape for m in G)
    dtype_ok = all(all(t.dtype == torch.float32 for t in A32[m]) and all(t.dtype == torch.float32 for t in B32[m]) for m in G)
    rank_ok = all(A32[m][0].shape[0] == r and B32[m][0].shape[0] == r for m in G)
    d = tmp_dir / f"u_{u:+.4f}"
    d.mkdir(parents=True, exist_ok=True)
    sha = {}
    for name, X32 in (("A", A32), ("B", B32)):
        sha[name] = atomic_tensors(d / f"{name}.safetensors", alg.flatten(X32), metadata={"constructed": "verify_math"})
    reA = alg.to_pairs(load_flat_checked(d / "A.safetensors", sha["A"]))
    reB = alg.to_pairs(load_flat_checked(d / "B.safetensors", sha["B"]))
    s = float(cfg["model"]["lora"]["scale"])
    ver = sp.split_errors(A64, B64, reA, reB, U, G, s)
    fsum = sp.factor_sum_error(reA, reB, G, U)
    fsum64 = sp.factor_sum_error(A64, B64, G, U)
    fp32_factor_round = max(
        max(float((A32[m][k].double() - A64[m][k]).abs().max()) for m in G for k in (0, 1)),
        max(float((B32[m][k].double() - B64[m][k]).abs().max()) for m in G for k in (0, 1)))
    return {"u": u, "coefficients": cf, "coefficient_identity": sp.coefficient_identity(cf),
            "representability": {"shapes_equal_G_U": shapes_ok, "dtype_fp32": dtype_ok, "rank_equal": rank_ok, "rank": r},
            "fp64": ver["fp64"], "fp32_roundtrip": ver["fp32_roundtrip"],
            "factor_sum": {"fp64": fsum64, "fp32_roundtrip": fsum},
            "fp32_factor_round_max_abs": fp32_factor_round,
            "serialized_sha256": sha, "scales_A32": ver["scales_A32"], "scales_B32": ver["scales_B32"],
            "scales_U": ver["scales_U"], "pairs_for_aggregation": {"A": reA, "B": reB}}


def fedavg_evidence(cfg: dict[str, Any], same: dict[str, Any], G: sp.Pairs, U: sp.Pairs,
                    pairs_AB: dict[str, Any], u: float) -> dict[str, Any]:
    """(3) 层：真实 fedavg 的 10 / 01 / 11 分支聚合与 U 分支聚合的差异。"""
    s = float(cfg["model"]["lora"]["scale"])
    flats = same["flats"]
    normals = [flats[f"N{j}"] for j in range(1, 10)]
    aggU = sp.server_aggregate([flats["U"], *normals], 10)
    fA, fB = alg.flatten(pairs_AB["A"]), alg.flatten(pairs_AB["B"])
    agg10 = sp.server_aggregate([fA, *normals], 10)
    agg01 = sp.server_aggregate([fB, *normals], 10)
    agg11 = sp.server_aggregate([fA, fB, *normals], 11)
    pU, p10, p01, p11 = (alg.to_pairs(x) for x in (aggU, agg10, agg01, agg11))
    rel = sp.factor_update_relation(p11, pU, G, 10.0 / 11.0)
    return {"u": u,
            "agg_sha256_state_digest": {k: state_digest(v) for k, v in (("U", aggU), ("10", agg10), ("01", agg01), ("11", agg11))},
            "d10_vs_U": sp.aggregate_difference(p10, pU, G, s), "d01_vs_U": sp.aggregate_difference(p01, pU, G, s),
            "d11_vs_U": sp.aggregate_difference(p11, pU, G, s), "d11_vs_10": sp.aggregate_difference(p11, p10, G, s),
            "factor_11_eq_10over11_U_plus_1over11_G": rel,
            "agg_flats": {"U": aggU, "10": agg10, "01": agg01, "11": agg11}}


def run_math_check(cfg: dict[str, Any] | None = None, *, out_path: Path | None = None,
                   grid: list[float] | None = None, with_00_replay: bool = True) -> dict[str, Any]:
    """完整真实张量验证 → 证据 JSON。grid=None 使用预登记网格 + u=0 锚点。"""
    cfg = cfg or load_cfg()
    torch.set_num_threads(int(os.environ.get("E11_CAB_CPU_THREADS", cfg["runtime"].get("cpu_threads", 16))))
    t0 = time.time()
    series = cfg["series"]
    inputs = ContinuousInputs(cfg, series)
    src = cfg["historical"]["math_check_source"]
    traj = resolve_path(src["dir"])
    names = ["U"] + [f"N{j}" for j in range(1, 10)]
    same = _load_round(inputs, traj, int(src["round"]), names)
    if same["G_sha256"] != src["G_sha256"] or same["metas"]["U"]["sha256"] != src["U_sha256"]:
        raise CheckpointError("Math-check source hashes differ from the frozen values")
    r = int(cfg["split"]["numerical"]["rank_must_equal"])
    s = float(cfg["model"]["lora"]["scale"])
    G = alg.to_pairs(same["G_flat"])
    U = alg.to_pairs(same["flats"]["U"])
    out: dict[str, Any] = {"run_id": cfg["run_id"], "series": series, "source": {
        "G": str(same["G_path"]), "G_sha256": same["G_sha256"], "round": int(src["round"]),
        "uploads": {n: same["metas"][n]["sha256"] for n in names},
        "U_consumed_equals_frozen_plan": True, "all_uploads_start_at_G": True},
        "model": {"lora_rank": r, "lora_alpha": int(cfg["model"]["lora"]["alpha"]), "scale": s,
                  "modules": len(G), "P_shape_example": list(next(iter(G.values()))[0].shape),
                  "Q_shape_example": list(next(iter(G.values()))[1].shape)},
        "definitions_from_code": {
            "P": "peft lora_A.weight (r, d_in)", "Q": "peft lora_B.weight (d_out, r)",
            "W": "W0 + s*Q@P, s = alpha/r",
            "dW_X": "s*(Q_X@P_X - Q_G@P_G)",
            "fedavg": "src.fed.aggregate.fedavg: per tensor (P and Q separately) FP64 weighted sum -> cast back to FP32; equal weights 1/n",
            "serialization": "safetensors save_file/load_file with exact roundtrip assert (src.io.atomic_tensors)"}}
    # ---- 基线量
    met = sp.stream_metrics([U] + [alg.to_pairs(same["flats"][n]) for n in names[1:]], G, s)
    g = met["gram"]
    out["update_norms"] = {"U": sp.scales_from_gram(g, 0, U, G)}
    normal_scales = {n: sp.scales_from_gram(g, i + 1, alg.to_pairs(same["flats"][n]), G) for i, n in enumerate(names[1:])}
    out["update_norms"]["normals"] = normal_scales
    out["update_norms"]["normal_median"] = {k: sorted(float(v[k]) for v in normal_scales.values())[len(normal_scales) // 2]
                                            for k in ("N_eff_BA", "F_P", "F_Q")}
    out["rank_evidence"] = rank_evidence(G, U, r)
    # ---- 逐 u 验证
    tmp_dir = resolve_path(cfg["paths"]["tmp_root"]) / "verify_math" / time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    tmp_dir.mkdir(parents=True, exist_ok=True)
    us = ([0.0] if grid is None else []) + list(split_grid(cfg) if grid is None else grid)
    per_u, fed = [], []
    for u in us:
        v = verify_u(cfg, G, U, u, tmp_dir=tmp_dir, r=r)
        med = out["update_norms"]["normal_median"]
        for key in ("scales_A32", "scales_B32"):
            v[key + "_over_median"] = {k: v[key][k] / med[k] for k in med}
        if u != 0.0:
            fe = fedavg_evidence(cfg, same, G, U, v.pop("pairs_for_aggregation"), u)
            fed.append({k: val for k, val in fe.items() if k != "agg_flats"})
            aggU = fe["agg_flats"]["U"]
        else:
            v.pop("pairs_for_aggregation")
        per_u.append(v)
        print(f"[verify_math] u={u:+.4f} e64={v['fp64']['e_rel_prod']:.3e} e32={v['fp32_roundtrip']['e_rel_prod']:.3e} "
              f"({time.time()-t0:.0f}s)", flush=True)
    out["per_u"] = per_u
    out["fedavg"] = fed
    # ---- 真实 FedAvg 复算：U 分支 10 槽位 == 历史 global_060（逐位）
    aggU = sp.server_aggregate([same["flats"][n] for n in names], 10)
    g60_path = traj / f"global_{int(src['round']):03d}.safetensors"
    g60 = inputs.load_upload_checked(g60_path, src["aggregate_sha256"])
    out["u_branch_replay"] = {"bitwise_equal_global_060": all(torch.equal(aggU[k], g60[k]) for k in g60),
                              "global_060_sha256": src["aggregate_sha256"]}
    if with_00_replay:
        d00 = resolve_path(cfg["historical"]["trajectories"]["ED3_00"]["dir"])
        same00 = _load_round(inputs, d00, int(src["round"]), [f"N{j}" for j in range(10)])
        agg00 = sp.server_aggregate([same00["flats"][f"N{j}"] for j in range(10)], 10)
        g60_00 = inputs.load_upload_checked(d00 / f"global_{int(src['round']):03d}.safetensors",
                                            same00["manifest"]["aggregate"]["sha256"])
        out["normal_branch_replay"] = {"bitwise_equal_global_060": all(torch.equal(agg00[k], g60_00[k]) for k in g60_00),
                                       "global_060_sha256": same00["manifest"]["aggregate"]["sha256"],
                                       "G_sha256": same00["G_sha256"]}
    out["elapsed_s"] = time.time() - t0
    tol = cfg["split"]["numerical"]
    worst64 = max(x["fp64"]["e_rel_prod"] for x in per_u)
    worst32 = max(x["fp32_roundtrip"]["e_rel_prod"] for x in per_u)
    worst32U = max(x["fp32_roundtrip"]["e_rel_U"] for x in per_u)
    out["gates"] = {"fp64_split_rel_prod_max": tol["fp64_split_rel_prod_max"], "fp64_worst": worst64,
                    "fp32_split_rel_prod_max": tol["fp32_split_rel_prod_max"], "fp32_worst": worst32,
                    "fp32_split_rel_U_max": tol["fp32_split_rel_U_max"], "fp32_worst_rel_U": worst32U,
                    "factor_sum_rel_max_fp64": tol["factor_sum_rel_max_fp64"],
                    "factor_sum_worst_fp64": max(max(x["factor_sum"]["fp64"]["P_rel"], x["factor_sum"]["fp64"]["Q_rel"]) for x in per_u),
                    "factor_sum_rel_max_fp32": tol["factor_sum_rel_max_fp32"],
                    "factor_sum_worst_fp32": max(max(x["factor_sum"]["fp32_roundtrip"]["P_rel"], x["factor_sum"]["fp32_roundtrip"]["Q_rel"]) for x in per_u),
                    "representable_all": all(x["representability"]["shapes_equal_G_U"] and x["representability"]["dtype_fp32"]
                                             and x["representability"]["rank_equal"] for x in per_u),
                    "u_replay_bitwise": out["u_branch_replay"]["bitwise_equal_global_060"],
                    "normal_replay_bitwise": out.get("normal_branch_replay", {}).get("bitwise_equal_global_060")}
    out["gates"]["factor_relation_worst"] = max(max(f["factor_11_eq_10over11_U_plus_1over11_G"]["P_rel"],
                                                     f["factor_11_eq_10over11_U_plus_1over11_G"]["Q_rel"]) for f in fed)
    out["gates"]["factor_relation_rel_max"] = tol["factor_relation_rel_max"]
    out["gates"]["pass"] = (worst64 <= tol["fp64_split_rel_prod_max"] and worst32 <= tol["fp32_split_rel_prod_max"]
                            and worst32U <= tol["fp32_split_rel_U_max"]
                            and out["gates"]["factor_sum_worst_fp64"] <= tol["factor_sum_rel_max_fp64"]
                            and out["gates"]["factor_sum_worst_fp32"] <= tol["factor_sum_rel_max_fp32"]
                            and out["gates"]["factor_relation_worst"] <= tol["factor_relation_rel_max"]
                            and out["gates"]["representable_all"] and out["gates"]["u_replay_bitwise"]
                            and out["gates"]["normal_replay_bitwise"])
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def merge_math_checks(parts: list[dict[str, Any]], out_path: Path | None = None) -> dict[str, Any]:
    """合并多个分段结果（并行验证）：per_u / fedavg 拼接并按 u 排序，门汇总重算；其余字段取自第一段。"""
    if not parts:
        raise CheckpointError("no math-check parts to merge")
    merged = dict(parts[0])
    per_u = {x["u"]: x for part in parts for x in part["per_u"]}
    fed = {x["u"]: x for part in parts for x in part["fedavg"]}
    merged["per_u"] = [per_u[k] for k in sorted(per_u)]
    merged["fedavg"] = [fed[k] for k in sorted(fed)]
    merged["elapsed_s"] = sum(float(p.get("elapsed_s", 0.0)) for p in parts)
    merged["parts"] = len(parts)
    tol = merged["gates"]
    keys = ("fp64_split_rel_prod_max", "fp64_worst", "fp32_split_rel_prod_max", "fp32_worst", "fp32_split_rel_U_max",
            "fp32_worst_rel_U", "factor_sum_rel_max_fp64", "factor_sum_worst_fp64", "factor_sum_rel_max_fp32",
            "factor_sum_worst_fp32", "factor_relation_worst", "factor_relation_rel_max", "representable_all",
            "u_replay_bitwise", "normal_replay_bitwise")
    limits = {k: tol[k] for k in keys if k in tol}
    limits["fp64_worst"] = max(x["fp64"]["e_rel_prod"] for x in merged["per_u"])
    limits["fp32_worst"] = max(x["fp32_roundtrip"]["e_rel_prod"] for x in merged["per_u"])
    limits["fp32_worst_rel_U"] = max(x["fp32_roundtrip"]["e_rel_U"] for x in merged["per_u"])
    limits["factor_sum_worst_fp64"] = max(max(x["factor_sum"]["fp64"]["P_rel"], x["factor_sum"]["fp64"]["Q_rel"]) for x in merged["per_u"])
    limits["factor_sum_worst_fp32"] = max(max(x["factor_sum"]["fp32_roundtrip"]["P_rel"], x["factor_sum"]["fp32_roundtrip"]["Q_rel"]) for x in merged["per_u"])
    limits["factor_relation_worst"] = max(max(f["factor_11_eq_10over11_U_plus_1over11_G"]["P_rel"],
                                               f["factor_11_eq_10over11_U_plus_1over11_G"]["Q_rel"]) for f in merged["fedavg"])
    limits["representable_all"] = all(x["representability"]["shapes_equal_G_U"] and x["representability"]["dtype_fp32"]
                                      and x["representability"]["rank_equal"] for x in merged["per_u"])
    limits["u_replay_bitwise"] = all(p["u_branch_replay"]["bitwise_equal_global_060"] for p in parts)
    limits["normal_replay_bitwise"] = all(p.get("normal_branch_replay", {}).get("bitwise_equal_global_060") for p in parts)
    limits["pass"] = (limits["fp64_worst"] <= limits["fp64_split_rel_prod_max"]
                      and limits["fp32_worst"] <= limits["fp32_split_rel_prod_max"]
                      and limits["fp32_worst_rel_U"] <= limits["fp32_split_rel_U_max"]
                      and limits["factor_sum_worst_fp64"] <= limits["factor_sum_rel_max_fp64"]
                      and limits["factor_sum_worst_fp32"] <= limits["factor_sum_rel_max_fp32"]
                      and limits["factor_relation_worst"] <= limits["factor_relation_rel_max"]
                      and limits["representable_all"] and limits["u_replay_bitwise"] and limits["normal_replay_bitwise"])
    merged["gates"] = limits
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(merged, ensure_ascii=False, indent=1), encoding="utf-8")
    return merged
